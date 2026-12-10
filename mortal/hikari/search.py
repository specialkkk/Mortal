"""Inference-time search for Hikari (determinized, belief-guided Monte Carlo).

At a key decision (riichi, calls, push/fold discards, or any decision where
the policy is unsure) the searcher

1. samples ``n_worlds`` complete hidden states consistent with everything the
   player has seen: opponents' concealed hands are drawn from the belief head
   (per-tile expected counts), riichi players are given tenpai hands whose
   waits they have not passed on, and the past draws of every opponent are
   reconstructed backwards from their discards and calls;
2. builds a full wall for each world and **replays the public history** on a
   ``libriichi.arena.SearchBoard``, checking that the replay reproduces the
   player's real observation (worlds that fail any rule check are dropped);
3. copies each replayed board once per candidate action (the policy's top-k),
   applies the candidate and rolls all four seats out to the end of the kyoku
   with the policy network itself, batched over all worlds and candidates;
4. scores each rollout with a utility (score delta, or GRP expected placement
   points) and picks the action by a conservative, KL-regularised rule:
   ``argmax_a Q(a) + lam * log pi(a)``, but only moving away from the policy's
   own choice when the paired improvement is significant (``z`` standard
   errors). All candidates share the same worlds and the same rollout noise
   (common random numbers), so the comparison is paired and low variance.

This is the PIMC / Suphx pMCPA / piKL family; it needs no training. It gets
stronger as the belief heads and the policy improve, and the same machinery can
label counterfactual targets for training (Epsilon-Prism style).

Nothing here looks at hidden information: the searcher only receives the
player's own view of the mjai log (``player_view``) and its own observation.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from libriichi.arena import SearchBoard

# ---------------------------------------------------------------- tiles ----

TILE_STRS = [
    *(f'{n}m' for n in range(1, 10)), *(f'{n}p' for n in range(1, 10)), *(f'{n}s' for n in range(1, 10)),
    'E', 'S', 'W', 'N', 'P', 'F', 'C', '5mr', '5pr', '5sr',
]
TILE_ID = {s: i for i, s in enumerate(TILE_STRS)}
AKA_KIND = {34: 4, 35: 13, 36: 22}
KIND_AKA = {v: k for k, v in AKA_KIND.items()}


def kind(t: int) -> int:
    return AKA_KIND.get(t, t)


def full_set() -> np.ndarray:
    """Counts of the 136 physical tiles over the 37 tile ids."""
    c = np.full(37, 4, dtype=np.int64)
    c[34:] = 1
    for k in (4, 13, 22):
        c[k] = 3
    return c


def to_kinds(counts37: np.ndarray) -> np.ndarray:
    k = counts37[:34].copy()
    for a, n in AKA_KIND.items():
        k[n] += counts37[a]
    return k


# Riichi action indices (libriichi.consts / Mortal)
A_RIICHI, A_CHI_LOW, A_CHI_HIGH, A_PON, A_KAN, A_AGARI, A_RYUKYOKU, A_PASS = 37, 38, 40, 41, 42, 43, 44, 45


def player_view(log: Sequence, me: int) -> List[dict]:
    """The mjai events of the current kyoku as seen by seat ``me``: other
    players' starting hands and draws become ``'?'``. Accepts JSON strings or
    dicts. The mjai bot interface already receives exactly this."""
    out = []
    for ev in log:
        ev = json.loads(ev) if isinstance(ev, str) else dict(ev)
        t = ev['type']
        if t == 'start_kyoku':
            ev['tehais'] = [h if i == me else ['?'] * 13 for i, h in enumerate(ev['tehais'])]
        elif t == 'tsumo' and ev['actor'] != me:
            ev['pai'] = '?'
        out.append(ev)
    return out


# ------------------------------------------------------- history parsing ---

_AGENT_EVENTS = ('dahai', 'reach', 'chi', 'pon', 'daiminkan', 'kakan', 'ankan', 'hora', 'ryukyoku')


@dataclass
class KyokuHistory:
    me: int
    start: dict
    events: List[dict]                      # view events after start_kyoku
    ops: List[list] = field(default_factory=lambda: [[] for _ in range(4)])
    draws: List[tuple] = field(default_factory=list)  # (actor, rinshan, op index in ops[actor])
    riichi: List[Optional[int]] = field(default_factory=lambda: [None] * 4)  # event index of reach
    seen: np.ndarray = field(default_factory=lambda: np.zeros(37, dtype=np.int64))
    dora_revealed: List[int] = field(default_factory=list)
    discards: List[List[tuple]] = field(default_factory=lambda: [[] for _ in range(4)])  # (event idx, tile)

    @property
    def hidden_count(self):
        """Concealed tile count of every seat right now."""
        n = []
        for p in range(4):
            c = 13
            for op in self.ops[p]:
                if op[0] == 'draw':
                    c += 1
                elif op[0] == 'discard':
                    c -= 1
                elif op[0] == 'consume':
                    c -= len(op[1])
            n.append(c)
        return n


def parse_history(view: Sequence[dict], me: int) -> KyokuHistory:
    assert view and view[0]['type'] == 'start_kyoku', 'view must start with start_kyoku'
    start = view[0]
    h = KyokuHistory(me=me, start=start, events=list(view[1:]))
    seen = h.seen
    for t in start['tehais'][me]:
        seen[TILE_ID[t]] += 1
    d = TILE_ID[start['dora_marker']]
    seen[d] += 1
    h.dora_revealed.append(d)
    pending_rinshan = [False] * 4
    for idx, ev in enumerate(h.events):
        t = ev['type']
        if t == 'tsumo':
            a = ev['actor']
            tile = None if ev['pai'] == '?' else TILE_ID[ev['pai']]
            h.ops[a].append(['draw', tile])
            h.draws.append((a, pending_rinshan[a], len(h.ops[a]) - 1))
            pending_rinshan[a] = False
            if a == me:
                seen[tile] += 1
        elif t == 'dahai':
            a = ev['actor']
            tile = TILE_ID[ev['pai']]
            h.ops[a].append(['discard', tile, bool(ev.get('tsumogiri', False))])
            h.discards[a].append((idx, tile))
            if a != me:
                seen[tile] += 1
        elif t in ('chi', 'pon', 'daiminkan', 'ankan'):
            a = ev['actor']
            consumed = [TILE_ID[x] for x in ev['consumed']]
            h.ops[a].append(['consume', consumed])
            if a != me:
                for c in consumed:
                    seen[c] += 1
            if t in ('daiminkan', 'ankan'):
                pending_rinshan[a] = True
        elif t == 'kakan':
            a = ev['actor']
            tile = TILE_ID[ev['pai']]
            h.ops[a].append(['consume', [tile]])
            if a != me:
                seen[tile] += 1
            pending_rinshan[a] = True
        elif t == 'reach':
            h.riichi[ev['actor']] = idx
        elif t == 'dora':
            d = TILE_ID[ev['dora_marker']]
            seen[d] += 1
            h.dora_revealed.append(d)
        elif t in ('reach_accepted', 'none'):
            pass
        else:
            raise ValueError(f'unexpected event in kyoku history: {ev}')
    return h


# ------------------------------------------------------------ sampling ----

_SETS = [('seq', s * 9 + n) for s in range(3) for n in range(7)] + [('tri', k) for k in range(34)]


def _set_kinds(s):
    return [s[1], s[1] + 1, s[1] + 2] if s[0] == 'seq' else [s[1]] * 3


def _take_kind(pool37: np.ndarray, k: int, rng) -> int:
    """Removes one physical tile of kind ``k`` (red or not, proportionally)."""
    choices = [k] + ([KIND_AKA[k]] if k in KIND_AKA else [])
    w = np.array([pool37[c] for c in choices], dtype=np.float64)
    t = choices[rng.choice(len(choices), p=w / w.sum())] if len(choices) > 1 else k
    pool37[t] -= 1
    assert pool37[t] >= 0
    return t


def _waits(hand37: List[int]) -> List[int]:
    c = np.zeros(34, dtype=np.uint8)
    for t in hand37:
        c[kind(t)] += 1
    out = []
    for k in range(34):
        if c[k] >= 4:
            continue
        c[k] += 1
        if SearchBoard.shanten(c.tolist()) == -1:
            out.append(k)
        c[k] -= 1
    return out


def _remaining_expected(count_probs, held):
    """E[(N_k - held_k)^+] for every kind k, from the belief head's count
    distribution ``count_probs`` (34, 5) over N_k = 0..4."""
    c = np.arange(5)[None, :]
    return (count_probs * np.maximum(c - held[:, None], 0)).sum(-1)


def sample_general_hand(pool37, n, weights34, rng, count_probs=None):
    """``n`` tiles without replacement. Without ``count_probs`` a tile of kind
    k is picked with probability proportional to ``weights34[k]`` (the belief's
    expected count). With the belief head's per-tile count distribution
    ``count_probs`` (34, 5), the weight of kind k after already holding c_k
    copies is the *remaining* expected count E[(N_k - c_k)^+], so a tile the
    belief puts at "exactly one copy" is rarely drawn twice and a tile it is
    sure the opponent does not hold is (almost) never drawn."""
    hand = []
    held = np.zeros(34, dtype=np.int64)
    for _ in range(n):
        kinds = to_kinds(pool37).astype(np.float64)
        w = weights34 if count_probs is None else _remaining_expected(count_probs, held) + 1e-4
        p = np.where(kinds > 0, w, 0.0)
        if p.sum() <= 0:
            p = kinds
        k = rng.choice(34, p=p / p.sum())
        hand.append(_take_kind(pool37, k, rng))
        held[k] += 1
    return hand


def sample_tenpai_hand(pool37, n, weights34, rng, forbidden_waits=(), tries=64, wait_probs=None, n_cands=4):
    """A tenpai hand of ``n`` (= 13 - 3 * melds) tiles, built as a complete hand
    of n + 1 tiles (sets + pair, weighted by the belief) minus one tile, whose
    waits avoid ``forbidden_waits`` (tiles the player would have won on).
    With the wait head's per-tile probabilities ``wait_probs`` (34,), up to
    ``n_cands`` valid hands are drawn and one is kept with probability
    proportional to the mean wait probability of its waits (a cheap
    sampling-importance-resampling step towards the wait belief).
    Returns ``None`` if no such hand is found."""
    if wait_probs is not None and n_cands > 1:
        cands = []
        budget = tries
        while len(cands) < n_cands and budget > 0:
            pool = pool37.copy()
            h = sample_tenpai_hand(pool, n, weights34, rng, forbidden_waits, tries=min(budget, 16))
            budget -= 16
            if h is None:
                continue
            cands.append((h, pool, float(np.mean(wait_probs[_waits(h)]))))
        if not cands:
            return None
        sc = np.array([c[2] for c in cands]) + 1e-6
        h, pool, _ = cands[rng.choice(len(cands), p=sc / sc.sum())]
        pool37[:] = pool
        return h
    forbidden = set(forbidden_waits)
    n_sets = (n + 1 - 2) // 3
    w = np.maximum(weights34, 1e-3)
    for _ in range(tries):
        pool = pool37.copy()
        tiles = []
        ok = True
        for _ in range(n_sets):
            kinds = to_kinds(pool)
            sw = []
            for s in _SETS:
                ks = _set_kinds(s)
                need = np.bincount(ks, minlength=34)
                sw.append(float(np.prod(w[ks])) if (kinds >= need).all() else 0.0)
            sw = np.array(sw)
            if sw.sum() <= 0:
                ok = False
                break
            s = _SETS[rng.choice(len(_SETS), p=sw / sw.sum())]
            tiles += [_take_kind(pool, k, rng) for k in _set_kinds(s)]
        if not ok:
            continue
        kinds = to_kinds(pool)
        pw = np.where(kinds >= 2, w ** 2, 0.0)
        if pw.sum() <= 0:
            continue
        pk = rng.choice(34, p=pw / pw.sum())
        tiles += [_take_kind(pool, pk, rng), _take_kind(pool, pk, rng)]
        drop = int(rng.integers(len(tiles)))
        pool[tiles[drop]] += 1
        del tiles[drop]
        waits = _waits(tiles)
        if waits and not (set(waits) & forbidden):
            pool37[:] = pool
            return tiles
    return None


@dataclass
class Belief:
    """Per-opponent (relative seats 1, 2, 3) expected tile counts and tenpai
    probabilities, from HikariNet's belief heads or uniform."""
    expected: np.ndarray        # (3, 34)
    tenpai: np.ndarray          # (3,)
    counts: Optional[np.ndarray] = None   # (3, 34, 5) P(opponent holds 0..4 copies)
    waits: Optional[np.ndarray] = None    # (3, 34) P(tile is a wait | tenpai)

    @staticmethod
    def uniform():
        return Belief(np.ones((3, 34)), np.zeros(3))

    @staticmethod
    def from_outputs(out: Dict[str, torch.Tensor], i=0, *, full=True):
        """``full=False`` reproduces the old expected-count-only sampler."""
        hand = out['hand_logits'][i].float().softmax(-1)              # (3, 34, 5)
        exp = (hand * torch.arange(5, dtype=hand.dtype, device=hand.device)).sum(-1)
        ten = out['tenpai_logits'][i].float().sigmoid()
        if not full:
            return Belief(exp.cpu().numpy() + 1e-3, ten.cpu().numpy())
        waits = out['wait_logits'][i].float().sigmoid()
        return Belief(exp.cpu().numpy() + 1e-3, ten.cpu().numpy(), hand.cpu().numpy(), waits.cpu().numpy())


def _assign_past_draws(ops, hand, rng):
    """Walks an opponent's ops backwards from its current concealed ``hand``
    and fills in the unknown draws. Returns the 13-tile haipai."""
    hand = list(hand)
    for i in range(len(ops) - 1, -1, -1):
        op = ops[i]
        if op[0] == 'discard':
            hand.append(op[1])
        elif op[0] == 'consume':
            hand += op[1]
        elif op[0] == 'draw':
            nxt = None
            for later in ops[i + 1:]:
                if later[0] == 'draw':
                    break
                if later[0] == 'discard':
                    nxt = later
                    break
            if op[1] is not None:
                t = op[1]
            elif nxt is not None and nxt[2]:
                t = nxt[1]
            else:
                cand = [x for x in hand if nxt is None or x != nxt[1]] or hand
                t = cand[int(rng.integers(len(cand)))]
            hand.remove(t)
            op[1] = t
    if len(hand) != 13:
        raise ValueError(f'inconsistent reconstruction: {len(hand)} tiles at start')
    return hand


def sample_world(hist: KyokuHistory, belief: Belief, rng, *, use_tenpai_head=True):
    """Returns the kwargs of ``SearchBoard(...)`` for one hidden state
    consistent with ``hist``."""
    me = hist.me
    pool = full_set() - hist.seen
    assert (pool >= 0).all(), 'seen more tiles than exist'
    n_hidden = hist.hidden_count
    ops = [[list(op) for op in hist.ops[p]] for p in range(4)]
    hands = {}
    order = [1, 2, 3]
    rng.shuffle(order)
    # riichi players first: they are the most constrained
    order.sort(key=lambda j: hist.riichi[(me + j) % 4] is None)
    for j in order:
        p = (me + j) % 4
        n = n_hidden[p]
        exp = belief.expected[j - 1]
        hand = None
        riichi_at = hist.riichi[p]
        want_tenpai = riichi_at is not None or (use_tenpai_head and rng.random() < belief.tenpai[j - 1])
        if want_tenpai and n % 3 == 1:
            # waits they cannot have: own discards (furiten) and, after riichi,
            # everything they let pass (they would have won)
            forbidden = {kind(t) for _, t in hist.discards[p]}
            if riichi_at is not None:
                for q in range(4):
                    forbidden |= {kind(t) for idx, t in hist.discards[q] if idx > riichi_at}
            hand = sample_tenpai_hand(pool, n, exp, rng, forbidden,
                                      wait_probs=None if belief.waits is None else belief.waits[j - 1])
        if hand is None:
            hand = sample_general_hand(pool, n, exp, rng,
                                       count_probs=None if belief.counts is None else belief.counts[j - 1])
        hands[p] = hand
    haipai = [None] * 4
    haipai[me] = [TILE_ID[t] for t in hist.start['tehais'][me]]
    for p, hand in hands.items():
        haipai[p] = _assign_past_draws(ops[p], hand, rng)
    # the draw sequence
    yama_draws, rinshan_draws = [], []
    for actor, rinshan, op_idx in hist.draws:
        tile = ops[actor][op_idx][1]
        (rinshan_draws if rinshan else yama_draws).append(tile)
    rest = []
    for t in range(37):
        rest += [t] * int(pool[t])
    rng.shuffle(rest)
    n_yama = 70 - len(yama_draws)
    n_rin = 4 - len(rinshan_draws)
    n_dora = 5 - len(hist.dora_revealed)
    need = n_yama + n_rin + n_dora + 5
    if len(rest) != need:
        raise ValueError(f'tile accounting mismatch: {len(rest)} left, need {need}')
    future = rest[:n_yama]; rest = rest[n_yama:]
    rin_rest = rest[:n_rin]; rest = rest[n_rin:]
    dora_rest = rest[:n_dora]; ura = rest[n_dora:]
    s = lambda ts: [TILE_STRS[t] for t in ts]
    start = hist.start
    return dict(
        kyoku=(start['kyoku'] - 1) + 4 * 'ESWN'.index(start['bakaze']),
        honba=start['honba'],
        kyotaku=start['kyotaku'],
        scores=list(start['scores']),
        haipai=[s(h) for h in haipai],
        yama=s(list(reversed(yama_draws + future))),
        rinshan=s(list(reversed(rinshan_draws + rin_rest))),
        dora_indicators=s(list(reversed(hist.dora_revealed + dora_rest))),
        ura_indicators=s(ura),
    )


def replay(world: dict, hist: KyokuHistory) -> SearchBoard:
    """Builds the sampled board and replays the recorded actions on it up to
    the current decision. Raises if the history is not legal in this world."""
    b = SearchBoard(**world)
    events = hist.events
    # The replayed board writes the same log as the real one, so a recorded
    # reaction is applied exactly when the board's log has reached it; at
    # every other stop all seats pass. A dora / reach_accepted event right
    # before a reaction is written by the board in the same step (new dora at
    # discard, riichi accepted on a call), so it does not count.
    agent_idx = [j for j, ev in enumerate(events) if ev['type'] in _AGENT_EVENTS]
    for j in agent_idx:
        k = j
        while k > 0 and events[k - 1]['type'] in ('dora', 'reach_accepted'):
            k -= 1
        target = k + 1   # + start_kyoku
        while b.log_len() < target:
            if b.step():
                raise ValueError('kyoku ended during replay')
        if b.log_len() != target:
            raise ValueError('replay diverged')
        ev = events[j]
        if ev['actor'] not in b.actors():
            raise ValueError('recorded actor cannot act')
        b.set_event(ev['actor'], json.dumps(ev))
        if b.step():
            raise ValueError('kyoku ended during replay')
    while b.log_len() < len(events) + 1:
        if b.step():
            raise ValueError('kyoku ended during replay')
    if hist.me not in b.actors():
        raise ValueError('replay did not reach the decision')
    return b


# -------------------------------------------------------------- utility ----

class ScoreUtility:
    """Kyoku score delta of ``me`` in thousands of points."""

    def __call__(self, me, start_scores, result, ctx=None):
        return (result[0][me] - start_scores[me]) / 1000.0


class GrpUtility:
    """Change of expected final placement points, using Mortal's GRP (the
    same reward Hikari is trained on). ``ctx['grp_history']`` holds the GRP
    feature rows of the previous kyoku starts of this game."""

    def __init__(self, grp, pts, device='cpu'):
        self.grp = grp.to(device).eval()
        self.pts = torch.tensor(pts, dtype=torch.float64, device=device)
        self.device = device
        self.cache = {}

    def expected_pts(self, rows, me):
        key = (tuple(map(tuple, rows)), me)
        if key not in self.cache:
            with torch.no_grad():
                x = torch.tensor(rows, dtype=torch.float64, device=self.device)
                logits = self.grp([x])
                m = self.grp.calc_matrix(logits)[0]          # (player, rank)
                self.cache[key] = float((m[me] * self.pts).sum())
        return self.cache[key]

    def __call__(self, me, start_scores, result, ctx=None):
        hist = list(ctx.get('grp_history', [])) if ctx else []
        k, h, kt = ctx['grand_kyoku'], ctx['honba'], ctx['kyotaku']
        before = hist + [[k, h, kt, *[s / 10000 for s in start_scores]]]
        scores, renchan, has_hora, _, kyotaku_left = result
        nk = k if renchan else k + 1
        nh = h + 1 if (renchan or not has_hora) else 0
        after = before + [[nk, nh, kyotaku_left, *[s / 10000 for s in scores]]]
        return self.expected_pts(after, me) - self.expected_pts(before, me)


def value_scale_for(value_target: Optional[dict], utility) -> float:
    """Factor that puts the value head / critic (trained on ``value_target``,
    as recorded by ``belief_train``) on the scale of the search ``utility``.
    Raises if the two measure different things."""
    if value_target is None:
        raise ValueError('checkpoint has no value_target: train the heads with hikari.belief_train '
                         '(or pass value_scale explicitly)')
    if isinstance(utility, GrpUtility):
        if value_target.get('kind') != 'grp':
            raise ValueError('value head predicts score deltas but the utility is GRP placement points')
        pts = [float(x) for x in utility.pts.tolist()]
        if [float(x) for x in value_target['pts']] != pts:
            raise ValueError(f'value head trained with pts {value_target["pts"]}, utility uses {pts}')
        return 1.0
    if value_target.get('kind') != 'score':
        raise ValueError('value head predicts GRP placement points: use GrpUtility with the same GRP / pts')
    return value_target.get('unit', 10000) / 1000.0     # ScoreUtility counts thousands of points


# -------------------------------------------------------------- searcher ---

@dataclass
class SearchConfig:
    top_k: int = 3                 # candidates: policy's top-k legal actions
    min_prob: float = 0.02         # ... with at least this probability
    n_worlds: int = 16             # sampled hidden states per decision
    trigger_max_prob: float = 0.95 # search only if the policy's top action is below this
    search_riichi: bool = True
    search_calls: bool = True      # chi / pon / kan vs pass
    search_discards: str = 'danger'  # 'all' | 'danger' (an opponent in riichi) | 'none'
    lam: float = 0.5               # weight of log pi in the selection (piKL)
    z: float = 1.0                 # required paired improvement, in standard errors
    rollout_temperature: float = 1.0
    rollout_greedy: bool = False
    belief: str = 'model'          # 'model' (count + wait sampler) | 'expected' (old: expected counts only) | 'uniform'
    max_world_tries: int = 3       # sampling attempts per world before giving up
    world_batch: Optional[int] = None  # adaptive (off by default): roll out this many worlds at a time and
    min_worlds: int = 8            # ... after min_worlds, drop candidates whose optimistic
    prune_z: float = 2.0           # ... (prune_z s.e.) improvement cannot beat the policy's choice
    version: int = 4
    amp: bool = False
    # Truncated rollouts: after this many lockstep steps, score unfinished
    # rollouts with the value head on ``me``'s observation. Only meaningful for
    # a trained Hikari checkpoint together with GrpUtility (the value head
    # predicts the GRP kyoku reward). None = play every rollout to the end.
    max_depth: Optional[int] = None
    # What scores a cut-off rollout: 'value' = the value head on ``me``'s own
    # observation; 'critic' = the oracle critic, which sees the whole sampled
    # world (opponent hands, wall) -- in a determinised rollout that hidden
    # state is known, so the perfect-information value is the better estimate.
    cutoff: str = 'value'
    # utility = value_scale * network value. The value head / critic predict
    # the training reward: GRP placement-point deltas (scale 1 with
    # GrpUtility and the same pts) or score deltas in 10k points (scale 10
    # with ScoreUtility, which counts 1k points). See ``value_scale_for``.
    value_scale: float = 1.0


@dataclass
class SearchResult:
    action: int
    policy_action: int
    searched: bool
    candidates: List[int] = field(default_factory=list)
    q: List[float] = field(default_factory=list)
    q_se: List[float] = field(default_factory=list)
    prior: List[float] = field(default_factory=list)
    worlds: int = 0
    rollout_steps: int = 0
    nn_batches: int = 0
    latency: float = 0.0
    reason: str = ''


class Searcher:
    def __init__(self, net, cfg: SearchConfig = None, *, device=None, utility=None, seed=0, critic=None):
        self.net = net.eval()
        self.critic = critic.eval() if critic is not None else None
        self.cfg = cfg or SearchConfig()
        self.device = device or next(net.parameters()).device
        self.utility = utility or ScoreUtility()
        self.rng = np.random.default_rng(seed)

    # -- network ----------------------------------------------------------
    @torch.inference_mode()
    def _forward(self, obs, masks, with_aux=False):
        obs = torch.as_tensor(np.asarray(obs), device=self.device)
        masks = torch.as_tensor(np.asarray(masks), device=self.device)
        with torch.autocast(self.device.type, enabled=self.cfg.amp):
            out = self.net(obs, masks, with_aux=with_aux)
        return out

    # -- trigger ----------------------------------------------------------
    def should_search(self, hist: KyokuHistory, mask, probs):
        cfg = self.cfg
        legal = np.flatnonzero(mask)
        if len(legal) < 2:
            return False, 'single legal action'
        if probs.max() >= cfg.trigger_max_prob:
            return False, 'policy confident'
        if mask[A_AGARI]:
            return False, 'agari available'
        if cfg.search_riichi and mask[A_RIICHI]:
            return True, 'riichi'
        if cfg.search_calls and mask[A_PASS] and mask[A_CHI_LOW:A_KAN + 1].any():
            return True, 'call'
        if mask[:37].any():
            if cfg.search_discards == 'all':
                return True, 'discard'
            if cfg.search_discards == 'danger' and any(
                    r is not None for p, r in enumerate(hist.riichi) if p != hist.me):
                return True, 'push/fold'
        return False, 'not a key decision'

    # -- main entry -------------------------------------------------------
    def decide(self, view: Sequence[dict], me: int, obs, mask, ctx=None, *, force=False) -> SearchResult:
        t0 = time.perf_counter()
        cfg = self.cfg
        mask = np.asarray(mask, dtype=bool)
        out = self._forward(np.asarray(obs)[None], mask[None], with_aux=cfg.belief in ('model', 'expected'))
        logits = out['logits'][0].float()
        probs = logits.softmax(-1).cpu().numpy()
        policy_action = int(probs.argmax())
        hist = parse_history(view, me)
        do, reason = self.should_search(hist, mask, probs)
        res = SearchResult(action=policy_action, policy_action=policy_action, searched=False, reason=reason)
        if not (do or force) or mask.sum() < 2:
            res.latency = time.perf_counter() - t0
            return res

        order = np.argsort(-probs)
        cands = [int(a) for a in order[:cfg.top_k] if mask[a] and (probs[a] >= cfg.min_prob or a == policy_action)]
        if len(cands) < 2:
            res.reason = 'one candidate'
            res.latency = time.perf_counter() - t0
            return res

        belief = (Belief.from_outputs(out, full=cfg.belief == 'model') if cfg.belief in ('model', 'expected')
                  else Belief.uniform())
        K = len(cands)
        base = cands.index(policy_action)
        logp = np.log(np.maximum(probs[cands], 1e-8))
        # optimistic bar a candidate must still be able to clear to be chosen
        need = np.maximum(0.0, -cfg.lam * (logp - logp[base]))
        rows, active = [], list(range(K))
        steps = batches = tried = 0
        max_tries = cfg.n_worlds * cfg.max_world_tries
        while len(rows) < cfg.n_worlds and len(active) > 1 and tried < max_tries:
            boards = []
            want = min(cfg.world_batch or cfg.n_worlds, cfg.n_worlds - len(rows))
            while len(boards) < want and tried < max_tries:
                tried += 1
                try:
                    b = replay(sample_world(hist, belief, self.rng), hist)
                    _, m2 = b.encode_obs(me, cfg.version)
                    if not np.array_equal(m2, mask):
                        raise ValueError('mask mismatch')
                    boards.append(b)
                except Exception:
                    continue
            if not boards:
                break
            u, st, bt = self.rollout(boards, me, [cands[k] for k in active], ctx)
            steps += st
            batches += bt
            for row in u:
                full = np.full(K, np.nan)
                full[active] = row
                rows.append(full)
            # adaptive: drop candidates that cannot beat the policy's choice
            if cfg.world_batch and len(rows) >= cfg.min_worlds:
                U = np.array(rows)
                keep = [base]
                for k in active:
                    if k == base:
                        continue
                    ok = ~np.isnan(U[:, k])
                    d = U[ok, k] - U[ok, base]
                    se_k = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else np.inf
                    if d.mean() + cfg.prune_z * se_k >= need[k]:
                        keep.append(k)
                active = sorted(keep)
        if not rows:
            res.reason = 'no consistent world'
            res.latency = time.perf_counter() - t0
            return res

        U = np.array(rows)                                   # (W, K), NaN = pruned
        n = U.shape[0]
        q = np.full(K, np.nan)
        se = np.full(K, np.inf)
        dmean = np.full(K, -np.inf)
        for k in range(K):
            ok = ~np.isnan(U[:, k])
            q[k] = U[ok, k].mean()
            d = U[ok, k] - U[ok, base]
            dmean[k] = d.mean()
            se[k] = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else (0.0 if k == base else np.inf)
        score = dmean + cfg.lam * (logp - logp[base])
        score[[k for k in range(K) if k not in active]] = -np.inf
        best = int(np.argmax(score))
        if best != base and not (dmean[best] > cfg.z * se[best] and score[best] > 0):
            best = base
        res.action = cands[best]
        res.searched = True
        res.candidates = cands
        res.q = [float(x) for x in q]
        res.q_se = [float(x) for x in se]
        res.prior = probs[cands].tolist()
        res.worlds = n
        res.rollout_steps = steps
        res.nn_batches = batches
        res.latency = time.perf_counter() - t0
        return res

    # -- rollouts ---------------------------------------------------------
    @torch.inference_mode()
    def _cutoff_values(self, boards, me):
        cfg = self.cfg
        obs_b, mask_b = SearchBoard.encode_batch(boards, [me] * len(boards), cfg.version)
        if cfg.cutoff == 'critic':
            if self.critic is None:
                raise ValueError("cutoff='critic' needs Searcher(critic=...)")
            inv = np.stack([b.encode_oracle_obs(me, cfg.version) for b in boards])
            o = torch.as_tensor(obs_b, device=self.device)
            i = torch.as_tensor(inv, device=self.device)
            with torch.autocast(self.device.type, enabled=cfg.amp):
                return self.critic(o, i).float().cpu().numpy()
        return self._forward(obs_b, mask_b, with_aux=True)['value'].float().cpu().numpy()

    def rollout(self, boards: List[SearchBoard], me: int, cands: List[int], ctx=None):
        """Plays every (world, candidate) to the end of the kyoku. All
        candidates of a world share the same rollout noise. Returns the
        utilities ``(W, K)``, the number of lockstep steps and NN batches."""
        cfg = self.cfg
        W, K = len(boards), len(cands)
        sims = []
        for w, b in enumerate(boards):
            for k, a in enumerate(cands):
                c = b.copy()
                for p in c.actors():
                    if p == me:
                        c.set_action(p, a)
                sims.append((w, k, c))
        # The other seats that can act at the root (e.g. a competing call) are
        # decided by the policy in the first lockstep below; ``me`` is set.
        root_pending = {i: True for i in range(len(sims))}
        seeds = self.rng.integers(1 << 62, size=W)
        noise_rngs = [np.random.default_rng(int(s)) for s in seeds]
        noise_cache: Dict[tuple, np.ndarray] = {}
        step_of = [0] * len(sims)
        utils = np.zeros((W, K))
        steps = batches = 0
        live = list(range(len(sims)))
        while live:
            steps += 1
            pairs = [(i, p) for i in live for p in sims[i][2].actors() if not (root_pending.get(i) and p == me)]
            if pairs:
                obs_b, mask_b = SearchBoard.encode_batch([sims[i][2] for i, _ in pairs], [p for _, p in pairs],
                                                         cfg.version)
                multi = mask_b.sum(1) > 1
                for (i, p), m, many in zip(pairs, mask_b, multi):
                    if not many:
                        sims[i][2].set_action(p, int(m.argmax()))
                if multi.any():
                    batches += 1
                    idx = np.flatnonzero(multi)
                    logits = self._forward(obs_b[idx], mask_b[idx])['logits'].float().cpu().numpy()
                    for j, lg in zip(idx, logits):
                        i, p = pairs[j]
                        w, k, b = sims[i]
                        m = mask_b[j]
                        if cfg.rollout_greedy:
                            a = int(np.argmax(lg))
                        else:
                            key = (w, step_of[i], p)
                            g = noise_cache.get(key)
                            if g is None:
                                g = noise_rngs[w].gumbel(size=lg.shape[0])
                                noise_cache[key] = g
                            a = int(np.argmax(np.where(m, lg / cfg.rollout_temperature + g, -np.inf)))
                        b.set_action(p, a)
            nxt = []
            for i in live:
                w, k, b = sims[i]
                root_pending.pop(i, None)
                step_of[i] += 1
                if b.step():
                    utils[w, k] = self.utility(me, b.start_scores, b.result(), ctx)
                else:
                    nxt.append(i)
            live = nxt
            if live and cfg.max_depth is not None and steps >= cfg.max_depth:
                v = self._cutoff_values([sims[i][2] for i in live], me)
                batches += 1
                for i, val in zip(live, v):
                    w, k, _ = sims[i]
                    utils[w, k] = float(val) * cfg.value_scale
                live = []
        return utils, steps, batches

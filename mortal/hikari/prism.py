"""Counterfactual rollout labels (Epsilon-Prism style) and expert iteration.

Plain self-play RL learns from one sampled outcome per decision, and in mahjong
that outcome is mostly luck. Prism removes most of the luck from the target:
at a decision taken from a recorded game, every candidate action is played
out on **the same wall, with the same opponent hands** to the end of the
kyoku, by the current policy for all four seats, and the GRP placement value
of each branch becomes the label. The difference between two candidates is
then mostly caused by the action itself.

Pipeline (``python -m hikari.prism ...``):

``label``  walks recorded games (arena self-play / teacher logs, or human mjai
           logs: the walls are rebuilt from the full log, the never-drawn tail
           is shuffled), picks decisions where the policy is unsure between
           several plausible actions, and rolls every candidate out
           ``rollouts`` times. All rollouts of all decisions advance in
           lockstep, so every step is one large batched forward pass.
           Labels are written to compressed ``.npz`` shards.
``train``  distils the labels into the policy (expert iteration): on the
           candidate set the target is ``pi_old(a) * exp(A(a) / tau)``, where
           ``A`` is the paired advantage of the candidate, shrunk towards 0
           by its standard error; a KL anchor to the starting network keeps
           the rest of the distribution in place.
``loop``   repeats generate (self-play with the current EMA net) -> label ->
           train, keeping a window of recent shards.

Why this is unbiased: a recorded game is a sample from the real distribution
of hidden states given the decision maker's observation, so the rollout value
of a candidate in the *true* world is an unbiased sample of its value given
the observation (with the policy as continuation). Nothing hidden leaks into
the policy input; only the label uses the true world.

Variance reduction: common random numbers (the same Gumbel noise per rollout
index, seat and step for every candidate), paired differences, and a
James-Stein-like shrinkage ``A * A^2 / (A^2 + c * se^2)`` in the loss.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import logging
import math
import os
import time
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch

from libriichi.arena import SearchBoard

from .search import (
    A_AGARI, A_CHI_LOW, A_KAN, A_PASS, A_RIICHI, TILE_ID, TILE_STRS, ScoreUtility, GrpUtility, full_set,
)
from .losses import masked_log_softmax, kl_to_anchor

log = logging.getLogger('hikari')

_AGENT_EVENTS = ('dahai', 'reach', 'chi', 'pon', 'daiminkan', 'kakan', 'ankan', 'hora', 'ryukyoku')
_KAN_EVENTS = ('daiminkan', 'ankan', 'kakan')


# ------------------------------------------------------------- config ----

@dataclass
class PrismConfig:
    top_k: int = 3                  # candidates: the policy's top-k legal actions ...
    min_prob: float = 0.03          # ... with at least this probability
    trigger_max_prob: float = 0.95  # label only decisions where the top action is below this
    # discard decisions: 'danger' = only when an opponent is in riichi (push /
    # fold), 'all', or 'none'. Riichi and call decisions are always labeled.
    discards: str = 'danger'
    rollouts: int = 8               # rollouts per candidate (shared noise across candidates)
    temperature: float = 1.0        # rollout policy temperature (Gumbel-max sampling)
    max_depth: Optional[int] = None # truncate with the value head after this many steps
    max_sims: int = 2048            # rollouts in flight (bounds memory; refilled as they end)
    max_batch: int = 4096           # forward-pass chunk
    version: int = 4
    amp: bool = False
    seed: int = 0


# ---------------------------------------------------------- game logs ----

def read_log(file) -> List[dict]:
    opener = gzip.open if str(file).endswith('.gz') else open
    with opener(file, 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def split_kyokus(events: Sequence[dict]):
    """Yields ``(start_kyoku, events_between)`` per kyoku of a full game log."""
    cur = None
    for ev in events:
        t = ev['type']
        if t == 'start_kyoku':
            cur = (ev, [])
        elif t == 'end_kyoku':
            if cur is not None:
                yield cur
            cur = None
        elif cur is not None:
            cur[1].append(ev)


def grand_kyoku(start: dict) -> int:
    return (start['kyoku'] - 1) + 4 * 'ESWN'.index(start['bakaze'])


def true_world(start: dict, events: Sequence[dict], rng) -> dict:
    """The wall of a recorded kyoku, rebuilt from its full (omniscient) log:
    real starting hands, real draw order, real dora indicators; the tiles that
    were never revealed are shuffled. Returns ``SearchBoard(**world)`` kwargs."""
    pool = full_set()
    haipai = [[TILE_ID[t] for t in h] for h in start['tehais']]
    for h in haipai:
        for t in h:
            pool[t] -= 1
    yama_draws, rinshan_draws = [], []
    doras = [TILE_ID[start['dora_marker']]]
    pool[doras[0]] -= 1
    pending_rinshan = False
    for ev in events:
        t = ev['type']
        if t == 'tsumo':
            if ev['pai'] == '?':
                raise ValueError('log is not omniscient (hidden draws)')
            tile = TILE_ID[ev['pai']]
            (rinshan_draws if pending_rinshan else yama_draws).append(tile)
            pending_rinshan = False
            pool[tile] -= 1
        elif t in _KAN_EVENTS:
            pending_rinshan = True
        elif t == 'dora':
            d = TILE_ID[ev['dora_marker']]
            doras.append(d)
            pool[d] -= 1
    if (pool < 0).any():
        raise ValueError('tile accounting mismatch')
    rest = []
    for t in range(37):
        rest += [t] * int(pool[t])
    rng.shuffle(rest)
    n_yama, n_rin, n_dora = 70 - len(yama_draws), 4 - len(rinshan_draws), 5 - len(doras)
    if len(rest) != n_yama + n_rin + n_dora + 5:
        raise ValueError('tile accounting mismatch')
    future, rest = rest[:n_yama], rest[n_yama:]
    rin_rest, rest = rest[:n_rin], rest[n_rin:]
    dora_rest, ura = rest[:n_dora], rest[n_dora:]
    s = lambda ts: [TILE_STRS[t] for t in ts]
    return dict(
        kyoku=grand_kyoku(start), honba=start['honba'], kyotaku=start['kyotaku'], scores=list(start['scores']),
        haipai=[s(h) for h in haipai],
        yama=s(list(reversed(yama_draws + future))),
        rinshan=s(list(reversed(rinshan_draws + rin_rest))),
        dora_indicators=s(list(reversed(doras + dora_rest))),
        ura_indicators=s(ura),
    )


def _clean(ev: dict) -> str:
    return json.dumps({k: v for k, v in ev.items() if k != 'meta'})


def walk_kyoku(board: SearchBoard, events: Sequence[dict], visit):
    """Replays a recorded kyoku on ``board`` and calls ``visit(board, player)``
    at every decision of every seat, before the decision is applied. Stops at
    the end of the kyoku (a win or a draw is not replayed)."""
    agent_idx = [j for j, ev in enumerate(events) if ev['type'] in _AGENT_EVENTS]
    for j in agent_idx:
        ev = events[j]
        k = j
        while k > 0 and events[k - 1]['type'] in ('dora', 'reach_accepted'):
            k -= 1
        target = k + 1  # + start_kyoku
        while True:
            if board.ended:
                return
            n = board.log_len()
            if n > target:
                raise ValueError('replay diverged')
            for p in board.actors():
                visit(board, p)
            if n == target:
                break
            board.step()  # every seat passes
        if ev['type'] in ('hora', 'ryukyoku'):
            return
        if ev['actor'] not in board.actors():
            raise ValueError('recorded actor cannot act')
        board.set_event(ev['actor'], _clean(ev))
        if board.step():
            return


def select_candidates(probs: np.ndarray, mask: np.ndarray, cfg: PrismConfig, danger: bool = False) -> Optional[List[int]]:
    """Candidate actions to label, or None if the decision is not worth it.
    ``danger``: an opponent of the deciding player is in riichi."""
    if mask.sum() < 2 or mask[A_AGARI]:
        return None
    if probs.max() >= cfg.trigger_max_prob:
        return None
    key = bool(mask[A_RIICHI]) or bool(mask[A_PASS] and mask[A_CHI_LOW:A_KAN + 1].any())
    discard_ok = cfg.discards == 'all' or (cfg.discards == 'danger' and danger)
    if not key and not (discard_ok and mask[:37].any()):
        return None
    order = np.argsort(-probs)
    top = int(order[0])
    cands = [int(a) for a in order[:cfg.top_k] if mask[a] and (probs[a] >= cfg.min_prob or a == top)]
    return cands if len(cands) >= 2 else None


# ------------------------------------------------------------ rollouts ----

@dataclass
class Job:
    board: SearchBoard        # at the decision; nothing set yet
    me: int
    cands: List[int]
    ctx: dict = field(default_factory=dict)


class RolloutEngine:
    """Plays ``(job, rollout, candidate)`` branches to the end of the kyoku with
    the policy for all four seats, lockstep-batched across all jobs."""

    def __init__(self, net, cfg: PrismConfig, *, device=None, utility=None):
        self.net = net.eval()
        self.cfg = cfg
        self.device = device or next(net.parameters()).device
        self.utility = utility or ScoreUtility()
        self.rng = np.random.default_rng(cfg.seed)
        self.stats = dict(steps=0, batches=0, rows=0)

    @torch.inference_mode()
    def forward(self, obs, masks, with_aux=False):
        out = {}
        for s in range(0, len(obs), self.cfg.max_batch):
            o = torch.as_tensor(obs[s:s + self.cfg.max_batch], device=self.device)
            m = torch.as_tensor(masks[s:s + self.cfg.max_batch], device=self.device)
            with torch.autocast(self.device.type, enabled=self.cfg.amp):
                r = self.net(o, m, with_aux=with_aux)
            for k in ('logits', 'value'):
                if k in r:
                    out.setdefault(k, []).append(r[k].float().cpu().numpy())
        return {k: np.concatenate(v) for k, v in out.items()}

    def run(self, jobs: Sequence[Job]) -> List[np.ndarray]:
        """Returns, per job, utilities of shape ``(rollouts, len(cands))``."""
        cfg = self.cfg
        R = cfg.rollouts
        results = [np.zeros((R, len(j.cands))) for j in jobs]
        queue = deque(range(len(jobs)))
        sims = []          # [job, r, k, board, root_pending, group]
        groups = {}        # group id -> rng (one per (job, rollout): common random numbers)
        next_group = 0

        def refill():
            nonlocal next_group
            while queue and len(sims) + R * len(jobs[queue[0]].cands) <= max(cfg.max_sims, R * cfg.top_k):
                j = queue.popleft()
                job = jobs[j]
                for r in range(R):
                    g = next_group
                    next_group += 1
                    groups[g] = np.random.default_rng(int(self.rng.integers(1 << 62)))
                    for k, a in enumerate(job.cands):
                        b = job.board.copy()
                        b.set_action(job.me, a)
                        sims.append([j, r, k, b, True, g, 0])

        refill()
        while sims:
            self.stats['steps'] += 1
            pairs = [(i, p) for i, s in enumerate(sims) for p in s[3].actors() if not (s[4] and p == jobs[s[0]].me)]
            if pairs:
                obs, masks = SearchBoard.encode_batch([sims[i][3] for i, _ in pairs], [p for _, p in pairs], cfg.version)
                multi = masks.sum(1) > 1
                for (i, p), m, many in zip(pairs, masks, multi):
                    if not many:
                        sims[i][3].set_action(p, int(m.argmax()))
                if multi.any():
                    idx = np.flatnonzero(multi)
                    logits = self.forward(obs[idx], masks[idx])['logits']
                    self.stats['batches'] += 1
                    self.stats['rows'] += len(idx)
                    # One (seat, action) Gumbel table per group and step: every
                    # candidate branch of the same rollout index sees the same
                    # noise (common random numbers).
                    noise = {}
                    for j_, lg in zip(idx, logits):
                        i, p = pairs[j_]
                        s = sims[i]
                        g = noise.get(s[5])
                        if g is None:
                            g = noise[s[5]] = groups[s[5]].gumbel(size=(4, lg.shape[0]))
                        a = int(np.argmax(np.where(masks[j_], lg / cfg.temperature + g[p], -np.inf)))
                        s[3].set_action(p, a)
            alive = []
            for s in sims:
                s[4] = False
                s[6] += 1
                job = jobs[s[0]]
                if s[3].step():
                    results[s[0]][s[1], s[2]] = self.utility(job.me, s[3].start_scores, s[3].result(), job.ctx)
                else:
                    alive.append(s)
            sims = alive
            if cfg.max_depth is not None and sims:
                deep = [s for s in sims if s[6] >= cfg.max_depth]
                if deep:
                    obs, masks = SearchBoard.encode_batch([s[3] for s in deep], [jobs[s[0]].me for s in deep], cfg.version)
                    v = self.forward(obs, masks, with_aux=True)['value']
                    for s, val in zip(deep, v):
                        results[s[0]][s[1], s[2]] = float(val)
                    sims = [s for s in sims if s[6] < cfg.max_depth]
            live_groups = {s[5] for s in sims}
            for g in [g for g in groups if g not in live_groups]:
                del groups[g]
            refill()
        return results


def summarize(utils: np.ndarray, prior: np.ndarray):
    """Paired advantages of the candidates against the prior-weighted mean.
    ``utils``: (R, K); ``prior``: (K,) policy probabilities of the candidates.
    Returns ``(q, adv, adv_se)``."""
    w = prior / prior.sum()
    base = utils @ w                       # (R,)
    diff = utils - base[:, None]
    R = utils.shape[0]
    adv = diff.mean(0)
    se = diff.std(0, ddof=1) / math.sqrt(R) if R > 1 else np.full(utils.shape[1], 1e3)
    return utils.mean(0), adv, se


# ------------------------------------------------------------- labeler ----

LABEL_KEYS = ('obs', 'mask', 'cands', 'prior', 'q', 'adv', 'adv_se')


class Labeler:
    def __init__(self, net, cfg: PrismConfig, *, device=None, utility=None, player_names=None):
        self.cfg = cfg
        self.engine = RolloutEngine(net, cfg, device=device, utility=utility)
        self.player_names = set(player_names) if player_names else None
        self.rng = np.random.default_rng(cfg.seed + 1)
        self.stats = dict(games=0, kyokus=0, decisions=0, labeled=0, skipped_kyokus=0)

    def decisions_of_game(self, events: Sequence[dict]):
        """All candidate decisions of one game as ``(board_copy, me, obs, mask, ctx, danger)``."""
        names = next((e.get('names') for e in events if e['type'] == 'start_game'), None) or [''] * 4
        seats = {p for p in range(4) if self.player_names is None or names[p] in self.player_names}
        out = []
        grp_history = []
        for start, evs in split_kyokus(events):
            k = grand_kyoku(start)
            ctx = dict(grand_kyoku=k, honba=start['honba'], kyotaku=start['kyotaku'], grp_history=list(grp_history))
            grp_history.append([k, start['honba'], start['kyotaku'], *[s / 10000 for s in start['scores']]])
            self.stats['kyokus'] += 1
            found = []
            # log index (start_kyoku = 0) at which each riichi became public
            riichi_at = [(j + 1, ev['actor']) for j, ev in enumerate(evs) if ev['type'] == 'reach']

            def visit(b, p):
                if p not in seats:
                    return
                obs, mask = b.encode_obs(p, self.cfg.version)
                if mask.sum() < 2 or mask[A_AGARI]:
                    return
                n = b.log_len()
                danger = any(at < n and a != p for at, a in riichi_at)
                found.append((b.copy(), p, obs, mask, ctx, danger))

            try:
                world = true_world(start, evs, self.rng)
                walk_kyoku(SearchBoard(**world), evs, visit)
            except Exception as ex:  # malformed / unsupported log: skip the kyoku
                log.debug(f'skip kyoku: {ex}')
                self.stats['skipped_kyokus'] += 1
                continue
            out += found
        self.stats['games'] += 1
        return out

    def label(self, decisions):
        """Selects decisions, runs the rollouts, returns a dict of arrays."""
        cfg = self.cfg
        if not decisions:
            return None
        self.stats['decisions'] += len(decisions)
        obs = np.stack([d[2] for d in decisions])
        masks = np.stack([d[3] for d in decisions])
        logits = self.engine.forward(obs, masks)['logits']
        probs = torch.from_numpy(logits).softmax(-1).numpy()
        jobs, rows = [], []
        for i, (b, p, _, m, ctx, danger) in enumerate(decisions):
            c = select_candidates(probs[i], m, cfg, danger)
            if c is not None:
                jobs.append(Job(b, p, c, ctx))
                rows.append(i)
        if not jobs:
            return None
        utils = self.engine.run(jobs)
        K = cfg.top_k
        n = len(jobs)
        out = dict(
            obs=obs[rows].astype(np.float16), mask=masks[rows],
            cands=np.full((n, K), -1, np.int16), prior=np.zeros((n, K), np.float32),
            q=np.zeros((n, K), np.float32), adv=np.zeros((n, K), np.float32), adv_se=np.zeros((n, K), np.float32),
        )
        for j, (job, u, i) in enumerate(zip(jobs, utils, rows)):
            pr = probs[i][job.cands]
            q, adv, se = summarize(u, pr)
            kk = len(job.cands)
            out['cands'][j, :kk] = job.cands
            out['prior'][j, :kk] = pr
            out['q'][j, :kk] = q
            out['adv'][j, :kk] = adv
            out['adv_se'][j, :kk] = se
        self.stats['labeled'] += n
        return out


def save_shard(file, arrays):
    os.makedirs(os.path.dirname(file) or '.', exist_ok=True)
    tmp = file + '.tmp.npz'
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, file)


def concat(parts):
    parts = [p for p in parts if p is not None]
    if not parts:
        return None
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def label_files(labeler: Labeler, files: Sequence[str], out_dir: str, *, games_per_shard=64, prefix='shard'):
    """Labels ``files`` (one game per file, as the arena writes them) and
    writes one shard per ``games_per_shard`` games. Returns the shard paths."""
    shards = []
    t0 = time.time()
    for s in range(0, len(files), games_per_shard):
        decisions = []
        for f in files[s:s + games_per_shard]:
            try:
                decisions += labeler.decisions_of_game(read_log(f))
            except Exception as ex:
                log.warning(f'skip {f}: {ex}')
        arrays = labeler.label(decisions)
        if arrays is None:
            continue
        name = os.path.join(out_dir, f'{prefix}_{s // games_per_shard:05d}.npz')
        save_shard(name, arrays)
        shards.append(name)
        st = labeler.stats
        log.info(f'{name}: {len(arrays["cands"])} labels; total {st["labeled"]} labels from {st["games"]} games, '
                 f'{st["labeled"] / max(time.time() - t0, 1e-9):.1f} labels/s')
    return shards


# ---------------------------------------------------------------- loss ----

def prism_targets(prior, adv, adv_se, valid, *, tau=0.5, shrink=1.0):
    """Improved policy on the candidate set: ``pi_old * exp(A_shrunk / tau)``."""
    a2 = adv * adv
    a_s = adv * a2 / (a2 + shrink * adv_se * adv_se + 1e-12)
    t = torch.log(prior.clamp_min(1e-8)) + a_s / tau
    t = t.masked_fill(~valid, -torch.inf)
    return t.softmax(-1)


def prism_loss(logits, cands, prior, adv, adv_se, *, tau=0.5, shrink=1.0):
    """Cross-entropy between the improved target and the policy renormalised
    over the candidates. Only the relative probabilities of the candidates
    are pushed; the anchor KL takes care of the rest. Returns (loss, stats)."""
    valid = cands >= 0
    lg = logits.gather(-1, cands.clamp_min(0).long())
    logp = masked_log_softmax(lg, valid)
    target = prism_targets(prior, adv, adv_se, valid, tau=tau, shrink=shrink)
    loss = -(target * logp.masked_fill(~valid, 0.)).sum(-1).mean()
    with torch.no_grad():
        agree = (logp.argmax(-1) == target.argmax(-1)).float().mean()
        moved = (target.argmax(-1) != prior.masked_fill(~valid, -1).argmax(-1)).float().mean()
    return loss, dict(target_agree=agree, target_moved=moved)


class LabelDataset(torch.utils.data.Dataset):
    def __init__(self, shards: Sequence[str]):
        parts = []
        for f in shards:
            with np.load(f) as z:
                parts.append({k: z[k] for k in LABEL_KEYS})
        self.d = concat(parts) or {k: np.zeros((0,)) for k in LABEL_KEYS}

    def __len__(self):
        return len(self.d['cands'])

    def __getitem__(self, i):
        return tuple(self.d[k][i] for k in LABEL_KEYS)


def train_on_labels(net, shards, *, device, epochs=1, batch_size=256, lr=1e-5, weight_decay=0.0, tau=0.5,
                    shrink=1.0, anchor_kl=0.1, ema=None, max_grad_norm=1.0, amp=False, anchor=None):
    """Distils the labels into ``net`` (in place). ``anchor`` is a frozen copy
    of the starting network (taken from ``net`` if not given)."""
    import copy
    ds = LabelDataset(shards)
    if len(ds) == 0:
        return {}
    anchor = anchor if anchor is not None else copy.deepcopy(net).eval().requires_grad_(False)
    net.train()
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=len(ds) > batch_size)
    sums, n = {}, 0
    for _ in range(epochs):
        for obs, mask, cands, prior, q, adv, adv_se in dl:
            obs = obs.to(device, torch.float32)
            mask = mask.to(device, torch.bool)
            cands, prior, adv, adv_se = (x.to(device) for x in (cands, prior, adv, adv_se))
            with torch.autocast(device.type, enabled=amp):
                logits = net(obs, mask, with_aux=False)['logits'].float()
                with torch.no_grad():
                    a_logits = anchor(obs, mask, with_aux=False)['logits'].float()
            pl, st = prism_loss(logits, cands, prior, adv, adv_se, tau=tau, shrink=shrink)
            kl = kl_to_anchor(logits, a_logits, mask)
            loss = pl + anchor_kl * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_grad_norm)
            opt.step()
            if ema is not None:
                ema.update(net)
            for k, v in dict(prism_loss=pl, anchor_kl=kl, **st).items():
                sums[k] = sums.get(k, 0.0) + float(v.detach() if torch.is_tensor(v) else v)
            n += 1
    net.eval()
    return {k: v / max(n, 1) for k, v in sums.items()} | {'labels': len(ds), 'updates': n}


# ----------------------------------------------------------------- CLI ----

def load_any(args, device):
    """(net, source checkpoint state or None)."""
    from .model import HikariNet, init_from_mortal, mortal_net_config
    if getattr(args, 'ckpt', None):
        from .train import load_net
        net, state = load_net(args.ckpt, device)
        if state.get('ema'):
            net.load_state_dict(state['ema'])
        return net.to(device).eval(), state
    if getattr(args, 'mortal', None):
        net = HikariNet(**mortal_net_config(args.mortal))
        init_from_mortal(net, args.mortal)
        return net.to(device).eval(), None
    raise SystemExit('need --ckpt or --mortal')


def make_utility(args):
    if not getattr(args, 'grp', None):
        return None
    from model import GRP
    st = torch.load(args.grp, weights_only=True, map_location='cpu')
    grp = GRP(**st.get('network', {}))
    grp.load_state_dict(st['model'])
    return GrpUtility(grp, [float(x) for x in args.pts.split(',')])


def save_net(file, net, src_state, **extra):
    from .train import save_ckpt
    from .model import OracleCritic
    critic = None
    if src_state and src_state.get('critic') is not None and src_state.get('critic_config'):
        critic = OracleCritic(**src_state['critic_config'])
        critic.load_state_dict(src_state['critic'])
    os.makedirs(os.path.dirname(file) or '.', exist_ok=True)
    save_ckpt(file, net, critic, **extra)


def cfg_from_args(args, device):
    return PrismConfig(top_k=args.top_k, min_prob=args.min_prob, trigger_max_prob=args.trigger,
                       discards=args.discards, rollouts=args.rollouts, temperature=args.temperature,
                       max_depth=args.max_depth, max_sims=args.max_sims, amp=device.type == 'cuda', seed=args.seed)


def _add_label_args(ap):
    ap.add_argument('--top-k', type=int, default=3)
    ap.add_argument('--min-prob', type=float, default=0.03)
    ap.add_argument('--trigger', type=float, default=0.95)
    ap.add_argument('--discards', default='danger', choices=['danger', 'all', 'none'],
                    help='which discard decisions to label (riichi / calls always): danger = an opponent is in riichi')
    ap.add_argument('--rollouts', type=int, default=8)
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--max-depth', type=int, default=None)
    ap.add_argument('--max-sims', type=int, default=2048)
    ap.add_argument('--grp', help='GRP checkpoint: label with expected placement points (recommended)')
    ap.add_argument('--pts', default='6,3,0,-9')
    ap.add_argument('--player-names', default='', help='comma separated; label only these seats')
    ap.add_argument('--games-per-shard', type=int, default=64)
    ap.add_argument('--seed', type=int, default=0)


def _add_train_args(ap):
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--tau', type=float, default=0.5, help='temperature of the advantage, in utility units')
    ap.add_argument('--shrink', type=float, default=1.0)
    ap.add_argument('--anchor-kl', type=float, default=0.1)
    ap.add_argument('--ema', type=float, default=0.999)


def main(argv=None):
    from .cli import pre_parse_config, config_defaults, fill_ckpt
    cfg = pre_parse_config(argv)
    defaults = config_defaults(cfg, 'prism')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('-c', '--config', help='shared Hikari config (see hikari/cli.py)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    subs = []
    for name in ('label', 'train', 'loop'):
        p = sub.add_parser(name)
        subs.append(p)
        p.add_argument('--ckpt', help='Hikari checkpoint')
        p.add_argument('--mortal', help='Mortal v4 checkpoint (through init_from_mortal)')
        p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
        if name in ('label', 'loop'):
            _add_label_args(p)
        if name in ('train', 'loop'):
            _add_train_args(p)
            p.add_argument('--out', required=name == 'train', help='output checkpoint / run dir')
        if name == 'label':
            p.add_argument('--logs', required=True, help='directory (recursive) or glob of *.json(.gz) game logs')
            p.add_argument('--out', required=True, help='label shard directory')
            p.add_argument('--limit', type=int, default=0, help='label at most this many games')
        if name == 'train':
            p.add_argument('--labels', required=True, help='directory or glob of label shards')
        if name == 'loop':
            p.add_argument('--iterations', type=int, default=0, help='0 = run until interrupted')
            p.add_argument('--games', type=int, default=64, help='self-play seeds per iteration (x4 hanchan)')
            p.add_argument('--window', type=int, default=8, help='train on the label shards of the last N iterations')
            p.add_argument('--gen-temperature', type=float, default=1.0)
            p.add_argument('--eval-opponent', help='e.g. mortal:/path/zeus.pth; evaluated every --eval-every iterations')
            p.add_argument('--eval-every', type=int, default=5)
            p.add_argument('--eval-seeds', type=int, default=0, help='walls on the promotion panel (default: [eval] seeds, else 250)')
            p.add_argument('--eval-extra', action='append', metavar='NAME=SPEC',
                           help='extra veto opponent, e.g. Aegis_v2=mortal:/path/Aegis_v2.pth (repeatable; adds to [eval.extra_opponents])')
    for p in subs:
        p.set_defaults(**defaults)
    args = fill_ckpt(ap.parse_args(argv))
    args.eval_section = (cfg or {}).get('eval')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    device = torch.device(args.device)
    net, src = load_any(args, device)

    if args.cmd == 'label':
        files = _glob_logs(args.logs)
        if args.limit:
            files = files[:args.limit]
        labeler = Labeler(net, cfg_from_args(args, device), device=device, utility=make_utility(args),
                          player_names=[x for x in args.player_names.split(',') if x] or None)
        shards = label_files(labeler, files, args.out, games_per_shard=args.games_per_shard)
        print(json.dumps(dict(shards=len(shards), **labeler.stats, **labeler.engine.stats)))
    elif args.cmd == 'train':
        from .train import EMA
        shards = _glob_shards(args.labels)
        ema = EMA(net, args.ema) if args.ema else None
        st = train_on_labels(net, shards, device=device, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                             tau=args.tau, shrink=args.shrink, anchor_kl=args.anchor_kl, ema=ema,
                             amp=device.type == 'cuda')
        save_net(args.out, net, src, ema=ema.net.state_dict() if ema else None, prism=st)
        print(json.dumps(st))
    else:
        run_loop(args, net, src, device)


def _glob_logs(spec):
    if os.path.isdir(spec):
        return sorted(glob.glob(os.path.join(spec, '**', '*.json*'), recursive=True))
    return sorted(glob.glob(spec))


def _glob_shards(spec):
    if os.path.isdir(spec):
        return sorted(glob.glob(os.path.join(spec, '**', '*.npz'), recursive=True))
    return sorted(glob.glob(spec))


def eval_config(args):
    """Promotion settings for ``loop``: the ``[eval]`` section of the training
    config (``-c``), so Prism and self-play share one rule; ``--eval-*``
    flags override it."""
    ev = dict(getattr(args, 'eval_section', None) or {})
    if args.eval_opponent:
        ev['opponent'] = args.eval_opponent
    if args.eval_seeds:
        ev['seeds'] = args.eval_seeds
    ev.setdefault('seeds', 250)
    ev.setdefault('chunk_seeds', min(250, ev['seeds']))
    for item in args.eval_extra or []:
        name, spec = item.split('=', 1)
        ev.setdefault('extra_opponents', {})
        ev['extra_opponents'] = dict(ev['extra_opponents'], **{name: spec})
    return ev


def run_loop(args, net, src, device):
    """generate -> label -> train, resumable from ``<out>/latest.pth``."""
    import copy
    import secrets
    from .engine import HikariEngine
    from .train import EMA, selfplay_games, gated_eval, promotion_eval, reference_groups_for, public
    from .stats import format_summary
    from .duplicate import format_eval
    out = args.out or 'runs/prism'
    os.makedirs(out, exist_ok=True)
    state_file = os.path.join(out, 'loop.json')
    st = dict(iteration=0, seed_cursor=0, seed_key=secrets.randbits(63), best=None)
    latest = os.path.join(out, 'latest.pth')
    if os.path.exists(state_file) and os.path.exists(latest):
        st = json.load(open(state_file))
        from .train import load_net
        net, _ = load_net(latest, device)
        net.eval()
        log.info(f'resumed at iteration {st["iteration"]}')
    ema = EMA(net, args.ema) if args.ema else None
    if ema is not None and os.path.exists(latest):
        s = torch.load(latest, weights_only=True, map_location='cpu')
        if s.get('ema'):
            ema.net.load_state_dict(s['ema'])
    anchor = copy.deepcopy(net).eval().requires_grad_(False)
    cfg = cfg_from_args(args, device)
    utility = make_utility(args)
    ev_cfg = eval_config(args)
    best_groups_file = os.path.join(out, 'best_groups.json')
    best_groups = json.load(open(best_groups_file)) if os.path.exists(best_groups_file) else None
    if ev_cfg.get('opponent') and best_groups is None:
        # Prism must beat the weights it started from (e.g. selfplay's
        # best.pth), not just its own first evaluation
        best_groups = reference_groups_for(os.path.join(out, 'best.pth'), ev_cfg, device, out)
        if best_groups is None:
            log.info('playing the promotion panel once with the starting weights (the bar Prism has to clear)')
            best_groups = gated_eval(ema.net if ema else net, ev_cfg['opponent'], dict(ev_cfg, gate=False), device,
                                     os.path.join(out, 'eval_games_start'))['groups']
        with open(best_groups_file, 'w') as f:
            json.dump(best_groups, f)
    while not args.iterations or st['iteration'] < args.iterations:
        it = st['iteration']
        play = ema.net if ema is not None else net
        game_dir = os.path.join(out, 'games')
        a = HikariEngine(play, name='trainee', device=device, temperature=args.gen_temperature,
                         enable_amp=device.type == 'cuda')
        b = HikariEngine(play, name='trainee', device=device, temperature=args.gen_temperature,
                         enable_amp=device.type == 'cuda')
        t0 = time.time()
        _, files = selfplay_games(lambda i: (a, b), game_dir, (st['seed_cursor'], st['seed_key']), args.games)
        st['seed_cursor'] += args.games
        t1 = time.time()
        cfg.seed = args.seed + it
        labeler = Labeler(play, cfg, device=device, utility=utility)
        shards = label_files(labeler, files, os.path.join(out, 'labels'), games_per_shard=len(files) or 1,
                             prefix=f'it{it:05d}')
        t2 = time.time()
        recent = sorted(glob.glob(os.path.join(out, 'labels', '*.npz')))
        keep = {f'it{i:05d}' for i in range(max(0, it - args.window + 1), it + 1)}
        window = [f for f in recent if os.path.basename(f)[:7] in keep]
        for f in recent:
            if os.path.basename(f)[:7] not in keep:
                os.remove(f)
        tst = train_on_labels(net, window, device=device, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                              tau=args.tau, shrink=args.shrink, anchor_kl=args.anchor_kl, ema=ema,
                              amp=device.type == 'cuda', anchor=anchor)
        t3 = time.time()
        st['iteration'] = it + 1
        rec = dict(iteration=it, gen_sec=t1 - t0, label_sec=t2 - t1, train_sec=t3 - t2, new_labels=labeler.stats['labeled'],
                   window_shards=len(window), **{k: v for k, v in tst.items()})
        if ev_cfg.get('opponent') and (it + 1) % args.eval_every == 0:
            # same promotion rule as selfplay (train.promotion_eval): paired
            # sequential gate vs the current best on the fixed panel, then the
            # veto against the extra opponents
            s, promote, extras = promotion_eval(ema.net if ema else net, ev_cfg, device, out, best_groups)
            rec['eval'] = public(s)
            if extras:
                rec['eval_extra'] = extras
            log.info(f'eval: {format_summary(s)} {format_eval(s)} -> {s["verdict"]}; {s["decision"]}')
            if promote:
                st['best'] = s['avg_pt']
                best_groups = s['groups']
                save_net(os.path.join(out, 'best.pth'), ema.net if ema else net, src, iteration=it)
                with open(best_groups_file, 'w') as f:
                    json.dump(best_groups, f)
        save_net(latest, net, src, ema=ema.net.state_dict() if ema else None, iteration=it)
        with open(state_file, 'w') as f:
            json.dump(st, f)
        with open(os.path.join(out, 'metrics.jsonl'), 'a') as f:
            f.write(json.dumps(rec, default=float) + '\n')
        log.info(json.dumps(rec, default=float))


if __name__ == '__main__':
    main()

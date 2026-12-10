"""Duplicate evaluation of Hikari with and without inference-time search.

Games are played by a small Python driver on top of ``SearchBoard`` (same
walls as the Rust arena for a given seed, same kyoku / renchan / ending rules
as ``libriichi/src/arena/game.rs``), so the searching seat can see its own
mjai view of the log. For every seed:

* one baseline game: all four seats play the plain policy (greedy);
* four search games: the searching agent sits in each seat in turn, the other
  three seats play the plain policy.

With greedy play both games are identical until the searcher first overrides
the policy, so ``rank(search, seat) - rank(baseline, seat)`` is a paired,
low-variance estimate of what search adds against the base policy.

Example (from the ``mortal`` directory)::

    python -m hikari.search_eval --mortal D:/majhongai/models/zeus.pth --seeds 50 \
        --device cuda --worlds 16 --top-k 3 --belief uniform
    python -m hikari.search_eval --ckpt runs/hikari_4090/best.pth --seeds 50 --device cuda
"""
import argparse
import json
import logging
import math
import os
import time
from collections import Counter

import numpy as np
import torch

from libriichi.arena import SearchBoard
from hikari.search import Searcher, SearchConfig, player_view

log = logging.getLogger('hikari')


def rank_of(scores):
    order = sorted(range(4), key=lambda i: (-scores[i], i))
    ranks = [0] * 4
    for r, i in enumerate(order):
        ranks[i] = r
    return ranks


class PolicyAgent:
    """Plain policy, greedy by default (no search)."""

    def __init__(self, net, device, version=4, greedy=True, amp=False):
        self.net, self.device, self.version, self.greedy, self.amp = net.eval(), device, version, greedy, amp

    @torch.inference_mode()
    def act(self, board, p, ctx):
        obs, mask = board.encode_obs(p, self.version)
        if mask.sum() == 1:
            return int(mask.argmax()), None
        with torch.autocast(self.device.type, enabled=self.amp):
            lg = self.net(torch.as_tensor(obs[None], device=self.device),
                          torch.as_tensor(mask[None], device=self.device), with_aux=False)['logits'][0].float()
        a = int(lg.argmax()) if self.greedy else int(torch.distributions.Categorical(logits=lg).sample())
        return a, None


class SearchAgent:
    def __init__(self, searcher: Searcher, version=4):
        self.searcher, self.version = searcher, version

    def act(self, board, p, ctx):
        obs, mask = board.encode_obs(p, self.version)
        if mask.sum() == 1:
            return int(mask.argmax()), None
        view = player_view(board.log(), p)      # only what seat p has seen
        res = self.searcher.decide(view, p, obs, mask, ctx)
        return res.action, res


def play_game(seed, agents, *, length=8, on_decision=None):
    """Hanchan (length 8) or tonpuu (4) under Tenhou rules. Returns final scores."""
    kyoku = honba = kyotaku = 0
    scores = [25000] * 4
    in_renchan = False
    grp_history = []
    while True:
        if kyoku >= length + 4 or (kyoku >= length and not in_renchan and any(s >= 30000 for s in scores)):
            break
        b = SearchBoard.from_seed(seed, kyoku=kyoku, honba=honba, kyotaku=kyotaku, scores=scores)
        ctx = dict(grand_kyoku=kyoku, honba=honba, kyotaku=kyotaku, grp_history=list(grp_history))
        grp_history.append([kyoku, honba, kyotaku, *[s / 10000 for s in scores]])
        while not b.ended:
            for p in b.actors():
                a, info = agents[p].act(b, p, ctx)
                if info is not None and on_decision:
                    on_decision(p, info)
                b.set_action(p, a)
            b.step()
        new_scores, can_renchan, has_hora, abortive, kyotaku_left = b.result()
        scores, kyotaku = list(new_scores), kyotaku_left
        in_renchan = False
        if any(s < 0 for s in scores):
            break
        if abortive:
            honba += 1
            continue
        if not can_renchan:
            kyoku += 1
            honba = 0 if has_hora else honba + 1
            continue
        oya = kyoku % 4
        if kyoku >= length - 1 and scores[oya] >= 30000 and rank_of(scores)[oya] == 0:
            break
        in_renchan = True
        honba += 1
    if kyotaku > 0:
        scores[rank_of(scores).index(0)] += kyotaku * 1000
    return scores


def mean_ci(xs):
    xs = np.asarray(xs, dtype=np.float64)
    if len(xs) < 2:
        return float(xs.mean()) if len(xs) else float('nan'), float('nan')
    return float(xs.mean()), float(1.96 * xs.std(ddof=1) / math.sqrt(len(xs)))


def duplicate_eval(net, cfg: SearchConfig, seeds, *, device, length=8, seed_key=0x5EA2C4, out=None, utility=None,
                   critic=None):
    pts = [90, 45, 0, -135]
    base_agent = PolicyAgent(net, device, cfg.version, amp=cfg.amp)
    rows, decisions = [], []
    t_start = time.time()
    for s in seeds:
        seed = (int(s), seed_key)
        base_scores = play_game(seed, [base_agent] * 4, length=length)
        base_ranks = rank_of(base_scores)
        for seat in range(4):
            searcher = Searcher(net, cfg, device=device, utility=utility, seed=hash((s, seat)) & 0xFFFFFFFF,
                                critic=critic)
            agents = [base_agent] * 4
            agents[seat] = SearchAgent(searcher, cfg.version)

            def on_decision(p, info):
                decisions.append(dict(
                    searched=info.searched, changed=info.action != info.policy_action, reason=info.reason,
                    latency=info.latency, worlds=info.worlds, steps=info.rollout_steps, batches=info.nn_batches,
                ))

            sc = play_game(seed, agents, length=length, on_decision=on_decision)
            r = rank_of(sc)
            rows.append(dict(seed=int(s), seat=seat, rank=r[seat] + 1, base_rank=base_ranks[seat] + 1,
                             score=sc[seat], base_score=base_scores[seat]))
        n = len(rows)
        d = [x['rank'] - x['base_rank'] for x in rows]
        log.info(f'seed {s}: {n} games, mean rank search {np.mean([x["rank"] for x in rows]):.3f} '
                 f'vs base {np.mean([x["base_rank"] for x in rows]):.3f} (diff {np.mean(d):+.3f}), '
                 f'{time.time() - t_start:.0f}s')
    searched = [x for x in decisions if x['searched']]
    lat = np.array([x['latency'] for x in searched]) if searched else np.zeros(1)
    quick = np.array([x['latency'] for x in decisions if not x['searched']]) if decisions else np.zeros(1)
    rank_d = [x['rank'] - x['base_rank'] for x in rows]
    pt_d = [pts[x['rank'] - 1] - pts[x['base_rank'] - 1] for x in rows]
    score_d = [(x['score'] - x['base_score']) / 1000 for x in rows]
    summary = dict(
        games=len(rows),
        mean_rank_search=float(np.mean([x['rank'] for x in rows])),
        mean_rank_base=float(np.mean([x['base_rank'] for x in rows])),
        rank_diff=mean_ci(rank_d),
        tenhou_pt_diff=mean_ci(pt_d),
        score_diff_k=mean_ci(score_d),
        rank_dist_search=dict(Counter(x['rank'] for x in rows)),
        rank_dist_base=dict(Counter(x['base_rank'] for x in rows)),
        games_changed=int(sum(1 for x in rows if x['rank'] != x['base_rank'] or x['score'] != x['base_score'])),
        decisions=len(decisions),
        searched=len(searched),
        overrides=int(sum(x['changed'] for x in searched)),
        reasons=dict(Counter(x['reason'] for x in decisions)),
        latency_searched_ms=dict(mean=float(lat.mean() * 1e3), p50=float(np.percentile(lat, 50) * 1e3),
                                 p90=float(np.percentile(lat, 90) * 1e3), max=float(lat.max() * 1e3)),
        latency_unsearched_ms=float(quick.mean() * 1e3),
        mean_worlds=float(np.mean([x['worlds'] for x in searched])) if searched else 0.0,
        mean_rollout_steps=float(np.mean([x['steps'] for x in searched])) if searched else 0.0,
        config=cfg.__dict__,
        wall_seconds=time.time() - t_start,
    )
    if out:
        os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
        with open(out, 'w') as f:
            json.dump(dict(summary=summary, games=rows), f, indent=1)
    return summary


def load_policy(args, device):
    """Returns (net, critic or None, value_target or None)."""
    from hikari.model import HikariNet, OracleCritic, init_from_mortal, mortal_net_config
    if args.ckpt:
        from hikari.train import load_net
        net, state = load_net(args.ckpt, device)
        if state.get('ema'):
            net.load_state_dict(state['ema'])
        critic = None
        if state.get('critic') is not None and state.get('critic_config'):
            critic = OracleCritic(**state['critic_config'])
            critic.load_state_dict(state['critic'])
            critic = critic.to(device).eval()
        return net.to(device).eval(), critic, state.get('value_target')
    if args.mortal:
        net = HikariNet(**mortal_net_config(args.mortal))
        init_from_mortal(net, args.mortal)
        return net.to(device).eval(), None, None
    raise SystemExit('need --ckpt or --mortal')


def main(argv=None):
    from .cli import pre_parse_config, config_defaults, fill_ckpt
    cfg = pre_parse_config(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('-c', '--config', help='shared Hikari config (see hikari/cli.py)')
    ap.add_argument('--ckpt', help='Hikari checkpoint (with trained belief heads)')
    ap.add_argument('--mortal', help='Mortal v4 checkpoint, used through init_from_mortal')
    ap.add_argument('--seeds', type=int, default=8)
    ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--length', type=int, default=8, help='8 = hanchan, 4 = tonpuu')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--worlds', type=int, default=16)
    ap.add_argument('--top-k', type=int, default=3)
    ap.add_argument('--trigger', type=float, default=0.95)
    ap.add_argument('--discards', default='danger', choices=['all', 'danger', 'none'])
    ap.add_argument('--belief', default='model', choices=['model', 'expected', 'uniform'],
                    help='model: count + wait belief sampler; expected: expected counts only; uniform: no belief')
    ap.add_argument('--max-depth', type=int, default=0,
                    help='cut rollouts after this many steps and score them with --cutoff (0 = play to the end)')
    ap.add_argument('--cutoff', default='value', choices=['value', 'critic'])
    ap.add_argument('--value-scale', type=float, help='override the automatic value -> utility scale')
    ap.add_argument('--lam', type=float, default=0.5)
    ap.add_argument('--world-batch', type=int, default=0, help='adaptive pruning batch; 0 = off (all worlds at once)')
    ap.add_argument('--min-prob', type=float, default=0.02, help='candidate must have at least this policy probability')
    ap.add_argument('--z', type=float, default=1.0)
    ap.add_argument('--grp', help='GRP checkpoint for a placement-aware utility (default: score delta)')
    ap.add_argument('--pts', default='6,3,0,-9')
    ap.add_argument('--out', default='runs/search_eval.json')
    ap.set_defaults(**config_defaults(cfg, 'search'))
    args = fill_ckpt(ap.parse_args(argv))
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    device = torch.device(args.device)
    torch.set_grad_enabled(False)
    net, critic, value_target = load_policy(args, device)
    cfg = SearchConfig(top_k=args.top_k, n_worlds=args.worlds, trigger_max_prob=args.trigger,
                       search_discards=args.discards, belief=args.belief, lam=args.lam, z=args.z, min_prob=args.min_prob, world_batch=args.world_batch or None,
                       amp=device.type == 'cuda', max_depth=args.max_depth or None, cutoff=args.cutoff)
    utility = None
    if args.grp:
        from model import GRP
        from hikari.search import GrpUtility
        st = torch.load(args.grp, weights_only=True, map_location='cpu')
        grp = GRP(**st.get('network', {}))
        grp.load_state_dict(st['model'])
        utility = GrpUtility(grp, [float(x) for x in args.pts.split(',')])
    if cfg.max_depth:
        from hikari.search import ScoreUtility, value_scale_for
        cfg.value_scale = args.value_scale if args.value_scale is not None else \
            value_scale_for(value_target, utility or ScoreUtility())
        if cfg.cutoff == 'critic' and critic is None:
            raise SystemExit('--cutoff critic needs a checkpoint with a trained critic (hikari.belief_train)')
    seeds = range(args.seed_start, args.seed_start + args.seeds)
    summary = duplicate_eval(net, cfg, seeds, device=device, length=args.length, out=args.out, utility=utility,
                             critic=critic)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()

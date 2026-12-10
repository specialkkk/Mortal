"""Latency / fidelity benchmark of search settings on the same decisions.

Collects key decisions (riichi, calls, discards while someone is in riichi,
plus random discards) from games the policy plays against itself, then runs
``Searcher.decide(force=True)`` with every setting on exactly those decisions
and reports latency, rollout steps, and how close truncated rollouts are to
full ones (correlation of the per-candidate Q advantages and agreement of the
chosen action with the full-rollout setting).

    python -m hikari.search_bench --ckpt runs/belief/zeus_belief.pth --device cuda --positions 60 \\
        --settings full,depth8,depth16,depth8-critic --worlds 16
"""
import argparse
import json
import logging
import time

import numpy as np
import torch

from libriichi.arena import SearchBoard
from hikari.search import A_PASS, A_RIICHI, ScoreUtility, SearchConfig, Searcher, player_view, value_scale_for
from hikari.search_eval import load_policy

log = logging.getLogger('hikari')

SETTINGS = {
    'full': dict(),
    'depth8': dict(max_depth=8),
    'depth16': dict(max_depth=16),
    'depth8-critic': dict(max_depth=8, cutoff='critic'),
    'depth16-critic': dict(max_depth=16, cutoff='critic'),
}


@torch.inference_mode()
def collect_positions(net, device, n, seed=0, version=4, discard_prob=0.05):
    rng = np.random.default_rng(seed)
    out, s = [], 0
    while len(out) < n:
        b = SearchBoard.from_seed((s, 0xBE7C4), kyoku=int(rng.integers(8)), honba=0, kyotaku=0, scores=[25000] * 4)
        s += 1
        riichi = [False] * 4
        while not b.ended and len(out) < n:
            for p in b.actors():
                obs, mask = b.encode_obs(p, version)
                key = mask.sum() > 1 and (mask[A_RIICHI] or (mask[A_PASS] and mask[38:43].any())
                                          or (mask[:37].any() and (any(riichi[q] for q in range(4) if q != p)
                                                                   or rng.random() < discard_prob)))
                if key and not mask[43]:
                    out.append((b.copy(), p, obs, mask))
                lg = net(torch.as_tensor(obs[None], device=device), torch.as_tensor(mask[None], device=device),
                         with_aux=False)['logits'][0]
                a = int(lg.argmax())
                if a == A_RIICHI:
                    riichi[p] = True
                b.set_action(p, a)
            b.step()
    return out


def run(net, critic, value_target, positions, settings, base_cfg, device, utility=None, seed=0):
    res = {}
    for name in settings:
        cfg = SearchConfig(**{**base_cfg.__dict__, **SETTINGS[name]})
        if cfg.max_depth:
            cfg.value_scale = value_scale_for(value_target, utility or ScoreUtility())
        rows = []
        for i, (b, p, obs, mask) in enumerate(positions):
            s = Searcher(net, cfg, device=device, utility=utility, seed=seed + i, critic=critic)
            t = time.perf_counter()
            r = s.decide(player_view(b.log(), p), p, obs, mask, force=True)
            rows.append(dict(latency=time.perf_counter() - t, searched=r.searched, action=r.action,
                             policy=r.policy_action, cands=r.candidates, q=r.q, steps=r.rollout_steps,
                             worlds=r.worlds))
        res[name] = rows
        lat = np.array([x['latency'] for x in rows if x['searched']] or [0.0])
        log.info(f'{name}: searched {sum(x["searched"] for x in rows)}/{len(rows)}, latency mean '
                 f'{lat.mean() * 1e3:.0f} ms p90 {np.percentile(lat, 90) * 1e3:.0f} ms, mean steps '
                 f'{np.mean([x["steps"] for x in rows if x["searched"]] or [0]):.1f}')
    return res


def compare(res, ref='full'):
    out = {}
    base = res[ref]
    for name, rows in res.items():
        lat = [x['latency'] for x in rows if x['searched']]
        d = dict(latency_ms=float(np.mean(lat) * 1e3) if lat else float('nan'),
                 p90_ms=float(np.percentile(lat, 90) * 1e3) if lat else float('nan'),
                 steps=float(np.mean([x['steps'] for x in rows if x['searched']] or [0])),
                 overrides=int(sum(x['action'] != x['policy'] for x in rows)))
        if name != ref:
            agree, cors = [], []
            for a, b in zip(rows, base):
                if not (a['searched'] and b['searched']) or a['cands'] != b['cands']:
                    continue
                agree.append(a['action'] == b['action'])
                qa, qb = np.array(a['q']) - a['q'][0], np.array(b['q']) - b['q'][0]
                if len(qa) > 2 and qa[1:].std() > 0 and qb[1:].std() > 0:
                    cors.append(np.corrcoef(qa, qb)[0, 1])
                elif len(qa) == 2:
                    cors.append(float(np.sign(qa[1]) == np.sign(qb[1])))
            d.update(action_agree_vs_full=float(np.mean(agree)) if agree else float('nan'),
                     q_adv_agreement_vs_full=float(np.mean(cors)) if cors else float('nan'))
        out[name] = d
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt')
    ap.add_argument('--mortal')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--positions', type=int, default=40)
    ap.add_argument('--settings', default='full,depth8,depth16')
    ap.add_argument('--worlds', type=int, default=16)
    ap.add_argument('--top-k', type=int, default=3)
    ap.add_argument('--belief', default='model', choices=['model', 'expected', 'uniform'])
    ap.add_argument('--grp')
    ap.add_argument('--pts', default='6,3,0,-9')
    ap.add_argument('--out', default='runs/search_bench.json')
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    device = torch.device(args.device)
    net, critic, value_target = load_policy(args, device)
    utility = None
    if args.grp:
        from model import GRP
        from hikari.search import GrpUtility
        st = torch.load(args.grp, weights_only=True, map_location='cpu')
        grp = GRP(**st.get('network', {}))
        grp.load_state_dict(st['model'])
        utility = GrpUtility(grp, [float(x) for x in args.pts.split(',')])
    positions = collect_positions(net, device, args.positions)
    base = SearchConfig(n_worlds=args.worlds, top_k=args.top_k, belief=args.belief, min_prob=0.0,
                        amp=device.type == 'cuda')
    names = args.settings.split(',')
    res = run(net, critic, value_target, positions, names, base, device, utility)
    summary = compare(res, names[0])
    print(json.dumps(summary, indent=1))
    import os
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(dict(summary=summary, raw=res), f, indent=1, default=float)


if __name__ == '__main__':
    main()

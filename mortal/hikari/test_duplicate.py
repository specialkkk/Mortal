"""Tests for duplicate-aware evaluation and the entropy anneal.

    python -m pytest hikari/test_duplicate.py -q
"""
import json
import math
import os

import numpy as np
import pytest
import torch

from hikari.duplicate import TENHOU_PTS, EvalLogs, Gate, paired, group_summary, sequential_eval, diag_rates
from hikari.train import entropy_target_at
from hikari.test_hikari import _fake_mortal_ckpt, _tiny_cfg


def _groups(means, noise=0.0, rng=None, prefix=''):
    rng = rng or np.random.default_rng(0)
    return {f'{prefix}{i}_7': [float(m + noise * rng.standard_normal()) for _ in range(4)] for i, m in enumerate(means)}


def test_paired_cancels_wall_luck():
    rng = np.random.default_rng(1)
    luck = rng.normal(0, 40, size=400)          # how good each wall is, shared by both models
    a = {f'{i}_7': [luck[i] + 3.0] * 4 for i in range(400)}
    b = {f'{i}_7': [luck[i]] * 4 for i in range(400)}
    c = paired(a, b)
    assert c['walls'] == 400 and abs(c['diff'] - 3.0) < 1e-9
    # unpaired CIs overlap massively, the paired one is exact
    sa, sb = group_summary(a), group_summary(b)
    assert sa['avg_pt_ci95'][0] < sb['avg_pt_ci95'][1]
    # only common walls count
    c2 = paired({k: v for k, v in a.items() if int(k.split('_')[0]) < 100}, b)
    assert c2['walls'] == 100


def test_gate_rules():
    g = Gate(futility_z=2.0, promote_z=1.0, min_walls=100)
    assert g.step({'walls': 50, 'diff': -5, 'z': -5}, 50, 1000) == 'continue'    # too few walls
    assert g.step({'walls': 200, 'diff': -5, 'z': -3}, 200, 1000) == 'drop'
    assert g.step({'walls': 200, 'diff': 5, 'z': 5}, 200, 1000) == 'continue'   # no early promotion by default
    assert g.step({'walls': 1000, 'diff': 0.5, 'z': 0.5}, 1000, 1000) == 'drop'  # lead within noise
    assert g.step({'walls': 1000, 'diff': 2, 'z': 1.5}, 1000, 1000) == 'promote'
    assert Gate(early_promote_z=3, min_walls=100).step({'walls': 200, 'diff': 5, 'z': 4}, 200, 1000) == 'promote'


def _play_factory(true_diff, rng, calls):
    luck = rng.normal(0, 40, size=10_000)

    def play(start, count):
        calls.append((start, count))
        g = {f'{start + i}_7': [float(luck[start + i] + true_diff + rng.normal(0, 30)) for _ in range(4)]
             for i in range(count)}
        return EvalLogs(g, [count, count, count, count], {k: 0 for k in ('kyoku', 'win', 'deal_in', 'riichi', 'call_kyoku', 'tsumo', 'ryukyoku_tenpai')})
    return play, {f'{i}_7': [float(luck[i])] * 4 for i in range(10_000)}


def test_sequential_eval_saves_games_on_bad_candidates():
    rng = np.random.default_rng(2)
    calls = []
    play, ref = _play_factory(-6.0, rng, calls)
    logs, decision, cmp = sequential_eval(play, 2000, 250, ref, Gate(min_walls=200))
    assert decision == 'drop' and len(logs.groups) < 2000
    calls.clear()
    play, ref = _play_factory(+6.0, rng, calls)
    logs, decision, cmp = sequential_eval(play, 2000, 250, ref, Gate(min_walls=200))
    assert decision == 'promote' and len(logs.groups) == 2000 and len(calls) == 8
    # without a reference the full panel is always played
    calls.clear()
    logs, decision, cmp = sequential_eval(play, 600, 250, None)
    assert decision == 'promote' and cmp is None and [c[1] for c in calls] == [250, 250, 100]


def test_entropy_anneal_schedule():
    assert entropy_target_at({}, 10) is None
    lw = {'entropy_target': 0.4}
    assert entropy_target_at(lw, 1000) == 0.4
    lw.update(entropy_anneal_start=100, entropy_anneal_iters=50, entropy_target_final=0.1)
    assert entropy_target_at(lw, 99) == 0.4
    assert math.isclose(entropy_target_at(lw, 125), 0.25)
    assert math.isclose(entropy_target_at(lw, 150), 0.1)
    assert math.isclose(entropy_target_at(lw, 10_000), 0.1)


def test_real_eval_logs_and_gate(tmp_path):
    """Real libriichi games: per-wall points agree with the rank counts,
    diagnostics are sane, and a hopeless candidate stops early."""
    from hikari.train import evaluate, gated_eval, compare, run_selfplay, public
    mortal_ckpt = str(tmp_path / 'mortal.pth')
    _fake_mortal_ckpt(mortal_ckpt)
    dev = torch.device('cpu')
    s = evaluate(f'mortal:{mortal_ckpt}', 'mortal', mortal_ckpt, 2, dev, str(tmp_path / 'ev'), seed_start=5)
    assert s['games'] == 8 and s['walls'] == 2
    assert set(s['groups']) == {f'5_{0x4B1C}', f'6_{0x4B1C}'}
    assert all(len(v) == 4 for v in s['groups'].values())
    pts = [p for v in s['groups'].values() for p in v]
    assert math.isclose(sum(pts), sum(c * p for c, p in zip(s['rank_counts'], TENHOU_PTS)))
    assert math.isclose(s['avg_pt'], sum(pts) / len(pts))
    d = s['diag']
    assert 0 <= d['deal_in_rate'] <= 1 and 0 <= d['win_rate'] <= 1 and s['diag_counts']['kyoku'] >= 8
    json.dumps(public(s))                      # metrics stay serialisable

    # reference far better on every wall -> dropped after min_walls
    ref = {k: [1000.0] * 4 for k in (f'{100000 + i}_{0x4B1C}' for i in range(6))}
    ev = {'seeds': 6, 'chunk_seeds': 2, 'min_walls': 2, 'futility_z': 2.0}
    g = gated_eval(f'mortal:{mortal_ckpt}', f'mortal:{mortal_ckpt}', ev, dev, str(tmp_path / 'gate'), ref)
    # identical points on every wall -> infinite z, dropped at the first look
    assert g['decision'] == 'drop' and g['stopped_early'] and g['walls'] == 2

    # selfplay with the gate: first eval becomes best, later ones are compared on the same walls
    cfg = _tiny_cfg(tmp_path / 'run')
    cfg['selfplay']['external_opponents'] = {}
    cfg['eval'] = {'every': 1, 'opponent': f'mortal:{mortal_ckpt}', 'seeds': 2, 'chunk_seeds': 1, 'min_walls': 1}
    cfg['loss'].update(entropy_target=1.0, entropy_beta=1e-3, entropy_anneal_start=1, entropy_anneal_iters=1,
                       entropy_target_final=0.5)
    assert run_selfplay(cfg, iterations=2) == 2
    recs = [json.loads(l) for l in open(tmp_path / 'run' / 'metrics.jsonl')]
    assert recs[0]['eval']['decision'] == 'promote' and 'vs_best' not in recs[0]['eval']
    assert 'vs_best' in recs[1]['eval'] and recs[1]['eval']['decision'] in ('promote', 'drop')
    assert recs[0]['entropy_target'] == 1.0 and recs[1]['entropy_target'] == 0.5
    assert os.path.exists(tmp_path / 'run' / 'best_groups.json')
    best = json.load(open(tmp_path / 'run' / 'best_groups.json'))
    assert len(best) == 2

    # compare CLI path
    sa, sb = compare(cfg, str(tmp_path / 'run' / 'latest.pth'), f'mortal:{mortal_ckpt}', f'mortal:{mortal_ckpt}', 2, 1,
                     str(tmp_path / 'cmp'))
    assert sb['walls'] == 2 and 'vs_best' in sa

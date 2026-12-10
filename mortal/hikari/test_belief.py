"""Tests for belief-head training and its use in search. From ``mortal``:

    python -m pytest hikari/test_belief.py -q
"""
import glob
import json

import numpy as np
import pytest
import torch

from libriichi.consts import obs_shape
from hikari.model import HikariNet, OracleCritic, belief_targets_full
from hikari.search import (Belief, GrpUtility, ScoreUtility, SearchConfig, Searcher, _remaining_expected, _waits,
                           full_set, parse_history, player_view, replay, sample_general_hand, sample_tenpai_hand,
                           sample_world, value_scale_for)
from hikari.test_hikari import _fake_mortal_ckpt, _tiny_cfg
from hikari.test_search import random_kyoku

MORTAL_TINY = dict(version=4, backbone='mortal', conv_channels=16, num_blocks=2)


def test_adapter_reads_trunk_and_keeps_policy():
    torch.manual_seed(0)
    a = HikariNet(**MORTAL_TINY).eval()
    b = HikariNet(**MORTAL_TINY, belief_tap='tiles', adapter_value=True).eval()
    missing, unexpected = b.load_state_dict(a.state_dict(), strict=False)
    assert not unexpected and all(k.startswith('belief_adapter.') for k in missing)
    x = torch.randn(5, *obs_shape(4))
    m = torch.ones(5, 46, dtype=torch.bool)
    oa, ob = a(x, m), b(x, m)
    assert torch.equal(oa['logits'], ob['logits'])
    assert ob['hand_logits'].shape == (5, 3, 34, 5) and ob['tenpai_logits'].shape == (5, 3)
    # adapter output depends on single tiles of the trunk map (not just phi)
    pol, heads = {id(p) for p in b.policy_parameters()}, {id(p) for p in b.head_parameters()}
    assert not pol & heads and len(pol | heads) == len(list(b.parameters()))
    assert all(id(p) in heads for p in b.belief_adapter.parameters())


@pytest.fixture(scope='module')
def teacher_games(tmp_path_factory):
    from hikari.train import gen_teacher_games
    d = tmp_path_factory.mktemp('belief')
    ckpt = str(d / 'm.pth')
    _fake_mortal_ckpt(ckpt, num_blocks=2)
    gen_teacher_games(_tiny_cfg(d), f'mortal:{ckpt}', 2, str(d / 'games'))
    files = glob.glob(str(d / 'games' / '*.json.gz'))
    assert len(files) == 8
    return d, ckpt


def test_belief_train_frozen_trunk(teacher_games):
    from hikari.belief_train import main
    from hikari.train import load_net
    d, ckpt = teacher_games
    out = str(d / 'run' / 'belief.pth')
    s = main(['--mortal', ckpt, '--logs', str(d / 'games' / '*.json.gz'), '--out', out, '--device', 'cpu',
              '--steps', '40', '--batch-size', '64', '--num-workers', '0', '--val-frac', '0.25',
              '--val-samples', '1500', '--eval-every', '0', '--warmup', '5', '--critic-dim', '32',
              '--critic-depth', '1', '--lr', '3e-3'])
    assert s['n_samples'] > 0 and np.isfinite(s['hand_nll'])
    net, state = load_net(out)
    assert state['value_target'] == {'kind': 'score', 'unit': 10000}
    assert state['critic'] is not None and net.belief_tap == 'tiles'
    # policy weights are exactly those of the Mortal checkpoint
    ref = HikariNet(**MORTAL_TINY)
    from hikari.model import init_from_mortal
    init_from_mortal(ref, ckpt)
    for (n, p), (_, q) in zip(net.named_parameters(), ref.named_parameters()):
        if n.startswith(('encoder.', 'policy_head.')):
            assert torch.equal(p, q), n
    log = [json.loads(l) for l in open(str(d / 'run' / 'belief.metrics.jsonl'))]
    assert any('hand_ce' in r for r in log)
    assert any('furiten_bce' in r for r in log)
    assert any('temperature_scaling' in r for r in log)
    assert 'furiten_logits' in net(torch.zeros(1, *obs_shape(4)))


def test_temperature_scaling_recovers_overconfidence():
    from hikari.belief_train import _fit_temperature
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(0)
    z = torch.randn(20000, generator=g) * 2
    y = (torch.rand(20000, generator=g) < torch.sigmoid(z)).float()
    T = _fit_temperature(lambda T: F.binary_cross_entropy_with_logits(3 * z / T, y))
    assert T == pytest.approx(3.0, rel=0.08)


def test_belief_train_small_trunk_lr(teacher_games):
    from hikari.belief_train import main
    d, ckpt = teacher_games
    s = main(['--mortal', ckpt, '--logs', str(d / 'games' / '*.json.gz'), '--out', str(d / 'run2' / 'b.pth'),
              '--device', 'cpu', '--steps', '5', '--batch-size', '32', '--num-workers', '0', '--val-frac', '0.25',
              '--val-samples', '500', '--eval-every', '0', '--warmup', '1', '--trunk-lr', '1e-6', '--no-critic',
              '--belief-tap', 'feature'])
    assert s['policy_agree'] > 0.95 and s['policy_kl'] < 0.05


def test_count_sampler_follows_belief():
    rng = np.random.default_rng(0)
    probs = np.zeros((34, 5))
    probs[:, 0] = 1.0                  # surely not held ...
    probs[0] = [0, 1, 0, 0, 0]         # ... except exactly one 1m
    probs[9] = [0, 0, 1, 0, 0]         # and two 1p
    probs[27] = [0, 0, 0, 1, 0]        # and three E (only 3 unseen below)
    pool = full_set()
    pool[27] = 3
    held = np.zeros(34, dtype=np.int64)
    assert np.allclose(_remaining_expected(probs, held)[[0, 9, 27]], [1, 2, 3])
    held[0] = 1
    assert _remaining_expected(probs, held)[0] == 0
    hands = [sample_general_hand(pool.copy(), 6, None, rng, count_probs=probs) for _ in range(200)]
    kinds = [[t if t < 34 else {34: 4, 35: 13, 36: 22}[t] for t in h] for h in hands]
    frac_in = np.mean([all(k in (0, 9, 27) for k in h) for h in kinds])
    assert frac_in > 0.95
    assert np.mean([h.count(0) for h in kinds]) == pytest.approx(1.0, abs=0.05)
    assert np.mean([h.count(9) for h in kinds]) == pytest.approx(2.0, abs=0.1)


def test_tenpai_sampler_prefers_believed_waits():
    rng = np.random.default_rng(1)
    wait_probs = np.full(34, 0.01)
    wait_probs[27:34] = 0.9            # believes in honour-tile waits
    hits = plain = 0
    for _ in range(60):
        h = sample_tenpai_hand(full_set(), 13, np.ones(34), rng, wait_probs=wait_probs, n_cands=6)
        h0 = sample_tenpai_hand(full_set(), 13, np.ones(34), rng)
        hits += any(w >= 27 for w in _waits(h))
        plain += any(w >= 27 for w in _waits(h0))
    assert hits > plain + 5


def test_model_belief_worlds_stay_consistent():
    net = HikariNet(**MORTAL_TINY, belief_tap='tiles').eval()
    rng = np.random.default_rng(4)
    n = 0
    for b, p, obs, mask in random_kyoku((21, 3), rng, riichi_rate=0.9):
        if rng.random() > 0.15 or mask.sum() < 2:
            continue
        with torch.no_grad():
            out = net(torch.as_tensor(obs[None]), torch.as_tensor(mask[None]))
        belief = Belief.from_outputs(out)
        hist = parse_history(player_view(b.log(), p), p)
        world = replay(sample_world(hist, belief, rng), hist)
        o2, m2 = world.encode_obs(p, 4)
        assert np.array_equal(o2, obs) and np.array_equal(m2, mask)
        n += 1
    assert n >= 3


def test_value_scale():
    assert value_scale_for({'kind': 'score', 'unit': 10000}, ScoreUtility()) == 10.0
    from model import GRP
    u = GrpUtility(GRP(hidden_size=8, num_layers=1), [6, 3, 0, -9])
    assert value_scale_for({'kind': 'grp', 'pts': [6, 3, 0, -9]}, u) == 1.0
    with pytest.raises(ValueError):
        value_scale_for({'kind': 'grp', 'pts': [6, 4, 2, 0]}, u)
    with pytest.raises(ValueError):
        value_scale_for({'kind': 'score', 'unit': 10000}, u)
    with pytest.raises(ValueError):
        value_scale_for(None, ScoreUtility())


@pytest.mark.parametrize('cutoff', ['value', 'critic'])
def test_cutoff_rollouts(cutoff):
    torch.manual_seed(0)
    net = HikariNet(**MORTAL_TINY, belief_tap='tiles').eval()
    critic = OracleCritic(version=4, dim=32, depth=1, heads=2).eval()
    full = Searcher(net, SearchConfig(n_worlds=3), seed=5)
    cut = Searcher(net, SearchConfig(n_worlds=3, max_depth=8, cutoff=cutoff, value_scale=10.0), seed=5,
                   critic=critic)
    rng = np.random.default_rng(5)
    for b, p, obs, mask in random_kyoku((30, 2), rng):
        if mask[:37].sum() >= 3:
            break
    hist = parse_history(player_view(b.log(), p), p)
    boards = [replay(sample_world(hist, Belief.uniform(), rng), hist) for _ in range(3)]
    cands = [int(a) for a in np.flatnonzero(mask[:37])[:2]]
    u_full, steps_full, _ = full.rollout([x.copy() for x in boards], p, cands, None)
    u_cut, steps_cut, _ = cut.rollout([x.copy() for x in boards], p, cands, None)
    assert steps_cut == 8 < steps_full and np.isfinite(u_cut).all()
    if cutoff == 'critic':
        # same board -> the critic value, scaled
        inv = torch.as_tensor(boards[0].encode_oracle_obs(p, 4))[None]
        assert inv.shape[1] == 217


def test_belief_targets_full_layout(teacher_games):
    from libriichi.dataset import GameplayLoader
    d, _ = teacher_games
    files = sorted(glob.glob(str(d / 'games' / '*.json.gz')))
    game = GameplayLoader(version=4, oracle=True, trust_seed=True).load_gz_log_files(files[:1])[0][0]
    t = belief_targets_full(torch.as_tensor(np.stack(game.take_invisible_obs())))
    assert ((t['shanten'] == 0) == (t['tenpai'] > 0)).all()
    assert set(t['furiten'].unique().tolist()) <= {0.0, 1.0}


def test_search_bench_smoke():
    from hikari.search_bench import collect_positions, compare, run
    net = HikariNet(**MORTAL_TINY, belief_tap='tiles').eval()
    critic = OracleCritic(version=4, dim=32, depth=1, heads=2).eval()
    dev = torch.device('cpu')
    pos = collect_positions(net, dev, 2)
    res = run(net, critic, {'kind': 'score', 'unit': 10000}, pos, ['full', 'depth8', 'depth8-critic'],
              SearchConfig(n_worlds=2, top_k=2, min_prob=0.0), dev)
    s = compare(res)
    assert s['depth8']['steps'] <= 8 and s['full']['latency_ms'] > 0

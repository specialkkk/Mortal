"""Tests for counterfactual rollout labels. Run from ``mortal`` (libriichi.so built):

    python -m pytest hikari/test_prism.py -q
"""
import glob
import json
import os

import numpy as np
import pytest
import torch

from libriichi.arena import SearchBoard
from hikari.model import HikariNet
from hikari.prism import (
    Job, Labeler, PrismConfig, RolloutEngine, label_files, load_any, prism_loss, prism_targets, read_log,
    select_candidates, split_kyokus, summarize, train_on_labels, true_world, walk_kyoku, main as prism_main,
)
from hikari.test_search import random_kyoku

TINY = dict(version=4, dim=32, depth=1, heads=2)


def _tiny_ckpt(path):
    from hikari.train import save_ckpt
    torch.manual_seed(0)
    net = HikariNet(**TINY)
    save_ckpt(str(path), net, None)
    return net


@pytest.mark.parametrize('seed', [(1, 1), (2, 9), (5, 3), (11, 0), (21, 4)])
def test_true_world_walk_reproduces_every_decision(seed):
    """Rebuilding the wall from the omniscient log and replaying it visits
    exactly the same decisions with exactly the same observations."""
    rng = np.random.default_rng(seed[0])
    real = []
    b = None
    for b, p, obs, mask in random_kyoku(seed, rng):
        real.append((p, obs.copy(), mask.copy()))
    events = [json.loads(e) for e in b.log()]
    start, evs = events[0], events[1:]
    seen = []

    def visit(board, p):
        o, m = board.encode_obs(p, 4)
        seen.append((p, o, m))

    walk_kyoku(SearchBoard(**true_world(start, evs, np.random.default_rng(0))), evs, visit)
    # the final decision (a win) is visited too; the replay stops at the end
    assert len(seen) == len(real)
    for (p1, o1, m1), (p2, o2, m2) in zip(real, seen):
        assert p1 == p2
        assert np.array_equal(m1, m2)
        assert np.array_equal(o1, o2)


def test_select_candidates():
    cfg = PrismConfig(top_k=3, min_prob=0.05, trigger_max_prob=0.9)
    mask = np.zeros(46, bool)
    mask[[0, 5, 9]] = True
    probs = np.zeros(46)
    probs[[0, 5, 9]] = [0.6, 0.38, 0.02]
    assert select_candidates(probs, mask, cfg) is None          # plain discard, nobody in riichi
    assert select_candidates(probs, mask, cfg, danger=True) == [0, 5]
    assert select_candidates(probs, mask, PrismConfig(top_k=3, min_prob=0.05, discards='all')) == [0, 5]
    probs[[0, 5, 9]] = [0.95, 0.04, 0.01]
    assert select_candidates(probs, mask, cfg, True) is None    # confident
    mask[43] = True
    probs[[0, 5, 9]] = [0.5, 0.3, 0.2]
    assert select_candidates(probs, mask, cfg, True) is None    # agari available
    mask[43] = False
    assert select_candidates(probs, mask, PrismConfig(discards='none'), True) is None
    mask[37] = True                                              # riichi decision: always labeled
    probs[37] = 0.3
    assert 37 in select_candidates(probs / probs.sum(), mask, PrismConfig(discards='none'))


def test_common_random_numbers():
    """Two copies of the same candidate get exactly the same rollouts."""
    torch.manual_seed(0)
    net = HikariNet(**TINY).eval()
    rng = np.random.default_rng(0)
    jobs = []
    for b, p, obs, mask in random_kyoku((3, 3), rng):
        legal = np.flatnonzero(mask)
        if len(legal) >= 2 and not mask[43] and len(jobs) < 3 and rng.random() < 0.2:
            a = int(legal[0])
            jobs.append(Job(b.copy(), p, [a, a, int(legal[1])], {}))
    assert jobs
    eng = RolloutEngine(net, PrismConfig(rollouts=4, max_sims=10, top_k=3))
    res = eng.run(jobs)
    for u in res:
        assert u.shape == (4, 3)
        assert np.array_equal(u[:, 0], u[:, 1])
    # deterministic given the seed
    res2 = RolloutEngine(net, PrismConfig(rollouts=4, max_sims=10, top_k=3)).run(jobs)
    for u, v in zip(res, res2):
        assert np.array_equal(u, v)


def test_summarize_paired():
    u = np.array([[1.0, 2.0], [3.0, 4.0], [-1.0, 0.0]])
    q, adv, se = summarize(u, np.array([0.5, 0.5]))
    assert np.allclose(q, u.mean(0))
    assert np.allclose(adv, [-0.5, 0.5])
    assert np.allclose(se, 0.0)          # perfectly paired: no noise in the difference


def test_prism_targets_and_loss():
    prior = torch.tensor([[0.7, 0.3, 0.0]])
    cands = torch.tensor([[4, 9, -1]])
    valid = cands >= 0
    zero = torch.zeros(1, 3)
    t = prism_targets(prior, zero, zero, valid)
    assert torch.allclose(t, torch.tensor([[0.7, 0.3, 0.0]]), atol=1e-6)
    adv = torch.tensor([[-0.5, 0.5, 0.0]])
    t = prism_targets(prior, adv, zero, valid, tau=0.25)
    assert t[0, 1] > 0.9 and t[0, 2] == 0
    # a very noisy advantage is shrunk away
    t = prism_targets(prior, adv, torch.full((1, 3), 100.0), valid, tau=0.25)
    assert torch.allclose(t, prior, atol=1e-3)
    # gradient pushes the logit of the better candidate up
    logits = torch.zeros(1, 46, requires_grad=True)
    loss, st = prism_loss(logits, cands, prior, adv, zero, tau=0.25)
    loss.backward()
    assert logits.grad[0, 9] < 0 < logits.grad[0, 4]
    assert logits.grad[0, 0] == 0


def test_label_and_train_on_arena_games(tmp_path):
    """Arena self-play logs -> decisions (all walls rebuilt) -> labels -> a
    training step that moves the policy towards the labels."""
    from libriichi.arena import OneVsThree
    from hikari.engine import HikariEngine
    net = _tiny_ckpt(tmp_path / 'tiny.pth')
    eng = lambda: HikariEngine(net, name='trainee', device=torch.device('cpu'))
    OneVsThree(disable_progress_bar=True, log_dir=str(tmp_path / 'games')).py_vs_py(
        challenger=eng(), champion=eng(), seed_start=(0, 7), seed_count=1)
    files = sorted(glob.glob(str(tmp_path / 'games' / '*.json.gz')))
    assert len(files) == 4

    cfg = PrismConfig(rollouts=2, top_k=2, max_sims=512, trigger_max_prob=0.99, discards='all')
    labeler = Labeler(net, cfg)
    events = read_log(files[0])
    assert any(e['type'] == 'start_game' for e in events)
    decisions = labeler.decisions_of_game(events)
    assert labeler.stats['skipped_kyokus'] == 0
    assert len(decisions) > 50
    assert any(d[5] for d in decisions) or not any(e['type'] == 'reach' for e in events)
    n_kyoku = len(list(split_kyokus(events)))
    assert labeler.stats['kyokus'] == n_kyoku

    # label a slice (CPU budget)
    out = labeler.label(decisions[:12])
    assert out is not None
    n = len(out['cands'])
    assert out['obs'].shape == (n, 1012, 34) and out['obs'].dtype == np.float16
    for i in range(n):
        c = out['cands'][i]
        c = c[c >= 0]
        assert len(c) >= 2 and out['mask'][i][c].all()
        w = out['prior'][i][:len(c)] / out['prior'][i][:len(c)].sum()
        assert abs(float((w * out['adv'][i][:len(c)]).sum())) < 1e-4   # centred on the prior-weighted mean

    from hikari.prism import save_shard
    shard = str(tmp_path / 'labels' / 'shard_00000.npz')
    save_shard(shard, out)

    # training lowers the distillation loss on the labels
    from hikari.train import EMA
    torch.manual_seed(0)
    before = train_on_labels(net, [shard], device=torch.device('cpu'), epochs=1, lr=0.0, batch_size=64)
    st = train_on_labels(net, [shard], device=torch.device('cpu'), epochs=30, lr=3e-3, batch_size=64,
                         anchor_kl=0.0, ema=EMA(net, 0.9))
    after = train_on_labels(net, [shard], device=torch.device('cpu'), epochs=1, lr=0.0, batch_size=64)
    assert st['labels'] == n
    assert after['prism_loss'] < before['prism_loss']


def test_cli_label_train(tmp_path):
    from libriichi.arena import OneVsThree
    from hikari.engine import HikariEngine
    from hikari.train import load_net
    net = _tiny_ckpt(tmp_path / 'tiny.pth')
    OneVsThree(disable_progress_bar=True, log_dir=str(tmp_path / 'games')).py_vs_py(
        challenger=HikariEngine(net, name='a'), champion=HikariEngine(net, name='b'), seed_start=(5, 7), seed_count=1)
    prism_main(['label', '--ckpt', str(tmp_path / 'tiny.pth'), '--device', 'cpu', '--logs', str(tmp_path / 'games'),
                '--out', str(tmp_path / 'labels'), '--limit', '1', '--rollouts', '2', '--top-k', '2',
                '--max-depth', '6', '--player-names', 'a', '--discards', 'all'])
    shards = glob.glob(str(tmp_path / 'labels' / '*.npz'))
    assert len(shards) == 1
    prism_main(['train', '--ckpt', str(tmp_path / 'tiny.pth'), '--device', 'cpu', '--labels', str(tmp_path / 'labels'),
                '--out', str(tmp_path / 'prism.pth'), '--epochs', '1'])
    net2, state = load_net(str(tmp_path / 'prism.pth'))
    assert state['ema'] is not None and state['prism']['labels'] > 0


def test_loop_one_iteration(tmp_path):
    _tiny_ckpt(tmp_path / 'tiny.pth')
    run = tmp_path / 'run'
    args = ['loop', '--ckpt', str(tmp_path / 'tiny.pth'), '--device', 'cpu', '--out', str(run), '--iterations', '1',
            '--games', '1', '--rollouts', '2', '--top-k', '2', '--max-depth', '4', '--trigger', '0.5', '--discards', 'all']
    prism_main(args)
    assert os.path.exists(run / 'latest.pth')
    assert json.load(open(run / 'loop.json'))['iteration'] == 1
    rec = [json.loads(l) for l in open(run / 'metrics.jsonl')]
    assert len(rec) == 1 and rec[0]['new_labels'] >= 0
    # resume
    prism_main(args[:8] + ['2'] + args[9:])
    assert json.load(open(run / 'loop.json'))['iteration'] == 2


def test_loop_promotion_uses_shared_rule(tmp_path):
    """prism loop with an eval opponent: the starting weights are played on
    the panel first (the bar to clear), then the shared gate + veto decide."""
    _tiny_ckpt(tmp_path / 'tiny.pth')
    run = tmp_path / 'run'
    opp = 'hikari:' + str(tmp_path / 'tiny.pth')
    prism_main(['loop', '--ckpt', str(tmp_path / 'tiny.pth'), '--device', 'cpu', '--out', str(run), '--iterations', '1',
                '--games', '1', '--rollouts', '2', '--top-k', '2', '--max-depth', '4', '--trigger', '0.5',
                '--discards', 'all', '--eval-opponent', opp, '--eval-seeds', '2', '--eval-every', '1',
                '--eval-extra', 'veto=' + opp])
    assert os.path.exists(run / 'best_groups.json')
    assert len(json.load(open(run / 'best_groups.json'))) == 2
    rec = [json.loads(l) for l in open(run / 'metrics.jsonl')]
    ev = rec[0]['eval']
    assert ev['decision'] in ('promote', 'drop') or ev['decision'].startswith('vetoed')
    assert 'verdict' in ev and 'groups' not in ev
    assert os.path.exists(run / 'best.pth') == (ev['decision'] == 'promote')

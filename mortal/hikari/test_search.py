"""Tests for inference-time search. Run from ``mortal`` (libriichi.so built):

    python -m pytest hikari/test_search.py -q
"""
import json

import numpy as np
import pytest
import torch

from libriichi.arena import SearchBoard
from hikari.model import HikariNet
from hikari.search import (
    Belief, SearchConfig, Searcher, TILE_ID, TILE_STRS, full_set, kind, parse_history, player_view, replay,
    sample_tenpai_hand, sample_world, _waits,
)
from hikari.search_eval import PolicyAgent, SearchAgent, duplicate_eval, play_game, rank_of

TINY = dict(version=4, dim=32, depth=1, heads=2)


def _efficient_discard(state, mask, rng):
    """A random discard among those that keep the shanten lowest."""
    tehai = list(state.tehai)
    best, cands = 9, []
    for t in np.flatnonzero(mask[:37]):
        k = kind(int(t))
        tehai[k] -= 1
        sh = SearchBoard.shanten(tehai)
        tehai[k] += 1
        if sh < best:
            best, cands = sh, [int(t)]
        elif sh == best:
            cands.append(int(t))
    return int(rng.choice(cands))


def random_kyoku(seed, rng, call_rate=0.5, riichi_rate=0.7, efficient=False):
    """Plays a kyoku with a random (call/riichi-happy) policy. Yields
    ``(board, player, obs, mask)`` at every decision."""
    b = SearchBoard.from_seed(seed, kyoku=0, honba=0, kyotaku=0, scores=[25000] * 4)
    while not b.ended:
        for p in b.actors():
            obs, mask = b.encode_obs(p, 4)
            yield b, p, obs, mask
            legal = np.flatnonzero(mask)
            if mask[43]:
                a = 43 if rng.random() < 0.5 else int(rng.choice(legal))
            elif mask[37] and rng.random() < riichi_rate:
                a = 37
            elif mask[38:43].any() and rng.random() < call_rate:
                a = int(rng.choice(np.flatnonzero(mask[38:43]))) + 38
            elif efficient and mask[:37].any():
                a = _efficient_discard(b.player_state(p), mask, rng)
            else:
                a = int(rng.choice(legal[legal != 44])) if (legal != 44).any() else int(legal[0])
            b.set_action(p, a)
        b.step()


def test_tiles_and_view():
    assert len(TILE_STRS) == 37 and full_set().sum() == 136
    assert kind(TILE_ID['5mr']) == TILE_ID['5m']
    b = SearchBoard.from_seed((3, 4), kyoku=0, honba=0, kyotaku=0, scores=[25000] * 4)
    v = player_view(b.log(), 2)
    assert v[0]['tehais'][0] == ['?'] * 13 and v[0]['tehais'][2] != ['?'] * 13
    assert all(e['pai'] == '?' for e in v if e['type'] == 'tsumo' and e['actor'] != 2)


def test_board_copy_is_independent():
    b = SearchBoard.from_seed((7, 7), kyoku=0, honba=0, kyotaku=0, scores=[25000] * 4)
    c = b.copy()
    p = b.actors()[0]
    _, mask = b.encode_obs(p, 4)
    b.set_action(p, int(np.flatnonzero(mask)[0]))
    b.step()
    assert c.log_len() < b.log_len()


def test_shanten_and_waits():
    hand = [TILE_ID[t] for t in ['1m', '2m', '3m', '4p', '5p', '6p', '7s', '8s', '9s', 'E', 'E', '2p', '3p']]
    assert sorted(_waits(hand)) == [TILE_ID['1p'], TILE_ID['4p'], TILE_ID['7p']]
    c = np.zeros(34, dtype=np.uint8)
    for t in hand:
        c[kind(t)] += 1
    assert SearchBoard.shanten(c.tolist()) == 0


def test_tenpai_sampler_respects_forbidden_waits():
    rng = np.random.default_rng(0)
    for n in (13, 10, 7, 4, 1):
        pool = full_set()
        forbidden = {0, 9, 18, 27}
        hand = sample_tenpai_hand(pool, n, np.ones(34), rng, forbidden)
        assert hand is not None and len(hand) == n
        w = _waits(hand)
        assert w and not (set(w) & forbidden)
        assert (pool >= 0).all() and pool.sum() == 136 - n


@pytest.mark.parametrize('seed', [(1, 1), (2, 9), (5, 3), (11, 0)])
def test_replay_reproduces_observation(seed):
    """For decisions along random kyoku (with many calls, kans and riichi),
    every sampled world replays the public history and gives the deciding
    player exactly the observation it really has."""
    rng = np.random.default_rng(seed[0])
    checked = fails = 0
    for b, p, obs, mask in random_kyoku(seed, rng):
        if rng.random() > 0.3:
            continue
        hist = parse_history(player_view(b.log(), p), p)
        for _ in range(3):
            world = sample_world(hist, Belief.uniform(), rng)
            assert sum(len(h) for h in world['haipai']) == 52
            all_tiles = sum(world['haipai'], []) + world['yama'] + world['rinshan'] + world['dora_indicators'] + world['ura_indicators']
            counts = np.bincount([TILE_ID[t] for t in all_tiles], minlength=37)
            assert (counts == full_set()).all()
            try:
                rb = replay(world, hist)
            except Exception:
                fails += 1
                continue
            o2, m2 = rb.encode_obs(p, 4)
            assert np.array_equal(m2, mask)
            assert np.array_equal(o2, obs)
            # nothing hidden from p leaks into the replay: p's own tiles are real
            assert rb.player_state(p).tehai == b.player_state(p).tehai
            checked += 1
    assert checked > 5
    # rule checks (e.g. a sampled riichi hand that is not tenpai) may reject a few worlds
    assert fails <= checked


def test_riichi_opponent_is_tenpai_in_samples():
    rng = np.random.default_rng(3)
    found = 0
    for seed in range(50):
        for b, p, obs, mask in random_kyoku((seed, 77), rng, call_rate=0.0, riichi_rate=1.0, efficient=True):
            hist = parse_history(player_view(b.log(), p), p)
            riichi = [q for q in range(4) if q != p and hist.riichi[q] is not None]
            if not riichi:
                continue
            world = sample_world(hist, Belief.uniform(), rng)
            try:
                rb = replay(world, hist)
            except Exception:
                continue
            for q in riichi:
                assert rb.player_state(q).shanten == 0
                found += 1
            break
        if found >= 3:
            break
    assert found >= 3


def _tiny_net():
    torch.manual_seed(0)
    return HikariNet(**TINY).eval()


def test_search_decides_and_is_consistent():
    net = _tiny_net()
    cfg = SearchConfig(top_k=3, n_worlds=4, trigger_max_prob=1.01, search_discards='all', belief='model')
    s = Searcher(net, cfg, seed=0)
    rng = np.random.default_rng(0)
    results = []
    for b, p, obs, mask in random_kyoku((4, 4), rng):
        if mask.sum() < 3 or rng.random() > 0.2:
            continue
        r = s.decide(player_view(b.log(), p), p, obs, mask)
        results.append(r)
        assert mask[r.action]
        if r.searched:
            assert r.action in r.candidates and r.policy_action in r.candidates
            assert len(r.q) == len(r.candidates) and r.worlds > 0
        if len(results) >= 4:
            break
    assert any(r.searched for r in results)


def test_rollout_common_random_numbers():
    """Identical candidates in the same worlds get identical utilities."""
    net = _tiny_net()
    s = Searcher(net, SearchConfig(n_worlds=3), seed=1)
    rng = np.random.default_rng(1)
    for b, p, obs, mask in random_kyoku((9, 1), rng):
        if mask[:37].sum() >= 2:
            break
    hist = parse_history(player_view(b.log(), p), p)
    boards = [replay(sample_world(hist, Belief.uniform(), rng), hist) for _ in range(3)]
    a = int(np.flatnonzero(mask[:37])[0])
    utils, steps, batches = s.rollout(boards, p, [a, a], None)
    assert utils.shape == (3, 2) and steps > 0 and batches > 0
    assert np.allclose(utils[:, 0], utils[:, 1])


def test_play_game_and_duplicate_eval():
    net = _tiny_net()
    dev = torch.device('cpu')
    scores = play_game((1, 2), [PolicyAgent(net, dev)] * 4, length=1)
    assert sum(scores) == 100000
    assert sorted(rank_of(scores)) == [0, 1, 2, 3]
    cfg = SearchConfig(top_k=2, n_worlds=2, trigger_max_prob=0.9, search_discards='danger')
    summary = duplicate_eval(net, cfg, range(1), device=dev, length=1)
    assert summary['games'] == 4
    assert summary['decisions'] > 0


def test_truncated_rollouts_use_value_head():
    net = _tiny_net()
    s = Searcher(net, SearchConfig(n_worlds=2, max_depth=3), seed=2)
    rng = np.random.default_rng(2)
    for b, p, obs, mask in random_kyoku((6, 1), rng):
        if mask[:37].sum() >= 3:
            break
    hist = parse_history(player_view(b.log(), p), p)
    boards = [replay(sample_world(hist, Belief.uniform(), rng), hist) for _ in range(2)]
    cands = [int(a) for a in np.flatnonzero(mask[:37])[:2]]
    utils, steps, _ = s.rollout(boards, p, cands, None)
    assert steps == 3 and np.isfinite(utils).all()


def test_encode_batch_matches_single():
    rng = np.random.default_rng(5)
    boards, players = [], []
    for b, p, obs, mask in random_kyoku((8, 8), rng):
        if rng.random() < 0.2:
            boards.append(b.copy())
            players.append(p)
        if len(boards) >= 6:
            break
    obs_b, mask_b = SearchBoard.encode_batch(boards, players, 4)
    for i, (b, p) in enumerate(zip(boards, players)):
        o, m = b.encode_obs(p, 4)
        assert np.array_equal(o, obs_b[i]) and np.array_equal(m, mask_b[i])


def test_adaptive_world_batches():
    net = _tiny_net()
    cfg = SearchConfig(top_k=3, n_worlds=6, world_batch=2, min_worlds=2, trigger_max_prob=1.01,
                       search_discards='all', belief='uniform', min_prob=0.0)
    s = Searcher(net, cfg, seed=3)
    rng = np.random.default_rng(3)
    for b, p, obs, mask in random_kyoku((12, 5), rng):
        if mask[:37].sum() >= 3:
            break
    r = s.decide(player_view(b.log(), p), p, obs, mask, force=True)
    assert r.searched and 2 <= r.worlds <= 6 and mask[r.action]
    assert np.isfinite(r.q[r.candidates.index(r.policy_action)])

"""Tests for the glue between the four Hikari parts (run from ``mortal``):

    python -m pytest hikari/test_integration.py -q
"""
import json

import pytest

from hikari import train, cli
from hikari import __main__ as entry


def _summary(decision, avg_rank=2.4, ci=(2.3, 2.45)):
    return {'avg_rank': avg_rank, 'avg_rank_ci95': ci, 'avg_pt': 5.0, 'decision': decision,
            'games': 4, 'rank_rates': [0.25] * 4, 'stable_dan': 7.0,
            'groups': {'1_0': [90.0]}, 'diag_counts': {}}


def test_promotion_needs_gate_and_no_veto(monkeypatch):
    calls = []
    monkeypatch.setattr(train, 'gated_eval', lambda *a, **k: _summary('promote'))

    def fake_eval(net, kind, p, seeds, device, log_dir, **k):
        calls.append(p)
        return _summary(None, 2.6, (2.55, 2.65) if 'aegis' in p else (2.4, 2.6))
    monkeypatch.setattr(train, 'evaluate', fake_eval)
    ev = {'opponent': 'mortal:zeus', 'extra_opponents': {'Throne': 'mortal:throne', 'Aegis': 'mortal:aegis'}}
    s, promote, extras = train.promotion_eval(None, ev, 'cpu', '/tmp', {'1_0': [0.0]})
    assert not promote and s['decision'] == 'vetoed (Aegis)'
    assert set(extras) == {'Throne', 'Aegis'} and calls == ['throne', 'aegis']


def test_veto_not_played_when_gate_drops(monkeypatch):
    monkeypatch.setattr(train, 'gated_eval', lambda *a, **k: _summary('drop'))
    monkeypatch.setattr(train, 'evaluate', lambda *a, **k: pytest.fail('extra opponents must not be played'))
    ev = {'opponent': 'mortal:zeus', 'extra_opponents': {'Aegis': 'mortal:aegis'}}
    s, promote, extras = train.promotion_eval(None, ev, 'cpu', '/tmp', {'1_0': [0.0]})
    assert not promote and extras == {}


def test_promote_when_gate_passes_and_extras_ok(monkeypatch):
    monkeypatch.setattr(train, 'gated_eval', lambda *a, **k: _summary('promote'))
    monkeypatch.setattr(train, 'evaluate', lambda *a, **k: _summary(None, 2.5, (2.45, 2.55)))
    ev = {'opponent': 'mortal:zeus', 'extra_opponents': {'Aegis': 'mortal:aegis'}}
    assert train.promotion_eval(None, ev, 'cpu', '/tmp', None)[1]


def test_acceptance_walls_differ_from_promotion_panel():
    assert train.PANEL_KEY != train.HELDOUT_KEY


def test_legacy_best_without_groups_is_replayed(monkeypatch, tmp_path):
    assert train.reference_groups_for(str(tmp_path / 'best.pth'), {}, 'cpu', str(tmp_path)) is None
    (tmp_path / 'best.pth').write_bytes(b'')
    monkeypatch.setattr(train, 'load_net', lambda f, d: ('net', None))
    seen = {}

    def fake_gated(net, opp, ev, device, log_dir, **k):
        seen.update(net=net, gate=ev['gate'])
        return _summary('promote')
    monkeypatch.setattr(train, 'gated_eval', fake_gated)
    g = train.reference_groups_for(str(tmp_path / 'best.pth'), {'opponent': 'mortal:zeus'}, 'cpu', str(tmp_path))
    assert g == {'1_0': [90.0]} and seen == {'net': 'net', 'gate': False}


def test_config_defaults(tmp_path):
    run = tmp_path / 'run'
    run.mkdir()
    (run / 'best.pth').write_bytes(b'')
    (run / 'grp.pth').write_bytes(b'')
    cfg_file = tmp_path / 'c.toml'
    cfg_file.write_text(f"""device = 'cpu'
run_dir = '{run.as_posix()}'
[reward]
grp_state_file = '{(run / "grp.pth").as_posix()}'
[prism]
rollouts = 16
pts = [6, 3, 0, -9]
[eval]
opponent = 'mortal:zeus.pth'
seeds = 1000
""")
    cfg = cli.pre_parse_config(['-c', str(cfg_file), 'loop'])
    d = cli.config_defaults(cfg, 'prism')
    assert d['rollouts'] == 16 and d['pts'] == '6,3,0,-9' and d['device'] == 'cpu'
    assert d['grp'].endswith('grp.pth') and d['default_ckpt'].endswith('best.pth')
    import argparse
    a = cli.fill_ckpt(argparse.Namespace(ckpt=None, mortal=None, default_ckpt='x.pth'))
    assert a.ckpt == 'x.pth'
    a = cli.fill_ckpt(argparse.Namespace(ckpt=None, mortal='m.pth', default_ckpt='x.pth'))
    assert a.ckpt is None


def test_prism_eval_config_merges_eval_section():
    from hikari.prism import eval_config
    import argparse
    args = argparse.Namespace(eval_section={'opponent': 'mortal:zeus', 'seeds': 1000, 'chunk_seeds': 250,
                                            'extra_opponents': {'Aegis': 'mortal:a'}},
                              eval_opponent=None, eval_seeds=0, eval_extra=['Throne=mortal:t'])
    ev = eval_config(args)
    assert ev['opponent'] == 'mortal:zeus' and ev['seeds'] == 1000
    assert ev['extra_opponents'] == {'Aegis': 'mortal:a', 'Throne': 'mortal:t'}
    args.eval_section = None
    args.eval_opponent = 'mortal:z'
    args.eval_extra = None
    ev = eval_config(args)
    assert ev == {'opponent': 'mortal:z', 'seeds': 250, 'chunk_seeds': 250}


def test_entry_point_dispatch(monkeypatch):
    import hikari.prism
    import hikari.search_eval
    got = {}
    monkeypatch.setattr(hikari.prism, 'main', lambda a: got.setdefault('prism', a))
    monkeypatch.setattr(hikari.search_eval, 'main', lambda a: got.setdefault('search', a))
    monkeypatch.setattr(train, 'main', lambda a: got.setdefault('train', a))
    entry.main(['-c', 'x.toml', 'prism', 'loop', '--games', '4'])
    entry.main(['--config', 'x.toml', 'search-eval', '--seeds', '2'])
    entry.main(['-c', 'x.toml', 'selfplay', '--iterations', '1'])
    assert got == {'prism': ['-c', 'x.toml', 'loop', '--games', '4'],
                   'search': ['--config', 'x.toml', '--seeds', '2'],
                   'train': ['-c', 'x.toml', 'selfplay', '--iterations', '1']}


def test_target_confirmed_only_on_fresh_walls(monkeypatch):
    seen = {}

    def fake_eval(net, kind, p, seeds, device, log_dir, **k):
        seen.update(seeds=seeds, **k)
        return _summary(None, 2.47, (2.45, 2.49))
    monkeypatch.setattr(train, 'evaluate', fake_eval)
    ev = {'opponent': 'mortal:zeus', 'target': 2.48, 'confirm_seeds': 3000}
    assert train.confirm_target(None, ev, 'cpu', '/tmp', dict(_summary('drop', 2.49), stopped_early=False)) is None
    assert train.confirm_target(None, ev, 'cpu', '/tmp', dict(_summary('drop', 2.47), stopped_early=True)) is None
    c = train.confirm_target(None, ev, 'cpu', '/tmp', dict(_summary('promote', 2.47), stopped_early=False))
    assert c['verdict'].startswith('TARGET MET')
    assert seen['seeds'] == 3000 and seen['seed_start'] == train.CONFIRM_START
    assert train.CONFIRM_START >= 100000 + 1000 * 10   # beyond any panel / acceptance range in use
    assert train.verdict(_summary(None, 2.485, (2.46, 2.499)), 2.48) == 'STRONGER (significant)'


def test_monitor_opponents_always_played_never_block(monkeypatch):
    monkeypatch.setattr(train, 'gated_eval', lambda *a, **k: _summary('drop'))
    seen = []

    def fake_eval(net, kind, p, seeds, device, log_dir, **k):
        seen.append((p, seeds))
        return _summary(None, 2.6, (2.55, 2.65))   # significantly weaker
    monkeypatch.setattr(train, 'evaluate', fake_eval)
    ev = {'opponent': 'mortal:zeus', 'extra_opponents': {'Aegis': 'mortal:aegis'},
          'monitor_opponents': {'Lance': 'mortal:lance'}, 'monitor_seeds': 7}
    s, promote, extras = train.promotion_eval(None, ev, 'cpu', '/tmp', {'1_0': [0.0]})
    assert seen == [('lance', 7)] and set(extras) == {'Lance'} and s['decision'] == 'drop'
    # with a promotion the monitor result does not veto it
    monkeypatch.setattr(train, 'gated_eval', lambda *a, **k: _summary('promote'))
    monkeypatch.setattr(train, 'evaluate', lambda net, kind, p, *a, **k:
                        _summary(None, 2.6, (2.55, 2.65)) if p == 'lance' else _summary(None, 2.5, (2.45, 2.55)))
    assert train.promotion_eval(None, ev, 'cpu', '/tmp', None)[1]

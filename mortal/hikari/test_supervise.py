"""Supervisor: OOM step-down + restart, expected-output check, give-up."""
import sys
import textwrap

import toml

from hikari.supervise import is_oom, main, step_down


def test_is_oom_and_step_down():
    assert is_oom(1, 'torch.OutOfMemoryError: CUDA out of memory. Tried to allocate')
    assert is_oom(-9, 'iter 3 ...') and not is_oom(-9, 'Traceback (most recent call last)')
    assert not is_oom(1, 'ValueError: bad')
    cfg, ov = {'selfplay': {'batch_size': 128, 'seeds_per_iter': 20}}, {}
    assert step_down(cfg, ov, 0.5) == 'batch_size 128 -> 64'
    assert step_down(cfg, ov, 0.5) == 'seeds_per_iter 20 -> 10'
    assert ov == {'selfplay': {'batch_size': 64, 'seeds_per_iter': 10}}


def _stub(tmp_path, body):
    pkg = tmp_path / 'stubpkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('')
    (pkg / '__main__.py').write_text(textwrap.dedent(body))
    sys.path.insert(0, str(tmp_path))
    return 'stubpkg'


def test_supervisor_restarts_after_oom(tmp_path, monkeypatch):
    run = tmp_path / 'run'
    cfg = tmp_path / 'cfg.toml'
    toml.dump({'run_dir': str(run), 'selfplay': {'batch_size': 512, 'seeds_per_iter': 100}}, open(cfg, 'w'))
    # first run "runs out of memory", the second sees the smaller batch and finishes
    mod = _stub(tmp_path, '''
        import os, sys, toml
        cfg = toml.load(sys.argv[sys.argv.index('-c') + 1])
        assert os.environ['HIKARI_HEARTBEAT'] and os.environ['PYTORCH_CUDA_ALLOC_CONF']
        if cfg['selfplay']['batch_size'] == 512:
            print('torch.OutOfMemoryError: CUDA out of memory.')
            sys.exit(1)
        open(os.path.join(cfg['run_dir'], 'out.bin'), 'w').write(str(cfg['selfplay']['batch_size']))
    ''')
    monkeypatch.setenv('PYTHONPATH', str(tmp_path))
    rc = main(['-c', str(cfg), '--poll', '0.2', '--backoff', '0', '--child-module', mod,
               '--expect', str(run / 'out.bin'), '--', 'selfplay'])
    assert rc == 0
    assert (run / 'out.bin').read_text() == '384'
    assert toml.load(run / 'supervise_overrides.toml') == {'selfplay': {'batch_size': 384}}
    assert 'out of memory -> batch_size 512 -> 384' in (run / 'supervise.log').read_text()
    assert not (run / 'supervisor.pid').exists()
    assert (run / 'memory.csv').read_text().startswith('time,ram_free_gb')
    # missing expected output fails the step; repeated crashes give up
    assert main(['-c', str(cfg), '--poll', '0.2', '--child-module', mod,
                 '--expect', str(run / 'nothing*'), '--', 'selfplay']) == 4
    sys.modules.pop(mod, None)


def test_supervisor_gives_up(tmp_path, monkeypatch):
    run = tmp_path / 'run'
    cfg = tmp_path / 'cfg.toml'
    toml.dump({'run_dir': str(run)}, open(cfg, 'w'))
    mod = _stub(tmp_path, 'import sys; sys.exit(2)\n')
    monkeypatch.setenv('PYTHONPATH', str(tmp_path))
    assert main(['-c', str(cfg), '--poll', '0.2', '--backoff', '0', '--max-restarts', '2',
                 '--child-module', mod, '--', 'selfplay']) == 3
    assert (run / 'supervise.log').read_text().count('child failed') == 3


def test_supervisor_memory_guard(tmp_path, monkeypatch):
    run = tmp_path / 'run'
    cfg = tmp_path / 'cfg.toml'
    toml.dump({'run_dir': str(run), 'selfplay': {'batch_size': 256}}, open(cfg, 'w'))
    mod = _stub(tmp_path, 'import time; time.sleep(30)\n')
    monkeypatch.setenv('PYTHONPATH', str(tmp_path))
    # "free RAM below 1e6 GB" is always true: the child is stopped and the
    # restart would be one step smaller
    assert main(['-c', str(cfg), '--poll', '0.2', '--backoff', '0', '--max-restarts', '0',
                 '--min-free-ram-gb', '0', '--min-free-vram-gb', '0', '--critical-free-ram-gb', '1e6',
                 '--child-module', mod, '--', 'selfplay']) == 3
    log = (run / 'supervise.log').read_text()
    assert 'memory before start' in log and 'memory critical' in log
    assert toml.load(run / 'supervise_overrides.toml') == {'selfplay': {'batch_size': 192}}
    assert len((run / 'memory.csv').read_text().splitlines()) >= 2


def test_supervisor_duty_cycle(tmp_path, monkeypatch):
    import time
    run = tmp_path / 'run'
    cfg = tmp_path / 'cfg.toml'
    toml.dump({'run_dir': str(run)}, open(cfg, 'w'))
    # 40 x 50 ms of work: ~2 s unthrottled, ~4 s at duty 0.5
    mod = _stub(tmp_path, '''
        import os, sys, time, toml
        assert os.environ['RAYON_NUM_THREADS'] == '3'
        for _ in range(40):
            time.sleep(0.05)
    ''')
    monkeypatch.setenv('PYTHONPATH', str(tmp_path))
    t = time.time()
    assert main(['-c', str(cfg), '--poll', '0.2', '--duty', '0.5', '--duty-period', '0.5', '--cpu-threads', '3',
                 '--min-free-ram-gb', '0', '--min-free-vram-gb', '0', '--child-module', mod, '--', 'selfplay']) == 0
    assert time.time() - t > 3.0
    assert 'load cap: running 50%' in (run / 'supervise.log').read_text()

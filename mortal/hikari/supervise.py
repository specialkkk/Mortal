"""Supervisor for long Hikari jobs: ``python -m hikari.supervise -c CFG [options] -- COMMAND ...``

Runs ``python -m hikari -c <effective config> COMMAND ...`` as a child process
and keeps it going without anyone watching:

* **detached** (``--detach``): re-launches itself in a new session / process
  group with its own log, so closing the terminal, SSH or the agent session
  does not stop training. ``supervisor.pid`` in the run dir guards against a
  second supervisor on the same run dir.
* **restart from checkpoints**: a crashed child is restarted with backoff;
  ``selfplay`` resumes from ``latest.pth`` by itself (checkpoints are written
  atomically). ``--max-restarts`` failures within ``--restart-window`` hours
  give up (exit 3) instead of looping forever.
* **watchdog**: the child touches a heartbeat file every 30 s from a
  background thread (liveness), and the run dir must show progress
  (``metrics.jsonl`` / ``latest.pth`` / the log) within ``--stall-hours``,
  otherwise the child is killed and restarted.
* **memory headroom with automatic step-down**: ``PYTORCH_CUDA_ALLOC_CONF=
  expandable_segments:True`` and an optional ``cuda_memory_fraction`` cap
  (config top level, default here 0.9) keep a margin for the desktop / other
  jobs; an out-of-memory failure (CUDA OOM, MemoryError, SIGKILL from the
  kernel OOM killer) multiplies ``[selfplay] batch_size`` and then
  ``seeds_per_iter`` by ``--step-down`` (default 0.75) before the restart.
  The reductions are kept in ``supervise_overrides.toml`` so later restarts
  keep them.
* **memory checks**: before every start, free RAM / VRAM must be at least
  ``--min-free-ram-gb`` / ``--min-free-vram-gb`` (waits up to
  ``--preflight-wait`` minutes, then starts with one step-down); while running,
  RAM, the child's resident memory and GPU memory are logged to ``memory.csv``
  every minute, and free RAM below ``--critical-free-ram-gb`` on two checks in
  a row kills the child and restarts it one step down (before the OS kills
  something at random).
* **load cap** (``--duty 0.5``): the child process tree is suspended and
  resumed in turns (``--duty-period`` seconds per cycle), so the machine is
  busy about ``duty`` of the time with any command; ``--cpu-threads`` caps
  the Rust / OpenMP thread pools as well.
* **check each step's output**: ``--expect GLOB`` (repeatable) must match at
  least one non-empty file after a successful exit, otherwise the step counts
  as failed (exit 4), so a chain like ``gen-teacher && train-grp && selfplay``
  stops instead of running on with missing data.

Exit codes: 0 done, 3 gave up after restarts, 4 expected output missing,
5 another supervisor is running on this run dir.
"""
import argparse
import glob
import os
import signal
import subprocess
import sys
import threading
import time
from os import path

import toml

from .memory import GB, describe, gpu_memory, process_rss, psutil, system_memory

OOM_PATTERNS = (
    'CUDA out of memory', 'OutOfMemoryError', 'MemoryError', 'CUBLAS_STATUS_ALLOC_FAILED',
    'cudaErrorMemoryAllocation', 'DefaultCPUAllocator: not enough memory', 'std::bad_alloc',
    'Cannot allocate memory', 'paging file is too small',
)
OOM_RETURNCODES = {-9, 137}  # SIGKILL, e.g. the Linux OOM killer; counted only without a Python traceback


def log(msg, fh=None):
    line = time.strftime('%Y-%m-%d %H:%M:%S ') + msg
    print(line, flush=True)
    if fh is not None:
        fh.write(line + '\n')
        fh.flush()


def pid_alive(pid):
    if pid <= 0:
        return False
    if os.name == 'nt':
        out = subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/NH'], capture_output=True, text=True).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def deep_update(base, extra):
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def is_oom(returncode, tail):
    if any(p in tail for p in OOM_PATTERNS):
        return True
    # killed without a Python traceback: most likely the kernel OOM killer
    return returncode in OOM_RETURNCODES and 'Traceback' not in tail


def step_down(cfg, overrides, factor, min_batch=64, min_seeds=8):
    """Smaller learner batches first, then fewer games in flight per
    iteration. Returns a description, or None when nothing is left to cut."""
    sp = cfg.setdefault('selfplay', {})
    ov = overrides.setdefault('selfplay', {})
    bs = int(sp.get('batch_size', 512))
    if bs > min_batch:
        ov['batch_size'] = sp['batch_size'] = max(min_batch, int(bs * factor) // 8 * 8)
        return f'batch_size {bs} -> {sp["batch_size"]}'
    seeds = int(sp.get('seeds_per_iter', 100))
    if seeds > min_seeds:
        ov['seeds_per_iter'] = sp['seeds_per_iter'] = max(min_seeds, int(seeds * factor))
        return f'seeds_per_iter {seeds} -> {sp["seeds_per_iter"]}'
    return None


def newest_mtime(paths):
    ts = [path.getmtime(p) for p in paths if path.exists(p)]
    return max(ts) if ts else 0.0


def kill_tree(proc):
    if proc.poll() is not None:
        return
    _signal_tree(proc, suspend=False)
    try:
        if os.name == 'nt':
            subprocess.run(['taskkill', '/T', '/F', '/PID', str(proc.pid)], capture_output=True)
        else:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
    except (OSError, ProcessLookupError):
        pass
    proc.wait()


def _tree(pid):
    if psutil is None:
        return None
    try:
        p = psutil.Process(pid)
        return [p] + p.children(recursive=True)
    except psutil.Error:
        return []


def _signal_tree(proc, suspend):
    """Suspend / resume the child and its children."""
    procs = _tree(proc.pid)
    if procs is not None:
        for q in procs:
            try:
                q.suspend() if suspend else q.resume()
            except psutil.Error:
                pass
        return True
    if os.name != 'nt':
        try:
            os.killpg(proc.pid, signal.SIGSTOP if suspend else signal.SIGCONT)
            return True
        except OSError:
            return False
    return False


class DutyCycle:
    """Run the child ``duty`` of each ``period`` seconds, pause it otherwise."""

    def __init__(self, proc, duty, period, fh):
        self.proc, self.duty, self.period = proc, max(0.05, duty), period
        self._stop = threading.Event()
        self.ok = _signal_tree(proc, suspend=False)
        if not self.ok:
            log('load cap unavailable here (install psutil); running at full load', fh)
            return
        log(f'load cap: running {self.duty:.0%} of every {period:g} s', fh)
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        on, off = self.period * self.duty, self.period * (1 - self.duty)
        while not self._stop.is_set() and self.proc.poll() is None:
            if self._stop.wait(on):
                break
            if self.proc.poll() is not None:
                break
            _signal_tree(self.proc, suspend=True)
            self._stop.wait(off)
            _signal_tree(self.proc, suspend=False)

    def stop(self):
        if self.ok:
            self._stop.set()
            self.t.join(timeout=5)
            _signal_tree(self.proc, suspend=False)


def detach(argv, run_dir):
    """Re-launch this supervisor in its own session, output to a log file."""
    os.makedirs(run_dir, exist_ok=True)
    out = open(path.join(run_dir, 'supervisor.out'), 'ab')
    args = [sys.executable, '-m', 'hikari.supervise', *[a for a in argv if a != '--detach']]
    kw = dict(stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, cwd=os.getcwd())
    if os.name == 'nt':
        kw['creationflags'] = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    else:
        kw['start_new_session'] = True
    p = subprocess.Popen(args, **kw)
    print(f'supervisor detached: pid {p.pid}, log {path.join(run_dir, "supervise.log")}')
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--' in argv:
        i = argv.index('--')
        own, child_args = argv[:i], argv[i + 1:]
    else:
        own, child_args = argv, []
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('-c', '--config', required=True)
    ap.add_argument('--run-dir', help='defaults to run_dir of the config')
    ap.add_argument('--detach', action='store_true')
    ap.add_argument('--max-restarts', type=int, default=10)
    ap.add_argument('--restart-window', type=float, default=6.0, help='hours')
    ap.add_argument('--stall-hours', type=float, default=6.0,
                    help='no progress in the run dir for this long = hung (evals with confirmation can take hours)')
    ap.add_argument('--step-down', type=float, default=0.75)
    ap.add_argument('--memory-fraction', type=float, default=0.9,
                    help='default cuda_memory_fraction when the config sets none (<= 0: no cap)')
    ap.add_argument('--min-free-ram-gb', type=float, default=4.0)
    ap.add_argument('--min-free-vram-gb', type=float, default=2.0)
    ap.add_argument('--critical-free-ram-gb', type=float, default=1.5)
    ap.add_argument('--preflight-wait', type=float, default=30.0, help='minutes')
    ap.add_argument('--duty', type=float, default=1.0, help='fraction of time the child may run (e.g. 0.5)')
    ap.add_argument('--duty-period', type=float, default=20.0, help='seconds per run/pause cycle')
    ap.add_argument('--cpu-threads', type=int, default=0, help='RAYON/OMP threads for the child (0 = all)')
    ap.add_argument('--expect', action='append', default=[], help='glob that must match a non-empty file after success')
    ap.add_argument('--backoff', type=float, default=30.0, help='seconds before the first restart (doubles, max 600)')
    ap.add_argument('--poll', type=float, default=30.0, help=argparse.SUPPRESS)
    ap.add_argument('--child-module', default='hikari', help=argparse.SUPPRESS)  # tests
    a = ap.parse_args(own)
    if not child_args:
        ap.error('give the hikari command after --, e.g. -- selfplay')

    user_cfg = toml.load(a.config)
    run_dir = a.run_dir or user_cfg.get('run_dir', 'runs/hikari')
    if a.detach:
        return detach(argv, run_dir)
    os.makedirs(run_dir, exist_ok=True)

    pid_file = path.join(run_dir, 'supervisor.pid')
    if path.exists(pid_file):
        try:
            other = int(open(pid_file).read().strip() or 0)
        except ValueError:
            other = 0
        if other != os.getpid() and pid_alive(other):
            print(f'another supervisor (pid {other}) is running on {run_dir}', file=sys.stderr)
            return 5
    with open(pid_file, 'w') as f:
        f.write(str(os.getpid()))

    sup_log = open(path.join(run_dir, 'supervise.log'), 'a', encoding='utf-8')
    child_log_file = path.join(run_dir, 'train.log')
    ov_file = path.join(run_dir, 'supervise_overrides.toml')
    eff_file = path.join(run_dir, 'effective_config.toml')
    heartbeat = path.join(run_dir, 'heartbeat')
    overrides = toml.load(ov_file) if path.exists(ov_file) else {}
    failures = []
    quick = 0  # consecutive failures within an hour of starting
    stop = {'now': False}

    def on_signal(signum, _frame):
        stop['now'] = True
    old_handlers = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM)}

    try:
        while True:
            # ---- memory preflight
            waited = 0.0
            while True:
                _, avail = system_memory()
                gpus = gpu_memory()
                low_ram = avail is not None and avail < a.min_free_ram_gb * GB
                low_vram = any(t - u < a.min_free_vram_gb * GB for u, t in gpus)
                if not (low_ram or low_vram) or stop['now']:
                    break
                if waited >= a.preflight_wait * 60:
                    change = step_down(deep_update(toml.load(a.config), overrides), overrides, a.step_down)
                    with open(ov_file, 'w') as f:
                        toml.dump(overrides, f)
                    log(f'memory still low after {a.preflight_wait:g} min ({describe()}); starting anyway, {change}', sup_log)
                    break
                if waited == 0:
                    log(f'waiting for memory: {describe()} (need {a.min_free_ram_gb:g} GB RAM, {a.min_free_vram_gb:g} GB VRAM free)', sup_log)
                time.sleep(min(60.0, a.poll))
                waited += min(60.0, a.poll)
            log(f'memory before start: {describe()}', sup_log)
            cfg = deep_update(toml.load(a.config), overrides)
            with open(eff_file, 'w') as f:
                toml.dump(cfg, f)
            frac = cfg.get('cuda_memory_fraction', a.memory_fraction)
            env = dict(os.environ, HIKARI_HEARTBEAT=heartbeat, PYTHONUNBUFFERED='1',
                       HIKARI_CUDA_MEMORY_FRACTION=str(frac if frac and frac > 0 else 0))
            env.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
            if a.cpu_threads > 0:
                for k in ('RAYON_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
                    env[k] = str(a.cpu_threads)
            cmd = [sys.executable, '-m', a.child_module, '-c', eff_file, *child_args]
            log(f'start: {" ".join(child_args)} (overrides {overrides or "none"})', sup_log)
            start = time.time()
            with open(child_log_file, 'ab') as out:
                kw = dict(stdout=out, stderr=subprocess.STDOUT, env=env)
                if os.name == 'nt':
                    kw['creationflags'] = 0x00000200
                else:
                    kw['start_new_session'] = True
                proc = subprocess.Popen(cmd, **kw)
                hung = mem_kill = False
                throttle = DutyCycle(proc, a.duty, a.duty_period, sup_log) if a.duty < 1 else None
                low_count, last_mem = 0, 0.0
                mem_csv = path.join(run_dir, 'memory.csv')
                if not path.exists(mem_csv):
                    with open(mem_csv, 'w') as f:
                        f.write('time,ram_free_gb,ram_total_gb,child_rss_gb,gpu_used_gb,gpu_total_gb\n')
                while proc.poll() is None:
                    time.sleep(a.poll)
                    if time.time() - last_mem >= 60 or a.poll < 1:
                        last_mem = time.time()
                        total, avail = system_memory()
                        gpus = gpu_memory()
                        rss = process_rss(proc.pid)
                        with open(mem_csv, 'a') as f:
                            f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")},{(avail or 0) / GB:.2f},{(total or 0) / GB:.2f},'
                                    f'{rss / GB:.2f},{sum(u for u, _ in gpus) / GB:.2f},{sum(t for _, t in gpus) / GB:.2f}\n')
                        low_count = low_count + 1 if avail is not None and avail < a.critical_free_ram_gb * GB else 0
                        if low_count >= 2:
                            log(f'memory critical: {describe()}, child uses {rss / GB:.1f} GB; stopping it to restart smaller', sup_log)
                            kill_tree(proc)
                            mem_kill = True
                            break
                    if stop['now']:
                        log('signal received: stopping the child', sup_log)
                        kill_tree(proc)
                        return 130
                    progress = max(start, newest_mtime([path.join(run_dir, 'metrics.jsonl'),
                                                        path.join(run_dir, 'latest.pth'), child_log_file]))
                    alive = newest_mtime([heartbeat])
                    if time.time() - progress > a.stall_hours * 3600 or (
                            alive and time.time() - max(alive, start) > 600):
                        log(f'watchdog: no progress for {(time.time() - progress) / 3600:.1f} h '
                            f'(heartbeat {time.time() - alive:.0f} s ago); killing', sup_log)
                        kill_tree(proc)
                        hung = True
            if throttle is not None:
                throttle.stop()
            rc = proc.returncode
            with open(child_log_file, 'rb') as f:
                f.seek(max(0, path.getsize(child_log_file) - 20000))
                tail = f.read().decode('utf-8', 'replace')

            if rc == 0 and not hung:
                missing = [g for g in a.expect
                           if not any(path.getsize(p) > 0 for p in glob.glob(g, recursive=True) if path.isfile(p))]
                if missing:
                    log(f'step finished but expected output is missing: {missing}', sup_log)
                    return 4
                log(f'done in {(time.time() - start) / 3600:.2f} h', sup_log)
                return 0

            now = time.time()
            failures = [t for t in failures if now - t < a.restart_window * 3600] + [now]
            reason = 'hung' if hung else 'stopped for low memory' if mem_kill else f'exit code {rc}'
            if mem_kill or (not hung and is_oom(rc, tail)):
                change = step_down(cfg, overrides, a.step_down)
                with open(ov_file, 'w') as f:
                    toml.dump(overrides, f)
                reason += f', out of memory -> {change or "nothing left to reduce"}'
            log(f'child failed ({reason}); failure {len(failures)}/{a.max_restarts} in the last {a.restart_window:g} h', sup_log)
            if len(failures) > a.max_restarts:
                log('giving up', sup_log)
                return 3
            # a run that got going resets the backoff
            quick = quick + 1 if now - start < 3600 else 1
            backoff = min(a.backoff * 2 ** (quick - 1), 600.0)
            log(f'restarting in {backoff:.0f} s (selfplay resumes from latest.pth)', sup_log)
            for _ in range(int(backoff)):
                if stop['now']:
                    return 130
                time.sleep(1)
    finally:
        for s, h in old_handlers.items():
            signal.signal(s, h)
        sup_log.close()
        try:
            if path.exists(pid_file) and open(pid_file).read().strip() == str(os.getpid()):
                os.remove(pid_file)
        except OSError:
            pass


if __name__ == '__main__':
    sys.exit(main())

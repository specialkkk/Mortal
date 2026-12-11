"""Self-play generation benchmark (no learning): ``python -m hikari.bench_gen -c CFG [--seeds 25] [--threads 1 2]``

Builds the learner exactly as ``selfplay`` would (``[init]`` + ``[model]``),
plays ``--seeds`` duplicate sets (x4 hanchans) of pure self-play with the
self-play engine settings, and prints hanchans/hour and the time spent in the
engine for each arena-thread count, so a change to the inference path can be
A/B tested on the real GPU in a few minutes.
"""
import argparse
import json
import tempfile
import time

import torch

from .engine import HikariEngine
from .train import build_models, configure_sp_cache, load_config, selfplay_games


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('-c', '--config', required=True)
    ap.add_argument('--seeds', type=int, default=25)
    ap.add_argument('--threads', type=int, nargs='+', default=[1])
    ap.add_argument('--seed-key', type=lambda x: int(x, 0), default=0x5EED)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    c = cfg['selfplay']
    device = torch.device(cfg['device'])
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    if c.get('sp_cache', True):
        configure_sp_cache(c.get('sp_cache_entries', 1_000_000))
    net, _ = build_models(cfg, device)
    net.eval().requires_grad_(False)
    amp = device.type == 'cuda' and cfg.get('amp', True)
    kw = dict(temperature=c.get('temperature', 1.0), enable_amp=amp,
              compile=c.get('compile_inference', False), batch_buckets=c.get('batch_buckets', False))
    timing = {}

    def make_engines(i):
        engines = [HikariEngine(net, name='trainee', device=device, **kw) for _ in range(2)]
        for e in engines:
            inner = e.react_batch

            def timed(*args, _inner=inner):
                t = time.perf_counter()
                try:
                    return _inner(*args)
                finally:
                    timing['engine_sec'] = timing.get('engine_sec', 0.0) + time.perf_counter() - t
                    timing['calls'] = timing.get('calls', 0) + 1
                    timing['states'] = timing.get('states', 0) + len(args[0])
            e.react_batch = timed
        return engines

    results = []
    for th in a.threads:
        timing.clear()
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t = time.time()
        with tempfile.TemporaryDirectory() as d:
            rankings, _ = selfplay_games(make_engines, d, (0, a.seed_key), a.seeds, th)
        sec = time.time() - t
        r = {'threads': th, 'seeds': a.seeds, 'sec': round(sec, 1),
             'hanchans_per_hour': round(4 * a.seeds * 3600 / sec),
             'engine_sec': round(timing.get('engine_sec', 0), 1),
             'avg_batch': round(timing.get('states', 0) / max(timing.get('calls', 1), 1), 1)}
        print(json.dumps(r), flush=True)
        results.append(r)
    return results


if __name__ == '__main__':
    main()

"""Single entry point: ``python -m hikari -c CONFIG COMMAND ...`` (run from ``mortal``).

Training / evaluation (hikari.train):
    bc, selfplay, train-grp, gen-teacher, eval, compare, gauntlet, league-eval
Counterfactual labels + expert iteration (hikari.prism):
    prism label | prism train | prism loop
Inference-time search A/B on paired walls (hikari.search_eval):
    search-eval

The same ``-c`` config feeds every command (see hikari/cli.py). The old
``python -m hikari.train`` / ``hikari.prism`` / ``hikari.search_eval`` forms
still work.
"""
import os
import sys
import threading
import time


def _supervised_setup():
    """Hooks for hikari.supervise: a liveness heartbeat file and a CUDA
    memory cap that leaves headroom for everything else on the GPU."""
    hb = os.environ.get('HIKARI_HEARTBEAT')
    if hb:
        def beat():
            while True:
                try:
                    with open(hb, 'w') as f:
                        f.write(str(time.time()))
                except OSError:
                    pass
                time.sleep(30)
        threading.Thread(target=beat, name='hikari-heartbeat', daemon=True).start()
    frac = float(os.environ.get('HIKARI_CUDA_MEMORY_FRACTION', 0) or 0)
    if 0 < frac < 1:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                torch.cuda.set_per_process_memory_fraction(frac, i)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    _supervised_setup()
    # first positional token that is not the value of -c/--config
    i, cmd_at = 0, None
    while i < len(argv):
        a = argv[i]
        if a in ('-c', '--config'):
            i += 2
            continue
        if a.startswith('-'):
            i += 1
            continue
        cmd_at = i
        break
    if cmd_at is None:
        print(__doc__)
        return 2
    cmd = argv[cmd_at]
    rest = argv[:cmd_at] + argv[cmd_at + 1:]
    if cmd == 'prism':
        from .prism import main as m
        return m(rest)
    if cmd == 'search-eval':
        from .search_eval import main as m
        return m(rest)
    from .train import main as m
    return m(argv)


if __name__ == '__main__':
    sys.exit(main())

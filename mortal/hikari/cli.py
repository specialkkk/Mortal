"""One config file for every Hikari command.

``train.py`` reads the whole TOML. ``prism`` and ``search-eval`` keep their own
flags, but with ``-c config.toml`` their defaults come from the config:

* ``device``                     -> ``--device``
* ``[reward] grp_state_file``    -> ``--grp`` (placement-aware utility)
* ``<run_dir>/best.pth``         -> ``--ckpt`` when neither ``--ckpt`` nor ``--mortal`` is given
* ``[prism]`` / ``[search]``     -> any flag of that command (``top_k = 3`` is ``--top-k 3``)
* ``[eval]`` (prism ``loop``)    -> the shared promotion rule (opponent, panel, gate, veto opponents)

Explicit flags always win.
"""
import argparse
import os


def pre_parse_config(argv):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('-c', '--config')
    known, _ = pre.parse_known_args(argv)
    if not known.config:
        return None
    from .train import load_config
    return load_config(known.config)


def config_defaults(cfg, section):
    """argparse defaults for a command from the shared config."""
    if cfg is None:
        return {}
    d = {}
    if cfg.get('device'):
        d['device'] = cfg['device']
    grp = (cfg.get('reward') or {}).get('grp_state_file')
    if grp and os.path.exists(grp):
        d['grp'] = grp
    best = os.path.join(cfg.get('run_dir', ''), 'best.pth')
    if os.path.exists(best):
        d['default_ckpt'] = best
    for k, v in (cfg.get(section) or {}).items():
        if isinstance(v, list):          # e.g. pts = [6, 3, 0, -9] -> '6,3,0,-9'
            v = ','.join(str(x) for x in v)
        d[k.replace('-', '_')] = v
    return d


def fill_ckpt(args):
    """--ckpt falls back to <run_dir>/best.pth when a config was given."""
    if not getattr(args, 'ckpt', None) and not getattr(args, 'mortal', None) and getattr(args, 'default_ckpt', None):
        args.ckpt = args.default_ckpt
    return args

"""Export a ``backbone='mortal'`` Hikari checkpoint as a plain Mortal v4
checkpoint (``mortal`` / ``current_dqn`` / ``config``), so it can be dropped
into anything that loads Mortal weights (mjai bots, ``one_vs_three.py``,
``mortal:`` specs in Hikari's own evals).

Greedy play is unchanged: Mortal acts by argmax Q, and with the DQN's value
row set to 0 and the advantage rows set to the policy head, Q = logits -
mean(logits over legal actions), whose argmax is the policy's argmax.

Only networks without tile-attention blocks can be exported (plain Mortal has
no place for them); train with ``[model] attn_after_blocks = []``.

    python -m hikari.export_mortal runs/light/best.pth light_hikari.pth
"""
import argparse
import time

import torch


def export(src, dst, use_ema=False):
    state = torch.load(src, weights_only=True, map_location='cpu')
    cfg = state['net_config']
    if cfg.get('backbone') != 'mortal':
        raise SystemExit(f"{src}: backbone {cfg.get('backbone')!r}, only 'mortal' can be exported")
    if cfg.get('attn_after_blocks'):
        raise SystemExit(f"{src}: has tile attention after blocks {cfg['attn_after_blocks']}; plain Mortal cannot hold it")
    weights = state['ema'] if use_ema and state.get('ema') else state['net']
    brain = {k[len('encoder.'):]: v for k, v in weights.items() if k.startswith('encoder.')}
    w, b = weights['policy_head.weight'], weights['policy_head.bias']
    dqn_w = torch.cat((torch.zeros(1, w.shape[1], dtype=w.dtype), w), 0)
    dqn_b = torch.cat((torch.zeros(1, dtype=b.dtype), b), 0)
    out = {
        'mortal': brain,
        'current_dqn': {'net.weight': dqn_w, 'net.bias': dqn_b},
        'config': {
            'control': {'version': cfg.get('version', 4)},
            'resnet': {'conv_channels': cfg['conv_channels'], 'num_blocks': cfg['num_blocks']},
        },
        'timestamp': time.time(),
        'hikari_source': str(src),
    }
    torch.save(out, dst)
    return out


def check(src, dst, n=256):
    """Greedy actions of the exported Mortal net == the Hikari net's, on random
    observations with random legal masks."""
    from model import Brain, DQN
    from .train import load_net
    net, _ = load_net(src)
    net.eval()
    st = torch.load(dst, weights_only=True, map_location='cpu')
    c = st['config']
    brain = Brain(version=c['control']['version'], **c['resnet']).eval()
    dqn = DQN(version=c['control']['version']).eval()
    brain.load_state_dict(st['mortal'])
    dqn.load_state_dict(st['current_dqn'])
    from libriichi.consts import obs_shape, ACTION_SPACE
    obs = torch.randn(n, *obs_shape(c['control']['version']))
    masks = torch.rand(n, ACTION_SPACE) < 0.3
    masks[:, 0] = True
    with torch.no_grad():
        a = net(obs, masks, with_aux=False)['logits'].argmax(-1)
        q = dqn(brain(obs), masks).argmax(-1)
    agree = (a == q).float().mean().item()
    return agree


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src', help='Hikari checkpoint (backbone mortal, no attention)')
    ap.add_argument('dst', help='output Mortal v4 checkpoint')
    ap.add_argument('--ema', action='store_true', help="export the 'ema' weights if the checkpoint has them")
    ap.add_argument('--no-check', action='store_true', help='skip the greedy-action agreement check')
    args = ap.parse_args(argv)
    export(args.src, args.dst, args.ema)
    print(f'wrote {args.dst}')
    if not args.no_check and not args.ema:
        agree = check(args.src, args.dst)
        print(f'greedy-action agreement on random positions: {agree:.4f}')
        if agree < 0.999:
            raise SystemExit('exported network disagrees with the source; do not use it')


if __name__ == '__main__':
    main()

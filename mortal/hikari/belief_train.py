"""Cheap training of HikariNet's belief / value heads without touching the policy.

Models initialised from Mortal (zeus etc.) have random belief, tenpai, wait
and value heads, so inference-time search can only sample worlds uniformly and
cannot cut rollouts short. This trains exactly those heads:

* labels come for free from libriichi's oracle observation of teacher
  self-play logs (``train.py gen-teacher`` writes the game seed, so with
  ``trust_seed`` the oracle features are exact);
* by default the trunk and the policy head are **frozen** (``--trunk-lr 0``):
  their parameters get ``requires_grad=False`` and BatchNorm stays in eval
  mode, so the action logits are bit-for-bit those of the starting model (this
  is asserted at the end of training);
* with ``--trunk-lr > 0`` the trunk is fine-tuned at that tiny rate while a
  KL term keeps the policy on the frozen starting policy (``--keep-kl``);
  the reported ``policy_agree`` / ``policy_kl`` say how much it moved;
* ``--belief-tap tiles`` (default for Mortal backbones) adds a small
  per-tile Transformer that reads the 34-tile trunk map *before* Mortal
  flattens it to the 1024-d policy feature. Per-tile beliefs are far easier
  to read from there than from the policy bottleneck;
* the oracle critic (perfect-information value, used for rollout cut-off in
  determinised worlds) is trained alongside unless ``--no-critic``.

Typical run (from ``mortal/``)::

    python -m hikari.train -c hikari/config.4090.toml gen-teacher \\
        --teacher mortal:D:/majhongai/models/zeus.pth --seeds 600 --out runs/belief_games
    python -m hikari.belief_train --mortal D:/majhongai/models/zeus.pth \\
        --logs "runs/belief_games/*.json.gz" --out runs/belief/zeus_belief.pth \\
        --grp runs/hikari_4090/grp.pth --pts 6,3,0,-9 --steps 20000 --device cuda

The output is a normal Hikari checkpoint (``load_net`` / ``search_eval --ckpt``
/ ``belief_eval --ckpt`` all read it); it also records what the value head
predicts (``value_target``) so the search can put rollout cut-offs on the same
scale as its utility.
"""
import argparse
import copy
import glob
import json
import logging
import math
import os
import random
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import LogDataset, RewardFn, to_device
from .losses import belief_loss, masked_log_softmax
from .model import (HikariNet, OracleCritic, belief_targets, belief_targets_full, init_from_mortal,
                    mortal_net_config, parameter_count)

log = logging.getLogger('hikari')


def build_net(args):
    """HikariNet from a Mortal checkpoint or a Hikari checkpoint, with the
    requested belief adapter. Returns (net, critic_state_or_None)."""
    extra = dict(belief_tap=args.belief_tap, belief_dim=args.belief_dim, belief_depth=args.belief_depth,
                 adapter_value=args.adapter_value)
    critic_state = None
    if args.mortal:
        cfg = mortal_net_config(args.mortal)
        if cfg['backbone'] != 'mortal':
            extra['belief_tap'] = 'feature'
        net = HikariNet(**cfg, **extra)
        init_from_mortal(net, args.mortal, args.q_temperature)
    else:
        state = torch.load(args.ckpt, weights_only=True, map_location='cpu')
        cfg = dict(state['net_config'])
        if cfg.get('backbone') == 'mortal':
            cfg.update(extra)
        net = HikariNet(**cfg)
        weights = state.get('ema') or state['net']
        missing, unexpected = net.load_state_dict(weights, strict=False)
        bad = [k for k in missing if not k.startswith('belief_adapter.')]
        if bad or unexpected:
            raise RuntimeError(f'checkpoint does not fit: missing {bad[:5]}, unexpected {unexpected[:5]}')
        if state.get('critic') is not None and state.get('critic_config'):
            critic_state = (state['critic_config'], state['critic'])
    return net, critic_state


def split_files(files, val_frac, seed=0):
    files = sorted(files)
    rng = random.Random(seed)
    rng.shuffle(files)
    n_val = max(1, int(round(len(files) * val_frac))) if val_frac > 0 and len(files) > 1 else 0
    return files[n_val:], files[:n_val]


def head_losses(out, inv, rewards, ranks, w, version=4):
    hand, tenpai, waits = belief_targets(inv, version)
    hand_ce, tenpai_bce, wait_bce = belief_loss(out, hand, tenpai, waits)
    value_mse = F.mse_loss(out['value'].float(), rewards)
    rank_ce = F.cross_entropy(out['rank_logits'].float(), ranks)
    total = (w['hand'] * hand_ce + w['tenpai'] * tenpai_bce + w['wait'] * wait_bce
             + w['value'] * value_mse + w['rank'] * rank_ce)
    st = dict(hand_ce=hand_ce, tenpai_bce=tenpai_bce, wait_bce=wait_bce, value_mse=value_mse, rank_ce=rank_ce)
    if 'furiten_logits' in out:
        # furiten only matters (and is only well defined) for tenpai opponents
        furiten = belief_targets_full(inv, version)['furiten']
        st['furiten_bce'] = F.binary_cross_entropy_with_logits(
            out['furiten_logits'].float(), furiten, weight=tenpai, reduction='sum') / tenpai.sum().clamp_min(1)
        total = total + w.get('furiten', 0.5) * st['furiten_bce']
    return total, st


@torch.no_grad()
def _collect_logits(net, files, device, version, trust_seed, batch_size, max_samples):
    """Raw (temperature 1) head logits and labels on held-out games."""
    ad = net.belief_adapter
    saved = ad.temps.clone()
    ad.temps.fill_(1.0)
    keys = ('hand_logits', 'tenpai_logits', 'wait_logits', 'furiten_logits')
    outs, tg, n = {k: [] for k in keys}, {k: [] for k in ('hand', 'tenpai', 'waits', 'furiten')}, 0
    loader = DataLoader(LogDataset(files, version=version, trust_seed=trust_seed, shuffle_buffer=False),
                        batch_size=batch_size)
    for batch in loader:
        obs, inv, _, masks, _, _ = to_device(batch, device)
        o = net(obs, masks)
        t = belief_targets_full(inv, version)
        for k in keys:
            outs[k].append(o[k].float().cpu())
        for k in tg:
            tg[k].append(t[k].float().cpu())
        n += obs.shape[0]
        if n >= max_samples:
            break
    ad.temps.copy_(saved)
    return {k: torch.cat(v) for k, v in outs.items()}, {k: torch.cat(v) for k, v in tg.items()}


def _fit_temperature(nll_of_scaled, init=1.0):
    """argmin_T NLL(logits / T) with T = exp(t), by LBFGS on t."""
    t = torch.tensor([math.log(init)], requires_grad=True)
    opt = torch.optim.LBFGS([t], lr=0.5, max_iter=100, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = nll_of_scaled(t.exp())
        loss.backward()
        return loss
    opt.step(closure)
    return float(t.detach().exp().clamp(0.2, 5.0))


def calibrate_temperatures(net, files, device, version, trust_seed, batch_size=512, max_samples=50000):
    """Post-hoc temperature scaling (Guo et al., 2017) of the hand, tenpai,
    wait and furiten logits on held-out games. It cannot change any ranking
    (AUC, top-k), only the calibration of the probabilities the search samples
    from. Returns the fitted temperatures and the NLLs before / after."""
    o, y = _collect_logits(net, files, device, version, trust_seed, batch_size, max_samples)
    hand = y['hand'].long()
    tp = y['tenpai'] > 0.5
    nll = {
        'hand': lambda T: F.cross_entropy((o['hand_logits'] / T).reshape(-1, 5), hand.reshape(-1)),
        'tenpai': lambda T: F.binary_cross_entropy_with_logits(o['tenpai_logits'] / T, y['tenpai']),
        'wait': lambda T: F.binary_cross_entropy_with_logits(o['wait_logits'][tp] / T, y['waits'][tp]),
        'furiten': lambda T: F.binary_cross_entropy_with_logits(o['furiten_logits'][tp] / T, y['furiten'][tp]),
    }
    temps, report = [], {}
    for name in ('hand', 'tenpai', 'wait', 'furiten'):
        if name in ('wait', 'furiten') and tp.sum() < 50:
            temps.append(1.0)
            continue
        T = _fit_temperature(nll[name])
        with torch.no_grad():
            report[name] = dict(T=T, nll_before=float(nll[name](torch.tensor(1.0))), nll_after=float(nll[name](torch.tensor(T))))
        temps.append(T)
    net.belief_adapter.temps.copy_(torch.tensor(temps))
    return report


@torch.no_grad()
def policy_drift(net, ref, loader, device, max_batches=20):
    """Argmax agreement and mean KL(ref || net) of the action distribution."""
    agree = kl = n = 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        obs, _, _, masks, _, _ = to_device(batch, device)
        a = net(obs, masks, with_aux=False)['logits'].float()
        b = ref(obs, masks, with_aux=False)['logits'].float()
        agree += (a.argmax(-1) == b.argmax(-1)).float().sum().item()
        la, lb = masked_log_softmax(a, masks), masked_log_softmax(b, masks)
        kl += (lb.exp() * (lb - la).masked_fill(~masks, 0.)).sum(-1).sum().item()
        n += obs.shape[0]
    return dict(policy_agree=agree / max(n, 1), policy_kl=kl / max(n, 1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--mortal', help='Mortal v4 checkpoint to start from (e.g. zeus.pth)')
    src.add_argument('--ckpt', help='Hikari checkpoint to start from')
    ap.add_argument('--logs', action='append', required=True, help='glob of mjai .json.gz logs (repeatable)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--steps', type=int, default=20000)
    ap.add_argument('--batch-size', type=int, default=512)
    ap.add_argument('--lr', type=float, default=1e-3, help='head learning rate')
    ap.add_argument('--trunk-lr', type=float, default=0.0, help='0 = frozen trunk and policy (default)')
    ap.add_argument('--keep-kl', type=float, default=1.0, help='KL weight to the starting policy when trunk-lr > 0')
    ap.add_argument('--warmup', type=int, default=500)
    ap.add_argument('--belief-tap', choices=['tiles', 'feature'], default='tiles')
    ap.add_argument('--belief-dim', type=int, default=128)
    ap.add_argument('--belief-depth', type=int, default=2)
    ap.add_argument('--adapter-value', action='store_true',
                    help='value / rank from the per-tile adapter instead of value_head(phi)')
    ap.add_argument('--no-critic', action='store_true', help='do not train the oracle critic')
    ap.add_argument('--no-calibrate', action='store_true',
                    help='skip post-hoc temperature scaling on the validation games (belief-tap tiles only)')
    ap.add_argument('--critic-dim', type=int, default=192)
    ap.add_argument('--critic-depth', type=int, default=4)
    ap.add_argument('--q-temperature', type=float, default=0.1)
    ap.add_argument('--grp', help='GRP checkpoint: value target = change of expected placement points')
    ap.add_argument('--pts', default='6,3,0,-9')
    ap.add_argument('--weights', default='hand=1,tenpai=1,wait=1,furiten=0.5,value=0.5,rank=0.1,critic=0.5')
    ap.add_argument('--player-names', nargs='*', help='only learn from these seats (default: all)')
    ap.add_argument('--no-trust-seed', action='store_true')
    ap.add_argument('--val-frac', type=float, default=0.05)
    ap.add_argument('--val-samples', type=int, default=50000)
    ap.add_argument('--eval-every', type=int, default=5000)
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--file-batch-size', type=int, default=20)
    ap.add_argument('--epochs', type=int, default=100, help='passes over the files (steps stop first)')
    ap.add_argument('--amp', action=argparse.BooleanOptionalAction, default=None, help='bf16 (default on cuda)')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    amp = device.type == 'cuda' if args.amp is None else args.amp
    w = {k: float(v) for k, v in (kv.split('=') for kv in args.weights.split(','))}
    pts = [float(x) for x in args.pts.split(',')]
    trust_seed = not args.no_trust_seed

    net, critic_state = build_net(args)
    net.to(device)
    version = net.version
    frozen = args.trunk_lr <= 0
    pol_params, head_params = net.policy_parameters(), net.head_parameters()
    ref = None
    if frozen:
        for p in pol_params:
            p.requires_grad_(False)
    else:
        ref = copy.deepcopy(net).eval().requires_grad_(False)
    critic = None
    if not args.no_critic:
        if critic_state is not None:
            critic = OracleCritic(**critic_state[0]); critic.load_state_dict(critic_state[1])
        else:
            critic = OracleCritic(version=version, dim=args.critic_dim, depth=args.critic_depth,
                                  heads=max(1, args.critic_dim // 32))
        critic.to(device)
    log.info(f'heads: {sum(p.numel() for p in head_params):,} params; trunk+policy: '
             f'{sum(p.numel() for p in pol_params):,} ({"frozen" if frozen else f"lr {args.trunk_lr:g}"}); '
             f'critic: {parameter_count(critic) if critic else 0:,}')

    groups = [{'params': head_params, 'lr': args.lr, 'base_lr': args.lr}]
    if critic is not None:
        groups.append({'params': list(critic.parameters()), 'lr': args.lr * 0.5, 'base_lr': args.lr * 0.5})
    if not frozen:
        groups.append({'params': pol_params, 'lr': args.trunk_lr, 'base_lr': args.trunk_lr})
    opt = torch.optim.AdamW(groups, weight_decay=0.01)

    def lr_at(step):
        if step < args.warmup:
            return (step + 1) / args.warmup
        t = (step - args.warmup) / max(1, args.steps - args.warmup)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))

    files = sorted({f for g in args.logs for f in glob.glob(g, recursive=True)})
    if not files:
        raise SystemExit(f'no logs match {args.logs}')
    train_files, val_files = split_files(files, args.val_frac, args.seed)
    log.info(f'{len(train_files)} train / {len(val_files)} validation log files')
    reward_fn = RewardFn(args.grp, None, pts) if args.grp else RewardFn()
    value_target = {'kind': 'grp', 'pts': pts} if args.grp else {'kind': 'score', 'unit': 10000}
    ds = LogDataset(train_files, version=version, reward_fn=reward_fn, player_names=args.player_names,
                    trust_seed=trust_seed, file_batch_size=args.file_batch_size, num_epochs=args.epochs)
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers,
                        pin_memory=device.type == 'cuda', drop_last=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    metrics_file = os.path.splitext(args.out)[0] + '.metrics.jsonl'
    from .belief_eval import evaluate_logs, format_report

    def validate(tag):
        if not val_files:
            return {}
        net.eval()
        s = evaluate_logs(net, val_files, device=device, version=version, batch_size=args.batch_size,
                          max_samples=args.val_samples, trust_seed=trust_seed)
        s['tag'] = tag
        if ref is not None:
            vl = DataLoader(LogDataset(val_files, version=version, trust_seed=trust_seed, shuffle_buffer=False),
                            batch_size=args.batch_size)
            s.update(policy_drift(net, ref, vl, device))
        with open(metrics_file, 'a') as f:
            f.write(json.dumps({k: v for k, v in s.items()}) + '\n')
        log.info(f'validation ({tag}):\n' + format_report(s))
        return s

    def save(tag_steps):
        from .train import save_ckpt
        save_ckpt(args.out, net, critic, steps=tag_steps, value_target=value_target,
                  belief_train=dict(vars(args), frozen=frozen))

    # policy fingerprint on a fixed batch: frozen training must not move it
    probe = None
    net.eval()   # no dropout anywhere; keeps (frozen) BatchNorm statistics untouched
    if critic is not None:
        critic.train()
    steps, t0, sums, n = 0, time.time(), {}, 0
    for batch in loader:
        obs, inv, actions, masks, rewards, ranks = to_device(batch, device)
        if probe is None:
            probe = (obs[:64].clone(), masks[:64].clone())
            with torch.no_grad():
                probe_logits = net(*probe, with_aux=False)['logits'].float().clone()
        for g in opt.param_groups:
            g['lr'] = g['base_lr'] * lr_at(steps)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out = net(obs, masks)
            loss, st = head_losses(out, inv, rewards, ranks, w, version)
            if critic is not None:
                st['critic_mse'] = F.mse_loss(critic(obs, inv).float(), rewards)
                loss = loss + w.get('critic', 0.5) * st['critic_mse']
            if ref is not None:
                with torch.no_grad():
                    ref_lp = masked_log_softmax(ref(obs, masks, with_aux=False)['logits'].float(), masks)
                lp = masked_log_softmax(out['logits'].float(), masks)
                st['keep_kl'] = (ref_lp.exp() * (ref_lp - lp).masked_fill(~masks, 0.)).sum(-1).mean()
                loss = loss + args.keep_kl * st['keep_kl']
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], 1.0)
        opt.step()
        steps += 1
        for k, v in st.items():
            sums[k] = sums.get(k, 0.0) + float(v.detach() if torch.is_tensor(v) else v)
        n += 1
        if steps % 100 == 0 or steps == args.steps:
            m = {k: v / n for k, v in sums.items()}
            log.info(f'step {steps}/{args.steps} ({(time.time() - t0) / steps:.3f}s/step): '
                     + ' '.join(f'{k}={v:.4f}' for k, v in m.items()))
            with open(metrics_file, 'a') as f:
                f.write(json.dumps({'step': steps, **m}) + '\n')
            sums, n = {}, 0
        if args.eval_every and steps % args.eval_every == 0 and steps < args.steps:
            save(steps)
            validate(f'step {steps}')
            if critic is not None:
                critic.train()
        if steps >= args.steps:
            break
    if steps == 0:
        raise SystemExit('no training samples were produced')
    with torch.no_grad():
        after = net(*probe, with_aux=False)['logits'].float()
    if frozen:
        if not torch.equal(after, probe_logits):
            raise RuntimeError('policy logits changed although the trunk is frozen')
        log.info('policy check: logits on the probe batch are unchanged (frozen trunk)')
    if net.belief_tap == 'tiles' and val_files and not args.no_calibrate:
        rep = calibrate_temperatures(net, val_files, device, version, trust_seed, args.batch_size, args.val_samples)
        log.info('temperature scaling: ' + ', '.join(
            f'{k} T={v["T"]:.3f} nll {v["nll_before"]:.4f}->{v["nll_after"]:.4f}' for k, v in rep.items()))
        with open(metrics_file, 'a') as f:
            f.write(json.dumps({'temperature_scaling': rep}) + '\n')
    save(steps)
    s = validate('final')
    log.info(f'saved {args.out} after {steps} steps')
    return s


if __name__ == '__main__':
    main()

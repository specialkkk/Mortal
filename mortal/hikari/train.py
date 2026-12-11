"""Hikari training entry point.

    cd mortal
    python -m hikari.train -c hikari/config.example.toml bc        # stage 1: warm start from logs
    python -m hikari.train -c hikari/config.example.toml selfplay  # stage 2: ACH self-play league
    python -m hikari.train -c hikari/config.example.toml eval --ckpt runs/x/latest.pth --opponent mortal:/path/mortal.pth --seeds 2500

See hikari/README.md for the design.
"""
import argparse
import copy
import gc
import glob
import json
import logging
import math
import os
import secrets
import shutil
import time
from os import path

import toml
import torch
from torch.utils.data import DataLoader

from .data import LogDataset, RewardFn, to_device
from .engine import HikariEngine
from .league import League
from .losses import POLICY_LOSSES, belief_loss, entropy, kl_to_anchor
from .model import (HikariNet, OracleCritic, MortalEnsemble, parse_ensemble_spec, belief_targets, init_from_mortal,
                    mortal_net_config, parameter_count)
from .stats import format_summary, summarize
from .duplicate import (TENHOU_PTS, format_pts_report, pts_report, EvalLogs, Gate, diag_rates, format_eval, group_summary, read_eval_logs,
                        sequential_eval)

log = logging.getLogger('hikari')


# --------------------------------------------------------------------------
# helpers

def build_models(cfg, device):
    mcfg = dict(cfg['model'])
    init = cfg.get('init', {}).get('mortal')
    if init:
        mcfg.update(mortal_net_config(init))
    net = HikariNet(**mcfg)
    if init:
        init_from_mortal(net, init, cfg['init'].get('q_temperature', 0.1))
        log.info(f'policy initialised from Mortal checkpoint {init}')
    critic = OracleCritic(version=mcfg.get('version', 4), **cfg['critic'])
    return net.to(device), critic.to(device)


def build_teacher(cfg, device):
    t = cfg.get('teachers', {})
    if not t.get('files'):
        return None
    ens = MortalEnsemble(t['files'], t.get('q_temperature', 0.1), device, weights=t.get('weights'))
    log.info(f'teacher ensemble of {len(t["files"])} Mortal checkpoints, weights {ens.weights}')
    return ens.to(device)


ACTOR_TRAIN_KEYS = ('enabled', 'lr', 'warmup_iters', 'rho_bar', 'distill_weight')


def build_actor(cfg, net, device):
    """Optional small self-play network ([actor] section); (None, None) if off."""
    acfg = cfg.get('actor') or {}
    if not acfg.get('enabled', bool(acfg)):
        return None, None
    model = {k: v for k, v in acfg.items() if k not in ACTOR_TRAIN_KEYS}
    model.setdefault('version', net.version)
    actor = HikariNet(**model).to(device)
    opt = torch.optim.AdamW(actor.parameters(), lr=acfg.get('lr', 3e-4), weight_decay=0.01)
    log.info(f'small actor: {parameter_count(actor):,} params (learner {parameter_count(net):,})')
    return actor, opt


def soft_ce(logits, teacher_logits, masks):
    p = teacher_logits.softmax(-1)
    logq = logits.masked_fill(~masks, -torch.inf).log_softmax(-1).masked_fill(~masks, 0.)
    return -(p * logq).sum(-1).mean()


def build_optimizer(cfg, *modules):
    """AdamW with no decay on norms / biases / embeddings. Parameters that are
    new relative to a Mortal warm start (heads, attention blocks, critic) get
    ``optim.new_param_lr_mult`` times the learning rate."""
    o = cfg['optim']
    mult = o.get('new_param_lr_mult', 1.0)
    new_ids = set()
    for m in modules:
        if isinstance(m, HikariNet) and m.backbone == 'mortal':
            new_ids |= {id(p) for p in m.new_parameters()}
        elif not isinstance(m, HikariNet):
            new_ids |= {id(p) for p in m.parameters()}
    groups = {}
    for m in modules:
        for name, p in m.named_parameters():
            decay = p.ndim >= 2 and not any(k in name for k in ('emb', 'tokens', 'rel_bias', 'gamma'))
            new = id(p) in new_ids
            groups.setdefault((decay, new), []).append(p)
    param_groups = [
        {'params': ps, 'weight_decay': o.get('weight_decay', 0.01) if decay else 0.0,
         'lr_mult': mult if new else 1.0, 'lr': o['lr'] * (mult if new else 1.0)}
        for (decay, new), ps in sorted(groups.items())
    ]
    return torch.optim.AdamW(param_groups, lr=o['lr'], betas=tuple(o.get('betas', (0.9, 0.999))), eps=o.get('eps', 1e-8))


def set_lr(opt, lr):
    for g in opt.param_groups:
        g['lr'] = lr * g.get('lr_mult', 1.0)


class EMA:
    """Exponential moving average of the weights; evaluation, snapshots and
    best.pth use the averaged network, which is usually a little stronger and
    much less noisy than the raw weights in RL fine-tuning."""

    def __init__(self, net, decay):
        self.decay = decay
        self.net = copy.deepcopy(net).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, net):
        for e, p in zip(self.net.parameters(), net.parameters()):
            e.lerp_(p.detach(), 1 - self.decay)
        for e, b in zip(self.net.buffers(), net.buffers()):
            e.copy_(b)


def lr_lambda(warmup, total, final_ratio=0.1):
    def f(step):
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        if total <= 0:
            return 1.0
        t = min((step - warmup) / max(total - warmup, 1), 1.0)
        return final_ratio + (1 - final_ratio) * 0.5 * (1 + math.cos(math.pi * t))
    return f


def save_ckpt(file, net, critic, optimizer=None, **extra):
    state = {
        'net': net.state_dict(),
        'net_config': net.config,
        'critic': critic.state_dict() if critic is not None else None,
        'critic_config': critic.config if critic is not None else None,
        'timestamp': time.time(),
        **extra,
    }
    if optimizer is not None:
        state['optimizer'] = optimizer.state_dict()
    tmp = file + '.tmp'
    torch.save(state, tmp)
    os.replace(tmp, file)


def load_net(file, device='cpu'):
    state = torch.load(file, weights_only=True, map_location='cpu')
    net = HikariNet(**state['net_config'])
    net.load_state_dict(state['net'])
    return net.to(device), state


def load_mortal_engine(state_file, device, name):
    from model import Brain, DQN
    from engine import MortalEngine
    state = torch.load(state_file, weights_only=True, map_location='cpu')
    c = state['config']
    version = c['control'].get('version', 1)
    brain = Brain(version=version, conv_channels=c['resnet']['conv_channels'], num_blocks=c['resnet']['num_blocks']).eval()
    dqn = DQN(version=version).eval()
    brain.load_state_dict(state['mortal'])
    dqn.load_state_dict(state['current_dqn'])
    return MortalEngine(
        brain, dqn, is_oracle=False, version=version, device=device,
        enable_amp=device.type == 'cuda', enable_rule_based_agari_guard=True, name=name,
    )


def opponent_engine(spec_kind, spec_path, device, name, temperature=1.0, greedy=True):
    if spec_kind == 'mortal':
        return load_mortal_engine(spec_path, device, name)
    if spec_kind == 'ensemble':  # comma separated Mortal checkpoints
        files, weights = parse_ensemble_spec(spec_path)
        net = MortalEnsemble(files, device=device, weights=weights)
        return HikariEngine(net, name=name, device=device, temperature=temperature, greedy=greedy,
                            enable_amp=device.type == 'cuda')
    net, _ = load_net(spec_path, device)
    return HikariEngine(net, name=name, device=device, temperature=temperature, greedy=greedy,
                        enable_amp=device.type == 'cuda')


def aux_losses(cfg, out, critic, obs, inv, rewards, ranks, version):
    lw = cfg['loss']
    hand, tenpai, waits = belief_targets(inv, version)
    hand_ce, tenpai_bce, wait_bce = belief_loss(out, hand, tenpai, waits)
    value_mse = torch.nn.functional.mse_loss(out['value'], rewards)
    rank_ce = torch.nn.functional.cross_entropy(out['rank_logits'], ranks)
    v_crit = critic(obs, inv)
    critic_mse = torch.nn.functional.mse_loss(v_crit, rewards)
    total = (
        lw['value_weight'] * value_mse
        + lw['rank_weight'] * rank_ce
        + lw['critic_weight'] * critic_mse
        + lw['hand_weight'] * hand_ce
        + lw['tenpai_weight'] * tenpai_bce
        + lw['wait_weight'] * wait_bce
    )
    stats = dict(value_mse=value_mse, rank_ce=rank_ce, critic_mse=critic_mse,
                 hand_ce=hand_ce, tenpai_bce=tenpai_bce, wait_bce=wait_bce)
    return total, stats, v_crit


class Meter:
    def __init__(self):
        self.sums, self.n = {}, 0

    def add(self, d):
        for k, v in d.items():
            self.sums[k] = self.sums.get(k, 0.0) + float(v.detach() if torch.is_tensor(v) else v)
        self.n += 1

    def mean(self):
        return {k: v / max(self.n, 1) for k, v in self.sums.items()}


def memory_stats(device):
    """RAM / VRAM figures logged with every iteration's metrics."""
    from .memory import GB, process_rss, system_memory
    total, avail = system_memory()
    m = {'mem_proc_gb': round(process_rss(os.getpid(), children=False) / GB, 2)}
    if avail is not None:
        m['mem_free_gb'] = round(avail / GB, 2)
    if device.type == 'cuda':
        m['cuda_peak_alloc_gb'] = round(torch.cuda.max_memory_allocated(device) / GB, 2)
        m['cuda_reserved_gb'] = round(torch.cuda.memory_reserved(device) / GB, 2)
    return m


def write_metrics(run_dir, record):
    with open(path.join(run_dir, 'metrics.jsonl'), 'a') as f:
        f.write(json.dumps(record) + '\n')


def make_loader(cfg_section, files, cfg, reward_fn, player_names, trust_seed):
    ds = LogDataset(
        files,
        version=cfg['model'].get('version', 4),
        reward_fn=reward_fn,
        player_names=player_names,
        trust_seed=trust_seed,
        file_batch_size=cfg_section.get('file_batch_size', 10),
        num_epochs=cfg_section.get('epochs', 1),
        skip_forced=cfg_section.get('skip_forced', False),
        keep_prob=cfg_section.get('train_fraction', 1.0),
    )
    return DataLoader(ds, batch_size=cfg_section['batch_size'], num_workers=cfg_section.get('num_workers', 0),
                      pin_memory=torch.cuda.is_available(), drop_last=True)


def make_reward_fn(cfg):
    r = cfg.get('reward', {})
    return RewardFn(r.get('grp_state_file') or None, r.get('grp_network'), r.get('pts', (6.0, 4.0, 2.0, 0.0)))


# --------------------------------------------------------------------------
# stage 1: behaviour cloning + auxiliary heads from logs

def run_bc(cfg):
    c = cfg['bc']
    device = torch.device(cfg['device'])
    run_dir = cfg['run_dir']
    os.makedirs(run_dir, exist_ok=True)
    version = cfg['model'].get('version', 4)

    net, critic = build_models(cfg, device)
    log.info(f'net params: {parameter_count(net):,}, critic params: {parameter_count(critic):,}')
    opt = build_optimizer(cfg, net, critic)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(cfg['optim'].get('warmup_steps', 0), c.get('max_steps', 0)))
    ema = EMA(net, cfg['ema_decay']) if cfg.get('ema_decay') else None
    train_net = torch.compile(net) if cfg.get('compile') else net

    files = sorted(f for g in c['globs'] for f in glob.glob(g, recursive=True))
    log.info(f'bc files: {len(files):,}')
    loader = make_loader(c, files, cfg, make_reward_fn(cfg), c.get('player_names') or None, trust_seed=c.get('trust_seed', False))
    amp = device.type == 'cuda' and cfg.get('amp', True)
    teacher = build_teacher(cfg, device) if c.get('soft_targets', True) else None
    actor, actor_opt = build_actor(cfg, net, device)

    steps, meter = 0, Meter()
    max_steps = c.get('max_steps', 0)
    net.train(); critic.train()
    for batch in loader:
        obs, inv, actions, masks, rewards, ranks = to_device(batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out = train_net(obs, masks)
            t_logits = teacher(obs, masks)['logits'].float() if teacher is not None else None
            if t_logits is not None:
                bc_ce = soft_ce(out['logits'].float(), t_logits, masks)
            else:
                bc_ce = torch.nn.functional.cross_entropy(out['logits'].float(), actions)
            aux, stats, _ = aux_losses(cfg, out, critic, obs, inv, rewards, ranks, version)
            loss = bc_ce + aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(net.parameters()) + list(critic.parameters()), cfg['optim'].get('max_grad_norm', 1.0))
        opt.step(); sched.step()
        if ema is not None:
            ema.update(net)
        if actor is not None:
            # the small self-play actor learns the same targets (teacher, else
            # the student) so self-play can start on it right away
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                target = t_logits if t_logits is not None else out['logits'].detach().float()
                a_ce = soft_ce(actor(obs, masks, with_aux=False)['logits'].float(), target, masks)
            actor_opt.zero_grad(set_to_none=True)
            a_ce.backward()
            actor_opt.step()
            stats['actor_ce'] = a_ce.detach()
        with torch.no_grad():
            acc = (out['logits'].argmax(-1) == actions).float().mean()
        meter.add({'bc_ce': bc_ce, 'acc': acc, **stats})
        steps += 1
        if steps % c.get('log_every', 100) == 0:
            m = meter.mean(); meter = Meter()
            log.info(f'bc step {steps}: ' + ' '.join(f'{k}={v:.4f}' for k, v in m.items()))
            write_metrics(run_dir, {'stage': 'bc', 'step': steps, **m})
        if steps % c.get('save_every', 1000) == 0:
            save_ckpt(path.join(run_dir, 'bc.pth'), net, critic, opt, steps=steps,
                      ema=ema.net.state_dict() if ema else None,
                      actor=actor.state_dict() if actor is not None else None)
        if max_steps and steps >= max_steps:
            break
    save_ckpt(path.join(run_dir, 'bc.pth'), net, critic, opt, steps=steps,
              ema=ema.net.state_dict() if ema else None,
              actor=actor.state_dict() if actor is not None else None)
    if ema is not None:  # the averaged weights are the deliverable
        save_ckpt(path.join(run_dir, 'bc_ema.pth'), ema.net, critic)
    log.info(f'bc finished after {steps} steps')
    return steps


# --------------------------------------------------------------------------
# stage 2: ACH self-play league

def selfplay_games(make_engines, log_dir, seed_start, seed_count, threads=1):
    """Run ``seed_count`` duplicate sets (x4 hanchans). With ``threads > 1``
    the seeds are split over several arenas running concurrently in threads:
    libriichi releases the GIL while it simulates and encodes features, so one
    arena encodes on the CPU while another runs the network on the GPU."""
    from concurrent.futures import ThreadPoolExecutor
    from libriichi.arena import OneVsThree
    if path.isdir(log_dir):
        shutil.rmtree(log_dir)
    threads = max(1, min(threads, seed_count))
    chunks = [seed_count // threads + (i < seed_count % threads) for i in range(threads)]

    def run(i):
        start = seed_start[0] + sum(chunks[:i])
        a, b = make_engines(i)
        env = OneVsThree(disable_progress_bar=True, log_dir=path.join(log_dir, str(i)))
        return env.py_vs_py(challenger=a, champion=b, seed_start=(start, seed_start[1]), seed_count=chunks[i])

    if threads == 1:
        results = [run(0)]
    else:
        with ThreadPoolExecutor(threads) as ex:
            results = list(ex.map(run, range(threads)))
    rankings = [sum(r[k] for r in results) for k in range(4)]
    files = sorted(glob.glob(path.join(log_dir, '*', '*.json.gz')))
    return rankings, files


def configure_sp_cache(capacity):
    """Reuse the v4 single-player EV tables computed while playing when the
    same decisions are re-encoded for training (libriichi.sp_cache)."""
    try:
        from libriichi import sp_cache
    except ImportError:
        log.warning('libriichi built without sp_cache, rebuild it for faster self-play')
        return None
    sp_cache.configure(capacity)
    return sp_cache


# Two disjoint sets of evaluation walls, both never used for training:
# * PANEL_KEY: the fixed promotion panel. Every in-training evaluation plays
#   the same walls so candidate and current best are compared pairwise.
# * HELDOUT_KEY: final acceptance (eval / gauntlet / compare). best.pth was
#   *selected* on the panel, so re-testing it there would inherit the
#   selection bias (winner's curse); acceptance uses walls it never saw.
# * CONFIRM_START: the target confirmation (eval.target / confirm_seeds) uses
#   panel-key walls from 200000 on, disjoint from both of the above.
PANEL_KEY = 0x4B1C
HELDOUT_KEY = 0x6A0E
CONFIRM_START = 200000


def evaluate(net, opp_kind, opp_path, seeds, device, log_dir, seed_key=PANEL_KEY, seed_start=100000, pts=None,
             with_logs=True):
    """1 trainee vs 3 opponents, duplicate seating (each wall played 4 times,
    trainee in every seat), greedy play on both sides. ``net`` may also be a
    ``kind:path`` spec string.

    Besides the rank summary the result carries duplicate-aware statistics
    read back from the logs (``duplicate.py``): placement points per hanchan
    with a CI over walls, per-wall scores in ``groups`` (for paired
    comparisons on the same walls) and win / deal-in / riichi / call rates."""
    from libriichi.arena import OneVsThree
    if isinstance(net, str):
        kind, p = net.split(':', 1)
        chal = opponent_engine(kind, p, device, 'hikari', greedy=True)
    else:
        chal = HikariEngine(net, name='hikari', device=device, greedy=True, enable_amp=device.type == 'cuda')
    opp = opponent_engine(opp_kind, opp_path, device, 'opponent', greedy=True)
    if path.isdir(log_dir):
        shutil.rmtree(log_dir)
    env = OneVsThree(disable_progress_bar=True, log_dir=log_dir)
    rankings = env.py_vs_py(challenger=chal, champion=opp, seed_start=(seed_start, seed_key), seed_count=seeds)
    out = summarize(rankings)
    if with_logs:
        logs = read_eval_logs(glob.glob(path.join(log_dir, '*.json.gz')), 'hikari', pts or TENHOU_PTS)
        out.update(group_summary(logs.groups))
        out['diag'] = diag_rates(logs.diag)
        out['groups'] = logs.groups
        out['rank_counts'] = logs.rank_counts
        out['diag_counts'] = logs.diag
    return out


def gated_eval(net, opp_spec, ev, device, log_dir, reference_groups=None, seed_key=PANEL_KEY):
    """Evaluate in chunks of walls on the fixed evaluation panel and stop
    early once the candidate is clearly worse than the reference (current
    best) on the same walls. See ``duplicate.Gate``."""
    kind, p = opp_spec.split(':', 1)
    total = ev.get('seeds', 250)
    chunk = ev.get('chunk_seeds', total) if ev.get('gate', True) else total
    pts = ev.get('pts') or TENHOU_PTS
    gate = Gate(futility_z=ev.get('futility_z', 2.0), promote_z=ev.get('promote_z', 1.0),
                min_walls=ev.get('min_walls', 200), early_promote_z=ev.get('early_promote_z', 0.0))

    def play_chunk(start, count):
        s = evaluate(net, kind, p, count, device, path.join(log_dir, f'{start:06d}'),
                     seed_key=seed_key, seed_start=100000 + start, pts=pts)
        return EvalLogs(s['groups'], s['rank_counts'], s['diag_counts'])

    logs, decision, cmp = sequential_eval(play_chunk, total, chunk, reference_groups or None, gate)
    s = summarize(logs.rank_counts)
    s.update(group_summary(logs.groups))
    s['diag'] = diag_rates(logs.diag)
    s['groups'] = logs.groups
    s['rank_counts'] = logs.rank_counts
    s['diag_counts'] = logs.diag
    s['decision'] = decision
    s['stopped_early'] = len(logs.groups) < total
    if cmp is not None:
        s['vs_best'] = cmp
    return s


def promotion_eval(net, ev, device, log_dir, best_groups):
    """The single promotion rule shared by ``selfplay`` and ``prism loop``.

    1. Sequential paired gate (PR #4, ``duplicate.Gate``): the candidate plays
       the fixed panel vs ``ev['opponent']`` chunk by chunk and is compared
       wall by wall with the current best; it is dropped as soon as it trails
       by ``futility_z`` SE and needs a lead of ``promote_z`` SE in placement
       points after the full panel.
    2. Anti-overfitting veto (PR #1): only if step 1 says promote, play every
       ``ev['extra_opponents']`` model; a candidate that is significantly
       weaker than any of them is not promoted, however good it is vs zeus.
    3. ``ev['monitor_opponents']`` (``monitor_seeds`` each) are played at every
       eval, promoted or not, for tracking only.

    Returns (summary, promote, extras)."""
    s = gated_eval(net, ev['opponent'], ev, device, path.join(log_dir, 'eval_games'), reference_groups=best_groups)
    s['verdict'] = verdict(s, ev.get('target'))
    extras = {}
    promote = s['decision'] == 'promote'
    if promote:
        for name, spec in (ev.get('extra_opponents') or {}).items():
            k2, p2 = spec.split(':', 1)
            s2 = evaluate(net, k2, p2, ev.get('extra_seeds', 250), device, path.join(log_dir, f'eval_games_{name}'),
                          pts=ev.get('pts'))
            s2['verdict'] = verdict(s2)
            extras[name] = public(s2)
            log.info(f'veto check vs {name}: {format_summary(s2)} -> {s2["verdict"]}')
            if s2['verdict'] == 'WEAKER (significant)':
                promote = False
                s['decision'] = f'vetoed ({name})'
    # 3. monitor opponents: always played and logged, never block promotion
    for name, spec in (ev.get('monitor_opponents') or {}).items():
        k2, p2 = spec.split(':', 1)
        s2 = evaluate(net, k2, p2, ev.get('monitor_seeds', ev.get('extra_seeds', 250)), device,
                      path.join(log_dir, f'eval_games_{name}'), pts=ev.get('pts'))
        s2['verdict'] = verdict(s2, ev.get('target'))
        extras[name] = public(s2)
        log.info(f'monitor vs {name}: {format_summary(s2)} -> {s2["verdict"]}')
    return s, promote, extras


def reference_groups_for(best_ckpt, ev, device, log_dir):
    """Per-wall panel results of the current best checkpoint, for runs whose
    best.pth predates the paired gate (no best_groups.json): play the panel
    once with it instead of comparing against a single noisy number."""
    if not path.exists(best_ckpt):
        return None
    log.info(f'no per-wall data for {best_ckpt}; playing the panel once to use it as the reference')
    s = gated_eval(load_net(best_ckpt, device)[0], ev['opponent'], dict(ev, gate=False), device,
                   path.join(log_dir, 'eval_games_best'))
    return s['groups']


def public(summary):
    """Summary without the bulky per-wall data, for logs and metrics."""
    return {k: v for k, v in summary.items() if k not in ('groups', 'diag_counts')}


def in_quiet_hours(sched, now=None):
    """``[schedule] quiet_hours = [start, end]`` in local hours, e.g. [0, 4];
    the window may wrap midnight, e.g. [23, 7]."""
    q = sched.get('quiet_hours')
    if not q:
        return False
    h = time.localtime(now).tm_hour + time.localtime(now).tm_min / 60
    a, b = q
    return a <= h < b if a <= b else (h >= a or h < b)


def quiet_pause(sched, busy_sec):
    """During quiet hours, idle so the machine is busy only ``quiet_duty`` of
    the time (default 0.5); re-checks the clock every minute so full speed
    resumes as soon as the window ends."""
    duty = float(sched.get('quiet_duty', 0.5))
    if busy_sec <= 0 or duty >= 1 or not in_quiet_hours(sched):
        return 0.0
    want = busy_sec * (1 / max(duty, 0.05) - 1)
    slept = 0.0
    log.info(f'quiet hours: idling up to {want:.0f}s (duty {duty})')
    while slept < want and in_quiet_hours(sched):
        d = min(60.0, want - slept)
        time.sleep(d)
        slept += d
    return slept


def verdict(s, target=None):
    """Success criterion vs the reference (zeus): 1 trainee vs 3 copies of
    the reference, so an equal player averages exactly 2.5. With ``target``
    (e.g. 2.48) a significant win whose mean also reaches the target is
    reported as TARGET MET."""
    lo, hi = s['avg_rank_ci95']
    if hi < 2.5:
        if target is not None and s['avg_rank'] <= target:
            return 'TARGET MET (significant, <= %.3f)' % target
        return 'STRONGER (significant)'
    if lo > 2.5:
        return 'WEAKER (significant)'
    return 'stronger (not yet significant)' if s['avg_rank'] < 2.5 else 'weaker (not yet significant)'


def confirm_target(net, ev, device, log_dir, screen):
    """The goal check (eval.target, e.g. avg rank <= 2.48 vs 3x zeus).

    The promotion panel only screens: when a full (not stopped early)
    screening eval reaches the target, the candidate is re-played on
    ``confirm_seeds`` fresh walls (CONFIRM_START, never used for screening,
    promotion or acceptance). Only that independent result can say TARGET
    MET, so the selection on the panel cannot inflate it."""
    target = ev.get('target')
    if target is None or not ev.get('confirm_seeds') or screen.get('stopped_early') or screen['avg_rank'] > target:
        return None
    kind, p = ev['opponent'].split(':', 1)
    c = evaluate(net, kind, p, ev['confirm_seeds'], device, path.join(log_dir, 'eval_games_confirm'),
                 seed_key=PANEL_KEY, seed_start=CONFIRM_START, pts=ev.get('pts'))
    c['verdict'] = verdict(c, target)
    return c


def gauntlet(cfg, ckpt, opponents, seeds, log_dir, target=None):
    """Final acceptance: the candidate against each opponent separately on
    held-out walls (eval seed key, never used for training). Passing means
    significantly stronger than the first (reference) opponent and not
    significantly weaker than any other."""
    device = torch.device(cfg['device'])
    net = ckpt if ckpt.startswith('mortal:') else load_net(ckpt, device)[0]
    results = {}
    for spec in opponents:
        kind, p = spec.split(':', 1)
        s = evaluate(net, kind, p, seeds, device, path.join(log_dir, path.basename(p)), seed_key=HELDOUT_KEY)
        s['verdict'] = verdict(s, target if spec == opponents[0] else None)
        results[spec] = public(s)
        print(f'{path.basename(p):<20} {format_summary(s)} {format_eval(s)} -> {s["verdict"]}')
    ref = results[opponents[0]]['verdict']
    passed = ref.startswith(('STRONGER (significant)', 'TARGET MET')) and all(
        r['verdict'] != 'WEAKER (significant)' for r in results.values())
    print('GAUNTLET', 'PASSED' if passed else 'NOT PASSED')
    return passed, results


def league_eval(cfg, specs, seeds, log_dir):
    """Round robin: every model plays 1v3 against three copies of every other
    model on the same walls. Lower avg rank = stronger."""
    device = torch.device(cfg['device'])
    names = [sp.rsplit('/', 1)[-1] for sp in specs]
    table = {}
    for i, a in enumerate(specs):
        for j, b in enumerate(specs):
            if i == j:
                continue
            kind, p = b.split(':', 1)
            s = evaluate(a, kind, p, seeds, device, path.join(log_dir, f'{i}_{j}'))
            table[(names[i], names[j])] = s
            log.info(f'{names[i]} vs 3x {names[j]}: {format_summary(s)}')
    print('\navg rank of row model vs 3 copies of column model (lower is better)')
    print(' ' * 16 + ''.join(f'{n[:12]:>13}' for n in names) + '     mean')
    for a in names:
        vals = [table[(a, b)]['avg_rank'] for b in names if b != a]
        cells = ''.join(f'{table[(a, b)]["avg_rank"]:>13.4f}' if b != a else f'{"-":>13}' for b in names)
        print(f'{a[:15]:<16}{cells}{sum(vals) / len(vals):>9.4f}')
    return table


def compare(cfg, a, b, opponent, seeds, chunk, log_dir):
    """Is ``a`` stronger than ``b``? Both play 1v3 against ``opponent`` on the
    same walls; ``b`` plays the full panel, ``a`` stops as soon as the paired
    difference is clear (either way) after 200 walls."""
    device = torch.device(cfg['device'])
    load = lambda spec: spec if spec.startswith(('mortal:', 'hikari:', 'ensemble:')) else load_net(spec, device)[0]
    ev = {'seeds': seeds, 'chunk_seeds': chunk, 'gate': True, 'futility_z': 2.0, 'promote_z': 2.0,
          'early_promote_z': 2.5, 'min_walls': min(200, seeds)}
    sb = gated_eval(load(b), opponent, dict(ev, gate=False), device, path.join(log_dir, 'b'), seed_key=HELDOUT_KEY)
    sa = gated_eval(load(a), opponent, ev, device, path.join(log_dir, 'a'), reference_groups=sb['groups'],
                    seed_key=HELDOUT_KEY)
    print('B:', format_summary(sb), format_eval(sb))
    print('A:', format_summary(sa), format_eval(sa))
    c = sa['vs_best']
    verdict = 'A stronger' if c['z'] >= 2 else 'B stronger' if c['z'] <= -2 else 'no clear difference'
    print(f"A - B = {c['diff']:+.2f} pt/hanchan ± {1.96 * c['se']:.2f} (95%) over {c['walls']} shared walls, "
          f"z={c['z']:+.2f}: {verdict}")
    return sa, sb


def gen_teacher_games(cfg, teacher, seeds, out_dir, seed_key=0x7EAC):
    """Fast path: let an existing strong model (e.g. a Mortal checkpoint) play
    all four seats and dump the logs. ``bc`` on these logs (with
    ``trust_seed = true``) distils the teacher into Hikari, including exact
    oracle features, so no human game records are needed to get a baseline."""
    from libriichi.arena import OneVsThree
    device = torch.device(cfg['device'])
    if teacher == 'ensemble':
        ens = build_teacher(cfg, device)
        a = HikariEngine(ens, name='teacher', device=device, enable_amp=device.type == 'cuda')
        b = HikariEngine(ens, name='teacher', device=device, enable_amp=device.type == 'cuda')
    else:
        kind, p = teacher.split(':', 1)
        a = opponent_engine(kind, p, device, 'teacher', greedy=True)
        b = opponent_engine(kind, p, device, 'teacher', greedy=True)
    os.makedirs(out_dir, exist_ok=True)
    env = OneVsThree(disable_progress_bar=False, log_dir=out_dir)
    rankings = env.py_vs_py(challenger=a, champion=b, seed_start=(0, seed_key), seed_count=seeds)
    log.info(f'teacher games written to {out_dir}: {sum(rankings)} hanchans')
    return rankings


def entropy_target_at(lw, it):
    """Entropy target for iteration ``it`` (None: fixed entropy weight).
    With ``entropy_anneal_start`` set, the target moves linearly from
    ``entropy_target`` to ``entropy_target_final`` over
    ``entropy_anneal_iters`` iterations."""
    target = lw.get('entropy_target')
    if not target:
        return None
    start = lw.get('entropy_anneal_start')
    if start is None or it < start:
        return target
    final = lw.get('entropy_target_final', target / 4)
    frac = min(1.0, (it - start) / max(lw.get('entropy_anneal_iters', 50), 1))
    return target + frac * (final - target)


def run_selfplay(cfg, iterations=None):
    c = cfg['selfplay']
    lw = cfg['loss']
    device = torch.device(cfg['device'])
    run_dir = cfg['run_dir']
    os.makedirs(path.join(run_dir, 'snapshots'), exist_ok=True)
    version = cfg['model'].get('version', 4)
    temperature = c.get('temperature', 1.0)
    policy_loss_fn = POLICY_LOSSES[lw.get('policy_loss', 'ach')]

    net, critic = build_models(cfg, device)
    opt = build_optimizer(cfg, net, critic)
    # Optional small actor: a cheap network plays the self-play games, the big
    # learner is trained on them (off-policy, V-trace-style correction) and is
    # distilled into the actor after every batch.
    acfg = cfg.get('actor') or {}
    actor, actor_opt = build_actor(cfg, net, device)
    latest = path.join(run_dir, 'latest.pth')
    bc_file = path.join(run_dir, 'bc.pth')
    it, seed_cursor, lr, ema_state = 0, 0, None, None
    ent_w = lw.get('entropy_weight', 1e-3)
    seed_key = secrets.randbits(63)
    best_file = path.join(run_dir, 'best.json')
    best = json.load(open(best_file)) if path.exists(best_file) else {'avg_rank': math.inf}
    best_groups_file = path.join(run_dir, 'best_groups.json')
    best_groups = json.load(open(best_groups_file)) if path.exists(best_groups_file) else None
    if path.exists(latest):
        state = torch.load(latest, weights_only=True, map_location=device)
        net.load_state_dict(state['net']); critic.load_state_dict(state['critic'])
        if 'optimizer' in state:
            opt.load_state_dict(state['optimizer'])
        it, seed_cursor, seed_key = state['iteration'], state['seed_cursor'], state['seed_key']
        lr = state.get('lr')
        ema_state = state.get('ema')
        ent_w = state.get('ent_w', ent_w)
        if actor is not None and state.get('actor'):
            actor.load_state_dict(state['actor'])
            if state.get('actor_opt'):
                actor_opt.load_state_dict(state['actor_opt'])
        log.info(f'resumed from iteration {it}')
    elif path.exists(bc_file):
        state = torch.load(bc_file, weights_only=True, map_location=device)
        net.load_state_dict(state.get('ema') or state['net']); critic.load_state_dict(state['critic'])
        if actor is not None and state.get('actor'):
            actor.load_state_dict(state['actor'])
            log.info('actor initialised from bc.pth')
        log.info('initialised from bc.pth' + (' (EMA weights)' if state.get('ema') else ''))
    else:
        log.warning('no bc.pth found, starting self-play from scratch')
    if not path.exists(latest) or lr is None:
        lr = cfg['optim']['selfplay_lr']
    set_lr(opt, lr)
    ema = EMA(net, cfg['ema_decay']) if cfg.get('ema_decay') else None
    if ema is not None and ema_state is not None:
        ema.net.load_state_dict(ema_state)
    play_net = lambda: ema.net if ema is not None else net
    train_net = torch.compile(net) if cfg.get('compile') else net

    anchor = None
    if lw.get('anchor_kl_weight', 0) > 0 and cfg.get('teachers', {}).get('files'):
        anchor = build_teacher(cfg, device)
    elif lw.get('anchor_kl_weight', 0) > 0 and path.exists(bc_file):
        anchor, _ = load_net(bc_file, device)
        anchor.eval().requires_grad_(False)

    # style reference (e.g. zeus): only measured, never trained towards
    style_ref = None
    if lw.get('style_ref'):
        style_ref = MortalEnsemble([lw['style_ref']], device=device).to(device)
        log.info(f'style reference {lw["style_ref"]}: logging top-1 agreement as style_top1')

    league = League(
        path.join(run_dir, 'league.json'),
        self_play_prob=c.get('self_play_prob', 0.6),
        max_snapshots=c.get('max_snapshots', 20),
        external=c.get('external_opponents', {}),
    )
    reward_fn = make_reward_fn(cfg)
    amp = device.type == 'cuda' and cfg.get('amp', True)
    iterations = iterations or c.get('iterations', 0)
    end_it = it + iterations if iterations else math.inf

    sp_cache = configure_sp_cache(c.get('sp_cache_entries', 1_000_000)) if c.get('sp_cache', True) else None
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True   # fastest conv kernels for the ResNet actor/learner
    pipeline = c.get('pipeline', True)
    eng_kw = dict(temperature=temperature, enable_amp=amp,
                  compile=c.get('compile_inference', False), batch_buckets=c.get('batch_buckets', False))
    # Multi-GPU: arenas are spread round-robin over actor devices; learning
    # stays on cfg['device']. 'auto' = every visible GPU.
    actor_devices = c.get('actor_devices', 'auto')
    if actor_devices == 'auto':
        n_gpu = torch.cuda.device_count() if device.type == 'cuda' else 0
        actor_devices = [f'cuda:{i}' for i in range(n_gpu)] or [str(device)]
    actor_devices = [torch.device(d) for d in actor_devices]
    from concurrent.futures import ThreadPoolExecutor
    gen_pool = ThreadPoolExecutor(1)

    def submit_generation(gen_idx):
        """Snapshot the current weights and play one iteration's games in a
        background thread (so it overlaps with learning when pipelined)."""
        nonlocal seed_cursor
        use_actor = actor is not None and gen_idx >= acfg.get('warmup_iters', 2)
        behaviour = copy.deepcopy(actor if use_actor else net).eval().requires_grad_(False)
        opp_name = league.pick()
        if opp_name is not None:
            m = league.members[opp_name]

        actor_nets = {}
        for d in actor_devices:
            actor_nets[str(d)] = behaviour if d == device else copy.deepcopy(behaviour).to(d)

        def make_engines(i):
            d = actor_devices[i % len(actor_devices)]
            trainee = HikariEngine(actor_nets[str(d)], name='trainee', device=d, **eng_kw)
            if opp_name is None:
                return trainee, HikariEngine(actor_nets[str(d)], name='trainee', device=d, **eng_kw)
            return trainee, opponent_engine(m['kind'], m['path'], d, 'opponent', temperature=temperature, greedy=False)

        seeds = c['seeds_per_iter']
        start = (seed_cursor, seed_key)
        seed_cursor += seeds
        game_dir = path.join(run_dir, f'games{gen_idx % 2}')

        def job():
            t = time.time()
            rankings, files = selfplay_games(make_engines, game_dir, start, seeds, gen_threads)
            return rankings, files, opp_name, behaviour, time.time() - t, use_actor

        return gen_pool.submit(job)

    gen_threads = c.get('gen_threads', 'auto')
    if gen_threads == 'auto':
        # One arena per actor GPU: Rust (rayon) already spreads simulation and
        # feature encoding over every CPU core, and on an RTX 4090 laptop more
        # arenas per GPU measured slower (1: 4,862/h, 4: 4,541/h, 5: ~4,200/h)
        # because they only compete for the same GPU.
        gen_threads = len(actor_devices)
    log.info(f'cpu cores: {os.cpu_count()}, rayon threads: {os.environ.get("RAYON_NUM_THREADS", "all")}, '
             f'arenas in parallel: {gen_threads}, actor devices: {[str(d) for d in actor_devices]}, pipeline: {pipeline}, sp cache: {sp_cache is not None}')
    pending = submit_generation(it)
    last_busy = 0.0
    while it < end_it:
        t0 = time.time()
        # ---- 1. games for this iteration (already running in the background)
        rankings, files, opp_name, behaviour, t_gen, by_actor = pending.result()
        t_wait = time.time() - t0
        if opp_name is not None:
            s = summarize(rankings)
            league.record(opp_name, s['avg_rank'], s['games'])
        # quiet hours: nothing runs between here and the next submit, so
        # idling now lowers the average CPU/GPU load to ~quiet_duty
        quiet_pause(cfg.get('schedule', {}), last_busy)
        t0 = time.time() - t_wait
        if pipeline and it + 1 < end_it:
            # next iteration's games are played by the current (pre-update)
            # weights; ACH's ratio uses exactly that behaviour policy
            pending = submit_generation(it + 1)

        # ---- 2. learn from the trainee seats
        loader = make_loader(dict(c, num_workers=0) if sp_cache is not None else c,
                             files, cfg, reward_fn, ['trainee'], trust_seed=True)
        # In actor mode the reference policy for the ACH ratio / gate, the
        # V-trace rho and approx_kl is the learner as it was at the start of
        # this iteration (pi_old), not the current learner: with the current
        # (detached) learner the ratio is identically 1, the gate never fires
        # and the KL-targeted lr only ever goes up.
        # With kl_stop the same snapshot gives the exact per-iteration
        # KL(pi_old || pi) for early stopping.
        kl_stop = c.get('kl_stop', 0)
        learner_old = (copy.deepcopy(net).eval().requires_grad_(False)
                       if actor is not None or kl_stop else None)
        policy_stopped = False
        stop_batch, last_iter_kl = None, None
        warmup = it < c.get('critic_warmup_iters', 0)
        net.train(); critic.train()
        if actor is not None:
            actor.train()
        meter = Meter()
        anchor_w = lw.get('anchor_kl_weight', 0) * (lw.get('anchor_kl_decay', 1.0) ** it)
        for batch in loader:
            obs, inv, actions, masks, rewards, ranks = to_device(batch, device)
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                old_logits = behaviour(obs, masks, with_aux=False)['logits'].float()
                old_logp_a = (old_logits / temperature).log_softmax(-1).gather(-1, actions[:, None]).squeeze(-1)
                # policy the learner is kept close to (trust region / warm-up KL)
                ref_logits = learner_old(obs, masks, with_aux=False)['logits'].float() if learner_old is not None else old_logits
                baseline = critic(obs, inv).float()
                anchor_logits = anchor(obs, masks, with_aux=False)['logits'].float() if anchor is not None and anchor_w > 0 else None
                style_logits = style_ref(obs, masks)['logits'] if style_ref is not None else None
            adv = rewards - baseline
            if lw.get('adv_norm', True):
                adv = adv / adv.std().clamp_min(1e-6)

            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                out = train_net(obs, masks)
                logits = out['logits'].float()
                ref_logp_a, extra = old_logp_a, {}
                if actor is not None:
                    # The behaviour policy (actor or a learner snapshot during
                    # warm-up) differs from the learner. Use pi_old (learner at
                    # the start of the iteration) as the reference policy and
                    # scale the advantage by the truncated ratio rho =
                    # min(rho_bar, pi_old(a) / pi_behaviour(a)): untruncated,
                    # the ACH estimate y(a) * A * rho / pi_old(a) equals the
                    # exact importance-weighted y(a) * A / pi_behaviour(a).
                    ref_logp_a = (ref_logits / temperature).log_softmax(-1).gather(-1, actions[:, None]).squeeze(-1)
                    rho = (ref_logp_a - old_logp_a).exp()
                    rho_bar = acfg.get('rho_bar', 1.0)
                    adv = adv * rho.clamp(max=rho_bar)
                    extra = {'rho': rho.mean(), 'rho_truncated': (rho > rho_bar).float().mean()}
                pl, pstats = policy_loss_fn(
                    logits / temperature, ref_logp_a, masks, actions, adv,
                    ratio_clip=lw.get('ratio_clip', 0.5), logit_threshold=lw.get('logit_threshold', 6.0),
                    **({'max_is_weight': lw['max_is_weight']} if 'max_is_weight' in lw else {}),
                )
                ent = entropy(logits, masks)
                if learner_old is not None:
                    with torch.no_grad():
                        iter_kl = kl_to_anchor(ref_logits, logits.detach(), masks)  # KL(pi_old || pi)
                    extra['iter_kl'] = iter_kl
                    last_iter_kl = iter_kl.item()
                    # per-iteration trust region (PPO-style early stop): once
                    # the policy has moved kl_stop away from pi_old, only the
                    # critic / heads keep learning this iteration
                    if kl_stop and not warmup and not policy_stopped and iter_kl.item() > kl_stop:
                        policy_stopped = True
                        stop_batch = meter.n
                        log.info(f'iteration {it + 1}: policy early stop at batch {meter.n} (KL {iter_kl.item():.4f} > {kl_stop})')
                aux, stats, _ = aux_losses(cfg, out, critic, obs, inv, rewards, ranks, version)
                # first iterations: only fit the critic / heads so advantages are meaningful
                pol_w = 0.0 if warmup or policy_stopped else 1.0
                loss = pol_w * (pl - ent_w * ent) + aux
                if pol_w == 0:
                    # critic warm-up / after an early stop: value / belief
                    # gradients still flow into the shared trunk; keep the
                    # policy where it is
                    hold = kl_to_anchor(logits, ref_logits, masks)
                    loss = loss + lw.get('warmup_hold_kl', 1.0) * hold
                    stats['hold_kl'] = hold
                if anchor_logits is not None:
                    akl = kl_to_anchor(logits, anchor_logits, masks)
                    loss = loss + anchor_w * akl
                    stats['anchor_kl'] = akl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(list(net.parameters()) + list(critic.parameters()), cfg['optim'].get('max_grad_norm', 1.0))
            opt.step()
            if ema is not None:
                ema.update(net)
            if actor is not None:
                # distil the learner into the actor on the same batch
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    a_logits = actor(obs, masks, with_aux=False)['logits'].float()
                    a_kl = kl_to_anchor(logits.detach(), a_logits, masks)  # KL(learner || actor)
                actor_opt.zero_grad(set_to_none=True)
                (acfg.get('distill_weight', 1.0) * a_kl).backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                actor_opt.step()
                with torch.no_grad():
                    extra['actor_kl'] = a_kl
                    extra['actor_agree'] = (a_logits.argmax(-1) == logits.argmax(-1)).float().mean()
            if style_logits is not None:
                extra['style_top1'] = (style_logits.argmax(-1) == logits.detach().argmax(-1)).float().mean()
            if anchor_logits is not None:
                extra['anchor_top1'] = (anchor_logits.argmax(-1) == logits.detach().argmax(-1)).float().mean()
            meter.add({'policy_loss': pl, 'entropy': ent, 'grad_norm': gn, 'adv_abs': adv.abs().mean(), **pstats, **stats, **extra})
        it += 1
        if not pipeline and it < end_it:
            pending = submit_generation(it)
        metrics = meter.mean()
        record = {'stage': 'selfplay', 'iteration': it, 'opponent': opp_name or 'self', 'samples_batches': meter.n,
                  'games_by': 'actor' if by_actor else 'learner',
                  'gen_sec': t_gen, 'wait_gen_sec': t_wait, 'total_sec': time.time() - t0,
                  'hanchans_per_hour': 4 * c['seeds_per_iter'] * 3600 / max(time.time() - t0, 1e-6), **metrics}
        if sp_cache is not None:
            record['sp_cache'] = dict(zip(('entries', 'hits', 'misses'), sp_cache.stats()))
        if opp_name is not None:
            record['vs_opponent'] = summarize(rankings)
        log.info(f'iter {it} vs {opp_name or "self"}: batches={meter.n} ' + ' '.join(f'{k}={v:.4f}' for k, v in metrics.items()))

        # Suphx-style adaptive entropy bonus: alpha += beta * (H_target - H)
        # The target itself can be annealed towards the end of training
        # (hongdp/LLM_Mahjong exp102: +0.68 +- 0.28 pp from an end-of-training
        # entropy anneal, all of it in offence).
        ent_target = entropy_target_at(lw, it)
        if ent_target is not None and meter.n:
            # two-sided controller: with entropy_weight_min < 0 the weight can
            # turn into an entropy *penalty* when ACH's logit gate (which only
            # lets the top logits fall) keeps spreading the policy past the target
            ent_w = min(max(lw.get('entropy_weight_min', 0.0),
                            ent_w + lw.get('entropy_beta', 1e-4) * (ent_target - metrics['entropy'])),
                        lw.get('entropy_weight_max', math.inf))
            record['entropy_target'] = ent_target
        record['entropy_weight'] = ent_w

        # ---- 3. KL-controlled learning rate (as in Epsilon-Nano), snapshot / league / eval
        kl_target = c.get('kl_target', 0)
        record['policy_early_stop'] = policy_stopped
        if stop_batch is not None:
            record['policy_stop_frac'] = stop_batch / max(meter.n, 1)
        # no adaptation during critic warm-up: the policy is held still there,
        # so a tiny KL would only inflate the lr the policy term starts with
        if kl_target and meter.n and not warmup:
            # the KL the policy update actually reached: at the end of the
            # iteration (the mean over batches is diluted by held batches);
            # an early stop means the steps were too large for one iteration
            kl = abs(last_iter_kl if last_iter_kl is not None else metrics.get('approx_kl', 0))
            if policy_stopped:
                lr /= 2
            elif kl > 2 * kl_target:
                lr /= 1.5
            elif kl < kl_target / 2 and not (ent_target is not None and meter.n
                                              and metrics['entropy'] > 1.2 * ent_target):
                # do not speed up a policy that is already spreading past
                # the entropy target
                lr *= 1.5
            lr = min(max(lr, c.get('min_lr', 1e-7)), c.get('max_lr', 1e-4))
            set_lr(opt, lr)
        record['lr'] = lr
        save_ckpt(latest, net, critic, opt, iteration=it, seed_cursor=seed_cursor, seed_key=seed_key, lr=lr, ent_w=ent_w,
                  actor=actor.state_dict() if actor is not None else None,
                  actor_opt=actor_opt.state_dict() if actor is not None else None,
                  actor_config=actor.config if actor is not None else None,
                  ema=ema.net.state_dict() if ema else None)
        if it % c.get('snapshot_every', 10) == 0:
            snap = path.join(run_dir, 'snapshots', f'{it:06d}.pth')
            save_ckpt(snap, play_net(), None)
            league.add_snapshot(f'snap{it:06d}', snap)
        league.save()
        ev = cfg.get('eval', {})
        if ev.get('every') and it % ev['every'] == 0 and ev.get('opponent'):
            # One promotion rule (see promotion_eval): paired sequential gate
            # vs the current best on the fixed panel, then the veto check
            # against the extra (held-out) opponents.
            if best_groups is None:
                best_groups = reference_groups_for(path.join(run_dir, 'best.pth'), ev, device, run_dir)
            s, promote, extras = promotion_eval(play_net(), ev, device, run_dir, best_groups)
            record['eval'] = public(s)
            if extras:
                record['eval_extra'] = extras
            log.info(f'eval iter {it}: {format_summary(s)} {format_eval(s)} -> {s["verdict"]}; {s["decision"]}')
            conf = confirm_target(play_net(), ev, device, run_dir, s)
            if conf is not None:
                record['eval_confirm'] = public(conf)
                log.info(f'confirm iter {it}: {format_summary(conf)} -> {conf["verdict"]}')
                if conf['verdict'].startswith('TARGET MET'):
                    save_ckpt(path.join(run_dir, f'target_met_{it:06d}.pth'), play_net(), critic, iteration=it)
            if promote:
                best = {'avg_rank': s['avg_rank'], 'avg_pt': s['avg_pt'], 'iteration': it, 'eval': public(s)}
                best_groups = s['groups']
                save_ckpt(path.join(run_dir, 'best.pth'), play_net(), critic, iteration=it)
                with open(best_file, 'w') as f:
                    json.dump(best, f, indent=2)
                with open(best_groups_file, 'w') as f:
                    json.dump(best_groups, f)
                log.info(f'new best at iteration {it}: {s["avg_pt"]:+.2f} pt/hanchan, avg rank {s["avg_rank"]:.4f}')
        record.update(memory_stats(device))
        write_metrics(run_dir, record)
        last_busy = time.time() - t0
        # release this iteration's data right away (games, loader, snapshots,
        # last batch) instead of keeping it alive until the next iteration
        loader = learner_old = behaviour = files = rankings = batch = None
        obs = inv = actions = masks = rewards = ranks = out = logits = loss = None
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
    gen_pool.shutdown(wait=True)
    return it


# --------------------------------------------------------------------------

def rollback(cfg, src):
    """Put the weights of ``src`` (e.g. best.pth, saved with the EMA/play
    weights) back into the run's latest.pth and keep the iteration counter and
    seed cursor, so self-play resumes from the better policy on new walls.
    The optimizer state, lr and entropy weight are reset; the old latest.pth
    is kept as latest_before_rollback_<iter>.pth."""
    run_dir = cfg['run_dir']
    latest = path.join(run_dir, 'latest.pth')
    if not path.isabs(src) and not path.exists(src):
        src = path.join(run_dir, src)
    state = torch.load(latest, weights_only=True, map_location='cpu')
    good = torch.load(src, weights_only=True, map_location='cpu')
    backup = path.join(run_dir, f'latest_before_rollback_{state["iteration"]:06d}.pth')
    shutil.copyfile(latest, backup)
    state['net'] = good['net']
    if good.get('critic') is not None:
        state['critic'] = good['critic']
    if state.get('ema') is not None:
        state['ema'] = good['net']
    for k in ('optimizer', 'lr', 'ent_w'):
        state.pop(k, None)
    state['rolled_back_from'] = {'file': src, 'iteration': good.get('iteration'), 'at_iteration': state['iteration']}
    tmp = latest + '.tmp'
    torch.save(state, tmp)
    os.replace(tmp, latest)
    log.info(f'latest.pth (iteration {state["iteration"]}) now holds the weights of {src} '
             f'(iteration {good.get("iteration")}); previous state kept in {backup}')
    return state['iteration']


DEFAULTS = {
    'device': 'cuda:0' if torch.cuda.is_available() else 'cpu',
    'run_dir': 'runs/hikari',
    'amp': True,
    'model': {'version': 4, 'dim': 256, 'depth': 8, 'heads': 8},
    'critic': {'dim': 192, 'depth': 4, 'heads': 6},
    'optim': {'lr': 3e-4, 'selfplay_lr': 3e-5, 'weight_decay': 0.01, 'max_grad_norm': 1.0, 'warmup_steps': 2000},
    'loss': {
        'policy_loss': 'ach', 'ratio_clip': 0.5, 'logit_threshold': 6.0, 'adv_norm': True,
        'entropy_weight': 1e-3, 'anchor_kl_weight': 0.05, 'anchor_kl_decay': 0.995,
        'value_weight': 0.5, 'rank_weight': 0.1, 'critic_weight': 0.5,
        'hand_weight': 0.05, 'tenpai_weight': 0.1, 'wait_weight': 0.1,
    },
    'bc': {'globs': [], 'batch_size': 512, 'max_steps': 0, 'file_batch_size': 10, 'num_workers': 4, 'epochs': 1},
    'selfplay': {'seeds_per_iter': 250, 'batch_size': 512, 'temperature': 1.0, 'self_play_prob': 0.6,
                 'snapshot_every': 10, 'max_snapshots': 20, 'epochs': 1, 'external_opponents': {}},
    'eval': {},
}


def load_config(file):
    cfg = copy.deepcopy(DEFAULTS)
    if file:
        user = toml.load(file)
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    ap = argparse.ArgumentParser()
    ap.add_argument('-c', '--config')
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('bc')
    sp = sub.add_parser('selfplay'); sp.add_argument('--iterations', type=int)
    rb = sub.add_parser('rollback', help='resume self-play from an earlier checkpoint (e.g. best.pth)')
    rb.add_argument('src', nargs='?', default='best.pth')
    gp = sub.add_parser('train-grp', help='train the GRP reward model on mjai logs (e.g. teacher games)')
    gp.add_argument('globs', nargs='+')
    gp.add_argument('--out', required=True)
    gp.add_argument('--steps', type=int, default=20000)
    tg = sub.add_parser('gen-teacher', help='dump games of a teacher model playing itself (for bc)')
    tg.add_argument('--teacher', required=True, help='mortal:/path or hikari:/path')
    tg.add_argument('--seeds', type=int, default=2500, help='each seed = 4 hanchan')
    tg.add_argument('--out', required=True)
    le = sub.add_parser('league-eval', help='round robin between models')
    le.add_argument('models', nargs='+', help='mortal:/path or hikari:/path')
    le.add_argument('--seeds', type=int, default=250)
    le.add_argument('--log-dir', default='league_eval_games')
    ga = sub.add_parser('gauntlet', help='final acceptance vs reference model and others')
    ga.add_argument('--ckpt', required=True)
    ga.add_argument('opponents', nargs='+', help='first one is the reference, e.g. mortal:/path/zeus.pth')
    ga.add_argument('--seeds', type=int, default=2500)
    ga.add_argument('--log-dir', default='gauntlet_games')
    ga.add_argument('--target', type=float, default=None, help='avg rank goal vs the reference (default: [eval] target)')
    ev = sub.add_parser('eval')
    ev.add_argument('--ckpt', required=True, help='hikari checkpoint, mortal:/path, or ensemble:/a.pth,/b.pth')
    ev.add_argument('--opponent', required=True, help='mortal:/path or hikari:/path')
    ev.add_argument('--seeds', type=int, default=250, help='each seed = 4 hanchan')
    ev.add_argument('--log-dir', default='eval_games')
    ev.add_argument('--panel', action='store_true',
                    help='play the promotion panel walls instead of the held-out acceptance walls')
    ev.add_argument('--target', type=float, default=None, help='avg rank goal (default: [eval] target), e.g. 2.48')
    cp = sub.add_parser('compare', help='paired comparison of two models on the same walls')
    cp.add_argument('--a', required=True, help='hikari checkpoint, mortal:/path, or ensemble:/a.pth,/b.pth')
    cp.add_argument('--b', required=True, help='hikari checkpoint, mortal:/path, or ensemble:/a.pth,/b.pth')
    cp.add_argument('--opponent', required=True, help='mortal:/path or hikari:/path, plays the other 3 seats')
    cp.add_argument('--seeds', type=int, default=1000, help='walls (x4 hanchan) at most per model')
    cp.add_argument('--chunk', type=int, default=250, help='walls per step of the sequential test')
    cp.add_argument('--log-dir', default='compare_games')
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.cmd == 'bc':
        run_bc(cfg)
    elif args.cmd == 'train-grp':
        from .grp import train_grp
        train_grp(args.globs, args.out, steps=args.steps, device=cfg['device'])
    elif args.cmd == 'gauntlet':
        gauntlet(cfg, args.ckpt, args.opponents, args.seeds, args.log_dir,
                 args.target if args.target is not None else cfg.get('eval', {}).get('target'))
    elif args.cmd == 'league-eval':
        league_eval(cfg, args.models, args.seeds, args.log_dir)
    elif args.cmd == 'gen-teacher':
        gen_teacher_games(cfg, args.teacher, args.seeds, args.out)
    elif args.cmd == 'selfplay':
        run_selfplay(cfg, args.iterations)
    elif args.cmd == 'rollback':
        rollback(cfg, args.src)
    elif args.cmd == 'compare':
        compare(cfg, args.a, args.b, args.opponent, args.seeds, args.chunk, args.log_dir)
    else:
        device = torch.device(cfg['device'])
        net = args.ckpt if args.ckpt.startswith(('mortal:', 'ensemble:')) else load_net(args.ckpt, device)[0]
        kind, p = args.opponent.split(':', 1)
        s = evaluate(net, kind, p, args.seeds, device, args.log_dir,
                     seed_key=PANEL_KEY if args.panel else HELDOUT_KEY)
        s['verdict'] = verdict(s, args.target if args.target is not None else cfg.get('eval', {}).get('target'))
        s['pts'] = pts_report(glob.glob(path.join(args.log_dir, '*.json.gz')))
        print(format_summary(s), '->', s['verdict'])
        print(format_eval(s))
        print(format_pts_report(s['pts']))
        print(json.dumps(public(s)))


if __name__ == '__main__':
    main()

"""Calibration / accuracy report for HikariNet's belief heads.

Measures, against the oracle labels of ``belief_targets_full``:
opponent hand counts, tenpai, waits, and the derived per-tile deal-in risk
``1 - prod_j (1 - P(tenpai_j) * P(wait_jt))``, plus value MSE.

    python -m hikari.belief_eval --ckpt hikari.pth --logs 'logs/*.json.gz' --max-samples 50000
    python -m hikari.belief_eval --mortal mortal.pth --logs ... --json out.json
"""
import argparse
import glob
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

AKA_KIND = (4, 13, 22)   # actions 34/35/36 discard red 5m/5p/5s


def auc(scores, labels):
    """Rank-based ROC AUC (average ranks for ties); nan if one class is missing."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(labels).ravel() > 0.5
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(s, kind='mergesort')
    ss = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    # average rank of each tie group (1-based)
    bounds = np.flatnonzero(np.diff(ss)) + 1
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [len(s)]))
    avg = (starts + ends + 1) / 2.0
    ranks[order] = np.repeat(avg, ends - starts)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def ece(probs, labels, bins=10):
    """Expected calibration error with equal-width bins on [0, 1]."""
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    if len(p) == 0:
        return float('nan')
    idx = np.clip((p * bins).astype(np.int64), 0, bins - 1)
    n = np.bincount(idx, minlength=bins)
    sp = np.bincount(idx, weights=p, minlength=bins)
    sy = np.bincount(idx, weights=y, minlength=bins)
    nz = n > 0
    return float(np.abs(sp[nz] - sy[nz]).sum() / len(p))


def _log1mexp(x):
    """log(1 - exp(x)) for x <= 0, numerically stable."""
    x = x.clamp(max=-1e-12)
    return torch.where(x > -math.log(2), torch.log(-torch.expm1(x)), torch.log1p(-torch.exp(x)))


class _Pool:
    """(score, label) rows for AUC / ECE, uniformly subsampled above ``cap``."""

    def __init__(self, cap, rng):
        self.cap, self.rng, self.keep = cap, rng, 1.0
        self.s, self.y, self.n = [], [], 0

    def add(self, s, y):
        s = s.detach().float().cpu().numpy().ravel().astype(np.float32)
        y = y.detach().float().cpu().numpy().ravel().astype(np.float32)
        if self.keep < 1.0:
            k = self.rng.random(len(s)) < self.keep
            s, y = s[k], y[k]
        self.s.append(s)
        self.y.append(y)
        self.n += len(s)
        if self.cap and self.n > self.cap:
            s, y = self.arrays()
            k = self.rng.random(len(s)) < 0.5
            self.s, self.y, self.n, self.keep = [s[k]], [y[k]], int(k.sum()), self.keep * 0.5

    def arrays(self):
        if not self.s:
            return np.zeros(0, np.float32), np.zeros(0, np.float32)
        return np.concatenate(self.s), np.concatenate(self.y)


class CalibrationMeter:
    def __init__(self, max_rows=2_000_000, seed=0):
        rng = np.random.default_rng(seed)
        self.pools = {k: _Pool(max_rows, rng) for k in ('tenpai', 'wait', 'furiten', 'dealin')}
        self.sums = {}
        self.hand_counts = np.zeros((34, 5), dtype=np.float64)

    def _acc(self, **kw):
        for k, v in kw.items():
            self.sums[k] = self.sums.get(k, 0.0) + float(v)

    @torch.no_grad()
    def add(self, out, targets, masks):
        f = lambda t: t.detach().float().cpu()
        hand_l, wait_l, ten_l = f(out['hand_logits']), f(out['wait_logits']), f(out['tenpai_logits'])
        pol = f(out['logits'])
        hand = targets['hand'].detach().long().cpu()
        ten, waits, furi = f(targets['tenpai']), f(targets['waits']), f(targets['furiten'])
        masks = masks.detach().bool().cpu()
        b = hand.shape[0]
        self._acc(n_samples=b)

        # --- hand counts
        logp = F.log_softmax(hand_l, -1)
        self._acc(hand_nll=-logp.gather(-1, hand.unsqueeze(-1)).sum(), hand_cells=hand.numel(),
                  hand_mae=((logp.exp() * torch.arange(5.)).sum(-1) - hand).abs().sum())
        self.hand_counts += np.bincount((torch.arange(34) * 5 + hand).view(-1).numpy(),
                                        minlength=170).reshape(34, 5)

        # --- tenpai
        p_ten = torch.sigmoid(ten_l)
        self._acc(tenpai_nll=F.binary_cross_entropy_with_logits(ten_l, ten, reduction='sum'),
                  tenpai_brier=((p_ten - ten) ** 2).sum(), tenpai_pos=ten.sum(), tenpai_n=ten.numel())
        self.pools['tenpai'].add(ten_l, ten)

        # --- waits, over tenpai (sample, opp) pairs
        tp = ten > 0.5
        if tp.any():
            wl, wy = wait_l[tp], waits[tp]                        # (P, 34)
            self.pools['wait'].add(wl, wy)
            self._acc(wait_nll=F.binary_cross_entropy_with_logits(wl, wy, reduction='sum'), wait_n=wy.numel())
            has = wy.sum(-1) > 0
            if has.any():
                wl, wy = wl[has], wy[has]
                top = wl.argsort(-1, descending=True)[:, :5]
                hit = wy.gather(-1, top)                          # (P, 5)
                self._acc(wait_pairs=len(wl), wait_top1=(hit[:, :1].sum(-1) > 0).sum(),
                          wait_top3=(hit[:, :3].sum(-1) > 0).sum(), wait_top5=(hit.sum(-1) > 0).sum(),
                          wait_recall3=(hit[:, :3].sum(-1) / wy.sum(-1)).sum())

        # --- furiten, over tenpai (sample, opp) pairs
        if 'furiten_logits' in out and tp.any():
            fl, fy = f(out['furiten_logits'])[tp], furi[tp]
            self.pools['furiten'].add(fl, fy)
            self._acc(furiten_nll=F.binary_cross_entropy_with_logits(fl, fy, reduction='sum'), furiten_n=fy.numel(),
                      furiten_pos=fy.sum())

        # --- deal-in risk per legal discard kind
        legal = masks[:, :34].clone()
        for a, k in enumerate(AKA_KIND):
            legal[:, k] |= masks[:, 34 + a]
        rows = legal.any(-1)
        if rows.any():
            log_pq = F.logsigmoid(ten_l).unsqueeze(-1) + F.logsigmoid(wait_l)   # (B, 3, 34)
            if 'furiten_logits' in out:   # a furiten opponent cannot ron
                log_pq = log_pq + F.logsigmoid(-f(out['furiten_logits'])).unsqueeze(-1)
            log_safe = _log1mexp(log_pq).sum(1)                                # log(1 - risk)
            log_risk = _log1mexp(log_safe)
            risk = -torch.expm1(log_safe)
            danger = ((ten * (1 - furi)).unsqueeze(-1) * waits).amax(1) > 0.5  # (B, 34)
            lg = legal & rows.unsqueeze(-1)
            y = danger[lg].float()
            nll = -(y * log_risk[lg] + (1 - y) * log_safe[lg]).sum()
            self.pools['dealin'].add(risk[lg], y)
            self._acc(dealin_nll=nll, dealin_n=y.numel(), dealin_samples=rows.sum())
            safest = risk.masked_fill(~legal, math.inf).argmin(-1)
            self._acc(safest_dealin=danger.gather(-1, safest[:, None])[:, 0][rows].sum())
            act = pol.argmax(-1)
            kind = act.clone()
            for a, k in enumerate(AKA_KIND):
                kind[act == 34 + a] = k
            ch = rows & (act < 37)
            kind = kind.clamp(max=33)[:, None]
            self._acc(chosen_n=ch.sum(), chosen_dealin=danger.gather(-1, kind)[:, 0][ch].sum(),
                      chosen_pred=risk.gather(-1, kind)[:, 0][ch].sum())

    def summary(self):
        s = self.sums
        d = lambda a, b: s.get(a, 0.0) / s[b] if s.get(b) else float('nan')
        r = {'n_samples': int(s.get('n_samples', 0))}

        c = self.hand_counts
        tot_t = c.sum(1, keepdims=True)
        freq = c / np.maximum(tot_t, 1)
        mean_t = (freq * np.arange(5)).sum(1, keepdims=True)
        n = max(c.sum(), 1)
        r['hand_nll'] = d('hand_nll', 'hand_cells')
        r['hand_nll_baseline'] = float(-(c * np.log(np.where(c > 0, freq, 1))).sum() / n)
        r['hand_count_mae'] = d('hand_mae', 'hand_cells')
        r['hand_count_mae_baseline'] = float((c * np.abs(mean_t - np.arange(5))).sum() / n)

        rate = d('tenpai_pos', 'tenpai_n')
        r['tenpai_nll'] = d('tenpai_nll', 'tenpai_n')
        r['tenpai_nll_baseline'] = (-(rate * math.log(rate) + (1 - rate) * math.log(1 - rate))
                                    if 0 < rate < 1 else 0.0 if rate == rate else float('nan'))
        r['tenpai_brier'] = d('tenpai_brier', 'tenpai_n')
        ts, ty = self.pools['tenpai'].arrays()
        r['tenpai_auc'] = auc(ts, ty)
        r['tenpai_ece'] = ece(1 / (1 + np.exp(-ts.astype(np.float64))), ty)
        r['tenpai_rate'] = rate

        for k in ('wait_top1', 'wait_top3', 'wait_top5', 'wait_recall3'):
            r[k] = d(k, 'wait_pairs')
        ws, wy = self.pools['wait'].arrays()
        r['wait_auc'] = auc(ws, wy)
        r['wait_nll'] = d('wait_nll', 'wait_n')

        if s.get('furiten_n'):
            fs, fy = self.pools['furiten'].arrays()
            r['furiten_rate'] = d('furiten_pos', 'furiten_n')
            r['furiten_nll'] = d('furiten_nll', 'furiten_n')
            r['furiten_auc'] = auc(fs, fy)

        ds, dy = self.pools['dealin'].arrays()
        r['dealin_auc'] = auc(ds, dy)
        r['dealin_nll'] = d('dealin_nll', 'dealin_n')
        r['dealin_ece'] = ece(ds, dy)
        r['dealin_rate'] = float(dy.mean()) if len(dy) else float('nan')
        r['chosen_dealin_rate'] = d('chosen_dealin', 'chosen_n')
        r['chosen_dealin_pred'] = d('chosen_pred', 'chosen_n')
        r['safest_dealin_rate'] = d('safest_dealin', 'dealin_samples')
        if 'value_se' in s:
            r['value_mse'] = d('value_se', 'n_samples')
        return r


@torch.inference_mode()
def evaluate_logs(net, files, *, device, version=4, batch_size=256, max_samples=None, trust_seed=True,
                  max_rows=2_000_000):
    from torch.utils.data import DataLoader
    from .data import LogDataset, to_device
    from .model import belief_targets_full
    device = torch.device(device)
    net = net.to(device).eval()
    ds = LogDataset(files, version=version, trust_seed=trust_seed, shuffle_buffer=False)
    meter, seen = CalibrationMeter(max_rows=max_rows), 0
    for batch in DataLoader(ds, batch_size=batch_size, num_workers=0):
        obs, inv, _, masks, reward, _ = to_device(batch, device)
        if max_samples is not None:
            k = max_samples - seen
            if k <= 0:
                break
            obs, inv, masks, reward = obs[:k], inv[:k], masks[:k], reward[:k]
        out = net(obs, masks, with_aux=True)
        meter.add(out, belief_targets_full(inv, version), masks)
        meter._acc(value_se=((out['value'].float() - reward) ** 2).sum().cpu())
        seen += obs.shape[0]
    return meter.summary()


ROWS = [
    ('n_samples', '样本数'),
    ('hand_nll', '手牌张数 NLL'), ('hand_nll_baseline', '手牌 NLL (频率基线)'),
    ('hand_count_mae', '手牌张数 MAE'), ('hand_count_mae_baseline', '手牌 MAE (均值基线)'),
    ('tenpai_rate', '听牌率'), ('tenpai_nll', '听牌 NLL'), ('tenpai_nll_baseline', '听牌 NLL (基率)'),
    ('tenpai_brier', '听牌 Brier'), ('tenpai_auc', '听牌 AUC'), ('tenpai_ece', '听牌 ECE'),
    ('wait_top1', '待牌 top1 命中'), ('wait_top3', '待牌 top3 命中'), ('wait_top5', '待牌 top5 命中'),
    ('wait_recall3', '待牌 top3 召回'), ('wait_auc', '待牌 AUC'), ('wait_nll', '待牌 NLL'),
    ('furiten_rate', '听牌家振听率'), ('furiten_nll', '振听 NLL'), ('furiten_auc', '振听 AUC'),
    ('dealin_rate', '放铳牌比例 (合法打牌)'), ('dealin_auc', '放铳 AUC'), ('dealin_nll', '放铳 NLL'),
    ('dealin_ece', '放铳 ECE'), ('chosen_dealin_rate', '策略所选牌 放铳率'),
    ('chosen_dealin_pred', '策略所选牌 预测风险'), ('safest_dealin_rate', '最安全牌 放铳率'),
    ('value_mse', '价值 MSE'),
]


def format_report(summary, baseline=None, names=('model', 'baseline')):
    def fmt(v):
        if v is None:
            return '-'
        if isinstance(v, int) or (isinstance(v, float) and v.is_integer() and abs(v) > 100):
            return f'{int(v)}'
        return f'{v:.4f}'
    head = f'{"指标":<22}{names[0]:>12}' + (f'{names[1]:>12}' if baseline is not None else '')
    lines = [head, '-' * len(head.encode('gbk', 'replace'))]
    for k, label in ROWS:
        if k not in summary and (baseline is None or k not in baseline):
            continue
        pad = 22 - (len(label.encode('gbk', 'replace')) - len(label))   # CJK chars are double width
        line = f'{label:<{pad}}{fmt(summary.get(k)):>12}'
        if baseline is not None:
            line += f'{fmt(baseline.get(k)):>12}'
        lines.append(line)
    return '\n'.join(lines)


def _mortal_net(path, device):
    from .model import HikariNet, mortal_net_config, init_from_mortal
    net = HikariNet(**mortal_net_config(path))
    return init_from_mortal(net, path).to(device)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--ckpt', help='Hikari checkpoint (hikari.train format)')
    src.add_argument('--mortal', help='Mortal v4 checkpoint (belief heads untrained)')
    ap.add_argument('--logs', action='append', required=True, help='glob of .json.gz logs (repeatable)')
    ap.add_argument('--max-samples', type=int)
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--no-trust-seed', action='store_true')
    ap.add_argument('--json')
    ap.add_argument('--baseline-mortal', help='also evaluate this Mortal checkpoint with untrained heads')
    ap.add_argument('--val-split', type=float, default=0.0,
                    help='only use the held-out files of hikari.belief_train --val-frac (same value / seed)')
    ap.add_argument('--split-seed', type=int, default=0)
    a = ap.parse_args(argv)

    files = sorted({f for g in a.logs for f in glob.glob(g, recursive=True)})
    if not files:
        ap.error('no log files matched')
    if a.val_split > 0:
        from .belief_train import split_files
        files = split_files(files, a.val_split, a.split_seed)[1]
    device = torch.device(a.device)
    if a.ckpt:
        from .train import load_net
        net, state = load_net(a.ckpt, device)
        if state.get('ema'):
            net.load_state_dict(state['ema'])
    else:
        net = _mortal_net(a.mortal, device)
    kw = dict(device=device, version=net.version, batch_size=a.batch_size,
              max_samples=a.max_samples, trust_seed=not a.no_trust_seed)
    summary = evaluate_logs(net, files, **kw)
    base = evaluate_logs(_mortal_net(a.baseline_mortal, device), files, **kw) if a.baseline_mortal else None
    print(f'{len(files)} log files')
    print(format_report(summary, base, names=('model', 'mortal-init')))
    if a.json:
        with open(a.json, 'w') as fp:
            json.dump({'model': summary, 'baseline': base}, fp, indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()

"""Duplicate-aware evaluation: per-wall statistics, paired comparisons and a
sequential promotion gate.

Ideas taken from open-source riichi projects:

* twu3202/TanyaoDojo: score by placement points (the training objective must
  be the evaluation objective), compute confidence intervals over *seed
  groups* (the four rotations of one wall) instead of single games, compare
  two models on the *same* walls (paired), and use a sequential test so that
  clearly-worse candidates stop early. They report the sequential rule made
  the same promote/drop decisions as a fixed 12k-game gate for about half the
  games.
* hongdp/LLM_Mahjong: every comparison on shared walls, verdicts in standard
  errors; decision-type diagnostics (deal-in, riichi, calls) to see *where* a
  model gains or loses.

A seed group is the four hanchans libriichi's ``OneVsThree`` plays on one
wall, the challenger rotating through every seat. Log files are named
``{seed}_{key}_{a|b|c|d}.json.gz`` and start with a ``start_game`` event that
carries the player names, so the challenger's seat can be read back.
"""
import gzip
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from os import path

import numpy as np

TENHOU_PTS = (90.0, 45.0, 0.0, -135.0)
THRONE_PTS = (90.0, 45.0, -45.0, -90.0)   # Mahjong Soul Throne room uma-style placement points
PTS_SCHEMES = {'tenhou': TENHOU_PTS, 'throne': THRONE_PTS}
_NAME_RE = re.compile(r'^(\d+)_(\d+)_([abcd])\.json\.gz$')

DIAG_KEYS = ('kyoku', 'win', 'deal_in', 'riichi', 'call_kyoku', 'tsumo', 'ryukyoku_tenpai')


def _read_events(file):
    with gzip.open(file, 'rt') as f:
        return [json.loads(line) for line in f if line.strip()]


def final_ranks(files):
    """Final rank (0-based) by seat for each log, using libriichi's own rule
    (leftover riichi sticks to the top, ties by seat order)."""
    from libriichi.dataset import Grp
    return [list(g.take_rank_by_player()) for g in Grp.load_gz_log_files(list(files))]


def game_diagnostics(events, seat):
    """Per-game counters for one seat (rates are taken per kyoku later)."""
    d = dict.fromkeys(DIAG_KEYS, 0)
    called = False
    for ev in events:
        t = ev.get('type')
        if t == 'start_kyoku':
            d['kyoku'] += 1
            called = False
        elif t == 'hora':
            if ev['actor'] == seat:
                d['win'] += 1
                if ev['target'] == seat:
                    d['tsumo'] += 1
            elif ev['target'] == seat:
                d['deal_in'] += 1
        elif t == 'reach_accepted' and ev['actor'] == seat:
            d['riichi'] += 1
        elif t in ('chi', 'pon', 'daiminkan') and ev['actor'] == seat and not called:
            d['call_kyoku'] += 1
            called = True
    return d


@dataclass
class EvalLogs:
    """Everything an evaluation produced, keyed by wall."""
    groups: dict          # 'seed_key' -> list of placement points (one per rotation)
    rank_counts: list     # [n1, n2, n3, n4] for the challenger
    diag: dict            # summed counters

    def merge(self, other):
        groups = dict(self.groups)
        for k, v in other.groups.items():
            groups.setdefault(k, []).extend(v)
        return EvalLogs(
            groups,
            [a + b for a, b in zip(self.rank_counts, other.rank_counts)],
            {k: self.diag.get(k, 0) + other.diag.get(k, 0) for k in DIAG_KEYS},
        )


def read_eval_logs(files, name, pts=TENHOU_PTS):
    """Parse the logs of a 1v3 evaluation for the player called ``name``."""
    files = sorted(files)
    ranks = final_ranks(files)
    groups = defaultdict(list)
    counts = [0, 0, 0, 0]
    diag = dict.fromkeys(DIAG_KEYS, 0)
    for file, rk in zip(files, ranks):
        events = _read_events(file)
        names = events[0]['names']
        seat = names.index(name)
        r = int(rk[seat])
        counts[r] += 1
        m = _NAME_RE.match(path.basename(file))
        key = f'{m[1]}_{m[2]}' if m else path.basename(file)
        groups[key].append(float(pts[r]))
        for k, v in game_diagnostics(events, seat).items():
            diag[k] += v
    return EvalLogs(dict(groups), counts, diag)


def group_means(groups):
    return {k: sum(v) / len(v) for k, v in groups.items() if v}


def group_summary(groups):
    """Mean placement points per hanchan with a CI over walls."""
    m = np.asarray(list(group_means(groups).values()), dtype=np.float64)
    n = len(m)
    if n == 0:
        return {'walls': 0}
    mean = float(m.mean())
    se = float(m.std(ddof=1) / math.sqrt(n)) if n > 1 else math.inf
    return {'walls': n, 'avg_pt': mean, 'avg_pt_se': se, 'avg_pt_ci95': (mean - 1.96 * se, mean + 1.96 * se)}


def pts_report(files, name='hikari'):
    """avg pt per hanchan (with a CI over walls) under every scoring scheme
    in ``PTS_SCHEMES``, read back from the same logs."""
    files = list(files)
    out = {}
    for scheme, pts in PTS_SCHEMES.items():
        g = group_summary(read_eval_logs(files, name, pts).groups)
        if g.get('walls'):
            out[scheme] = {'avg_pt': g['avg_pt'], 'avg_pt_ci95': g['avg_pt_ci95']}
    return out


def format_pts_report(rep):
    return ', '.join(f"{k} {v['avg_pt']:+.2f} pt [{v['avg_pt_ci95'][0]:+.2f}, {v['avg_pt_ci95'][1]:+.2f}]"
                     for k, v in rep.items())


def diag_rates(diag):
    k = max(diag.get('kyoku', 0), 1)
    return {
        'win_rate': diag['win'] / k,
        'deal_in_rate': diag['deal_in'] / k,
        'riichi_rate': diag['riichi'] / k,
        'call_rate': diag['call_kyoku'] / k,
        'tsumo_share': diag['tsumo'] / max(diag['win'], 1),
    }


def paired(a_groups, b_groups):
    """Paired difference a - b over the walls both have played (same walls,
    same opponents: the luck of the deal cancels)."""
    am, bm = group_means(a_groups), group_means(b_groups)
    common = sorted(set(am) & set(bm))
    n = len(common)
    if n == 0:
        return {'walls': 0, 'diff': 0.0, 'se': math.inf, 'z': 0.0}
    d = np.asarray([am[k] - bm[k] for k in common], dtype=np.float64)
    mean = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else math.inf
    z = mean / se if se > 0 and math.isfinite(se) else (math.copysign(math.inf, mean) if mean else 0.0)
    return {'walls': n, 'diff': mean, 'se': se, 'z': z, 'ci95': (mean - 1.96 * se, mean + 1.96 * se)}


@dataclass
class Gate:
    """Sequential promotion rule over chunks of walls.

    * stop early (drop) once the candidate trails the reference by more than
      ``futility_z`` standard errors after at least ``min_walls`` walls;
    * promote only after the full panel, when the paired lead is at least
      ``promote_z`` standard errors (guards against the winner's curse of
      keeping the maximum of many noisy evaluations);
    * ``early_promote_z`` (optional) lets a very clear winner stop early.
    """
    futility_z: float = 2.0
    promote_z: float = 1.0
    min_walls: int = 200
    early_promote_z: float = 0.0   # 0 = never promote before the full panel

    def step(self, cmp, walls_done, walls_total):
        """Return 'continue', 'drop' or 'promote'."""
        full = walls_done >= walls_total
        if cmp['walls'] >= self.min_walls and not full:
            if cmp['z'] <= -self.futility_z:
                return 'drop'
            if self.early_promote_z and cmp['z'] >= self.early_promote_z:
                return 'promote'
        if full:
            return 'promote' if cmp['diff'] > 0 and cmp['z'] >= self.promote_z else 'drop'
        return 'continue'


def sequential_eval(play_chunk, walls_total, chunk_walls, reference_groups=None, gate=None):
    """Run ``play_chunk(start, count) -> EvalLogs`` chunk by chunk.

    Without reference groups the full panel is always played (the result
    becomes the first reference). Returns (EvalLogs, decision, comparison).
    """
    gate = gate or Gate()
    chunk_walls = max(1, min(chunk_walls, walls_total))
    acc = EvalLogs({}, [0, 0, 0, 0], dict.fromkeys(DIAG_KEYS, 0))
    decision, cmp, done = 'continue', None, 0
    while done < walls_total:
        n = min(chunk_walls, walls_total - done)
        acc = acc.merge(play_chunk(done, n))
        done += n
        if reference_groups:
            cmp = paired(acc.groups, reference_groups)
            decision = gate.step(cmp, done, walls_total)
            if decision != 'continue':
                break
    if not reference_groups:
        decision = 'promote'
    return acc, decision, cmp


def format_eval(summary):
    parts = []
    if 'avg_pt' in summary:
        lo, hi = summary['avg_pt_ci95']
        parts.append(f"pt/hanchan={summary['avg_pt']:+.2f} (95% CI over {summary['walls']} walls {lo:+.2f}..{hi:+.2f})")
    if 'diag' in summary:
        d = summary['diag']
        parts.append('win={win_rate:.3f} deal_in={deal_in_rate:.3f} riichi={riichi_rate:.3f} call={call_rate:.3f}'.format(**d))
    if summary.get('vs_best'):
        c = summary['vs_best']
        parts.append(f"vs best: {c['diff']:+.2f} pt ± {1.96 * c['se']:.2f} over {c['walls']} walls (z={c['z']:+.2f})")
    return ' '.join(parts)

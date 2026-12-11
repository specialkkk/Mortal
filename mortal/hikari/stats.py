"""Evaluation statistics.

``stable_dan`` uses the usual Tenhou Houou-table hanchan approximation
(4th-place penalty grows with dan, so the equilibrium dan is)
    stable dan = 5 * (p1 + p2) / p4 - 2
which is the figure people quote when comparing NAGA, Mortal and LuckyJ
(LuckyJ is reported at roughly 10.68 stable dan on Tenhou).
"""
import math
import numpy as np

TENHOU_PTS = (90, 45, 0, -135)
THRONE_PTS = (90, 45, -45, -90)


def summarize(rank_counts, per_game_ranks=None):
    counts = np.asarray(rank_counts, dtype=np.float64)
    n = counts.sum()
    if n == 0:
        return {}
    p = counts / n
    avg_rank = float((p * np.arange(1, 5)).sum())
    pt = float((p * np.asarray(TENHOU_PTS)).sum())
    if per_game_ranks is not None and len(per_game_ranks) > 1:
        r = np.asarray(per_game_ranks, dtype=np.float64)
        se_rank = float(r.std(ddof=1) / math.sqrt(len(r)))
    else:
        var = float((p * (np.arange(1, 5) - avg_rank) ** 2).sum())
        se_rank = math.sqrt(var / n)
    out = {
        'games': int(n),
        'rank_rates': p.tolist(),
        'avg_rank': avg_rank,
        'avg_rank_ci95': (avg_rank - 1.96 * se_rank, avg_rank + 1.96 * se_rank),
        'avg_pt': pt,
        # Throne room scoring (90/45/-45/-90), used for the light-model target
        'avg_pt_throne': float((p * np.asarray(THRONE_PTS)).sum()),
        'stable_dan': stable_dan(p),
    }
    return out


def stable_dan(p):
    p1, p2, _, p4 = p
    if p4 <= 0:
        return math.inf
    return 5 * (p1 + p2) / p4 - 2


def format_summary(s):
    lo, hi = s['avg_rank_ci95']
    rates = ' '.join(f'{x:.3f}' for x in s['rank_rates'])
    return (
        f"games={s['games']} rank_rates=[{rates}] avg_rank={s['avg_rank']:.4f} "
        f"(95% CI {lo:.4f}..{hi:.4f}) avg_pt={s['avg_pt']:.2f} (throne {s.get('avg_pt_throne', float('nan')):.2f}) stable_dan={s['stable_dan']:.2f}"
    )

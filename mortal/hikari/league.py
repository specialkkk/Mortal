"""Opponent pool for self-play.

Pure self-play in a 4-player game can drift into conventions that only work
against itself. Following AlphaStar's prioritised fictitious self-play (PFSP),
each iteration the trainee either plays against itself or against a frozen
snapshot / external baseline (e.g. a strong Mortal checkpoint), with harder
opponents sampled more often.
"""
import json
import random
from os import path


class League:
    def __init__(self, state_path, *, self_play_prob=0.6, max_snapshots=20, external=None):
        self.state_path = state_path
        self.self_play_prob = self_play_prob
        self.max_snapshots = max_snapshots
        # name -> {"kind": "hikari"|"mortal", "path": str, "avg_rank": float, "games": int}
        self.members = {}
        for name, p in (external or {}).items():
            self.members[name] = {'kind': 'mortal', 'path': p, 'avg_rank': 2.5, 'games': 0, 'external': True}
        if path.exists(state_path):
            with open(state_path) as f:
                saved = json.load(f)
            for k, v in saved.items():
                self.members.setdefault(k, v).update({x: v[x] for x in ('avg_rank', 'games')})

    def save(self):
        with open(self.state_path, 'w') as f:
            json.dump(self.members, f, indent=2)

    def add_snapshot(self, name, ckpt_path):
        self.members[name] = {'kind': 'hikari', 'path': ckpt_path, 'avg_rank': 2.5, 'games': 0}
        snaps = [k for k, v in self.members.items() if not v.get('external')]
        for old in snaps[:-self.max_snapshots]:
            del self.members[old]

    def pick(self, rng=random):
        """Return None for pure self-play, else the opponent name."""
        if not self.members or rng.random() < self.self_play_prob:
            return None
        names = list(self.members)
        # trainee's avg rank vs that opponent: higher means opponent is harder
        weights = [max(m['avg_rank'] - 2.0, 0.05) ** 2 for m in self.members.values()]
        return rng.choices(names, weights=weights)[0]

    def record(self, name, avg_rank, games):
        m = self.members[name]
        total = m['games'] + games
        m['avg_rank'] = (m['avg_rank'] * m['games'] + avg_rank * games) / max(total, 1)
        m['games'] = total

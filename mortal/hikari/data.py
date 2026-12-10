"""Streaming dataset over mjai logs (human logs for BC, self-play logs for RL).

Every sample carries the invisible observation so that the oracle critic and
the belief heads can be trained. For logs produced by libriichi's arena the
game seed is recorded, so with ``trust_seed=True`` the wall is reconstructed
exactly.
"""
import random
import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

from libriichi.dataset import GameplayLoader


class RewardFn:
    """Per-kyoku reward. With a GRP checkpoint this is Mortal's
    "delta of expected final placement points"; without one it falls back to
    the raw score delta (in units of 10k points)."""

    def __init__(self, grp_state_file=None, grp_network=None, pts=(6.0, 4.0, 2.0, 0.0)):
        self.calc = None
        self.grp_state_file = grp_state_file
        self.grp_network = grp_network or {}
        self.pts = list(pts)

    def _lazy_init(self):
        from model import GRP
        from reward_calculator import RewardCalculator
        state = torch.load(self.grp_state_file, weights_only=True, map_location='cpu')
        grp = GRP(**(self.grp_network or state.get('network') or {}))
        grp.load_state_dict(state['model'])
        self.calc = RewardCalculator(grp, self.pts)

    def __call__(self, player_id, grp_feature, rank_by_player, final_scores):
        if self.grp_state_file is None:
            seq = np.concatenate((grp_feature[:, 3 + player_id] * 1e4, [final_scores[player_id]]))
            return (seq[1:] - seq[:-1]) / 1e4
        if self.calc is None:
            self._lazy_init()
        return self.calc.calc_delta_pt(player_id, grp_feature, rank_by_player)


def load_samples(loader, filenames, reward_fn):
    """Yield (obs, invisible_obs, action, mask, kyoku_reward, next_rank)."""
    for file in loader.load_gz_log_files(filenames):
        for game in file:
            obs = game.take_obs()
            inv = game.take_invisible_obs()
            actions = game.take_actions()
            masks = game.take_masks()
            at_kyoku = game.take_at_kyoku()
            grp = game.take_grp()
            player_id = game.take_player_id()

            grp_feature = grp.take_feature()
            rank_by_player = grp.take_rank_by_player()
            final_scores = grp.take_final_scores()
            rewards = reward_fn(player_id, grp_feature, rank_by_player, final_scores)

            scores_seq = np.concatenate((grp_feature[:, 3:] * 1e4, [final_scores]))
            ranks_seq = (-scores_seq).argsort(-1, kind='stable').argsort(-1, kind='stable')
            player_ranks = ranks_seq[:, player_id]

            for i in range(len(obs)):
                k = at_kyoku[i]
                yield obs[i], inv[i], actions[i], masks[i], np.float32(rewards[k]), player_ranks[k + 1]


class LogDataset(IterableDataset):
    def __init__(
        self,
        file_list,
        *,
        version=4,
        reward_fn=None,
        player_names=None,
        trust_seed=False,
        file_batch_size=10,
        shuffle_buffer=True,
        num_epochs=1,
        skip_forced=False,
        keep_prob=1.0,
    ):
        super().__init__()
        self.file_list = list(file_list)
        self.version = version
        self.reward_fn = reward_fn or RewardFn()
        self.player_names = player_names
        self.trust_seed = trust_seed
        self.file_batch_size = file_batch_size
        self.shuffle_buffer = shuffle_buffer
        self.num_epochs = num_epochs
        # GPU time is the bottleneck of the learner: positions with a single
        # legal action carry no policy gradient (e.g. tsumogiri after riichi),
        # and neighbouring positions of one game are highly correlated, so a
        # random subset loses little.
        self.skip_forced = skip_forced
        self.keep_prob = keep_prob

    def __iter__(self):
        files = self.file_list
        info = get_worker_info()
        if info is not None:
            files = files[info.id::info.num_workers]
        loader = GameplayLoader(
            version=self.version,
            oracle=True,
            player_names=self.player_names,
            trust_seed=self.trust_seed,
        )
        for _ in range(self.num_epochs):
            files = list(files)
            random.shuffle(files)
            for start in range(0, len(files), self.file_batch_size):
                buf = [
                    x for x in load_samples(loader, files[start:start + self.file_batch_size], self.reward_fn)
                    if (not self.skip_forced or x[3].sum() > 1)
                    and (self.keep_prob >= 1 or random.random() < self.keep_prob)
                ]
                if self.shuffle_buffer:
                    random.shuffle(buf)
                yield from buf


def to_device(batch, device):
    obs, inv, actions, masks, rewards, ranks = batch
    return (
        obs.to(device, torch.float32, non_blocking=True),
        inv.to(device, torch.float32, non_blocking=True),
        actions.to(device, torch.int64, non_blocking=True),
        masks.to(device, torch.bool, non_blocking=True),
        rewards.to(device, torch.float32, non_blocking=True),
        ranks.to(device, torch.int64, non_blocking=True),
    )

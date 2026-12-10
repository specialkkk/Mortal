"""Engine that plugs a HikariNet into libriichi's arena / mjai bot.

It implements the same duck-typed interface as ``engine.MortalEngine``
(``engine_type = 'mortal'``), so OneVsThree, TwoVsTwo and the mjai bot work
unchanged. The returned "q values" are the policy log-probabilities; they end
up in the log metadata, which is handy for review tools.
"""
import traceback
import numpy as np
import torch
from torch.distributions import Categorical


class HikariEngine:
    def __init__(
        self,
        net,
        *,
        name='hikari',
        device=None,
        temperature=1.0,
        greedy=False,
        enable_amp=False,
        enable_quick_eval=True,
        enable_rule_based_agari_guard=False,
        compile=False,
        batch_buckets=False,
    ):
        self.engine_type = 'mortal'
        self.device = device or torch.device('cpu')
        self.net = net.to(self.device).eval()
        self.version = net.version
        self.is_oracle = False
        self.name = name
        self.temperature = temperature
        self.greedy = greedy
        self.enable_amp = enable_amp
        self.enable_quick_eval = enable_quick_eval
        self.enable_rule_based_agari_guard = enable_rule_based_agari_guard
        # Padding batches to a few fixed sizes lets torch.compile(mode=
        # 'reduce-overhead') capture CUDA graphs instead of recompiling.
        self.batch_buckets = batch_buckets
        self.fwd = self._fwd
        if compile:
            mode = 'reduce-overhead' if self.device.type == 'cuda' else 'default'
            self.fwd = torch.compile(self._fwd, mode=mode, dynamic=not batch_buckets)

    def _fwd(self, obs, masks):
        return self.net(obs, masks, with_aux=False)['logits']

    def react_batch(self, obs, masks, invisible_obs):
        try:
            with (
                torch.autocast(self.device.type, enabled=self.enable_amp),
                torch.inference_mode(),
            ):
                return self._react_batch(obs, masks)
        except Exception as ex:
            raise Exception(f'{ex}\n{traceback.format_exc()}')

    def _react_batch(self, obs, masks):
        n = len(obs)
        obs_np = np.stack(obs, axis=0)
        masks_np = np.stack(masks, axis=0)
        if self.batch_buckets:
            size = 1 << max(n - 1, 31).bit_length()   # 32, 64, 128, ...
            if size > n:
                obs_np = np.concatenate((obs_np, np.zeros((size - n, *obs_np.shape[1:]), obs_np.dtype)))
                pad_mask = np.zeros((size - n, masks_np.shape[1]), masks_np.dtype)
                pad_mask[:, -1] = True
                masks_np = np.concatenate((masks_np, pad_mask))
        if self.device.type == 'cuda':
            # pinned host buffer -> async copy, half the bytes
            obs_t = torch.from_numpy(obs_np).to(torch.float16).pin_memory().to(self.device, non_blocking=True)
        else:
            obs_t = torch.from_numpy(obs_np)
        masks = torch.from_numpy(masks_np).to(self.device)
        logits = self.fwd(obs_t.to(torch.float32) if self.device.type != 'cuda' else obs_t, masks).float()[:n]
        masks = masks[:n]
        logp = logits.log_softmax(-1)
        greedy_actions = logits.argmax(-1)
        if self.greedy:
            actions = greedy_actions
        else:
            actions = Categorical(logits=logits / self.temperature).sample()
        is_greedy = actions == greedy_actions
        return actions.tolist(), logp.tolist(), masks.tolist(), is_greedy.tolist()

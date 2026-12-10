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
        obs = torch.as_tensor(np.stack(obs, axis=0), device=self.device)
        masks = torch.as_tensor(np.stack(masks, axis=0), device=self.device)
        logits = self.net(obs, masks, with_aux=False)['logits'].float()
        logp = logits.log_softmax(-1)
        greedy_actions = logits.argmax(-1)
        if self.greedy:
            actions = greedy_actions
        else:
            actions = Categorical(logits=logits / self.temperature).sample()
        is_greedy = actions == greedy_actions
        return actions.tolist(), logp.tolist(), masks.tolist(), is_greedy.tolist()

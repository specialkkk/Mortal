"""Loss functions for Hikari.

ACH (Actor-Critic Hedge, Fu et al., ICLR 2022) is the policy-gradient method
behind Tencent's mahjong agents. Instead of a softmax policy-gradient it
updates *centered logits* y(a) in the direction of the importance-weighted
advantage (a sampled Hedge / NeuRD update), and stops the update for a sample
when either the probability ratio or the centered logit leaves its trust
region. This keeps logits bounded, which is what makes the Hedge dynamics
converge towards an equilibrium in a multi-player imperfect-information game
rather than cycling.
"""
import torch
from torch import Tensor
from torch.nn import functional as F


def masked_log_softmax(logits: Tensor, masks: Tensor) -> Tensor:
    return logits.masked_fill(~masks, -torch.inf).log_softmax(-1)


def centered_logits(logits: Tensor, masks: Tensor) -> Tensor:
    legal = masks.to(logits.dtype)
    finite = logits.masked_fill(~masks, 0.)
    mean = (finite * legal).sum(-1, keepdim=True) / legal.sum(-1, keepdim=True).clamp_min(1)
    return (finite - mean).masked_fill(~masks, 0.)


def ach_policy_loss(
    logits: Tensor,
    old_logp_a: Tensor,
    masks: Tensor,
    actions: Tensor,
    adv: Tensor,
    *,
    ratio_clip: float = 0.5,
    logit_threshold: float = 6.0,
    max_is_weight: float = 100.0,
):
    """Returns (loss, stats). ``old_logp_a`` is log pi_behaviour(a|s)."""
    logp = masked_log_softmax(logits, masks)
    logp_a = logp.gather(-1, actions[:, None]).squeeze(-1)
    ratio = (logp_a - old_logp_a).exp()
    y_a = centered_logits(logits, masks).gather(-1, actions[:, None]).squeeze(-1)

    pos = adv >= 0
    gate = torch.where(
        pos,
        (ratio < 1 + ratio_clip) & (y_a < logit_threshold),
        (ratio > 1 - ratio_clip) & (y_a > -logit_threshold),
    ).to(logits.dtype)
    is_weight = (-old_logp_a).exp().clamp_max(max_is_weight)
    loss = -(gate * y_a * (adv * is_weight).detach()).mean()
    with torch.no_grad():
        stats = {
            'ratio': ratio.mean(),
            'gate_frac': gate.mean(),
            'approx_kl': (old_logp_a - logp_a).mean(),
        }
    return loss, stats


def ppo_policy_loss(logits, old_logp_a, masks, actions, adv, *, ratio_clip=0.2, **_):
    """Standard clipped PPO surrogate, kept for ablations."""
    logp = masked_log_softmax(logits, masks)
    logp_a = logp.gather(-1, actions[:, None]).squeeze(-1)
    ratio = (logp_a - old_logp_a).exp()
    surr = torch.minimum(ratio * adv, ratio.clamp(1 - ratio_clip, 1 + ratio_clip) * adv)
    loss = -surr.mean()
    with torch.no_grad():
        stats = {
            'ratio': ratio.mean(),
            'gate_frac': ((ratio - 1).abs() < ratio_clip).float().mean(),
            'approx_kl': (old_logp_a - logp_a).mean(),
        }
    return loss, stats


POLICY_LOSSES = {'ach': ach_policy_loss, 'ppo': ppo_policy_loss}


def entropy(logits: Tensor, masks: Tensor) -> Tensor:
    logp = masked_log_softmax(logits, masks)
    p = logp.exp()
    return -(p * logp.masked_fill(~masks, 0.)).sum(-1).mean()


def kl_to_anchor(logits: Tensor, anchor_logits: Tensor, masks: Tensor) -> Tensor:
    """KL(pi || pi_anchor), used to keep self-play close to a human/BC prior
    early on (piKL / R-NaD style regularisation)."""
    logp = masked_log_softmax(logits, masks)
    logq = masked_log_softmax(anchor_logits, masks)
    diff = (logp - logq).masked_fill(~masks, 0.)
    return (logp.exp() * diff).sum(-1).mean()


def belief_loss(out, hand, tenpai, waits):
    hand_ce = F.cross_entropy(out['hand_logits'].reshape(-1, out['hand_logits'].shape[-1]), hand.reshape(-1))
    tenpai_bce = F.binary_cross_entropy_with_logits(out['tenpai_logits'], tenpai)
    # waits only matter when the opponent is tenpai
    w = tenpai[..., None].expand_as(waits)
    wait_bce = F.binary_cross_entropy_with_logits(out['wait_logits'], waits, weight=w, reduction='sum') / w.sum().clamp_min(1)
    return hand_ce, tenpai_bce, wait_bce

"""Post-training losses for the P2 tiny post-training project (PyTorch).

All tensors are float32; every function works on CPU, CUDA and MPS.
See KNOWLEDGE.md for the derivations and TASK.md for the four levels.

Notation
--------
logp_w, logp_l : policy log-prob of the chosen / rejected completion (shape (B,))
ref_w, ref_l   : frozen reference-policy log-prob of the same completions
beta           : DPO temperature (larger = stay closer to the reference)
rewards        : (M, G) for M prompt groups of G sampled completions
advantages     : same shape as rewards
ratio          : pi_theta / pi_old, shape (N,) or (N, T) with advantages (N,)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# DPO (Direct Preference Optimization)
# --------------------------------------------------------------------------- #
def dpo_margin(logp_w, logp_l, ref_w, ref_l):
    """Implicit-reward gap relative to the reference policy.

    margin = (log pi_w - log pi_l) - (log ref_w - log ref_l)
           = (r_hat_w - r_hat_l) / beta,   with r_hat = beta * log(pi / pi_ref).
    Positive means the policy prefers the chosen completion more than the
    reference does. At initialization (policy == reference) margin == 0.
    """
    return (logp_w - logp_l) - (ref_w - ref_l)


def implicit_reward(logp, ref_logp, beta: float = 0.1):
    """DPO implicit reward r_hat = beta * log(pi(y|x) / pi_ref(y|x))."""
    return beta * (logp - ref_logp)


def dpo_loss(logp_w, logp_l, ref_w, ref_l, beta: float = 0.1):
    """DPO loss = -mean(log sigmoid(beta * margin)).

    Returns (loss, margin): scalar loss tensor and per-example margin tensor.
    At margin = 0 the loss equals log(2) for every example.
    """
    margin = dpo_margin(logp_w, logp_l, ref_w, ref_l)
    loss = -F.logsigmoid(beta * margin).mean()
    return loss, margin


# --------------------------------------------------------------------------- #
# GRPO (Group Relative Policy Optimization)
# --------------------------------------------------------------------------- #
def grpo_advantages(rewards, group_size: int | None = None, eps: float = 1e-8,
                    normalize_std: bool = True):
    """Group-relative advantages.

    rewards: (M, G) or flat (M*G,) when group_size is given -> reshaped to (M, G).
    Standard GRPO: A_i = (r_i - mean_g) / (std_g + eps), population std (ddof=0).
    Dr. GRPO variant (normalize_std=False): A_i = r_i - mean_g (no std division,
    which removes the difficulty-dependent gradient scaling).
    Degenerate groups (all rewards equal, or G == 1) return exact zeros.
    """
    r = torch.as_tensor(rewards, dtype=torch.float32)
    if group_size is not None:
        if r.numel() % group_size != 0:
            raise ValueError("rewards.numel() must be divisible by group_size")
        r = r.reshape(-1, group_size)
    if r.ndim == 1:
        r = r.unsqueeze(0)
    centered = r - r.mean(dim=1, keepdim=True)
    if not normalize_std:
        return centered
    std = r.std(dim=1, keepdim=True, unbiased=False)
    # A non-degenerate group has std > 0; all-equal groups get zero advantages.
    alive = std > 1e-12
    safe_std = torch.where(alive, std, torch.ones_like(std))
    adv = centered / (safe_std + eps)
    return torch.where(alive, adv, torch.zeros_like(centered))


def grpo_policy_loss(ratio, advantages, clip_low: float = 0.2,
                     clip_high: float = 0.2, kl=None, beta: float = 0.0):
    """Clipped GRPO/PPO surrogate loss (to minimize).

    loss = -mean(min(ratio * A, clip(ratio, 1-clip_low, 1+clip_high) * A))
           + beta * kl

    - clip_low == clip_high gives standard symmetric clipping (PPO / GRPO).
    - clip_high > clip_low gives DAPO-style clip-higher (asymmetric clipping).
    - ratio may carry one extra trailing token dimension; advantages broadcast.
    - kl is a scalar tensor (e.g. mean k3 penalty); beta is the KL coefficient.
    """
    if not torch.is_tensor(ratio):
        ratio = torch.as_tensor(ratio, dtype=torch.float32)
    adv = advantages
    if not torch.is_tensor(adv):
        adv = torch.as_tensor(adv, dtype=torch.float32)
    if ratio.ndim == adv.ndim + 1:
        adv = adv.unsqueeze(-1)
    clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
    surrogate = torch.minimum(ratio * adv, clipped * adv)
    loss = -surrogate.mean()
    if kl is not None:
        loss = loss + beta * kl
    return loss


def ppo_clip_loss(ratio, advantages, clip: float = 0.2):
    """Standard PPO clipped surrogate loss: symmetric clip [1-clip, 1+clip]."""
    return grpo_policy_loss(ratio, advantages, clip_low=clip, clip_high=clip)


def kl_penalty_k3(logp, ref_logp):
    """Per-element unbiased KL estimator k3: exp(ref - logp) - (ref - logp) - 1.

    Always >= 0 and equals 0 when policy == reference. Mean it over tokens to
    get a scalar KL penalty for the loss.
    """
    diff = ref_logp - logp
    return torch.exp(diff) - diff - 1.0

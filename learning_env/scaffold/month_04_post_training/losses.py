"""Month 04 scaffold: preference / RL losses used in LLM post-training.

Pure NumPy, no autograd. Each function is small enough to differentiate by
hand; README.md asks you to do exactly that before reading the implementation.

Notation
--------
logp_c, logp_r   : policy log-prob of chosen / rejected response
ref_c, ref_r     : reference-policy log-prob of the same responses
beta             : DPO temperature (larger = stay closer to the reference)
rewards          : shape (G,) for one prompt group, or (M, G) for M groups
advantages       : same shape as rewards
"""
from __future__ import annotations

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def log_sigmoid(x):
    """Numerically stable log(sigmoid(x)) = -log(1 + exp(-x))."""
    return -np.logaddexp(0.0, -x)


# --------------------------------------------------------------------------- #
# DPO
# --------------------------------------------------------------------------- #
def dpo_margin(policy_chosen_logp, policy_rejected_logp, ref_chosen_logp, ref_rejected_logp):
    """The scalar inside the sigmoid: (log pi_c - log pi_r) - (log ref_c - log ref_r).

    It measures how much the policy has increased the chosen-vs-rejected gap
    relative to the reference policy. Positive = policy prefers the chosen
    response more than the reference does.
    """
    return (np.asarray(policy_chosen_logp) - np.asarray(policy_rejected_logp)) - (
        np.asarray(ref_chosen_logp) - np.asarray(ref_rejected_logp)
    )


def dpo_loss(
    policy_chosen_logp,
    policy_rejected_logp,
    ref_chosen_logp,
    ref_rejected_logp,
    beta: float = 0.1,
):
    """DPO loss = -mean(log sigmoid(beta * margin)).

    Returns (loss, mean_margin).
    """
    margin = dpo_margin(
        policy_chosen_logp, policy_rejected_logp, ref_chosen_logp, ref_rejected_logp
    )
    loss = -np.mean(log_sigmoid(beta * margin))
    return float(loss), float(np.mean(margin))


def dpo_loss_grad_margin(margin, beta: float = 0.1):
    """d(loss)/d(margin) for a single example.

    loss = -log sigmoid(beta*m)
         = log(1 + exp(-beta*m))
    d/ds of log(1+exp(-s)) = -sigmoid(-s)
    => d(loss)/dm = -beta * sigmoid(-beta*m)
    """
    return -beta * sigmoid(-beta * np.asarray(margin))


# --------------------------------------------------------------------------- #
# GRPO
# --------------------------------------------------------------------------- #
def grpo_advantages(rewards, group_size: int | None = None, eps: float = 1e-8):
    """Group-relative advantages: (r - mean_group) / (std_group + eps).

    rewards: (G,) or (M, G). If group_size is given, reshape (M*G,) -> (M, G).
    Population std is used (ddof=0), matching the usual GRPO implementation.
    A group of size 1 has zero std; the result is all zeros.
    """
    r = np.asarray(rewards, dtype=np.float64)
    if group_size is not None:
        if r.size % group_size != 0:
            raise ValueError("rewards.size must be divisible by group_size")
        r = r.reshape(-1, group_size)
    if r.ndim == 1:
        r = r.reshape(1, -1)
    mean = r.mean(axis=1, keepdims=True)
    std = r.std(axis=1, keepdims=True)
    return (r - mean) / (std + eps)


def grpo_policy_loss(logps, advantages):
    """Toy policy-gradient surrogate: -mean(logp * A).

    No importance ratio / clipping here; that is PPO's job. The point is that
    the group baseline is already inside `advantages`.
    """
    logps = np.asarray(logps, dtype=np.float64)
    adv = np.asarray(advantages, dtype=np.float64)
    if logps.shape != adv.shape:
        raise ValueError(f"shape mismatch: {logps.shape} vs {adv.shape}")
    return float(-np.mean(logps * adv))


def ppo_clip_loss(ratio, advantages, clip: float = 0.2):
    """PPO clipped surrogate loss: -mean(min(r*A, clip(r,1-e,1+e)*A))."""
    ratio = np.asarray(ratio, dtype=np.float64)
    adv = np.asarray(advantages, dtype=np.float64)
    clipped = np.clip(ratio, 1.0 - clip, 1.0 + clip)
    return float(-np.mean(np.minimum(ratio * adv, clipped * adv)))


def grpo_kl_penalty(logp, ref_logp):
    """Unbiased-ish KL estimator k3: exp(ref-logp) - (ref-logp) - 1."""
    logp = np.asarray(logp, dtype=np.float64)
    ref = np.asarray(ref_logp, dtype=np.float64)
    diff = ref - logp
    return float(np.mean(np.exp(diff) - diff - 1.0))

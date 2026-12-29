"""RL variants for the P2 tiny post-training project (PyTorch, float32).

Algorithm definitions follow Stanford CS336 Spring 2026 Assignment 5
(handout sections 4-6: on-policy GRPO, Dr. GRPO, RFT, MaxRL, off-policy
token-level importance reweighting + clipping, GSPO).  This file is an
independent implementation on the existing tiny `add2p1` setup (TinyLM +
verifiable rule reward) and reuses `losses.py` / `tiny_lm.py` / `data.py` /
`train.py` where sensible.

Variants
--------
Group normalization (``group_normalized_advantages``):
    baseline = "mean" | "none"
    advantage_normalizer = "std" | "none" | "mean"
    - std  : standard GRPO          A = (r - group_mean) / (group_std + eps)
    - none : Dr. GRPO               A = r - group_mean
    - mean : MaxRL                  A = (r - group_mean) / (group_mean + eps)
             (baseline="none", normalizer="none" gives raw weights r, used by RFT)
Loss aggregation (``token_level_aggregation``):
    - "sequence": per-sequence token mean, then mean over sequences
                  (standard GRPO; tokens in short sequences get more weight)
    - "constant": sum over all tokens / fixed constant C (Dr. GRPO / RFT; no
                  per-response length bias; every token has the same weight)
Importance reweighting (``token_policy_gradient_loss`` / ``off_policy_clipped_loss``):
    - "none"  : -A * log pi                       (on-policy)
    - "noclip": -A * ratio_t, ratio_t = pi/pi_old (token-level IS, unclipped)
    - "grpo"  : -min(ratio_t A, clip(ratio_t) A)  (PPO/GRPO token-level clip)
    - "gspo"  : sequence ratio = exp(mean_t(log pi - log pi_old)) = geometric
                mean importance weight; shared across tokens; clipped the same way
RFT (``rft_loss``):
    keep only correct rollouts (reward >= threshold) and minimize the
    negative supervised log-likelihood on their tokens (constant normalizer).

CLI
---
    python rl_variants.py --check     # deterministic numeric/identity checks
    python rl_variants.py --demo      # synthetic table + short tiny comparison
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import torch

import train
from data import ANSWER_LEN, TASK_NAME, VOCAB_SIZE, make_splits, verifiable_reward
from losses import (dpo_loss, grpo_advantages, grpo_policy_loss, kl_penalty_k3,
                    ppo_clip_loss)
from tiny_lm import (TinyLM, completion_token_logprobs, greedy_generate,
                     sample_completions)

HERE = os.path.dirname(os.path.abspath(__file__))
ADV_EPS = 1e-8
FAILS: list[tuple[str, Exception]] = []


# --------------------------------------------------------------------------- #
# Group normalization (handout compute_group_normalized_rewards)
# --------------------------------------------------------------------------- #
def group_normalized_advantages(rewards, group_size: int | None = None,
                                baseline: str = "mean",
                                advantage_normalizer: str = "std",
                                eps: float = ADV_EPS):
    """Group-relative advantages for GRPO / Dr. GRPO / RFT / MaxRL.

    rewards: (M, G), or flat (M*G,) with ``group_size`` given.  A 1-D input
    without ``group_size`` is treated as a single group of shape (1, G).
    Returns a tensor shaped like the grouped rewards (M, G).

    baseline:
      - "mean": subtract the per-group mean reward (GRPO / Dr. GRPO / MaxRL)
      - "none": no baseline (raw reward weights; RFT uses this)
    advantage_normalizer:
      - "std" : divide by population std (ddof=0) + eps  (standard GRPO)
      - "none": no division                              (Dr. GRPO / RFT)
      - "mean": divide by group mean + eps               (MaxRL)
    Degenerate groups:
      - std normalization: groups with std <= 1e-12 (all rewards equal, G == 1)
        return exact zeros;
      - mean normalization: groups with |mean| <= 1e-12 (all-zero rewards)
        return exact zeros;
      - none: returns the baseline-adjusted reward (zeros when centered).
    """
    r = torch.as_tensor(rewards, dtype=torch.float32)
    if group_size is not None:
        if group_size <= 0 or r.numel() % group_size != 0:
            raise ValueError("rewards.numel() must be divisible by group_size")
        r = r.reshape(-1, group_size)
    if r.ndim == 1:
        r = r.unsqueeze(0)
    if r.ndim != 2:
        raise ValueError("rewards must be 1-D or 2-D (M, G)")

    if baseline == "mean":
        centered = r - r.mean(dim=1, keepdim=True)
    elif baseline == "none":
        centered = r
    else:
        raise ValueError(f"unknown baseline: {baseline!r} (expected 'mean' or 'none')")

    if advantage_normalizer == "none":
        return centered
    if advantage_normalizer == "std":
        std = r.std(dim=1, keepdim=True, unbiased=False)
        alive = std > 1e-12
        safe_std = torch.where(alive, std, torch.ones_like(std))
        adv = centered / (safe_std + eps)
        return torch.where(alive, adv, torch.zeros_like(centered))
    if advantage_normalizer == "mean":
        mean = r.mean(dim=1, keepdim=True)
        alive = mean.abs() > 1e-12
        safe_mean = torch.where(alive, mean, torch.ones_like(mean))
        adv = centered / (safe_mean + eps)
        return torch.where(alive, adv, torch.zeros_like(centered))
    raise ValueError(f"unknown advantage_normalizer: {advantage_normalizer!r}")


# --------------------------------------------------------------------------- #
# Per-token policy gradient loss with importance reweighting (handout §4.2.3/§6)
# --------------------------------------------------------------------------- #
def token_policy_gradient_loss(advantages, policy_log_probs, method: str = "none",
                               old_log_probs=None, cliprange: float = 0.2,
                               clip_low: float | None = None,
                               clip_high: float | None = None,
                               response_mask=None):
    """Per-token policy-gradient loss (B, T), to be minimized.

    advantages: (B,) or (B, 1) scalar advantage per rollout response.
    policy_log_probs: (B, T) current-policy per-token log-probs.
    method:
      - "none"  : loss_t = -A_i * log pi_i,t
      - "noclip": loss_t = -A_i * ratio_i,t,        ratio = exp(logp - old)
      - "grpo"  : loss_t = -min(ratio*A, clip(ratio, 1-clip_low, 1+clip_high)*A)
      - "gspo"  : sequence ratio R_i = exp(sum_t m_it (logp-old) / sum_t m_it)
                  (geometric mean importance weight over response tokens),
                  loss_t = -min(R_i A_i, clip(R_i, 1-clip_low, 1+clip_high) A_i),
                  identical for every token of the sequence.
    clip_low / clip_high default to ``cliprange`` (symmetric [1-eps, 1+eps]).
    response_mask: optional (B, T) 0/1 mask; only used by GSPO's average
    log-ratio (padded tokens are ignored), aggregation applies the mask later.

    Returns (per_token_loss, meta) where meta has method, clip_fraction and
    ratio_mean (detached Python floats for logging).
    """
    if not torch.is_tensor(policy_log_probs):
        policy_log_probs = torch.as_tensor(policy_log_probs, dtype=torch.float32)
    if policy_log_probs.ndim == 1:
        policy_log_probs = policy_log_probs.unsqueeze(0)
    if policy_log_probs.ndim != 2:
        raise ValueError("policy_log_probs must be (B, T)")

    adv = advantages if torch.is_tensor(advantages) else torch.as_tensor(advantages, dtype=torch.float32)
    adv = adv.to(device=policy_log_probs.device, dtype=policy_log_probs.dtype)
    if adv.ndim == 0:
        adv = adv.reshape(1)
    if adv.ndim == 2 and adv.shape[1] == 1:
        adv = adv.squeeze(1)
    if adv.ndim == 1:
        adv_bt = adv.unsqueeze(1)
    elif adv.ndim == 2 and adv.shape == policy_log_probs.shape:
        adv_bt = adv
    else:
        raise ValueError("advantages must be (B,), (B, 1) or (B, T)")

    if clip_low is None:
        clip_low = cliprange
    if clip_high is None:
        clip_high = cliprange

    meta = {"method": method, "clip_fraction": 0.0, "ratio_mean": 1.0}
    if method == "none":
        return -adv_bt * policy_log_probs, meta

    if old_log_probs is None:
        raise ValueError(f"old_log_probs is required for method={method!r}")
    old = old_log_probs.to(device=policy_log_probs.device,
                           dtype=policy_log_probs.dtype)
    if old.shape != policy_log_probs.shape:
        raise ValueError("old_log_probs must have the same shape as policy_log_probs")
    log_diff = policy_log_probs - old

    if method == "noclip":
        ratio = torch.exp(log_diff)
        meta["ratio_mean"] = float(ratio.detach().mean().item())
        return -adv_bt * ratio, meta

    if method == "grpo":
        ratio = torch.exp(log_diff)
        clipped_ratio = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
        surrogate = torch.minimum(ratio * adv_bt, clipped_ratio * adv_bt)
        outside = (ratio < 1.0 - clip_low) | (ratio > 1.0 + clip_high)
        meta["clip_fraction"] = float(outside.float().mean().item())
        meta["ratio_mean"] = float(ratio.detach().mean().item())
        return -surrogate, meta

    if method == "gspo":
        if response_mask is None:
            mask = torch.ones_like(log_diff)
        else:
            mask = response_mask.to(device=policy_log_probs.device,
                                    dtype=policy_log_probs.dtype)
            if mask.ndim == 1:
                mask = mask.unsqueeze(0).expand_as(log_diff)
            if mask.shape != log_diff.shape:
                raise ValueError("response_mask must be (B, T)")
        denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        # Average the log-ratio before exponentiating: stable geometric mean.
        mean_log_ratio = (log_diff * mask).sum(dim=1, keepdim=True) / denom
        seq_ratio = torch.exp(mean_log_ratio)  # (B, 1)
        clipped_ratio = torch.clamp(seq_ratio, 1.0 - clip_low, 1.0 + clip_high)
        surrogate = torch.minimum(seq_ratio * adv_bt, clipped_ratio * adv_bt)
        outside = (seq_ratio < 1.0 - clip_low) | (seq_ratio > 1.0 + clip_high)
        meta["clip_fraction"] = float(outside.expand_as(log_diff).float().mean().item())
        meta["ratio_mean"] = float(seq_ratio.expand_as(log_diff).detach().mean().item())
        meta["seq_ratio_mean"] = float(seq_ratio.detach().mean().item())
        return -surrogate.expand_as(log_diff), meta

    raise ValueError(f"unknown method: {method!r} "
                     "(expected 'none', 'noclip', 'grpo' or 'gspo')")


def off_policy_clipped_loss(policy_log_probs, old_log_probs, advantages,
                            cliprange: float = 0.2, method: str = "grpo",
                            clip_low: float | None = None,
                            clip_high: float | None = None,
                            mask=None):
    """Convenience wrapper: per-token off-policy loss (B, T) for one batch.

    Returns ``policy_log_probs``-shaped per-token losses; aggregate them with
    ``token_level_aggregation``.  method is one of none / noclip / grpo / gspo
    (see ``token_policy_gradient_loss``).  ``mask`` is only used for GSPO's
    average log-ratio.
    """
    per_tok, _ = token_policy_gradient_loss(
        advantages, policy_log_probs, method=method, old_log_probs=old_log_probs,
        cliprange=cliprange, clip_low=clip_low, clip_high=clip_high,
        response_mask=mask)
    return per_tok


# --------------------------------------------------------------------------- #
# Loss aggregation across tokens / sequences (handout §4.1.7, §5.1)
# --------------------------------------------------------------------------- #
def token_level_aggregation(per_token_loss, mask=None,
                            loss_normalization: str = "sequence",
                            normalization_constant: int | None = None):
    """Aggregate per-token losses into a scalar loss.

    per_token_loss: (B, T) tensor (or (T,) for a single sequence).
    mask: optional (B, T) 0/1 mask of valid response tokens (default all ones).
    loss_normalization:
      - "sequence": mean over valid tokens within each sequence, then mean
        over sequences (standard GRPO; short sequences keep full per-sequence
        weight, tokens in short sequences are weighted more).
      - "constant": sum of all valid token losses divided by a fixed constant
        C = normalization_constant (e.g. B * max_len).  Every token has the
        same weight, removing the per-response length bias (Dr. GRPO / RFT).
    """
    if not torch.is_tensor(per_token_loss):
        per_token_loss = torch.as_tensor(per_token_loss, dtype=torch.float32)
    if mask is None:
        mask_t = torch.ones_like(per_token_loss)
    else:
        mask_t = mask.to(device=per_token_loss.device, dtype=per_token_loss.dtype)
        if mask_t.ndim == 1:
            mask_t = mask_t.unsqueeze(0).expand_as(per_token_loss)
        if mask_t.shape != per_token_loss.shape:
            raise ValueError("mask must have the same shape as per_token_loss")
    masked = per_token_loss * mask_t

    if loss_normalization == "sequence":
        if masked.ndim == 1:
            return masked.mean()
        token_counts = mask_t.sum(dim=-1).clamp_min(1.0)
        return (masked.sum(dim=-1) / token_counts).mean()
    if loss_normalization == "constant":
        if normalization_constant is None:
            raise ValueError("normalization_constant is required for constant normalization")
        C = float(normalization_constant)
        if C <= 0:
            raise ValueError("normalization_constant must be positive")
        return masked.sum() / C
    raise ValueError(f"unknown loss_normalization: {loss_normalization!r} "
                     "(expected 'sequence' or 'constant')")


# --------------------------------------------------------------------------- #
# RFT: rejection fine-tuning (handout §5.2)
# --------------------------------------------------------------------------- #
def rft_loss(policy_token_log_probs, rewards, mask=None,
             normalization_constant: int | None = None,
             threshold: float = 1.0):
    """Rejection fine-tuning loss: supervised CE on correct rollouts only.

    Keeps sequences with reward >= threshold (finite-sample indicator
    1{correct}; in add2p1 exact-match rollouts score 1.1 and others 0.1), and
    returns the negative log-likelihood summed over their tokens divided by
    the constant normalizer C = normalization_constant (default B * T).
    Returns (loss, n_kept); when no rollout is kept the loss is a
    graph-connected zero.
    """
    if not torch.is_tensor(policy_token_log_probs):
        policy_token_log_probs = torch.as_tensor(policy_token_log_probs, dtype=torch.float32)
    if policy_token_log_probs.ndim == 1:
        policy_token_log_probs = policy_token_log_probs.unsqueeze(0)
    B, T = policy_token_log_probs.shape
    rew = torch.as_tensor(rewards, dtype=torch.float32, device=policy_token_log_probs.device)
    if rew.ndim == 2 and rew.shape[1] == 1:
        rew = rew.squeeze(1)
    if rew.ndim != 1 or rew.shape[0] != B:
        raise ValueError("rewards must be (B,) or (B, 1)")
    keep = (rew >= float(threshold)).to(policy_token_log_probs.dtype)  # (B,)
    if mask is None:
        mask_t = torch.ones_like(policy_token_log_probs)
    else:
        mask_t = mask.to(device=policy_token_log_probs.device,
                         dtype=policy_token_log_probs.dtype)
        if mask_t.ndim == 1:
            mask_t = mask_t.unsqueeze(0).expand_as(policy_token_log_probs)
        if mask_t.shape != policy_token_log_probs.shape:
            raise ValueError("mask must have the same shape as policy_token_log_probs")
    kept_mask = keep.unsqueeze(1) * mask_t
    n_kept = int((rew >= float(threshold)).sum().item())
    C = float(normalization_constant) if normalization_constant is not None else float(B * T)
    if C <= 0:
        raise ValueError("normalization_constant must be positive")
    loss = -(policy_token_log_probs * kept_mask).sum() / C
    return loss, n_kept


# --------------------------------------------------------------------------- #
# --check: deterministic numeric / identity tests
# --------------------------------------------------------------------------- #
def check(name: str, fn) -> None:
    try:
        fn()
        print(f"  [PASS] {name}")
    except Exception as exc:  # noqa: BLE001
        FAILS.append((name, exc))
        print(f"  [FAIL] {name}: {exc}")


def test_std_matches_existing() -> None:
    rewards = torch.tensor([[1.1, 0.1, 0.1, 1.1, 0.1, 0.1, 0.1, 1.1],
                            [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
                            [1.1, 1.1, 0.1, 0.1, 1.1, 0.1, 0.1, 0.1]])
    ours = group_normalized_advantages(rewards, eps=1e-8)
    ref = grpo_advantages(rewards, eps=1e-8, normalize_std=True)
    assert torch.allclose(ours, ref, atol=1e-6), (ours, ref)
    flat = rewards.reshape(-1)
    ours_flat = group_normalized_advantages(flat, group_size=8, eps=1e-8)
    assert ours_flat.shape == (3, 8)
    assert torch.allclose(ours_flat, ref, atol=1e-6), (ours_flat, ref)


def test_dr_matches_existing() -> None:
    rewards = torch.tensor([[1.1, 0.1, 0.1, 1.1], [0.1, 0.1, 0.1, 0.1]])
    ours = group_normalized_advantages(rewards, baseline="mean",
                                       advantage_normalizer="none")
    ref = grpo_advantages(rewards, normalize_std=False)
    assert torch.allclose(ours, ref, atol=1e-6), (ours, ref)
    hand = group_normalized_advantages(torch.tensor([[0.0, 2.0, 4.0]]),
                                       advantage_normalizer="none")
    assert torch.allclose(hand, torch.tensor([[-2.0, 0.0, 2.0]])), hand


def test_maxrl_hand_values() -> None:
    # Binary group with mean 0.5 and std 0.5: MaxRL and std normalization agree.
    a = group_normalized_advantages(torch.tensor([[1.0, 1.0, 0.0, 0.0]]),
                                    advantage_normalizer="mean")
    assert torch.allclose(a, torch.tensor([[1.0, 1.0, -1.0, -1.0]]), atol=1e-5), a
    # [1,0,0,0]: mean 0.25, centered [0.75,-0.25,-0.25,-0.25] -> [3,-1,-1,-1].
    b = group_normalized_advantages(torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
                                    advantage_normalizer="mean")
    assert torch.allclose(b, torch.tensor([[3.0, -1.0, -1.0, -1.0]]), atol=1e-4), b
    # Easier group [1,1,1,0] (mean 0.75): correct advantage 0.25/0.75 = 1/3 < 3.
    c = group_normalized_advantages(torch.tensor([[1.0, 1.0, 1.0, 0.0]]),
                                    advantage_normalizer="mean")
    assert abs(float(c[0, 0]) - (1.0 / 3.0)) < 1e-4, c
    assert float(b[0, 0]) > float(c[0, 0]), (b, c)
    # Mean over the group is zero for every normalizer with baseline mean.
    for norm in ("std", "none", "mean"):
        adv = group_normalized_advantages(torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
                                          advantage_normalizer=norm)
        assert abs(float(adv.mean())) < 1e-5, (norm, adv)


def test_degenerate_groups() -> None:
    for norm in ("std", "none", "mean"):
        deg = group_normalized_advantages(torch.tensor([[1.0, 1.0, 1.0],
                                                        [0.0, 0.0, 0.0]]),
                                          advantage_normalizer=norm)
        assert torch.isfinite(deg).all(), (norm, deg)
        assert torch.allclose(deg, torch.zeros_like(deg)), (norm, deg)
        single = group_normalized_advantages(torch.tensor([[5.0], [7.0]]),
                                             advantage_normalizer=norm)
        assert single.shape == (2, 1) and torch.allclose(single, torch.zeros(2, 1)), (norm, single)
    # baseline="none", normalizer="none" is the raw reward weight (RFT weights).
    raw = group_normalized_advantages(torch.tensor([[1.0, 0.0, 1.0]]),
                                      baseline="none", advantage_normalizer="none")
    assert torch.allclose(raw, torch.tensor([[1.0, 0.0, 1.0]])), raw


def test_rft_loss() -> None:
    logp = torch.tensor([[-0.5, -1.0, -1.5], [-0.2, -0.3, -0.4]])
    rewards = torch.tensor([1.1, 0.1])
    loss, n_kept = rft_loss(logp, rewards, normalization_constant=6)
    assert n_kept == 1
    # Only the correct rollout's log-probs count: -( -3.0 ) / 6 = 0.5
    assert abs(float(loss) - 0.5) < 1e-6, loss
    # Both correct: sum of all log-probs / C.
    loss2, n2 = rft_loss(logp, torch.tensor([1.1, 1.1]), normalization_constant=6)
    assert n2 == 2 and abs(float(loss2) - (3.9 / 6.0)) < 1e-6, loss2
    # No correct rollout: zero, finite and differentiable.
    lp = torch.tensor([[-0.5, -1.0, -1.5]], requires_grad=True)
    loss0, n0 = rft_loss(lp, torch.tensor([0.1]))
    assert n0 == 0 and float(loss0.detach()) == 0.0
    loss0.backward()
    assert torch.allclose(lp.grad, torch.zeros_like(lp))


def test_length_normalization() -> None:
    # Two sequences with lengths 3 and 1, losses all 1 on valid tokens.
    per_tok = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
    mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
    seq = token_level_aggregation(per_tok, mask, loss_normalization="sequence")
    const = token_level_aggregation(per_tok, mask, loss_normalization="constant",
                                    normalization_constant=6)
    assert abs(float(seq) - 1.0) < 1e-6, seq
    assert abs(float(const) - (4.0 / 6.0)) < 1e-6, const
    assert float(seq) != float(const), "variable-length sequences must differ"
    # With equal lengths both normalizations coincide (C = B * T).
    eq = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    seq_eq = token_level_aggregation(eq, loss_normalization="sequence")
    const_eq = token_level_aggregation(eq, loss_normalization="constant",
                                       normalization_constant=6)
    assert abs(float(seq_eq) - 3.5) < 1e-6 and abs(float(const_eq) - 3.5) < 1e-6
    # A zero-mask row contributes zero (no NaN) in sequence normalization.
    z = token_level_aggregation(torch.tensor([[2.0, 2.0], [5.0, 5.0]]),
                                mask=torch.tensor([[1.0, 1.0], [0.0, 0.0]]),
                                loss_normalization="sequence")
    assert abs(float(z) - 1.0) < 1e-6, z

    def _expect_raises(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("expected ValueError")

    _expect_raises(lambda: token_level_aggregation(per_tok, loss_normalization="constant"))
    _expect_raises(lambda: token_level_aggregation(per_tok, loss_normalization="constant",
                                                   normalization_constant=0))


def test_on_policy_token_loss() -> None:
    adv = torch.tensor([2.0, -1.0])
    logp = torch.tensor([[-0.5, -1.0], [-0.25, -0.75]])
    per_tok, meta = token_policy_gradient_loss(adv, logp, method="none")
    expected = -adv.unsqueeze(1) * logp
    assert torch.allclose(per_tok, expected), (per_tok, expected)
    assert meta["clip_fraction"] == 0.0
    # Aggregate with sequence normalization: mean(-A*logp) over all 4 tokens.
    loss = token_level_aggregation(per_tok, loss_normalization="sequence")
    assert abs(float(loss) - float(expected.mean())) < 1e-6, loss


def test_token_is_clip_boundaries() -> None:
    # ratio = 2 (log diff = log 2), A = +1 -> min(2, 1.2) = 1.2 -> loss -1.2
    logp = torch.tensor([[math.log(2.0)]])
    old = torch.zeros(1, 1)
    out, meta = token_policy_gradient_loss(torch.tensor([1.0]), logp, method="grpo",
                                           old_log_probs=old, cliprange=0.2)
    assert abs(float(out) - (-1.2)) < 1e-5, out
    assert abs(meta["clip_fraction"] - 1.0) < 1e-6
    # ratio = 2, A = -1 -> min(-2, -1.2) = -2 -> loss 2.0 (no clip on this side)
    out, _ = token_policy_gradient_loss(torch.tensor([-1.0]), logp, method="grpo",
                                        old_log_probs=old, cliprange=0.2)
    assert abs(float(out) - 2.0) < 1e-5, out
    # ratio = 0.5, A = -1 -> min(-0.5, -0.8) = -0.8 -> loss 0.8
    out, _ = token_policy_gradient_loss(torch.tensor([-1.0]), torch.full((1, 1), math.log(0.5)),
                                        method="grpo", old_log_probs=old, cliprange=0.2)
    assert abs(float(out) - 0.8) < 1e-5, out
    # In-range ratio is untouched: ratio 0.9, A = 1 -> loss -0.9
    out, meta = token_policy_gradient_loss(torch.tensor([1.0]), torch.full((1, 1), math.log(0.9)),
                                           method="grpo", old_log_probs=old, cliprange=0.2)
    assert abs(float(out) - (-0.9)) < 1e-5 and meta["clip_fraction"] == 0.0, (out, meta)
    # Must match existing losses.ppo_clip_loss per token.
    for ratio, a in ((2.0, 1.0), (2.0, -1.0), (0.5, -1.0), (0.9, 1.0)):
        lp = torch.tensor([[math.log(ratio)]])
        ours, _ = token_policy_gradient_loss(torch.tensor([a]), lp, method="grpo",
                                             old_log_probs=old, cliprange=0.2)
        ref = ppo_clip_loss(torch.tensor(ratio), torch.tensor(a), clip=0.2)
        assert abs(float(ours) - float(ref)) < 1e-5, (ratio, a, ours, ref)


def test_token_is_vectorized_and_clip_higher() -> None:
    # (B, T) ratios with (B,) advantages broadcast; token-level clipping differs
    # from sequence-level clipping inside one sequence.
    old = torch.zeros(2, 3)
    logp = torch.log(torch.tensor([[1.5, 0.5, 1.0], [1.0, 1.0, 1.0]]))
    adv = torch.tensor([1.0, -1.0])
    out, meta = token_policy_gradient_loss(adv, logp, method="grpo",
                                           old_log_probs=old, cliprange=0.2)
    # row1 A=+1: ratio 1.5 -> clip upper 1.2 -> -1.2; ratio 0.5 -> min(0.5, 0.8)
    # = 0.5 -> -0.5 (lower clip only truncates A<0); ratio 1.0 -> -1.0.
    expected = torch.tensor([[-1.2, -0.5, -1.0], [1.0, 1.0, 1.0]])
    # row2 A=-1, ratio=1 -> surrogate=-1 -> loss +1 per token
    assert torch.allclose(out, expected, atol=1e-5), (out, expected)
    assert abs(meta["clip_fraction"] - (2.0 / 6.0)) < 1e-6, meta
    # Asymmetric clip-higher (low 0.2, high 0.28): ratio 1.3 -> min(1.3, 1.28)=1.28
    lp = torch.tensor([[math.log(1.3)]])
    out, _ = token_policy_gradient_loss(torch.tensor([1.0]), lp, method="grpo",
                                        old_log_probs=torch.zeros(1, 1),
                                        clip_low=0.2, clip_high=0.28)
    assert abs(float(out) - (-1.28)) < 1e-5, out
    ref = grpo_policy_loss(torch.tensor(1.3), torch.tensor(1.0),
                           clip_low=0.2, clip_high=0.28)
    assert abs(float(out) - float(ref)) < 1e-5, (out, ref)


def test_noclip_vs_clip() -> None:
    logp = torch.tensor([[math.log(2.0), math.log(0.5)]])
    old = torch.zeros(1, 2)
    out, _ = token_policy_gradient_loss(torch.tensor([1.0]), logp, method="noclip",
                                        old_log_probs=old)
    # -A * ratio = [-2.0, -0.5]: the 0.5 token is not clipped below 1.0.
    assert torch.allclose(out, torch.tensor([[-2.0, -0.5]]), atol=1e-5), out
    out_clip, _ = token_policy_gradient_loss(torch.tensor([1.0]), logp, method="grpo",
                                             old_log_probs=old, cliprange=0.2)
    assert torch.allclose(out_clip, torch.tensor([[-1.2, -0.5]]), atol=1e-5), out_clip


def test_gspo_sequence_ratio() -> None:
    # Per-token log diff = log(8)/3 on all 3 tokens -> geometric-mean ratio
    # exp(mean(log 8/3, log 8/3, log 8/3)) = exp(log 8 / 3) = 2; clipped to 1.2.
    d = math.log(8.0) / 3.0
    logp = torch.full((1, 3), d)
    old = torch.zeros(1, 3)
    per_tok, meta = token_policy_gradient_loss(torch.tensor([1.0]), logp, method="gspo",
                                               old_log_probs=old, cliprange=0.2)
    # seq ratio = exp(mean(d,d,d)) = exp(log 8 / 3) = 2 -> clipped to 1.2.
    assert abs(meta["seq_ratio_mean"] - 2.0) < 1e-5, meta
    assert torch.allclose(per_tok, torch.full((1, 3), -1.2), atol=1e-5), per_tok
    assert abs(token_level_aggregation(per_tok, loss_normalization="sequence") + 1.2) < 1e-5
    # In-range geometric mean is not clipped: mean log diff log(1.1) -> 1.1.
    logp2 = torch.full((1, 3), math.log(1.1))
    out, meta2 = token_policy_gradient_loss(torch.tensor([1.0]), logp2, method="gspo",
                                            old_log_probs=old, cliprange=0.2)
    assert abs(meta2["seq_ratio_mean"] - 1.1) < 1e-5
    assert torch.allclose(out, torch.full((1, 3), -1.1), atol=1e-5), out


def test_gspo_identity_with_existing_loss() -> None:
    # Fixed length + all-ones mask: GSPO sequence aggregation equals the
    # existing sequence-level losses.grpo_policy_loss on (seq_ratio, adv).
    old = torch.zeros(4, 3)
    diffs = torch.tensor([[0.05, 0.02, -0.01], [0.30, 0.30, 0.30],
                          [-0.05, -0.05, -0.05], [0.01, -0.02, 0.03]])
    logp = diffs.clone().requires_grad_(True)
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5])
    per_tok, _ = token_policy_gradient_loss(adv, logp, method="gspo",
                                            old_log_probs=old, cliprange=0.2)
    ours = token_level_aggregation(per_tok, loss_normalization="sequence")
    with torch.no_grad():
        seq_ratio = torch.exp(diffs.mean(dim=1))
        ref = grpo_policy_loss(seq_ratio, adv, clip_low=0.2, clip_high=0.2)
    assert abs(float(ours.detach()) - float(ref)) < 1e-5, (ours, ref)


def test_gspo_mask_and_stability() -> None:
    # Padded token ignored: log diffs [log 4, 0, garbage], mask [1,1,0]
    # -> mean = (log 4 + 0) / 2 = log 2 -> ratio 2 -> clipped to 1.2.
    logp = torch.tensor([[math.log(4.0), 0.0, 50.0]])
    old = torch.zeros(1, 3)
    mask = torch.tensor([[1.0, 1.0, 0.0]])
    per_tok, meta = token_policy_gradient_loss(torch.tensor([1.0]), logp, method="gspo",
                                               old_log_probs=old, cliprange=0.2,
                                               response_mask=mask)
    assert abs(meta["seq_ratio_mean"] - 2.0) < 1e-5, meta
    assert torch.allclose(per_tok, torch.full((1, 3), -1.2), atol=1e-5), per_tok
    # Huge opposing log diffs cancel before exponentiating (no inf/NaN).
    logp2 = torch.tensor([[100.0, -100.0, 0.0]])
    out2, meta2 = token_policy_gradient_loss(torch.tensor([1.0]), logp2, method="gspo",
                                             old_log_probs=torch.zeros(1, 3), cliprange=0.2)
    assert torch.isfinite(out2).all(), out2
    assert abs(meta2["seq_ratio_mean"] - 1.0) < 1e-6, meta2
    assert torch.allclose(out2, torch.full((1, 3), -1.0), atol=1e-5), out2


def test_offpolicy_ratio_one_identity() -> None:
    logp = torch.tensor([[-0.5, -1.0, -1.5], [-0.2, -0.3, -0.4]])
    old = logp.clone()
    adv = torch.tensor([1.0, -0.5])
    # At ratio == 1 the clipped surrogates equal -A per token; their gradient
    # w.r.t. logp equals the on-policy -A * dlogp gradient.
    lp_none = logp.clone().requires_grad_(True)
    base, _ = token_policy_gradient_loss(adv, lp_none, method="none")
    base.mean().backward()
    expected_value = -adv.unsqueeze(1).expand_as(logp)
    for method in ("noclip", "grpo", "gspo"):
        lp = logp.clone().requires_grad_(True)
        out, meta = token_policy_gradient_loss(adv, lp, method=method,
                                               old_log_probs=old, cliprange=0.2)
        assert torch.allclose(out, expected_value, atol=1e-6), (method, out, expected_value)
        assert meta["clip_fraction"] == 0.0, (method, meta)
        out.mean().backward()
        assert torch.allclose(lp.grad, lp_none.grad, atol=1e-6), (method, lp.grad, lp_none.grad)
        wrapper = off_policy_clipped_loss(logp, old, adv, cliprange=0.2, method=method)
        assert torch.allclose(wrapper, out.detach(), atol=1e-6), (method, wrapper, out)


def test_autograd_gradient_identity() -> None:
    # For an unclipped token-level ratio, dL/dlogp = -A * ratio exactly.
    logp = torch.tensor([[0.1, -0.2]], requires_grad=True)
    old = torch.zeros(1, 2)
    adv = torch.tensor([1.5])
    per_tok = off_policy_clipped_loss(logp, old, adv, cliprange=0.2, method="grpo")
    loss = token_level_aggregation(per_tok, loss_normalization="sequence")
    loss.backward()
    ratio = torch.exp(logp.detach() - old)
    expected = -adv.unsqueeze(1) * ratio / 2.0  # mean over T tokens (B=1)
    assert torch.allclose(logp.grad, expected, atol=1e-6), (logp.grad, expected)
    # Aggregation is linear and differentiable.
    a = torch.tensor([[1.0, 2.0]], requires_grad=True)
    token_level_aggregation(a, mask=torch.tensor([[1.0, 0.0]]),
                            loss_normalization="constant",
                            normalization_constant=2).backward()
    assert torch.allclose(a.grad, torch.tensor([[0.5, 0.0]])), a.grad


def test_dpo_helpers_unchanged() -> None:
    # Sanity: the DPO helpers (reused by closed_book.py) still behave.
    z = torch.zeros(3)
    loss, margin = dpo_loss(z, z, z, z, beta=0.1)
    assert abs(float(loss) - math.log(2.0)) < 1e-6
    assert torch.allclose(margin, torch.zeros(3))


CHECKS = [
    ("standard GRPO advantages match losses.grpo_advantages", test_std_matches_existing),
    ("Dr. GRPO advantages match losses.grpo_advantages(normalize_std=False)", test_dr_matches_existing),
    ("MaxRL advantages: (r - mean)/(mean + eps), difficulty reweighting", test_maxrl_hand_values),
    ("degenerate groups (identical rewards, G=1, all-zero) -> zeros", test_degenerate_groups),
    ("RFT loss keeps only correct rollouts (supervised CE, constant normalizer)", test_rft_loss),
    ("length normalization: sequence vs constant, masks, errors", test_length_normalization),
    ("on-policy token loss = -A * logp", test_on_policy_token_loss),
    ("token-level IS + clip boundaries match losses.ppo_clip_loss", test_token_is_clip_boundaries),
    ("token-level IS vectorized broadcast + asymmetric clip-higher", test_token_is_vectorized_and_clip_higher),
    ("noclip vs clipped token-level reweighting", test_noclip_vs_clip),
    ("GSPO geometric-mean sequence ratio + clip", test_gspo_sequence_ratio),
    ("GSPO aggregation equals losses.grpo_policy_loss on fixed length", test_gspo_identity_with_existing_loss),
    ("GSPO response mask + numerical stability at extreme log diffs", test_gspo_mask_and_stability),
    ("off-policy ratio=1 reduces to on-policy for every method", test_offpolicy_ratio_one_identity),
    ("autograd gradient identity for token-level IS loss", test_autograd_gradient_identity),
    ("DPO helpers unchanged (zero margin = log 2)", test_dpo_helpers_unchanged),
]


def run_check() -> int:
    t0 = time.time()
    print("P2 RL variants self-check")
    for name, fn in CHECKS:
        check(name, fn)
    elapsed = time.time() - t0
    total = len(CHECKS)
    passed = total - len(FAILS)
    print(f"\n{passed}/{total} checks passed in {elapsed:.1f}s")
    if FAILS:
        print(f"{len(FAILS)} check(s) FAILED")
        return 1
    print("All checks PASS")
    return 0


# --------------------------------------------------------------------------- #
# --demo: synthetic rollout table + short tiny add2p1 comparison
# --------------------------------------------------------------------------- #
def _synthetic_rollouts():
    """Fixed 3 prompts x 4 rollouts: rewards, old log-probs and log-ratios."""
    rewards = torch.tensor([
        [1.1, 0.1, 0.1, 0.1],
        [1.1, 1.1, 0.1, 0.1],
        [1.1, 0.1, 0.1, 0.1],
    ], dtype=torch.float32)  # (M=3, G=4), 12 rollouts
    # Per-row token log-ratios (new - old) chosen to trigger both clip sides.
    patterns = torch.tensor([
        [0.30, 0.25, 0.20],    # token ratios 1.35/1.28/1.22; GSPO ratio ~1.28
        [-0.30, -0.25, -0.20],  # token ratios 0.74/0.78/0.82; GSPO ratio ~0.78
        [0.25, -0.25, 0.00],    # token-level out of bounds both sides; GSPO 1.0
        [0.02, -0.01, 0.00],    # inside bounds
    ], dtype=torch.float32)
    N, T = rewards.numel(), 3
    log_diff = patterns[torch.arange(N) % 4]
    old = -torch.linspace(0.6, 1.4, N).unsqueeze(1).repeat(1, T)
    policy = old + log_diff
    return rewards, old, policy


def synthetic_table() -> None:
    rewards, old, policy = _synthetic_rollouts()
    N, T = policy.shape
    C = N * T
    groups = rewards.numel() // rewards.shape[1]
    adv_grpo = group_normalized_advantages(rewards, advantage_normalizer="std").reshape(-1)
    adv_dr = group_normalized_advantages(rewards, advantage_normalizer="none").reshape(-1)
    adv_max = group_normalized_advantages(rewards, advantage_normalizer="mean").reshape(-1)
    adv_rft = group_normalized_advantages(rewards, baseline="none",
                                          advantage_normalizer="none").reshape(-1)

    rows = []
    # GRPO constant: std-normalized advantages, on-policy token loss, constant norm.
    pt, meta = token_policy_gradient_loss(adv_grpo, policy, method="none")
    loss = token_level_aggregation(pt, loss_normalization="constant", normalization_constant=C)
    rows.append(("grpo_constant", float(adv_grpo.mean()), float(loss), 0.0))
    pt, meta = token_policy_gradient_loss(adv_dr, policy, method="none")
    loss = token_level_aggregation(pt, loss_normalization="constant", normalization_constant=C)
    rows.append(("drgrpo", float(adv_dr.mean()), float(loss), 0.0))
    loss_rft, n_kept = rft_loss(policy, rewards.reshape(-1), normalization_constant=C)
    rows.append(("rft", float(adv_rft.mean()), float(loss_rft), 0.0))
    pt, meta = token_policy_gradient_loss(adv_max, policy, method="none")
    loss = token_level_aggregation(pt, loss_normalization="constant", normalization_constant=C)
    rows.append(("maxrl", float(adv_max.mean()), float(loss), 0.0))
    pt, meta = token_policy_gradient_loss(adv_grpo, policy, method="grpo",
                                          old_log_probs=old, cliprange=0.2)
    loss = token_level_aggregation(pt, loss_normalization="sequence")
    rows.append(("offpolicy_token_clip", float(adv_grpo.mean()), float(loss),
                 meta["clip_fraction"]))
    pt, meta = token_policy_gradient_loss(adv_grpo, policy, method="gspo",
                                          old_log_probs=old, cliprange=0.2)
    loss = token_level_aggregation(pt, loss_normalization="sequence")
    rows.append(("gspo", float(adv_grpo.mean()), float(loss), meta["clip_fraction"]))

    print(f"Synthetic rollouts: {groups} prompts x 4 samples = {N} rollouts, T={T}, "
          f"C={C}; rewards in {{0.1, 1.1}}")
    print(f"  (rft keeps {n_kept}/{N} correct rollouts; cliprange=0.2)")
    print(f"  {'variant':<20} {'mean_adv':>10} {'mean_loss':>10} {'clip_frac':>10}")
    for name, a, l, c in rows:
        print(f"  {name:<20} {a:>10.3f} {l:>10.4f} {c:>10.3f}")


def quick_sft(seed: int, device: torch.device, preset: str = "smoke",
              steps: int = 400) -> TinyLM:
    """Reproduce train.py --stage sft (smoke) in memory; returns the SFT model."""
    p = train.PRESETS[preset]
    train.seed_everything(seed)
    splits = make_splits(seed)
    model = TinyLM(train.model_config(p)).to(device).float()
    prompt_tr, ans_tr = train.example_tensors(splits.sft_train, device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.95),
                            weight_decay=0.01)
    gen = torch.Generator().manual_seed(seed + 101)
    n = prompt_tr.shape[0]
    model.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (32,), generator=gen).to(device)
        tok = completion_token_logprobs(model, prompt_tr[idx], ans_tr[idx])
        loss = -tok.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    return model


# Variant table for the tiny comparison.  Every variant takes exactly the same
# number of optimizer updates (--steps): on-policy variants take 1 update per
# rollout batch, off-policy variants (offpolicy_token_clip / gspo) reuse each
# rollout batch for 2 updates.
VARIANTS = {
    "grpo_constant": {"baseline": "mean", "normalizer": "std", "loss_norm": "constant",
                      "method": "none", "inner": 1, "rft": False},
    "drgrpo": {"baseline": "mean", "normalizer": "none", "loss_norm": "constant",
               "method": "none", "inner": 1, "rft": False},
    "rft": {"baseline": "none", "normalizer": "none", "loss_norm": "constant",
            "method": "none", "inner": 1, "rft": True},
    "maxrl": {"baseline": "mean", "normalizer": "mean", "loss_norm": "constant",
              "method": "none", "inner": 1, "rft": False},
    "offpolicy_token_clip": {"baseline": "mean", "normalizer": "std",
                             "loss_norm": "sequence", "method": "grpo",
                             "inner": 2, "rft": False},
    "gspo": {"baseline": "mean", "normalizer": "std", "loss_norm": "sequence",
             "method": "gspo", "inner": 2, "rft": False},
}

VARIANT_ORDER = ["grpo_constant", "drgrpo", "rft", "maxrl",
                 "offpolicy_token_clip", "gspo"]


def train_variant(name: str, spec: dict, init_model: TinyLM, ref_model: TinyLM,
                  splits, device: torch.device, args) -> dict:
    """Run one variant for args.steps optimizer updates from the SFT init."""
    cfg = init_model.cfg
    policy = TinyLM(cfg).to(device).float()
    policy.load_state_dict({k: v.detach().clone() for k, v in init_model.state_dict().items()})
    policy.train()

    prompt_tr, ans_tr, _ = train.pair_tensors(splits.pref_train, device)
    prompt_va, ans_va, _ = train.pair_tensors(splits.pref_val, device)
    n_prompts = prompt_tr.shape[0]
    N = args.batch_prompts * args.group_size
    C = N * ANSWER_LEN

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.0)
    gen = torch.Generator().manual_seed(args.seed + 303)
    t0 = time.time()
    updates = 0
    rollouts = 0
    clip_fracs = []
    kept_fracs = []
    train_rewards = []
    while updates < args.steps:
        idx = torch.randint(0, n_prompts, (args.batch_prompts,), generator=gen).to(device)
        prompt_b = prompt_tr[idx].repeat_interleave(args.group_size, dim=0)
        ans_b = ans_tr[idx].repeat_interleave(args.group_size, dim=0)
        comp = sample_completions(policy, prompt_b, ANSWER_LEN, gen,
                                  temperature=args.temperature)
        rewards = verifiable_reward(comp, ans_b)  # (N,)
        rollouts += 1
        train_rewards.append(float(rewards.mean().item()))
        with torch.no_grad():
            old_tok = completion_token_logprobs(policy, prompt_b, comp)
            ref_tok = completion_token_logprobs(ref_model, prompt_b, comp)
        adv = group_normalized_advantages(
            rewards, group_size=args.group_size, baseline=spec["baseline"],
            advantage_normalizer=spec["normalizer"]).reshape(-1)

        n_inner = min(spec["inner"], args.steps - updates)
        for _ in range(n_inner):
            tok_logp = completion_token_logprobs(policy, prompt_b, comp)
            if spec["rft"]:
                loss, n_kept = rft_loss(tok_logp, rewards, normalization_constant=C)
                kept_fracs.append(n_kept / float(N))
            else:
                per_tok, meta = token_policy_gradient_loss(
                    adv, tok_logp, method=spec["method"], old_log_probs=old_tok,
                    cliprange=args.clip)
                loss = token_level_aggregation(
                    per_tok, loss_normalization=spec["loss_norm"],
                    normalization_constant=C)
                kl = kl_penalty_k3(tok_logp, ref_tok).mean()
                loss = loss + args.kl_beta * kl
                clip_fracs.append(meta["clip_fraction"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            updates += 1
    elapsed = time.time() - t0
    ev = train.evaluate_grpo(policy, prompt_va, ans_va,
                             eval_group_size=args.eval_group_size,
                             temperature=args.temperature, seed=args.seed + 999)
    return {
        "variant": name, "time_s": elapsed, "rollout_batches": rollouts,
        "updates": updates, "val_acc": ev["val_acc"], "val_reward": ev["val_reward"],
        "val_sampled_acc": ev["val_sampled_acc"],
        "train_reward_mean": float(sum(train_rewards) / max(1, len(train_rewards))),
        "clip_frac": float(sum(clip_fracs) / len(clip_fracs)) if clip_fracs else 0.0,
        "kept_frac": float(sum(kept_fracs) / len(kept_fracs)) if kept_fracs else 0.0,
    }


def run_demo(args) -> int:
    t0 = time.time()
    device = train.pick_device(args.device)
    print(f"P2 RL variants demo (task={TASK_NAME}, device={device}, seed={args.seed})")
    print()
    synthetic_table()
    print()

    # 1) Self-contained SFT init (same procedure as train.py --stage sft smoke).
    t_sft = time.time()
    init_model = quick_sft(args.seed, device, preset="smoke", steps=args.sft_steps)
    init_model.eval()
    ref_model = TinyLM(init_model.cfg).to(device).float()
    ref_model.load_state_dict({k: v.detach().clone() for k, v in init_model.state_dict().items()})
    for prm in ref_model.parameters():
        prm.requires_grad_(False)
    ref_model.eval()
    sft_time = time.time() - t_sft

    train.seed_everything(args.seed)
    splits = make_splits(args.seed)
    prompt_va, ans_va, _ = train.pair_tensors(splits.pref_val, device)
    start = train.evaluate_grpo(init_model, prompt_va, ans_va,
                                eval_group_size=args.eval_group_size,
                                temperature=args.temperature, seed=args.seed + 999)
    print(f"Tiny add2p1 comparison: SFT init {args.sft_steps} steps "
          f"({sft_time:.1f}s), val_em {start['val_acc']:.3f}, "
          f"sampled reward {start['val_reward']:.3f}, sampled_acc {start['val_sampled_acc']:.3f}")
    print(f"  lr={args.lr:g}, steps(updates)={args.steps}, batch_prompts={args.batch_prompts}, "
          f"G={args.group_size}, KL beta={args.kl_beta:g}, clip={args.clip:g}, "
          f"temp={args.temperature:g}; on-policy = 1 update/rollout batch, "
          f"off-policy = 2 updates/rollout batch")
    print(f"  {'variant':<20} {'val_em':>7} {'d_em':>7} {'reward':>7} {'d_rew':>7} "
          f"{'samp_acc':>8} {'clip_fr':>7} {'roll':>5} {'time_s':>6}")
    results = []
    for name in VARIANT_ORDER:
        spec = VARIANTS[name]
        res = train_variant(name, spec, init_model, ref_model, splits, device, args)
        results.append(res)
        print(f"  {name:<20} {res['val_acc']:>7.3f} {res['val_acc'] - start['val_acc']:>+7.3f} "
              f"{res['val_reward']:>7.3f} {res['val_reward'] - start['val_reward']:>+7.3f} "
              f"{res['val_sampled_acc']:>8.3f} {res['clip_frac']:>7.3f} "
              f"{res['rollout_batches']:>5d} {res['time_s']:>6.1f}")
    total = time.time() - t0
    print()
    print(f"demo total time {total:.1f}s (CPU target <= 60s; single seed, short run, "
          "not a benchmark)")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="RL variants for the P2 tiny post-training project: "
                    "Dr. GRPO / RFT / MaxRL / off-policy token IS + clip / GSPO.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true",
                      help="run deterministic numeric/identity checks")
    mode.add_argument("--demo", action="store_true",
                      help="synthetic rollout table + short tiny add2p1 comparison")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto (mps > cuda > cpu) | cpu | cuda | mps")
    ap.add_argument("--steps", type=int, default=60,
                    help="demo: optimizer updates per variant (default 60)")
    ap.add_argument("--sft_steps", type=int, default=400,
                    help="demo: SFT cold-start steps in memory (default 400)")
    ap.add_argument("--batch_prompts", type=int, default=16,
                    help="demo: prompts per rollout batch (default 16)")
    ap.add_argument("--group_size", type=int, default=8,
                    help="demo: rollouts per prompt (default 8)")
    ap.add_argument("--lr", type=float, default=1e-3,
                    help="demo: optimizer learning rate for all variants (default 1e-3)")
    ap.add_argument("--kl_beta", type=float, default=0.01,
                    help="demo: KL coefficient for policy-gradient variants (default 0.01)")
    ap.add_argument("--clip", type=float, default=0.2,
                    help="demo: token-level / GSPO clip range (default 0.2)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--eval_group_size", type=int, default=8,
                    help="demo: samples per validation prompt (default 8)")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    if args.check:
        return run_check()
    return run_demo(args)


if __name__ == "__main__":
    sys.exit(main())

"""Self-check for the Month 04 post-training scaffold.

Run:
    python selfcheck.py

Exit codes: 0 = all checks pass, 1 = at least one check failed.
"""
from __future__ import annotations

import sys

import numpy as np

from losses import (
    dpo_loss,
    dpo_loss_grad_margin,
    grpo_advantages,
    grpo_kl_penalty,
    grpo_policy_loss,
    ppo_clip_loss,
)

FAILS = []


def check(name: str, fn) -> None:
    try:
        fn()
        print(f"  [PASS] {name}")
    except Exception as exc:  # noqa: BLE001
        FAILS.append((name, exc))
        print(f"  [FAIL] {name}: {exc}")


def test_dpo_zero_margin() -> None:
    loss, margin = dpo_loss(0.0, 0.0, 0.0, 0.0, beta=0.1)
    assert abs(margin) < 1e-12
    assert abs(loss - np.log(2.0)) < 1e-12, loss


def test_dpo_monotone() -> None:
    margins = np.linspace(-2, 4, 13)
    losses = [dpo_loss(m, 0.0, 0.0, 0.0)[0] for m in margins]
    assert all(b < a for a, b in zip(losses, losses[1:])), losses


def test_dpo_gradient_finite_difference() -> None:
    beta = 0.1
    for m in [-1.0, 0.0, 1.0, 2.0]:
        eps = 1e-6
        loss_p, _ = dpo_loss(m + eps, 0.0, 0.0, 0.0, beta=beta)
        loss_m, _ = dpo_loss(m - eps, 0.0, 0.0, 0.0, beta=beta)
        numeric = (loss_p - loss_m) / (2 * eps)
        analytic = float(dpo_loss_grad_margin(m, beta=beta))
        assert abs(numeric - analytic) < 1e-6, (m, numeric, analytic)


def test_grpo_advantage_properties() -> None:
    rewards = np.array([1.0, 2.0, 3.0, 4.0])
    adv = grpo_advantages(rewards)
    assert abs(float(adv.mean())) < 1e-6
    assert abs(float(adv.std()) - 1.0) < 1e-6, adv.std()


def test_grpo_group_reshape() -> None:
    rewards = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=float)
    adv = grpo_advantages(rewards, group_size=4)
    assert adv.shape == (2, 4)
    assert np.allclose(adv.mean(axis=1), 0.0, atol=1e-6)


def test_grpo_single_member_group() -> None:
    adv = grpo_advantages(np.array([[5.0], [7.0]]))
    assert adv.shape == (2, 1)
    assert np.allclose(adv, 0.0)


def test_ppo_clip() -> None:
    # ratio=2, A=+1: min(2, 1.2)=1.2 -> loss -1.2
    assert abs(ppo_clip_loss(2.0, 1.0, clip=0.2) + 1.2) < 1e-12
    # ratio=2, A=-1: min(-2, -1.2)=-2 -> loss 2
    assert abs(ppo_clip_loss(2.0, -1.0, clip=0.2) - 2.0) < 1e-12


def test_kl_penalty_zero() -> None:
    assert abs(grpo_kl_penalty(np.array([0.1, 0.2]), np.array([0.1, 0.2]))) < 1e-12


def test_policy_loss_shape_check() -> None:
    try:
        grpo_policy_loss(np.zeros((2, 3)), np.zeros((3, 2)))
    except ValueError:
        return
    raise AssertionError("shape mismatch should raise ValueError")


def main() -> int:
    print("Month 04 post-training self-check")
    check("DPO at zero margin = log(2)", test_dpo_zero_margin)
    check("DPO loss decreases with margin", test_dpo_monotone)
    check("DPO gradient matches finite difference", test_dpo_gradient_finite_difference)
    check("GRPO advantages: mean 0, std 1", test_grpo_advantage_properties)
    check("GRPO group reshape", test_grpo_group_reshape)
    check("GRPO single-member group is zero", test_grpo_single_member_group)
    check("PPO clipped loss", test_ppo_clip)
    check("KL penalty is zero at identity", test_kl_penalty_zero)
    check("policy-loss shape check", test_policy_loss_shape_check)
    if FAILS:
        print(f"\n{len(FAILS)} check(s) FAILED")
        return 1
    print("\nAll checks PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

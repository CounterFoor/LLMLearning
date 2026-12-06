"""Tiny, CPU-seconds post-training demos.

1. DPO loss + gradient on a grid of margins (no training loop needed).
2. GRPO on a 2-context, 3-action bandit: group-relative advantages should
   solve it in a few hundred steps.

Run:
    python toy_demo.py
"""
from __future__ import annotations

import numpy as np

from losses import dpo_loss, dpo_loss_grad_margin, grpo_advantages, grpo_policy_loss


def softmax_rows(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def run_grpo(steps: int = 300, group_size: int = 16, lr: float = 0.5, seed: int = 0):
    """REINFORCE/GRPO with a group-mean baseline on a deterministic bandit.

    Contexts c=0,1; actions a=0,1,2; reward 1 iff a == c (so context 1's best
    action is 1, context 2's is 2; the third action is always wrong).
    """
    rng = np.random.default_rng(seed)
    n_contexts, n_actions = 2, 3
    correct = np.array([0, 1])
    logits = np.zeros((n_contexts, n_actions))
    acc_history = []

    for _ in range(steps):
        probs = softmax_rows(logits)  # (C, A)
        actions = np.zeros((n_contexts, group_size), dtype=int)
        for c in range(n_contexts):
            actions[c] = rng.choice(n_actions, size=group_size, p=probs[c])
        rewards = (actions == correct[:, None]).astype(np.float64)
        adv = grpo_advantages(rewards)  # (C, G)

        grad = np.zeros_like(logits)
        for c in range(n_contexts):
            for g in range(group_size):
                onehot = np.zeros(n_actions)
                onehot[actions[c, g]] = 1.0
                # d(-log p_a)/d logits = p - onehot
                grad[c] += (probs[c] - onehot) * adv[c, g]
        grad /= n_contexts * group_size
        logits -= lr * grad

        acc_history.append(float(np.mean(probs.argmax(axis=1) == correct)))

    final_probs = softmax_rows(logits)
    final_acc = float(np.mean(final_probs.argmax(axis=1) == correct))
    return logits, final_probs, final_acc, acc_history


def main() -> int:
    print("=" * 64)
    print("1) DPO loss as a function of margin (beta=0.1)")
    print("=" * 64)
    print(f"{'margin':>7s} {'loss':>10s} {'d loss/d margin':>17s}")
    for m in [-1.0, 0.0, 1.0, 2.0, 4.0]:
        loss, _ = dpo_loss(m, 0.0, 0.0, 0.0, beta=0.1)
        grad = dpo_loss_grad_margin(m, beta=0.1)
        print(f"{m:7.1f} {loss:10.4f} {grad:17.6f}")
    print("Note: at margin=0 loss=log(2) ~= 0.6931; larger margin -> lower loss.")

    print()
    print("=" * 64)
    print("2) GRPO advantages on one group of rewards")
    print("=" * 64)
    rewards = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    adv = grpo_advantages(rewards)
    print("rewards   :", rewards)
    print("advantages:", np.round(adv, 4), " sum=", round(float(adv.sum()), 6))

    print()
    print("=" * 64)
    print("3) GRPO on a 2-context / 3-action bandit")
    print("=" * 64)
    logits, probs, final_acc, hist = run_grpo()
    print("final logits:\n", np.round(logits, 3))
    print("final action probabilities:\n", np.round(probs, 3))
    print(f"accuracy: first 20 steps={np.mean(hist[:20]):.2f}  "
          f"last 20 steps={np.mean(hist[-20:]):.2f}")
    print("PASS" if final_acc == 1.0 else "FAIL: GRPO did not solve the toy bandit")
    return 0 if final_acc == 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

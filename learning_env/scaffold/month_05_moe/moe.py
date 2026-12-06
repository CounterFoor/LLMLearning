"""Month 05 scaffold: a tiny Mixture-of-Experts layer and load-balancing tools.

Pure NumPy. The point is to make the routing / balancing / communication
mechanics observable, not to reproduce DeepSeek-V3 at scale.

Simplifications (read README before quoting this as "how DeepSeek does it"):
- Experts are 2-layer ReLU MLPs.
- Gating is softmax over all experts, then top-k renormalised.
- Shared experts are always applied (DeepSeekMoE style), default 1.
- The aux-loss-free bias update follows the DeepSeek-V3 idea: nudge a routing
  bias up for overloaded experts and down for underloaded ones, instead of
  adding a load-balancing term to the loss.
"""
from __future__ import annotations

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def relu(x):
    return np.maximum(0.0, x)


# --------------------------------------------------------------------------- #
# Routing
# --------------------------------------------------------------------------- #
def top_k_gating(x, W_gate, k: int = 2, bias=None, temperature: float = 1.0):
    """Route tokens to top-k experts.

    x      : (T, d_model)
    W_gate : (d_model, n_experts)
    bias   : optional (n_experts,) added to router logits (aux-loss-free)
    Returns (gates (T,k), indices (T,k), full_probs (T,n_experts)).
    """
    T = x.shape[0]
    n_experts = W_gate.shape[1]
    if not 1 <= k <= n_experts:
        raise ValueError("k must be in [1, n_experts]")
    logits = (x @ W_gate) / temperature
    if bias is not None:
        logits = logits + bias.reshape(1, -1)
    probs = softmax(logits, axis=-1)

    # Deterministic top-k: sort by (-prob, expert index).
    order = np.argsort(-probs, axis=1, kind="stable")
    idx = order[:, :k]
    top = np.take_along_axis(probs, idx, axis=1)
    gates = top / np.sum(top, axis=1, keepdims=True)
    return gates, idx, probs


def expert_utilization(indices, n_experts: int) -> np.ndarray:
    """Fraction of token->expert assignments received by each expert.

    Sums to 1 across experts because every token contributes exactly k
    assignments (k = indices.shape[1]).
    """
    counts = np.bincount(indices.reshape(-1), minlength=n_experts)
    total = counts.sum()
    return counts / total if total else counts.astype(float)


def expert_counts(indices, n_experts: int) -> np.ndarray:
    return np.bincount(indices.reshape(-1), minlength=n_experts)


def aux_load_balance_loss(probs, indices, n_experts: int) -> float:
    """Switch-Transformer-style auxiliary loss: n_experts * sum(f_i * p_i).

    f_i = fraction of tokens whose TOP-1 expert is i (hard assignment)
    p_i = mean router probability of expert i (soft assignment)

    Uniform routing gives exactly 1.0; a single hot expert drives it toward
    n_experts. Lower is better. This is the *auxiliary-loss* approach; it
    competes with the language-model gradient.
    """
    top1 = indices[:, 0]
    f = np.bincount(top1, minlength=n_experts).astype(float) / len(top1)
    p = probs.mean(axis=0)
    return float(n_experts * np.sum(f * p))


def aux_loss_free_bias_update(bias, counts, gamma: float = 0.001):
    """Nudge routing biases without touching the loss.

    The bias is added to the router score, so to *reduce* an expert's traffic
    the bias must go down:
        overloaded  (count > mean): bias -= gamma
        underloaded (count < mean): bias += gamma
    This is the direction used in the DeepSeek-V3 aux-loss-free scheme; confirm
    against the paper's equation in the Month 05 exercise.
    """
    counts = np.asarray(counts, dtype=float)
    mean = counts.mean()
    new_bias = np.asarray(bias, dtype=float).copy()
    new_bias[counts > mean] -= gamma
    new_bias[counts < mean] += gamma
    return new_bias


# --------------------------------------------------------------------------- #
# Expert / layer
# --------------------------------------------------------------------------- #
class Expert:
    def __init__(self, d_model: int, d_ff: int, rng):
        self.W1 = rng.normal(0.0, 1.0 / np.sqrt(d_model), (d_model, d_ff))
        self.b1 = np.zeros((1, d_ff))
        self.W2 = rng.normal(0.0, 1.0 / np.sqrt(d_ff), (d_ff, d_model))
        self.b2 = np.zeros((1, d_model))

    def __call__(self, x):
        return relu(x @ self.W1 + self.b1) @ self.W2 + self.b2


class MoELayer:
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_experts: int = 4,
        top_k: int = 2,
        n_shared: int = 1,
        seed: int = 0,
    ):
        rng = np.random.default_rng(seed)
        self.d_model = d_model
        self.n_experts = n_experts
        self.top_k = top_k
        self.W_gate = rng.normal(0.0, 0.1, (d_model, n_experts))
        self.experts = [Expert(d_model, d_ff, rng) for _ in range(n_experts)]
        self.shared = [Expert(d_model, d_ff, rng) for _ in range(n_shared)]

    def forward(self, x):
        """x: (T, d_model). Returns (out, stats)."""
        gates, idx, probs = top_k_gating(x, self.W_gate, self.top_k)
        out = np.zeros_like(x)
        for t in range(x.shape[0]):
            for j in range(self.top_k):
                out[t] += gates[t, j] * self.experts[idx[t, j]](x[t : t + 1])[0]
        for shared in self.shared:
            out += shared(x)
        stats = {
            "gates": gates,
            "indices": idx,
            "probs": probs,
            "counts": expert_counts(idx, self.n_experts),
            "utilization": expert_utilization(idx, self.n_experts),
            "aux_loss": aux_load_balance_loss(probs, idx, self.n_experts),
        }
        return out, stats

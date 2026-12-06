"""Observe MoE routing, aux-loss-free balancing, and all-to-all cost.

Run:
    python demo.py
"""
from __future__ import annotations

import numpy as np

from comm_cost import ep_communication_summary, imbalance_factor
from moe import (
    MoELayer,
    aux_load_balance_loss,
    aux_loss_free_bias_update,
    expert_counts,
    top_k_gating,
)


def simulate_balancing(steps: int = 300, gamma: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    T, d, E, k = 512, 64, 4, 2
    x = rng.normal(size=(T, d))
    W = rng.normal(0.0, 0.2, (d, E))

    # A deliberately skewed starting router bias: experts 0 and 1 dominate.
    bias = np.array([5.0, 3.0, 0.0, 0.0])
    _, idx0, probs0 = top_k_gating(x, W, k=k, bias=bias)
    counts0 = expert_counts(idx0, E)
    aux0 = aux_load_balance_loss(probs0, idx0, E)

    for _ in range(steps):
        _, idx, _ = top_k_gating(x, W, k=k, bias=bias)
        counts = expert_counts(idx, E)
        bias = aux_loss_free_bias_update(bias, counts, gamma=gamma)

    _, idx1, probs1 = top_k_gating(x, W, k=k, bias=bias)
    counts1 = expert_counts(idx1, E)
    aux1 = aux_load_balance_loss(probs1, idx1, E)
    return counts0, counts1, aux0, aux1, bias


def main() -> None:
    print("=" * 68)
    print("1) A tiny MoE layer: shapes, utilization, aux loss")
    print("=" * 68)
    rng = np.random.default_rng(1)
    T, d_model, d_ff, E, k = 64, 32, 64, 4, 2
    x = rng.normal(size=(T, d_model))
    layer = MoELayer(d_model, d_ff, n_experts=E, top_k=k, n_shared=1, seed=0)
    out, stats = layer.forward(x)
    print(f"input {x.shape} -> output {out.shape}")
    print("expert counts:", stats["counts"])
    print("utilization   :", np.round(stats["utilization"], 4))
    print(f"aux load-balance loss: {stats['aux_loss']:.4f} (uniform routing ~= 1.0)")

    print()
    print("=" * 68)
    print("2) Aux-loss-free bias update under a deliberately skewed router")
    print("=" * 68)
    counts0, counts1, aux0, aux1, bias, *_ = simulate_balancing()
    print("initial counts:", counts0, f"imbalance={imbalance_factor(counts0):.2f}x")
    print("final counts  :", counts1, f"imbalance={imbalance_factor(counts1):.2f}x")
    print(f"aux loss: {aux0:.4f} -> {aux1:.4f}")
    print("final bias:", np.round(bias, 3))
    print("The bias is a routing-only knob: it does not add a gradient term to the loss.")

    print()
    print("=" * 68)
    print("3) All-to-all traffic for one MoE layer (tokens=8192, hidden=4096, top-2)")
    print("=" * 68)
    for bw in (100, 400, 900):
        s = ep_communication_summary(
            tokens=8192, hidden=4096, top_k=2, world_size=8,
            bandwidth_gbps=bw, dtype_bytes=2,
        )
        print(
            f"{bw:4d} Gbps: {s['all_to_all_mib']:.0f} MiB  "
            f"ideal {s['ideal_ms_at_bandwidth']:.2f} ms  "
            f"(avg local-expert fraction {s['avg_local_expert_fraction']:.2f})"
        )


if __name__ == "__main__":
    main()

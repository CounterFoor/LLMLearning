"""Back-of-the-envelope all-to-all cost for expert parallelism.

The numbers are lower bounds: they ignore protocol overhead, routing
imbalance, and the fact that each token's top-k experts may live on different
ranks. Use them to build intuition, not to predict a cluster.
"""
from __future__ import annotations

import numpy as np


def dispatch_bytes(tokens: int, hidden: int, top_k: int, dtype_bytes: int = 2) -> int:
    """Bytes sent from the token's home rank to its selected experts."""
    return tokens * top_k * hidden * dtype_bytes


def all_to_all_bytes(
    tokens: int, hidden: int, top_k: int, dtype_bytes: int = 2, combine: bool = True
) -> int:
    """Dispatch + combine traffic. Combine sends expert outputs back."""
    total = dispatch_bytes(tokens, hidden, top_k, dtype_bytes)
    return total * (2 if combine else 1)


def transfer_time_ms(total_bytes: int, bandwidth_gbps: float) -> float:
    """Ideal transfer time in milliseconds (1 Gbps = 1e9 bits/s)."""
    return total_bytes * 8.0 / (bandwidth_gbps * 1e9) * 1000.0


def imbalance_factor(counts) -> float:
    """max(counts) / mean(counts); 1.0 is perfectly balanced."""
    c = np.asarray(counts, dtype=float)
    mean = c.mean()
    return float(c.max() / mean) if mean > 0 else float("inf")


def ep_communication_summary(
    tokens: int,
    hidden: int,
    top_k: int,
    world_size: int,
    bandwidth_gbps: float,
    dtype_bytes: int = 2,
) -> dict:
    """Very rough EP budget for one MoE layer forward pass.

    In expert parallelism every rank holds n_experts / world_size experts.
    A token is sent to top_k experts; on average top_k / world_size of them are
    local (ignoring routing skew). The all-to-all still has to move the token
    activation across ranks, so the formula below uses the full dispatch volume
    as a worst-case upper bound and notes the local fraction.
    """
    total = all_to_all_bytes(tokens, hidden, top_k, dtype_bytes)
    return {
        "all_to_all_bytes": total,
        "all_to_all_mib": total / 1024 ** 2,
        "ideal_ms_at_bandwidth": transfer_time_ms(total, bandwidth_gbps),
        "world_size": world_size,
        "avg_local_expert_fraction": min(1.0, top_k / world_size),
    }

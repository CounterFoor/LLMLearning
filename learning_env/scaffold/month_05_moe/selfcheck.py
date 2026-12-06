"""Self-check for the Month 05 MoE scaffold.

Run:
    python selfcheck.py

Exit codes: 0 = all checks pass, 1 = at least one check failed.
"""
from __future__ import annotations

import sys

import numpy as np

from comm_cost import (
    all_to_all_bytes,
    dispatch_bytes,
    imbalance_factor,
    transfer_time_ms,
)
from moe import (
    aux_load_balance_loss,
    aux_loss_free_bias_update,
    expert_utilization,
    top_k_gating,
)

FAILS = []


def check(name: str, fn) -> None:
    try:
        fn()
        print(f"  [PASS] {name}")
    except Exception as exc:  # noqa: BLE001
        FAILS.append((name, exc))
        print(f"  [FAIL] {name}: {exc}")


def test_top_k_gating() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(10, 8))
    W = rng.normal(size=(8, 4))
    gates, idx, probs = top_k_gating(x, W, k=2)
    assert gates.shape == (10, 2) and idx.shape == (10, 2)
    assert np.allclose(gates.sum(axis=1), 1.0)
    assert np.allclose(probs.sum(axis=1), 1.0)
    for row in idx:
        assert len(set(row.tolist())) == 2, row


def test_aux_loss_uniform() -> None:
    probs = np.full((10, 4), 0.25)
    idx = np.tile(np.array([[0, 1]]), (10, 1))
    assert abs(aux_load_balance_loss(probs, idx, 4) - 1.0) < 1e-12


def test_aux_loss_skewed() -> None:
    probs = np.tile(np.array([[0.7, 0.1, 0.1, 0.1]]), (10, 1))
    idx = np.tile(np.array([[0, 1]]), (10, 1))
    assert abs(aux_load_balance_loss(probs, idx, 4) - 2.8) < 1e-12


def test_bias_direction() -> None:
    bias = np.zeros(4)
    updated = aux_loss_free_bias_update(bias, np.array([10, 2, 2, 2]), gamma=0.1)
    assert np.allclose(updated, [-0.1, 0.1, 0.1, 0.1]), updated


def test_balancing_simulation() -> None:
    from demo import simulate_balancing

    counts0, counts1, aux0, aux1, bias = simulate_balancing(steps=400, gamma=0.05)
    assert imbalance_factor(counts1) < imbalance_factor(counts0), (counts0, counts1)
    assert counts1.max() - counts1.min() < counts0.max() - counts0.min()
    assert aux1 <= aux0 + 1e-9, (aux0, aux1)


def test_utilization_sums_to_one() -> None:
    idx = np.array([[0, 0], [0, 1], [2, 2], [3, 0]])
    u = expert_utilization(idx, 4)
    assert abs(u.sum() - 1.0) < 1e-12
    assert np.allclose(u, [4 / 8, 1 / 8, 2 / 8, 1 / 8])


def test_comm_arithmetic() -> None:
    # 8192 tokens * top-2 * 4096 hidden * 2 bytes = 134,217,728 B = 128 MiB
    d = dispatch_bytes(tokens=8192, hidden=4096, top_k=2, dtype_bytes=2)
    assert d == 8192 * 2 * 4096 * 2 == 134_217_728
    # dispatch + combine = 256 MiB
    total = all_to_all_bytes(tokens=8192, hidden=4096, top_k=2, dtype_bytes=2)
    assert total == 268_435_456
    # 256 MiB at 100 Gbps
    ms = transfer_time_ms(total, 100.0)
    assert abs(ms - 21.47483648) < 1e-6, ms


def main() -> int:
    print("Month 05 MoE self-check")
    check("top-k gating properties", test_top_k_gating)
    check("aux loss = 1.0 under uniform routing", test_aux_loss_uniform)
    check("aux loss formula on a skewed case", test_aux_loss_skewed)
    check("aux-loss-free bias update direction", test_bias_direction)
    check("bias updates reduce imbalance", test_balancing_simulation)
    check("expert utilization sums to 1", test_utilization_sums_to_one)
    check("all-to-all byte arithmetic", test_comm_arithmetic)
    if FAILS:
        print(f"\n{len(FAILS)} check(s) FAILED")
        return 1
    print("\nAll checks PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Self-check for the Month 06 systems calculators.

Run:
    python selfcheck.py

Exit codes: 0 = all checks pass, 1 = at least one check failed.
"""
from __future__ import annotations

import sys

from flops import (
    gpu_hours,
    mfu_from_time,
    tokens_for_chinchilla,
    training_flops,
    training_time_seconds,
)
from memory import (
    GIB,
    activation_bytes,
    bytes_to_gib,
    kv_cache_bytes,
    training_state_breakdown,
    zero_state_per_gpu,
)
from planner import enumerate_plans, estimate_config, pp_bubble_ratio

FAILS = []


def check(name: str, fn) -> None:
    try:
        fn()
        print(f"  [PASS] {name}")
    except Exception as exc:  # noqa: BLE001
        FAILS.append((name, exc))
        print(f"  [FAIL] {name}: {exc}")


def test_7b_state() -> None:
    b = training_state_breakdown(7e9)
    assert b["total"] == 112e9, b["total"]
    assert abs(bytes_to_gib(b["total"]) - 104.308) < 0.01, bytes_to_gib(b["total"])


def test_zero3_shards_state() -> None:
    z3 = zero_state_per_gpu(7e9, stage=3, world_size=8)
    assert z3["total"] == 14e9
    z1 = zero_state_per_gpu(7e9, stage=1, world_size=8)
    assert z1["total"] == 38.5e9, z1["total"]
    z2 = zero_state_per_gpu(7e9, stage=2, world_size=8)
    assert z2["total"] == 26.25e9, z2["total"]


def test_activation_estimate() -> None:
    no_ckpt = activation_bytes(1, 2048, 4096, 32, 2, checkpointing=False)
    assert no_ckpt == 34 * 1 * 2048 * 4096 * 32 * 2
    ckpt = activation_bytes(1, 2048, 4096, 32, 2, checkpointing=True)
    assert ckpt == 2 * 1 * 2048 * 4096 * 32 * 2
    assert abs(no_ckpt / ckpt - 17.0) < 1e-12


def test_kv_cache() -> None:
    kv = kv_cache_bytes(1, 2048, 32, 8, 128, 2)
    assert kv == 2 * 1 * 2048 * 32 * 8 * 128 * 2
    assert abs(bytes_to_gib(kv) - 0.25) < 1e-12


def test_flops_model_term() -> None:
    f = training_flops(1e9, 20e9)
    assert f["model_flops"] == 1.2e20
    assert f["attention_flops"] == 0.0

    f2 = training_flops(0.1e9, 20e9, 12, 768, 2048)
    expected_attn = 12 * 12 * 768 * 20e9 * 2048
    assert abs(f2["attention_flops"] - expected_attn) < 1e3


def test_time_and_mfu_roundtrip() -> None:
    flops = 1e19
    sec = training_time_seconds(flops, 8, 400e12, 0.4)
    assert abs(mfu_from_time(flops, 8, 400e12, sec) - 0.4) < 1e-12
    gh = gpu_hours(flops, 400e12, 0.4)
    assert abs(gh - flops / (400e12 * 0.4 * 3600)) < 1e-9


def test_chinchilla() -> None:
    assert tokens_for_chinchilla(0.1e9) == 2e9


def test_pipeline_bubble() -> None:
    assert pp_bubble_ratio(1, 8) == 0.0
    assert abs(pp_bubble_ratio(8, 8) - 7 / 15) < 1e-12


def test_planner_70b() -> None:
    plans = enumerate_plans(
        n_params=70e9, n_layers=80, hidden=8192, n_kv_heads=8, head_dim=128,
        batch=1, seq_len=4096, world_size=64, gpu_mem_gib=80,
        stage=3, checkpointing=True,
    )
    assert plans, "no plans returned"
    feasible = [p for p in plans if p["fits"]]
    assert feasible, "70B should be feasible on 64x80G with TP/PP/ZeRO-3"
    for p in plans:
        assert p["dp"] == 64 // (p["tp"] * p["pp"])
    best = feasible[0]
    assert best["total_gib"] <= 80 * 0.9


def test_tp_kv_not_double_divided() -> None:
    # Regression: TP splits KV heads once; dividing inside kv_cache_bytes and
    # again by TP under-counted KV by min(tp, n_kv_heads).
    n_kv, tp, world = 8, 8, 8
    r = estimate_config(
        n_params=7e9, n_layers=32, hidden=4096, n_kv_heads=n_kv, head_dim=128,
        batch=1, seq_len=2048, world_size=world, tp=tp, pp=1, stage=3,
        checkpointing=True,
    )
    expected = kv_cache_bytes(1, 2048, 32, n_kv, 128, 2) / min(tp, n_kv) / GIB
    assert abs(r["kv_cache_gib"] - expected) < 1e-12, (r["kv_cache_gib"], expected)
    assert abs(r["kv_cache_gib"] - 0.03125) < 1e-12, r["kv_cache_gib"]


def test_headroom_respected() -> None:
    plans = enumerate_plans(
        n_params=7e9, n_layers=32, hidden=4096, n_kv_heads=8, head_dim=128,
        batch=1, seq_len=2048, world_size=8, gpu_mem_gib=24,
        stage=3, checkpointing=True, headroom=0.9,
    )
    # A 7B ZeRO-3 plan with checkpointing should fit a 24 GiB GPU.
    assert any(p["fits"] for p in plans), [p["total_gib"] for p in plans]
    assert all(p["fits"] == (p["total_gib"] <= 24 * 0.9) for p in plans)


def main() -> int:
    print("Month 06 systems self-check")
    check("7B mixed-precision Adam state", test_7b_state)
    check("ZeRO-1/2/3 sharding arithmetic", test_zero3_shards_state)
    check("activation-memory estimate", test_activation_estimate)
    check("KV-cache arithmetic", test_kv_cache)
    check("6ND and attention FLOPs", test_flops_model_term)
    check("time <-> MFU roundtrip", test_time_and_mfu_roundtrip)
    check("Chinchilla token rule", test_chinchilla)
    check("pipeline bubble ratio", test_pipeline_bubble)
    check("70B planner has feasible plans", test_planner_70b)
    check("TP KV cache is not double-divided", test_tp_kv_not_double_divided)
    check("memory headroom respected", test_headroom_respected)
    if FAILS:
        print(f"\n{len(FAILS)} check(s) FAILED")
        return 1
    print("\nAll checks PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

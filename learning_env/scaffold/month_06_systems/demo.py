"""Hand-calculable systems estimates for interview practice.

Run:
    python demo.py

All numbers are estimates; the point is to make the trade-offs visible.
"""
from __future__ import annotations

from flops import (
    gpu_hours,
    human_time,
    tokens_for_chinchilla,
    training_flops,
    training_time_seconds,
)
from memory import GIB, memory_report
from planner import enumerate_plans, pp_bubble_ratio


def demo_memory() -> None:
    print("=" * 78)
    print("1) 7B model, batch=1, seq=2048, 8 GPUs: DDP vs ZeRO-1/2/3")
    print("   model: 32 layers, hidden=4096, 32 heads, 8 KV heads, head_dim=128")
    print("=" * 78)
    common = dict(
        n_params=7e9, n_layers=32, hidden=4096, n_heads=32, n_kv_heads=8,
        head_dim=128, batch=1, seq_len=2048, world_size=8, dtype_bytes=2,
    )
    print(f"{'plan':8s} {'state':>9s} {'act(no ckpt)':>13s} {'act(ckpt)':>10s} "
          f"{'KV':>7s} {'total(ckpt)':>11s}")
    for stage, name in [(0, "DDP"), (1, "ZeRO-1"), (2, "ZeRO-2"), (3, "ZeRO-3")]:
        r = memory_report(**common, stage=stage, checkpointing=True)
        r_nockpt = memory_report(**common, stage=stage, checkpointing=False)
        print(f"{name:8s} {r['state_gib']:8.2f}G {r_nockpt['activations_gib']:12.2f}G "
              f"{r['activations_gib']:9.2f}G {r['kv_cache_gib']:6.2f}G "
              f"{r['total_gib']:10.2f}G")
    print("Note: 'G' = GiB. 7B mixed-precision Adam state = 16 B/param * 7e9 = 104.3 GiB.")

    print()
    print("=" * 78)
    print("2) 70B model on 64 GPUs, 80 GiB/GPU: feasible parallel plans")
    print("=" * 78)
    plans = enumerate_plans(
        n_params=70e9, n_layers=80, hidden=8192, n_kv_heads=8, head_dim=128,
        batch=1, seq_len=4096, world_size=64, gpu_mem_gib=80,
        stage=3, checkpointing=True,
    )
    feasible = [p for p in plans if p["fits"]]
    print(f"{'TP':>3s} {'PP':>3s} {'DP':>3s} {'state':>8s} {'act':>7s} "
          f"{'KV':>6s} {'total':>8s} {'bubble':>8s}")
    for p in feasible[:6]:
        print(f"{p['tp']:3d} {p['pp']:3d} {p['dp']:3d} {p['state_gib']:7.2f}G "
              f"{p['activations_gib']:6.2f}G {p['kv_cache_gib']:5.2f}G "
              f"{p['total_gib']:7.2f}G {p['bubble_ratio']:8.2%}")
    print(f"feasible plans: {len(feasible)} / {len(plans)}")
    print(f"PP=8 bubble at 8 microbatches: {pp_bubble_ratio(8, 8):.2%}")


def demo_flops() -> None:
    print()
    print("=" * 78)
    print("3) Training FLOPs and GPU-hours (peak 400 TFLOPS/GPU, MFU 0.4)")
    print("=" * 78)
    cases = [
        ("0.1B / 20B tokens", 0.1e9, 20e9, 12, 768, 2048),
        ("0.5B / 10B tokens", 0.5e9, 10e9, 24, 1024, 2048),
        ("7B / 140B tokens", 7e9, 140e9, 32, 4096, 4096),
    ]
    peak, mfu = 400e12, 0.4
    print(f"{'case':22s} {'model FLOPs':>12s} {'attn FLOPs':>12s} "
          f"{'GPU-hours':>10s} {'8-GPU time':>12s}")
    for name, n, tokens, layers, hidden, seq in cases:
        f = training_flops(n, tokens, layers, hidden, seq)
        gh = gpu_hours(f["total_flops"], peak, mfu)
        sec = training_time_seconds(f["total_flops"], 8, peak, mfu)
        print(f"{name:22s} {f['model_flops']:12.2e} {f['attention_flops']:12.2e} "
              f"{gh:10.1f} {human_time(sec):>12s}")
    print(f"Chinchilla-style tokens for 0.1B: {tokens_for_chinchilla(0.1e9):.2e}")


def main() -> None:
    demo_memory()
    demo_flops()


if __name__ == "__main__":
    main()

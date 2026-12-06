"""Print a KV-cache comparison table and a tiny forward-pass shape check.

Run:
    python demo.py

The table is deliberately limited to batch=1 and fp16 so the arithmetic is easy
to reproduce by hand. Predict the numbers before you run it (Month 03 exercise).
"""
from __future__ import annotations

import numpy as np

from variants import CONFIGS, attention_forward, kv_cache_bytes

GIB = 1024 ** 3


def main() -> None:
    print("KV cache, batch=1, fp16 (Bytes per token shown in KiB)\n")
    header = f"{'config':22s} {'L':>3s} {'heads':>5s} {'kv':>3s} {'dk':>4s} " \
             f"{'KiB/token':>10s} {'2K ctx':>8s} {'8K ctx':>8s} {'32K ctx':>9s}"
    print(header)
    print("-" * len(header))
    for name, cfg in CONFIGS.items():
        base = dict(
            batch=1,
            n_layers=cfg["n_layers"],
            n_heads=cfg["n_heads"],
            n_kv_heads=cfg["n_kv_heads"],
            head_dim=cfg["head_dim"],
            dtype_bytes=2,
        )
        extra = {}
        if "mla_latent_dim" in cfg:
            extra = {
                "mla_latent_dim": cfg["mla_latent_dim"],
                "mla_rope_dim": cfg["mla_rope_dim"],
            }
        per_token = kv_cache_bytes(seq_len=1, **base, **extra)
        sizes = [
            kv_cache_bytes(seq_len=n, **base, **extra) / GIB for n in (2048, 8192, 32768)
        ]
        print(
            f"{name:22s} {cfg['n_layers']:3d} {cfg['n_heads']:5d} "
            f"{cfg['n_kv_heads']:3d} {cfg['head_dim']:4d} "
            f"{per_token / 1024:10.1f} {sizes[0]:8.3f} {sizes[1]:8.3f} {sizes[2]:9.2f}"
        )

    print("\nRatios (same layers/heads/dim, only KV-head count or MLA latent changes):")
    gqa = kv_cache_bytes(
        batch=1, seq_len=8192, n_layers=32, n_heads=32, n_kv_heads=8,
        head_dim=128, dtype_bytes=2,
    )
    mha = kv_cache_bytes(
        batch=1, seq_len=8192, n_layers=32, n_heads=32, n_kv_heads=32,
        head_dim=128, dtype_bytes=2,
    )
    mqa = kv_cache_bytes(
        batch=1, seq_len=8192, n_layers=32, n_heads=32, n_kv_heads=1,
        head_dim=128, dtype_bytes=2,
    )
    print(f"  MHA / GQA = {mha / gqa:.1f}x    MHA / MQA = {mha / mqa:.1f}x")

    print("\nTiny forward pass (MHA vs GQA vs MQA, shapes only):")
    rng = np.random.default_rng(0)
    B, T, d_model, n_heads, dk = 2, 8, 32, 4, 8
    X = rng.normal(size=(B, T, d_model))
    for label, n_kv in [("MHA", 4), ("GQA", 2), ("MQA", 1)]:
        Wq = rng.normal(0, 0.1, (d_model, n_heads * dk))
        Wk = rng.normal(0, 0.1, (d_model, n_kv * dk))
        Wv = rng.normal(0, 0.1, (d_model, n_kv * dk))
        Wo = rng.normal(0, 0.1, (n_heads * dk, d_model))
        out, attn = attention_forward(
            X, Wq, Wk, Wv, Wo, n_heads, n_kv, causal=True, use_rope=True
        )
        print(f"  {label:3s}: n_kv_heads={n_kv}  out={out.shape}  attn={attn.shape}")


if __name__ == "__main__":
    main()

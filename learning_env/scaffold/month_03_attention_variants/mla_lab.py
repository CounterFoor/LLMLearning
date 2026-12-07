"""A compact MLA (Multi-head Latent Attention) forward lab.

This is a teaching implementation of the DeepSeek-V2 decomposition, not a
production kernel. It shows:

    c_q  = X W_DQ                 # query latent (optional low-rank query)
    Q_C  = c_q W_UQ               # per-head content query
    Q_R  = RoPE(c_q W_QR)         # per-head RoPE query
    c_kv = X W_DKV                # shared KV latent  <-- the cached vector
    K_C  = c_kv W_UK              # per-head content key
    V_C  = c_kv W_UV              # per-head value
    K_R  = RoPE(X W_KR)           # shared decoupled RoPE key (all heads)
    Q    = concat(Q_C, Q_R); K = concat(K_C, K_R broadcast)
    out  = softmax(QK^T / sqrt(dk+d_rope)) V_C  -> concat -> Wo

The cache stores c_kv and K_R, i.e. (d_c + d_rope) elements per token per layer,
instead of 2 * n_heads * dk.

Shapes: X (B,T,d_model); output (B,T,d_model).

Run:
    python mla_lab.py --demo
    python mla_lab.py --check
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

import numpy as np


@dataclass
class MLAConfig:
    d_model: int = 32
    n_heads: int = 4
    dk: int = 8
    d_c: int = 8          # shared KV latent (bottleneck)
    d_cq: int = 16        # query latent (DeepSeek-V2 uses 1536 for 5120)
    d_rope: int = 4       # decoupled RoPE key dimension
    n_layers: int = 2

    @property
    def hdk(self) -> int:
        return self.n_heads * self.dk


def softmax(x, axis=-1):
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def rope_tables(seq_len: int, dim: int, base: float = 10000.0):
    half = dim // 2
    inv_freq = 1.0 / (base ** (np.arange(half, dtype=np.float64) / half))
    pos = np.arange(seq_len, dtype=np.float64)
    freqs = np.outer(pos, inv_freq)
    return np.cos(freqs), np.sin(freqs)


def apply_rope(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


def split_heads(x, n_heads):
    B, T, D = x.shape
    dk = D // n_heads
    return x.reshape(B, T, n_heads, dk).transpose(0, 2, 1, 3)


def merge_heads(x):
    B, H, T, dk = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, T, H * dk)


def init_params(cfg: MLAConfig, seed: int = 0):
    rng = np.random.default_rng(seed)

    def w(fan_in, fan_out):
        return rng.normal(0.0, 1.0 / np.sqrt(fan_in), (fan_in, fan_out))

    return {
        "W_DQ": w(cfg.d_model, cfg.d_cq),
        "W_UQ": w(cfg.d_cq, cfg.hdk),
        "W_QR": w(cfg.d_cq, cfg.n_heads * cfg.d_rope),
        "W_DKV": w(cfg.d_model, cfg.d_c),
        "W_UK": w(cfg.d_c, cfg.hdk),
        "W_UV": w(cfg.d_c, cfg.hdk),
        "W_KR": w(cfg.d_model, cfg.d_rope),
        "Wo": w(cfg.hdk, cfg.d_model),
    }


def mla_forward(X, params, cfg: MLAConfig, causal: bool = True):
    B, T, _ = X.shape
    cos, sin = rope_tables(T, cfg.d_rope)

    # Query: low-rank compression + per-head content / RoPE parts.
    c_q = X @ params["W_DQ"]                         # (B,T,d_cq)
    Q_C = split_heads(c_q @ params["W_UQ"], cfg.n_heads)  # (B,H,T,dk)
    Q_R = split_heads(c_q @ params["W_QR"], cfg.n_heads)  # (B,H,T,d_rope)
    Q_R = apply_rope(Q_R, cos, sin)

    # KV: shared latent, up-projected to per-head K_C/V_C.
    c_kv = X @ params["W_DKV"]                       # (B,T,d_c) <-- cached
    K_C = split_heads(c_kv @ params["W_UK"], cfg.n_heads)
    V_C = split_heads(c_kv @ params["W_UV"], cfg.n_heads)

    # Decoupled RoPE key: shared across heads, then broadcast.
    K_R = apply_rope((X @ params["W_KR"])[:, None, :, :], cos, sin)  # (B,1,T,d_rope)
    K_R = np.broadcast_to(K_R, (B, cfg.n_heads, T, cfg.d_rope))

    Q = np.concatenate([Q_C, Q_R], axis=-1)          # (B,H,T,dk+d_rope)
    K = np.concatenate([K_C, K_R], axis=-1)          # (B,H,T,dk+d_rope)

    scores = (Q @ K.transpose(0, 1, 3, 2)) / np.sqrt(cfg.dk + cfg.d_rope)
    if causal:
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = scores + np.where(mask, -1e9, 0.0)
    attn = softmax(scores, axis=-1)
    out_h = attn @ V_C
    out = merge_heads(out_h) @ params["Wo"]
    info = {
        "cache_per_token_elements": cfg.d_c + cfg.d_rope,
        "cache_bytes": B * T * cfg.n_layers * (cfg.d_c + cfg.d_rope) * 2,
        "q_latent": c_q,
        "kv_latent": c_kv,
        "rope_key": K_R[:, 0],
    }
    return out, attn, info


def run_check(seed: int = 0) -> bool:
    cfg = MLAConfig(d_model=32, n_heads=4, dk=8, d_c=8, d_cq=16, d_rope=4, n_layers=2)
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 0.2, (2, 6, cfg.d_model))
    params = init_params(cfg, seed)
    out, attn, info = mla_forward(X, params, cfg, causal=True)
    ok = True
    checks = []
    checks.append(("output shape", out.shape == (2, 6, cfg.d_model), out.shape))
    checks.append(("attn shape", attn.shape == (2, cfg.n_heads, 6, 6), attn.shape))
    checks.append(("attn rows sum to 1", np.allclose(attn.sum(-1), 1.0), None))
    checks.append(("causal: pos0 only sees itself", np.allclose(attn[:, :, 0, 1:], 0.0), None))
    expected = 2 * 6 * cfg.n_layers * (cfg.d_c + cfg.d_rope) * 2
    checks.append(("cache bytes", info["cache_bytes"] == expected, info["cache_bytes"]))
    checks.append(("latent shapes", info["kv_latent"].shape == (2, 6, cfg.d_c), info["kv_latent"].shape))
    for name, passed, detail in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f" ({detail})" if detail is not None else ""))
        ok &= bool(passed)
    return ok


def demo():
    cfg = MLAConfig(d_model=64, n_heads=8, dk=8, d_c=16, d_cq=32, d_rope=8, n_layers=4)
    rng = np.random.default_rng(0)
    X = rng.normal(0, 0.2, (1, 8, cfg.d_model))
    params = init_params(cfg)
    out, attn, info = mla_forward(X, params, cfg)
    print("MLA demo")
    print(f"  X {X.shape} -> out {out.shape}, attn {attn.shape}")
    print(f"  cache/token/layer = d_c + d_rope = {info['cache_per_token_elements']} elements")
    print(f"  standard MHA would cache 2*H*dk = {2*cfg.hdk} elements/token/layer")
    print(f"  ratio = {2*cfg.hdk / info['cache_per_token_elements']:.1f}x smaller")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    if args.check:
        return 0 if run_check() else 1
    demo()
    return 0


if __name__ == "__main__":
    sys.exit(main())

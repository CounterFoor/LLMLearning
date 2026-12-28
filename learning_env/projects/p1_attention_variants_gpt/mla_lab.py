"""Simplified MLA (Multi-head Latent Attention) lab + KV-cache accounting.

Teaching implementation of the DeepSeek-V2 decomposition (arXiv:2405.04434):

    c_q  = x W_DQ                    # query latent (low-rank)
    Q_C  = c_q W_UQ                  # per-head content query
    Q_R  = RoPE(c_q W_QR)            # per-head RoPE query
    c_kv = x W_DKV                   # shared KV latent  <-- cached (d_c)
    K_C  = c_kv W_UK                 # per-head content key
    V_C  = c_kv W_UV                 # per-head value
    K_R  = RoPE(x W_KR)              # shared decoupled RoPE key <-- cached (d_rope)
    Q = [Q_C; Q_R], K = [K_C; K_R broadcast to heads]
    out = softmax(Q K^T / sqrt(dk + d_rope)) V_C -> merge heads -> W_o

The cache stores (c_kv, K_R), i.e. (d_c + d_rope) elements per token per layer
(576 = 512 + 64 for DeepSeek-V2), instead of 2 * n_kv_head * dk for standard
attention. Q is never cached. K_C/V_C are up-projected from the cached latent.

Run:
    python mla_lab.py --check
    python mla_lab.py --demo
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass

import torch
import torch.nn as nn

from model import apply_rope, precompute_rope


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class MLAConfig:
    d_model: int = 64
    n_heads: int = 8
    dk: int = 8
    d_c: int = 16        # shared KV latent bottleneck
    d_cq: int = 32       # query latent (low-rank)
    d_rope: int = 8      # decoupled RoPE key dimension
    n_layers: int = 2
    rope_base: float = 10000.0

    @property
    def hdk(self) -> int:
        return self.n_heads * self.dk


# --------------------------------------------------------------------------- #
# MLA attention module
# --------------------------------------------------------------------------- #
class MLAttention(nn.Module):
    def __init__(self, cfg: MLAConfig):
        super().__init__()
        if cfg.d_rope <= 0 or cfg.d_rope % 2 != 0:
            raise ValueError("d_rope must be a positive even number (split-half RoPE)")
        self.cfg = cfg
        self.w_dq = nn.Linear(cfg.d_model, cfg.d_cq, bias=False)
        self.w_uq = nn.Linear(cfg.d_cq, cfg.hdk, bias=False)
        self.w_qr = nn.Linear(cfg.d_cq, cfg.n_heads * cfg.d_rope, bias=False)
        self.w_dkv = nn.Linear(cfg.d_model, cfg.d_c, bias=False)
        self.w_uk = nn.Linear(cfg.d_c, cfg.hdk, bias=False)
        self.w_uv = nn.Linear(cfg.d_c, cfg.hdk, bias=False)
        self.w_kr = nn.Linear(cfg.d_model, cfg.d_rope, bias=False)
        self.wo = nn.Linear(cfg.hdk, cfg.d_model, bias=False)

    @staticmethod
    def _split(x, n_heads: int, d: int):
        B, T, _ = x.shape
        return x.view(B, T, n_heads, d).transpose(1, 2)  # (B, H, T, d)

    def forward(self, x, causal: bool = True, past_cache=None, position_offset: int = 0):
        """x: (B, T, d_model).

        past_cache: None or (c_kv_past, k_r_past) with shapes (B, T_past, d_c)
        and (B, T_past, d_rope); k_r_past is already RoPE-rotated.
        Returns (out, attn, new_cache, info); new_cache = (c_kv_full, k_r_full).
        """
        cfg = self.cfg
        B, T, _ = x.shape
        cos, sin = precompute_rope(
            position_offset + T, cfg.d_rope, base=cfg.rope_base, device=x.device, dtype=x.dtype
        )
        cos = cos[position_offset : position_offset + T]
        sin = sin[position_offset : position_offset + T]

        # Query: low-rank latent, then per-head content + RoPE parts.
        c_q = self.w_dq(x)  # (B, T, d_cq)
        q_c = self._split(self.w_uq(c_q), cfg.n_heads, cfg.dk)  # (B, H, T, dk)
        q_r = self._split(self.w_qr(c_q), cfg.n_heads, cfg.d_rope)  # (B, H, T, d_rope)
        q_r = apply_rope(q_r, cos, sin)

        # KV: latent c_kv is what gets cached; K_R is a shared rotated key.
        c_kv_new = self.w_dkv(x)  # (B, T, d_c)
        k_r_new = apply_rope(self.w_kr(x).unsqueeze(1), cos, sin).squeeze(1)  # (B, T, d_rope)
        if past_cache is not None:
            c_kv_past, k_r_past = past_cache
            c_kv_full = torch.cat([c_kv_past, c_kv_new], dim=1)
            k_r_full = torch.cat([k_r_past, k_r_new], dim=1)
        else:
            c_kv_full = c_kv_new
            k_r_full = k_r_new
        new_cache = (c_kv_full, k_r_full)

        # Up-project the full latent history to per-head content K/V.
        k_c = self._split(self.w_uk(c_kv_full), cfg.n_heads, cfg.dk)
        v_c = self._split(self.w_uv(c_kv_full), cfg.n_heads, cfg.dk)
        T_total = c_kv_full.shape[1]
        k_r = k_r_full[:, None, :, :].expand(B, cfg.n_heads, T_total, cfg.d_rope)

        Q = torch.cat([q_c, q_r], dim=-1)  # (B, H, T, dk + d_rope)
        K = torch.cat([k_c, k_r], dim=-1)  # (B, H, T_total, dk + d_rope)
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(cfg.dk + cfg.d_rope)

        if causal or past_cache is not None:
            key_start = position_offset - (T_total - T)
            if key_start < 0:
                raise ValueError("cache covers fewer tokens than position_offset implies")
            q_pos = torch.arange(
                position_offset, position_offset + T, device=x.device, dtype=torch.float32
            )[:, None]
            k_pos = torch.arange(
                key_start, key_start + T_total, device=x.device, dtype=torch.float32
            )[None, :]
            scores = scores.masked_fill(~(k_pos <= q_pos), float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        y = (attn @ v_c).transpose(1, 2).contiguous().view(B, T, cfg.hdk)
        out = self.wo(y)
        info = {
            "cache_per_token_elements": cfg.d_c + cfg.d_rope,  # per layer
            "kv_latent": c_kv_full,   # (B, T_total, d_c)     -- cached
            "rope_key": k_r_full,     # (B, T_total, d_rope)  -- cached
            "q_latent": c_q,          # (B, T, d_cq)          -- not cached
        }
        return out, attn, new_cache, info


@torch.no_grad()
def mla_cached_decode_logits(attn: MLAttention, x, prefill_len: int = 4):
    """Full forward vs prefill + single-token decode with the latent cache."""
    attn.eval()
    T = x.shape[1]
    out_full, _, _, _ = attn(x, causal=True)
    out, _, cache, _ = attn(x[:, :prefill_len], causal=True)
    pieces = [out]
    for i in range(prefill_len, T):
        out, _, cache, _ = attn(
            x[:, i : i + 1], causal=True, past_cache=cache, position_offset=i
        )
        pieces.append(out)
    return out_full, torch.cat(pieces, dim=1)


# --------------------------------------------------------------------------- #
# KV-cache accounting (mirrors Month 03 mla_lab / variants)
# --------------------------------------------------------------------------- #
def cache_accounting(
    *,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    dtype_bytes: int = 2,
    mla_latent_dim: int | None = None,
    mla_rope_dim: int = 0,
) -> dict:
    """Elements / bytes per token across all layers for MHA / GQA / MQA / MLA.

    Standard attention: 2 * n_kv_heads * head_dim elements per token per layer.
    MLA:                mla_latent_dim + mla_rope_dim elements per token per layer.
    """
    if mla_latent_dim is not None:
        per_layer_elements = mla_latent_dim + mla_rope_dim
        kind = "mla"
    else:
        per_layer_elements = 2 * n_kv_heads * head_dim
        kind = "mha" if n_kv_heads == n_heads else ("mqa" if n_kv_heads == 1 else "gqa")
    per_token_elements = per_layer_elements * n_layers
    return {
        "kind": kind,
        "per_layer_elements": per_layer_elements,
        "per_token_elements": per_token_elements,
        "per_token_bytes": per_token_elements * dtype_bytes,
    }


def kv_cache_bytes(batch: int, seq_len: int, cfg: dict, dtype_bytes: int = 2) -> int:
    """Total KV-cache bytes for ``cfg`` at batch x seq_len (one K/V copy per layer)."""
    acc = cache_accounting(dtype_bytes=dtype_bytes, **cfg)
    return batch * seq_len * acc["per_token_bytes"]


# Illustrative configs mirroring Month 03 demo.py. Llama-3-8B follows the public
# config (32 layers, 32 query heads, 8 KV heads, head_dim 128). The MLA row is a
# teaching config: DeepSeek-V2 reports a 512-d latent + 64-d decoupled RoPE key
# (576 elements/token/layer, arXiv:2405.04434); 60 layers is illustrative, not
# an official layer count. Check the paper/config before quoting in an interview.
MODEL_CONFIGS = {
    "MHA  (8B-style)": dict(n_layers=32, n_heads=32, n_kv_heads=32, head_dim=128),
    "GQA  (Llama-3-8B)": dict(n_layers=32, n_heads=32, n_kv_heads=8, head_dim=128),
    "MQA  (8B-style)": dict(n_layers=32, n_heads=32, n_kv_heads=1, head_dim=128),
    "MLA  (DeepSeek-V2 teaching)": dict(
        n_layers=60,
        n_heads=128,
        n_kv_heads=128,
        head_dim=128,
        mla_latent_dim=512,
        mla_rope_dim=64,
    ),
}


# --------------------------------------------------------------------------- #
# Self-check and demo
# --------------------------------------------------------------------------- #
def mla_check(seed: int = 0) -> bool:
    torch.manual_seed(seed)
    cfg = MLAConfig(d_model=32, n_heads=4, dk=8, d_c=8, d_cq=16, d_rope=4, n_layers=2)
    attn = MLAttention(cfg)
    x = torch.randn(2, 6, cfg.d_model)
    out, attn_w, _, info = attn(x, causal=True)
    checks = [
        ("output shape", tuple(out.shape) == (2, 6, cfg.d_model), tuple(out.shape)),
        ("attn shape", tuple(attn_w.shape) == (2, cfg.n_heads, 6, 6), tuple(attn_w.shape)),
        ("attn rows sum to 1", bool(torch.allclose(attn_w.sum(-1), torch.ones(2, cfg.n_heads, 6))), None),
        ("causal: pos 0 only sees itself", bool(torch.allclose(attn_w[:, :, 0, 1:], torch.zeros_like(attn_w[:, :, 0, 1:]))), None),
        ("latent shape", tuple(info["kv_latent"].shape) == (2, 6, cfg.d_c), tuple(info["kv_latent"].shape)),
        ("cache elements/token/layer", info["cache_per_token_elements"] == cfg.d_c + cfg.d_rope, info["cache_per_token_elements"]),
    ]
    ok = True
    for name, passed, detail in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f" ({detail})" if detail is not None else ""))
        ok &= bool(passed)

    # Cached decode equivalence.
    full, cached = mla_cached_decode_logits(attn, torch.randn(2, 8, cfg.d_model), prefill_len=3)
    diff = float((full - cached).abs().max())
    passed = diff < 1e-5
    print(f"  [{'PASS' if passed else 'FAIL'}] cached decode == full forward (max|diff|={diff:.2e})")
    ok &= passed

    # Cache arithmetic mirroring Month 03.
    acc_gqa = cache_accounting(n_layers=32, n_heads=32, n_kv_heads=8, head_dim=128, dtype_bytes=2)
    acc_mla = cache_accounting(
        n_layers=60, n_heads=128, n_kv_heads=128, head_dim=128, dtype_bytes=2,
        mla_latent_dim=512, mla_rope_dim=64,
    )
    passed = (
        acc_gqa["per_token_bytes"] == 131072
        and acc_mla["per_layer_elements"] == 576
        and acc_mla["per_token_bytes"] == 60 * 576 * 2
    )
    print(
        f"  [{'PASS' if passed else 'FAIL'}] cache accounting "
        f"(Llama-3-8B GQA {acc_gqa['per_token_bytes']} B/token; "
        f"MLA {acc_mla['per_layer_elements']} elem/layer, {acc_mla['per_token_bytes']} B/token)"
    )
    ok &= passed
    return ok


def demo() -> None:
    torch.manual_seed(0)
    cfg = MLAConfig(d_model=64, n_heads=8, dk=8, d_c=16, d_cq=32, d_rope=8, n_layers=4)
    attn = MLAttention(cfg)
    x = torch.randn(1, 8, cfg.d_model)
    out, attn_w, _, info = attn(x)
    hdk = cfg.hdk
    print("MLA lab demo")
    print(f"  x {tuple(x.shape)} -> out {tuple(out.shape)}, attn {tuple(attn_w.shape)}")
    print(f"  cache/token/layer = d_c + d_rope = {info['cache_per_token_elements']} elements")
    print(f"  standard MHA would cache 2*H*dk = {2 * hdk} elements/token/layer")
    print(f"  ratio = {2 * hdk / info['cache_per_token_elements']:.1f}x smaller")
    print("\nCache accounting (fp16, batch=1) from MODEL_CONFIGS:")
    for name, c in MODEL_CONFIGS.items():
        acc = cache_accounting(dtype_bytes=2, **c)
        print(
            f"  {name:30s} elem/token/layer={acc['per_layer_elements']:5d}  "
            f"B/token={acc['per_token_bytes']:8d}  "
            f"8K ctx={kv_cache_bytes(1, 8192, c, 2) / 1024 ** 3:6.3f} GiB"
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    if args.check:
        return 0 if mla_check() else 1
    demo()
    return 0


if __name__ == "__main__":
    sys.exit(main())

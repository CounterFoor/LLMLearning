"""A small, exact FlashAttention-style forward pass (NumPy).

The point is pedagogical: show that tiling + online softmax produces the same
result as materialising the T x T matrix, while never storing it.

Shapes: Q, K, V are (B, H, T, dk). Output is (B, H, T, dk).

Run:
    python flash_attention.py --demo
"""
from __future__ import annotations

import argparse
import sys

import numpy as np


def softmax(x, axis=-1):
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def naive_attention(Q, K, V, causal=True):
    """Reference: materialise the full scores/attn matrices."""
    dk = Q.shape[-1]
    scores = (Q @ K.transpose(0, 1, 3, 2)) / np.sqrt(dk)
    T = Q.shape[-2]
    if causal:
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = scores + np.where(mask, -1e9, 0.0)
    attn = softmax(scores, axis=-1)
    return attn @ V, attn


def flash_attention_forward(Q, K, V, block_size: int = 32, causal: bool = True):
    """Exact tiled attention with online softmax; never stores (B,H,T,T)."""
    B, H, T, dk = Q.shape
    out = np.zeros_like(Q)
    scale = 1.0 / np.sqrt(dk)

    for i0 in range(0, T, block_size):
        i1 = min(i0 + block_size, T)
        q = Q[:, :, i0:i1]                       # (B,H,bs,dk)
        bs = i1 - i0
        m = np.full((B, H, bs), -np.inf)         # running max
        l = np.zeros((B, H, bs))                 # running sum
        acc = np.zeros((B, H, bs, dk))           # running output

        for j0 in range(0, T, block_size):
            j1 = min(j0 + block_size, T)
            k = K[:, :, j0:j1]
            v = V[:, :, j0:j1]
            s = (q @ k.transpose(0, 1, 3, 2)) * scale   # (B,H,bs,bj)

            if causal:
                # Mask future positions: query i can attend to key j <= i.
                qi = np.arange(i0, i1)[:, None]
                kj = np.arange(j0, j1)[None, :]
                s = np.where(kj <= qi, s, -1e9)

            m_new = np.maximum(m, np.max(s, axis=-1))
            alpha = np.exp(m - m_new)                   # (B,H,bs)
            p = np.exp(s - m_new[..., None])
            l = l * alpha + np.sum(p, axis=-1)
            acc = acc * alpha[..., None] + p @ v
            m = m_new

        out[:, :, i0:i1] = acc / l[..., None]
    return out


def demo(seed=0):
    rng = np.random.default_rng(seed)
    B, H, T, dk = 2, 4, 64, 16
    Q = rng.normal(0, 0.2, (B, H, T, dk))
    K = rng.normal(0, 0.2, (B, H, T, dk))
    V = rng.normal(0, 0.2, (B, H, T, dk))

    ref, attn = naive_attention(Q, K, V, causal=True)
    for block in (8, 16, 32, 64):
        out = flash_attention_forward(Q, K, V, block_size=block, causal=True)
        err = float(np.max(np.abs(out - ref)))
        print(f"block={block:2d}  max|flash-naive|={err:.3e}  attn_matrix_shape={attn.shape}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--block-size", type=int, default=32)
    args = ap.parse_args()
    demo()
    return 0


if __name__ == "__main__":
    sys.exit(main())

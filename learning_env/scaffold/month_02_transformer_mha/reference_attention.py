"""Bundled CORRECT NumPy reference implementation of multi-head attention.

Same interface and same initialization as attention_scratch.MultiHeadAttention.
Used by test_attention_alignment.py and ablation_switches.py for self-checks.
"""
from __future__ import annotations

import numpy as np


def softmax(x, axis=-1):
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


class ReferenceAttention:
    def __init__(self, d_model, n_heads, max_len=64, seed=0):
        assert d_model % n_heads == 0
        rng = np.random.default_rng(seed)
        self.d_model = d_model
        self.n_heads = n_heads
        self.dk = d_model // n_heads
        self.Wq = rng.normal(0.0, 0.1, (d_model, d_model))
        self.Wk = rng.normal(0.0, 0.1, (d_model, d_model))
        self.Wv = rng.normal(0.0, 0.1, (d_model, d_model))
        self.Wo = rng.normal(0.0, 0.1, (d_model, d_model))
        self.pos_emb = rng.normal(0.0, 0.1, (max_len, d_model))

    def forward(self, X, causal=True, position=True, heads=None):
        B, T, _ = X.shape
        Q = X @ self.Wq + (self.pos_emb[:T] if position else 0.0)
        K = X @ self.Wk + (self.pos_emb[:T] if position else 0.0)
        V = X @ self.Wv

        H, dk = self.n_heads, self.dk
        Qh = Q.reshape(B, T, H, dk).transpose(0, 2, 1, 3)
        Kh = K.reshape(B, T, H, dk).transpose(0, 2, 1, 3)
        Vh = V.reshape(B, T, H, dk).transpose(0, 2, 1, 3)

        scores = (Qh @ Kh.transpose(0, 1, 3, 2)) / np.sqrt(dk)
        if causal:
            mask = np.triu(np.ones((T, T), dtype=bool), k=1)
            scores = scores + np.where(mask, -1e9, 0.0)
        attn = softmax(scores, axis=-1)

        if heads is not None:
            keep = np.zeros(H, dtype=bool)
            keep[list(heads)] = True
            attn = attn * keep.reshape(1, H, 1, 1)

        out_h = attn @ Vh
        out = out_h.transpose(0, 2, 1, 3).reshape(B, T, self.d_model) @ self.Wo
        return out, attn

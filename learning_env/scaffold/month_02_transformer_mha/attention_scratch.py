"""Multi-head attention skeleton — YOUR TASK for Month 2.

Rules:
- NumPy only. No autograd, no `torch.nn.functional` inside this file.
- Implement the TODO parts in `forward`. The projection matrices and the
  position-encoding table are already computed for you in `__init__`.

Architecture (documented so you can compare against your own mental model):
    Q = X @ Wq + pos_emb   (position encoding added to Q and K)
    K = X @ Wk + pos_emb
    V = X @ Wv
    split into n_heads heads of size dk = d_model // n_heads
    scores = Q @ K^T / sqrt(dk)
    if causal: mask out future positions with -inf before softmax
    attn   = softmax(scores)
    if heads is not None: zero the attention of every head NOT in the list
    out_h  = attn @ V          per head
    out    = concat(out_h) @ Wo

Check yourself with:
    python test_attention_alignment.py            # vs torch / numpy reference
    python ablation_switches.py                   # 3 ablation experiments
"""
from __future__ import annotations

import numpy as np


def softmax(x, axis=-1):
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


class MultiHeadAttention:
    def __init__(self, d_model: int, n_heads: int, max_len: int = 64, seed: int = 0):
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

    def forward(self, X, causal: bool = True, position: bool = True, heads=None):
        """X: (B, T, d_model).

        causal   : True => token t may only attend to positions <= t.
        position : False => the position-encoding table is NOT added
                   (the "remove position encoding" ablation).
        heads    : None => all heads active; a list like [0, 2] => only
                   those heads contribute (the "remove heads" ablation).

        Returns (out (B, T, d_model), attn (B, n_heads, T, T)).
        """
        B, T, _ = X.shape

        # TODO: compute Q, K, V (add pos_emb when position=True)
        Q = K = V = None
        Q = X @ self.Wq + (self.pos_emb[:T] if position else 0.0)
        K = X @ self.Wk + (self.pos_emb[:T] if position else 0.0)
        V = X @ self.Wv

        # TODO: split into heads: (B, n_heads, T, dk)
        # MHA implementation
        if self.n_heads > 1:
            Q = Q.reshape(B, T, self.n_heads, self.dk).transpose(0, 2, 1, 3)
            K = K.reshape(B, T, self.n_heads, self.dk).transpose(0, 2, 1, 3)
            V = V.reshape(B, T, self.n_heads, self.dk).transpose(0, 2, 1, 3)

        # TODO: scores = Q @ K^T / sqrt(dk)
        scores = Q @ K.transpose(0, 1, 3, 2) / np.sqrt(self.dk)
        
        # TODO: causal mask (add -1e9 to masked positions before softmax)
        if causal:
            future = np.triu(np.ones((T, T), dtype=bool), k=1)
            scores = np.where(future, -1e9, scores)

        # TODO: softmax -> attn
        attn = softmax(scores, axis=-1)

        # TODO: heads restriction (zero non-selected heads)
        if heads is not None:
            keep = np.zeros(self.n_heads, dtype=bool)
            keep[list(heads)] = True
            attn = attn * keep.reshape(1, self.n_heads, 1, 1)

        # TODO: out_h = attn @ V; concat heads; out = concat @ Wo
        out_h = attn @ V
        heads_list = [out_h[:, h] for h in range(self.n_heads)]  # 每个 (B,T,dk)
        out = np.concatenate(heads_list, axis=-1) @ self.Wo      # (B,T,H*dk)

        return out, attn

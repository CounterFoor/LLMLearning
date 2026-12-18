"""Month 03 scaffold: attention variants (MHA / MQA / GQA), RoPE, KV-cache accounting.

Pure NumPy, no autograd. This file is a reference implementation you can read,
run and modify; the exercises in README.md ask you to *derive* the formulas and
predict the cache numbers before running demo.py.

Conventions
-----------
X          : (B, T, d_model)
Wq         : (d_model, n_heads * dk)
Wk, Wv     : (d_model, n_kv_heads * dk)      # n_kv_heads <= n_heads
Wo         : (n_heads * dk, d_model)
Q, K, V    : (B, heads, T, dk)
attn       : (B, n_heads, T, T)
out        : (B, T, d_model)

n_kv_heads == n_heads  -> MHA
n_kv_heads == 1        -> MQA
1 < n_kv_heads < heads -> GQA
MLA is modelled separately as a *cache accounting* function; the full latent
projection is intentionally left as an exercise (see README).
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# Basic ops
# --------------------------------------------------------------------------- #
def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def rope_tables(seq_len: int, head_dim: int, base: float = 10000.0):
    """Return (cos, sin), each of shape (seq_len, head_dim // 2).

    The split-half convention is used: dimension i and i + head_dim/2 form a
    rotation pair. This is equivalent (up to a fixed permutation) to the
    interleaved convention used in the original RoPE paper.
    """
    if head_dim % 2 != 0:
        raise ValueError("head_dim must be even")
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (np.arange(half, dtype=np.float64) / half))
    pos = np.arange(seq_len, dtype=np.float64)
    freqs = np.outer(pos, inv_freq)          # (T, half)
    return np.cos(freqs), np.sin(freqs)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Apply RoPE to the last dimension.

    x   : (..., T, head_dim)
    cos : (T, head_dim // 2), sin : same
    """
    d = x.shape[-1]
    half = d // 2
    x1, x2 = x[..., :half], x[..., half:]
    # cos/sin broadcast over leading dimensions: (T, half) -> (..., T, half)
    return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


def repeat_kv(x: np.ndarray, n_rep: int) -> np.ndarray:
    """(B, n_kv_heads, T, dk) -> (B, n_kv_heads * n_rep, T, dk).

    Query head h reads KV head h // n_rep. np.repeat with axis=1 gives exactly
    that grouping.
    """
    if n_rep == 1:
        return x
    return np.repeat(x, n_rep, axis=1)


# --------------------------------------------------------------------------- #
# Attention forward
# --------------------------------------------------------------------------- #
def attention_forward(
    X,
    Wq,
    Wk,
    Wv,
    Wo,
    n_heads: int,
    n_kv_heads: int,
    causal: bool = True,
    use_rope: bool = True,
    rope_base: float = 10000.0,
    position_offset: int = 0,
    past_kv = None,
    return_kv: bool = False
):
    """Forward MHA / GQA / MQA with optional RoPE.

    position_offset is used for decoding with a KV cache: the new token's
    absolute position is offset, and cos/sin are sliced accordingly. The
    causal mask here assumes a full-sequence pass; cached decoding is out of
    scope for this scaffold (see README exercise).
    """
    B, T, d_model = X.shape
    if n_heads % n_kv_heads != 0:
        raise ValueError("n_heads must be divisible by n_kv_heads")
    dk = Wq.shape[1] // n_heads
    if dk * n_heads != Wq.shape[1]:
        raise ValueError("Wq output dimension must equal n_heads * dk")
    if Wk.shape[1] != n_kv_heads * dk or Wv.shape[1] != n_kv_heads * dk:
        raise ValueError("Wk/Wv output dimension must equal n_kv_heads * dk")

    if past_kv != None:
        rows = past_kv.shape[0]
        K_past = past_kv[:rows / 2 - 1, ...]
        V_past = past_kv[rows / 2:, ...]

    

    Q = (X @ Wq).reshape(B, T, n_heads, dk).transpose(0, 2, 1, 3)
    K = (X @ Wk).reshape(B, T, n_kv_heads, dk).transpose(0, 2, 1, 3)
    V = (X @ Wv).reshape(B, T, n_kv_heads, dk).transpose(0, 2, 1, 3)

    if use_rope:
        cos, sin = rope_tables(T + position_offset, dk, base=rope_base)
        cos, sin = cos[position_offset:], sin[position_offset:]
        Q = apply_rope(Q, cos, sin)
        K = apply_rope(K, cos, sin)

    K = repeat_kv(K, n_heads // n_kv_heads)
    V = repeat_kv(V, n_heads // n_kv_heads)

    scores = (Q @ K.transpose(0, 1, 3, 2)) / np.sqrt(dk)
    if causal:
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = scores + np.where(mask, -1e9, 0.0)
    attn = softmax(scores, axis=-1)
    out_h = attn @ V
    out = out_h.transpose(0, 2, 1, 3).reshape(B, T, n_heads * dk) @ Wo

    

    return out, attn


# --------------------------------------------------------------------------- #
# KV-cache accounting
# --------------------------------------------------------------------------- #
def cache_bytes_per_token(
    *,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    dtype_bytes: int = 2,
    mla_latent_dim: int | None = None,
    mla_rope_dim: int = 0,
) -> dict:
    """KV-cache bytes for ONE token across all layers.

    Standard attention stores K and V for every KV head:
        2 * n_kv_heads * head_dim                       (elements per layer)
    MLA stores one compressed latent vector plus the decoupled RoPE key:
        mla_latent_dim + mla_rope_dim                   (elements per layer)
    """
    if mla_latent_dim is not None:
        per_layer_elements = mla_latent_dim + mla_rope_dim
        kind = "mla"
    else:
        per_layer_elements = 2 * n_kv_heads * head_dim
        kind = "mha" if n_kv_heads == n_heads else ("mqa" if n_kv_heads == 1 else "gqa")
    return {
        "kind": kind,
        "per_layer_elements": per_layer_elements,
        "per_token_bytes": per_layer_elements * n_layers * dtype_bytes,
    }


def kv_cache_bytes(
    *,
    batch: int,
    seq_len: int,
    n_layers: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    dtype_bytes: int = 2,
    mla_latent_dim: int | None = None,
    mla_rope_dim: int = 0,
) -> int:
    per_token = cache_bytes_per_token(
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        dtype_bytes=dtype_bytes,
        mla_latent_dim=mla_latent_dim,
        mla_rope_dim=mla_rope_dim,
    )["per_token_bytes"]
    return batch * seq_len * per_token


# Illustrative configs for self-check and demo. The Llama-3-8B numbers follow
# the public model config; the MLA row uses DeepSeek-V2's reported latent 512
# + decoupled RoPE 64 (576 elements per token per layer, 93.3% KV reduction
# vs DeepSeek 67B). Layer/head counts are a teaching approximation; always
# check the official paper/config before quoting numbers in an interview.
CONFIGS = {
    "MHA  (8B-style)": dict(
        n_layers=32, n_heads=32, n_kv_heads=32, head_dim=128, d_model=4096
    ),
    "GQA  (Llama-3-8B)": dict(
        n_layers=32, n_heads=32, n_kv_heads=8, head_dim=128, d_model=4096
    ),
    "MQA  (8B-style)": dict(
        n_layers=32, n_heads=32, n_kv_heads=1, head_dim=128, d_model=4096
    ),
    "MLA  (illustrative)": dict(
        n_layers=60,
        n_heads=128,
        n_kv_heads=1,
        head_dim=128,
        d_model=5120,
        mla_latent_dim=512,
        mla_rope_dim=64,
    ),
}

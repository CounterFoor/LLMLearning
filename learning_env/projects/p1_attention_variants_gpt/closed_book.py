"""P1 closed-book fixed-interface harness (CS336-style).

Closed-book rule: write ``closed_book_impl.py`` yourself first (AI autocomplete
off), then run ``--check``. Only after you pass (or are truly stuck) compare
with the reference code in ``model.py``.

Commands:
    python closed_book.py --init                 # create stub in workspace (never overwrites)
    python closed_book.py --check                # AST ban check + 13 hidden boundary tests
    python closed_book.py --check --impl PATH    # grade another implementation file

Policy enforced by AST (Abstract Syntax Tree) inspection of the impl:
    banned imports / attribute use: torch.nn, torch.nn.functional, torch.optim
    banned manual-softmax shortcuts: any ``.softmax`` / ``.log_softmax`` attribute
    banned reference imports: model, mla_lab, selfcheck, bench, train, challenge,
        milestones, data, closed_book
    allowed: torch tensor ops (matmul, exp, cat, arange, cos, sin, ...), math,
        standard library. Softmax must be written by hand with max subtraction.

Hidden tests compare every function against independent NumPy/loop math
(float64 reference cast to float32 tolerances) and against the P1 reference
``Attention`` layer conventions (pre-repeat_kv cache, split-half RoPE,
absolute position offset, full-cache rule).

Exit codes: 0 = all tests PASS and AST clean; 1 = failure or missing impl.
Results are written to ``workspace/projects/p1_attention_variants_gpt/closed_book_pass.json``.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]  # p1 dir -> projects -> learning_env -> repo root
WORKSPACE_DIR = REPO_ROOT / "workspace" / "projects" / "p1_attention_variants_gpt"
IMPL_PATH = WORKSPACE_DIR / "closed_book_impl.py"
PASS_JSON = WORKSPACE_DIR / "closed_book_pass.json"

BANNED_MODULES = ("torch.nn", "torch.optim")
BANNED_REFERENCE_IMPORTS = (
    "model",
    "mla_lab",
    "selfcheck",
    "bench",
    "train",
    "challenge",
    "milestones",
    "data",
    "closed_book",
)
BANNED_ATTRS = ("softmax", "log_softmax")

STUB = '''"""P1 closed-book implementation (write this from scratch, without peeking).

Rules (checked by ``python closed_book.py --check``):
- Allowed: torch tensor ops (matmul, exp, cat, arange, cos, sin, ...), math,
  standard library. Keep everything float32 and deterministic.
- Banned: imports or attribute use of torch.nn, torch.nn.functional, torch.optim;
  any ``.softmax`` / ``.log_softmax`` attribute call (write softmax manually with
  max subtraction); importing the project reference modules (model, mla_lab,
  selfcheck, bench, train, challenge, milestones, data, closed_book).
- Fill in every function below; do not change the names or parameter names.
  Run ``python closed_book.py --check`` to grade.

Reference conventions used across P1:
- Head layout for attention: q is (B, H, T_q, d); k, v are (B, G, T_k, d) with
  G = n_kv_heads and query head h reading KV head h // (H // G).
- Causal mask for non-square shapes is bottom-right aligned: the last query
  aligns with the last key; query i (0-based) has absolute position
  (T_k - T_q + i).
- RoPE uses the split-half convention on the last dimension, only on q and k.
- KV cache stores pre-repeat_kv K/V of shape (B, G, T, d); K is already rotated.
"""
from __future__ import annotations

import torch


def rmsnorm(x, weight, eps=1e-6):
    """Root Mean Square Layer Normalization over the last dim (no mean subtraction).

    Args:
      x: float32 tensor of shape (..., d), d >= 1.
      weight: float32 tensor of shape (d,).
      eps: positive float added inside the square root.

    Returns:
      float32 tensor with the same shape as x:
        out = x * rsqrt(mean(x ** 2, dim=-1, keepdim=True) + eps) * weight

    Notes:
      - All-zero rows with eps > 0 return zeros (not NaN).
      - Raise ValueError if weight.shape != (x.shape[-1],).
    """
    raise NotImplementedError("TODO: implement rmsnorm")


def build_rope_tables(seq_len, head_dim, base=10000.0):
    """Build RoPE cos/sin tables in the split-half convention used by apply_rope.

    Args:
      seq_len: int >= 1 (number of absolute positions 0 .. seq_len-1).
      head_dim: positive even int (d = 2 * half); odd head_dim raises ValueError.
      base: RoPE theta base (default 10000.0); base <= 0 raises ValueError.

    Returns:
      (cos, sin), each a float32 CPU tensor of shape (seq_len, head_dim // 2):
        half = head_dim // 2
        theta_i = base ** (-2 * i / head_dim),   i = 0 .. half-1
        freqs[p, i] = p * theta_i
        cos = cos(freqs), sin = sin(freqs)

    Notes:
      - Position 0 has cos = 1 and sin = 0 (no rotation).
      - This layout must be directly usable by apply_rope(x, cos, sin) where x
        has shape (..., T, head_dim) and matches P1's model.precompute_rope.
      - seq_len < 1 raises ValueError.
    """
    raise NotImplementedError("TODO: implement build_rope_tables")


def apply_rope(x, cos, sin):
    """Apply split-half rotary position embedding to the last dimension of x.

    Args:
      x: float32 tensor of shape (..., T, head_dim); head_dim must be even.
      cos, sin: float32 tensors of shape (T, head_dim // 2), e.g. from
        build_rope_tables(T, head_dim). They broadcast over leading dims.

    Returns:
      float32 tensor with the same shape as x:
        half = head_dim // 2
        x1, x2 = x[..., :half], x[..., half:]
        out = cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    Notes:
      - Works for 2D (T, d), 3D (B, T, d) and 4D (B, H, T, d) inputs.
      - Raise ValueError if head_dim is odd, x.ndim < 2, or cos/sin shapes do
        not match (T, head_dim // 2).
    """
    raise NotImplementedError("TODO: implement apply_rope")


def repeat_kv(x, n_rep):
    """Repeat each KV head ``n_rep`` times along the head dimension (dim=1).

    Args:
      x: float32 tensor of shape (B, G, T, dk).
      n_rep: int >= 1 (H // G). n_rep < 1 raises ValueError.

    Returns:
      float32 tensor of shape (B, G * n_rep, T, dk) where output head h equals
      input head h // n_rep (same as torch.repeat_interleave(x, n_rep, dim=1)),
      so query head h reads KV head h // n_rep.

    Notes:
      - n_rep == 1 returns a tensor equal to x.
    """
    raise NotImplementedError("TODO: implement repeat_kv")


def scaled_dot_product_attention(q, k, v, causal=True):
    """Manual softmax scaled dot-product attention (MHA shapes: same H for q/k/v).

    Args:
      q: float32 (B, H, T_q, d)
      k: float32 (B, H, T_k, d)
      v: float32 (B, H, T_k, d)
      causal: bool. If True, use a bottom-right aligned causal mask: query i
        (0-based) has absolute position (T_k - T_q + i) and may attend to key j
        iff j <= T_k - T_q + i. Requires T_q <= T_k, else raise ValueError.
        If False, all T_k keys are visible.

    Returns:
      float32 tensor (B, H, T_q, d):
        scores = (q @ k.transpose(-2, -1)) / sqrt(d)
        probs  = softmax(scores, dim=-1)   # implemented manually
        out    = probs @ v
      For causal=True, masked entries are excluded before softmax (masked keys
      contribute probability exactly 0, even if their keys/values are huge).

    Notes:
      - Implement softmax yourself: subtract the row max, exp, normalize, so
        large scores stay finite. Do not call torch.softmax / F.softmax /
        tensor.softmax.
      - Raise ValueError on shape mismatches (non-4D, H mismatch, d mismatch,
        T_k mismatch between k and v, T_q < 1, T_k < 1).
    """
    raise NotImplementedError("TODO: implement scaled_dot_product_attention")


def gqa_attention(q, k, v, n_kv_heads, causal=True):
    """Grouped-Query Attention supporting MHA (G=H), GQA and MQA (G=1).

    Args:
      q: float32 (B, H, T_q, d)
      k: float32 (B, G, T_k, d)   # pre-repeat_kv layout, G == n_kv_heads
      v: float32 (B, G, T_k, d)
      n_kv_heads: int G, must equal k.shape[1], satisfy 1 <= G <= H and
        H % G == 0 (otherwise ValueError).
      causal: same bottom-right aligned causal semantics as
        scaled_dot_product_attention.

    Returns:
      float32 tensor (B, H, T_q, d). Equivalent to repeat_kv(k, H // G),
      repeat_kv(v, H // G) followed by scaled_dot_product_attention; query
      head h reads KV head h // (H // G).
    """
    raise NotImplementedError("TODO: implement gqa_attention")


def causal_mask(seq_len_q, seq_len_k, sliding_window=None):
    """Boolean allowed-attention mask, bottom-right aligned, causal.

    Args:
      seq_len_q: int >= 1 (number of queries).
      seq_len_k: int >= 1 (number of keys).
      sliding_window: None or int w. None (and 0) means full causal attention.
        w > 0 keeps only keys with j >= pos_q - w + 1 (window of w positions
        including the query itself; w = 1 means each query sees only itself).
        w < 0 raises ValueError.

    Returns:
      torch.bool tensor of shape (seq_len_q, seq_len_k), True = allowed:
        pos_q(i) = seq_len_k - seq_len_q + i
        allowed(i, j) = (j <= pos_q(i))
                        and (w is None/<= 0 or j >= pos_q(i) - w + 1)

    Notes:
      - Rows with no allowed key (possible when seq_len_q > seq_len_k) are all
        False; the function does not raise for that case.
      - seq_len_q < 1 or seq_len_k < 1 raises ValueError.
    """
    raise NotImplementedError("TODO: implement causal_mask")


def qk_norm(q, k, weight_q, weight_k, eps=1e-6):
    """Per-head QK-Norm: RMSNorm on the last dim of q and k with separate weights.

    Args:
      q: float32 tensor (..., d), typically (B, H, T_q, d).
      k: float32 tensor (..., d), typically (B, G, T_k, d); head counts and
        sequence lengths may differ from q (GQA).
      weight_q: float32 (d,) applied to q.
      weight_k: float32 (d,) applied to k.
      eps: RMSNorm epsilon.

    Returns:
      (q_norm, k_norm) with the same shapes as q and k:
        q_norm = rmsnorm(q, weight_q, eps)
        k_norm = rmsnorm(k, weight_k, eps)
      In P1 this is called per head BEFORE RoPE (Qwen3 / GLM-4.5 style).
      Raise ValueError if weight_q does not match q's last dim or weight_k does
      not match k's last dim.
    """
    raise NotImplementedError("TODO: implement qk_norm")


def cached_decode_step(q, k, v, past_kv=None, position_offset=0, sliding_window=None):
    """One prefill/decode attention step with P1's pre-repeat_kv full-cache semantics.

    Args:
      q: float32 (B, H, T_new, d), new queries already QK-normed and
        RoPE-rotated with absolute positions
        position_offset .. position_offset + T_new - 1.
      k, v: float32 (B, G, T_new, d), new K/V in pre-repeat_kv layout; K is
        already RoPE-rotated, V is not rotated.
      past_kv: None or (K_past, V_past), each float32 (B, G, T_past, d),
        pre-repeat_kv, K already RoPE-rotated.
      position_offset: int absolute position of the first new token. Full-cache
        rule (same as P1 GPT.forward): if past_kv is None then position_offset
        must be 0 (T_past = 0); otherwise T_past must equal position_offset.
        Any mismatch raises ValueError.
      sliding_window: None / 0 = full causal; w > 0 keeps the last w keys per
        query (same semantics as causal_mask).

    Returns:
      (out, (K_full, V_full)) where:
        K_full = cat([K_past, k], dim=2), V_full = cat([V_past, v], dim=2)
          -> each (B, G, position_offset + T_new, d); cache keeps G KV heads
             (never repeat_kv before caching) and K is NOT rotated again.
        out: float32 (B, H, T_new, d) attention output for the new tokens only:
          scores = (q @ K_full_rep^T) / sqrt(d), then causal mask over absolute
          positions (key j is visible to new query i iff
          j <= position_offset + i, plus the sliding-window lower bound), then
          manual softmax and value mix. Equivalent to:
            causal_mask(T_new, T_total, sliding_window)
          because T_past == position_offset (bottom-right alignment).

    Notes:
      - Raise ValueError for shape mismatches (batch, head_dim, past_kv shapes,
        H % G != 0, position_offset < 0, non-integer T_new != k.shape[2], etc.).
    """
    raise NotImplementedError("TODO: implement cached_decode_step")
'''


# --------------------------------------------------------------------------- #
# AST policy check
# --------------------------------------------------------------------------- #
def _is_banned_module(name: str) -> bool:
    for banned in BANNED_MODULES:
        if name == banned or name.startswith(banned + "."):
            return True
    return False


def _attr_chain(node: ast.AST) -> tuple[str, list[str]] | None:
    """Return (root_name, [attr, ...]) for a pure Name/Attribute chain, else None."""
    attrs: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        attrs.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        attrs.reverse()
        return cur.id, attrs
    return None


def scan_forbidden(source: str) -> list[str]:
    """Return human-readable AST policy violations (empty list = clean)."""
    issues: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"line {exc.lineno}: SyntaxError: {exc.msg}"]

    torch_aliases: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                bound = alias.asname or name.split(".")[0]
                if name == "torch":
                    torch_aliases.add(alias.asname or "torch")
                if _is_banned_module(name):
                    issues.append(
                        f"line {node.lineno}: banned import '{name}' "
                        f"(torch.nn / torch.nn.functional / torch.optim are forbidden)"
                    )
                root = name.split(".")[0]
                if root in BANNED_REFERENCE_IMPORTS:
                    issues.append(
                        f"line {node.lineno}: banned reference import '{name}' "
                        f"(closed-book: do not import project modules)"
                    )
                if name.startswith("torch.nn") or name.startswith("torch.optim"):
                    torch_aliases.add(bound)  # already flagged; avoid noisy attr errors
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root = module.split(".")[0] if module else ""
            names = [a.name for a in node.names]
            if _is_banned_module(module):
                issues.append(
                    f"line {node.lineno}: banned import from '{module}' "
                    f"(torch.nn / torch.nn.functional / torch.optim are forbidden)"
                )
            elif module == "torch":
                for nm in names:
                    if nm in ("nn", "optim", "*"):
                        issues.append(
                            f"line {node.lineno}: banned import 'from torch import {nm}'"
                        )
                    if nm in BANNED_ATTRS:
                        issues.append(
                            f"line {node.lineno}: banned import 'from torch import {nm}' "
                            f"(implement softmax manually)"
                        )
            elif module == "torch.special" and any(nm in BANNED_ATTRS for nm in names):
                issues.append(
                    f"line {node.lineno}: banned import from 'torch.special' "
                    f"(implement softmax manually)"
                )
            if root in BANNED_REFERENCE_IMPORTS:
                issues.append(
                    f"line {node.lineno}: banned reference import from '{module}' "
                    f"(closed-book: do not import project modules)"
                )
            if module == "torch":
                for alias in node.names:
                    if alias.name == "nn":
                        torch_aliases.add(alias.asname or "nn")
        elif isinstance(node, ast.Attribute):
            chain = _attr_chain(node)
            if chain is not None:
                root_name, attrs = chain
                if root_name in torch_aliases:
                    if attrs and attrs[0] in ("nn", "optim"):
                        issues.append(
                            f"line {node.lineno}: banned attribute use "
                            f"'{root_name}.{'.'.join(attrs[:2])}'"
                        )
                    if attrs and attrs[-1] in BANNED_ATTRS:
                        issues.append(
                            f"line {node.lineno}: banned softmax shortcut "
                            f"'{root_name}.{'.'.join(attrs)}' (implement softmax manually)"
                        )
            if node.attr in BANNED_ATTRS:
                issues.append(
                    f"line {node.lineno}: banned softmax shortcut '.{node.attr}' "
                    f"(implement softmax manually: max subtract, exp, normalize)"
                )
        elif isinstance(node, ast.Call):
            # Best-effort: __import__("torch.nn") / importlib.import_module("torch.nn")
            func = node.func
            fname = func.id if isinstance(func, ast.Name) else (
                func.attr if isinstance(func, ast.Attribute) else ""
            )
            if fname in ("__import__", "import_module") and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    val = arg.value
                    if _is_banned_module(val) or val.split(".")[0] in BANNED_REFERENCE_IMPORTS:
                        issues.append(
                            f"line {node.lineno}: banned dynamic import '{val}'"
                        )
            if fname == "getattr" and len(node.args) >= 2:
                target = node.args[0]
                name_arg = node.args[1]
                if (
                    isinstance(target, ast.Name)
                    and target.id in torch_aliases
                    and isinstance(name_arg, ast.Constant)
                    and name_arg.value in ("nn", "optim", *BANNED_ATTRS)
                ):
                    issues.append(
                        f"line {node.lineno}: banned getattr(torch, '{name_arg.value}')"
                    )

    # Deduplicate while preserving order (Attribute walk visits torch.nn and torch.nn.functional).
    seen: set[str] = set()
    unique: list[str] = []
    for item in issues:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


# --------------------------------------------------------------------------- #
# Independent NumPy reference math (float64)
# --------------------------------------------------------------------------- #
def _np(x) -> np.ndarray:
    return np.asarray(x.detach().cpu().numpy(), dtype=np.float64)


def _np_rmsnorm(x, w, eps=1e-6):
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(ms + eps) * w


def _np_rope_tables(seq_len, head_dim, base=10000.0):
    half = head_dim // 2
    inv = np.array([base ** (-2.0 * i / head_dim) for i in range(half)], dtype=np.float64)
    pos = np.arange(seq_len, dtype=np.float64)[:, None]
    ang = pos * inv[None, :]
    return np.cos(ang), np.sin(ang)


def _np_apply_rope(x, cos, sin):
    x = np.asarray(x, dtype=np.float64)
    cos = np.asarray(cos, dtype=np.float64)
    sin = np.asarray(sin, dtype=np.float64)
    half = x.shape[-1] // 2
    T = x.shape[-2]
    shape = (1,) * (x.ndim - 2) + (T, half)
    c = cos.reshape(shape)
    s = sin.reshape(shape)
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)


def _np_sdpa(q, k, v, causal=True, sliding_window=None):
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    B, H, Tq, d = q.shape
    Tk = k.shape[2]
    scale = 1.0 / math.sqrt(d)
    out = np.zeros((B, H, Tq, d), dtype=np.float64)
    w = sliding_window if (sliding_window is not None and sliding_window > 0) else None
    for b in range(B):
        for h in range(H):
            for i in range(Tq):
                pos_q = Tk - Tq + i
                allowed = []
                for j in range(Tk):
                    if causal and j > pos_q:
                        continue
                    if w is not None and j < pos_q - w + 1:
                        continue
                    allowed.append(j)
                if not allowed:
                    raise AssertionError("internal: naive reference has an empty row")
                s = np.array(
                    [float(np.dot(q[b, h, i], k[b, h, j])) * scale for j in allowed],
                    dtype=np.float64,
                )
                s = s - s.max()
                e = np.exp(s)
                p = e / e.sum()
                out[b, h, i] = sum(p[t] * v[b, h, allowed[t]] for t in range(len(allowed)))
    return out


def _np_repeat_kv(x, n_rep):
    x = np.asarray(x, dtype=np.float64)
    return np.repeat(x, n_rep, axis=1)


# --------------------------------------------------------------------------- #
# Assertion helpers
# --------------------------------------------------------------------------- #
def _tensor_np(t, name, shape=None, dtype=torch.float32):
    if not isinstance(t, torch.Tensor):
        raise AssertionError(f"{name}: expected torch.Tensor, got {type(t).__name__}")
    if shape is not None and tuple(t.shape) != tuple(shape):
        raise AssertionError(f"{name}: shape {tuple(t.shape)} != expected {tuple(shape)}")
    if t.dtype != dtype:
        raise AssertionError(f"{name}: dtype {t.dtype} != expected {dtype}")
    return _np(t)


def _close(actual, expected, atol, rtol, label):
    diff = np.abs(actual - expected)
    tol = atol + rtol * np.abs(expected)
    if np.isnan(actual).any():
        raise AssertionError(f"{label}: output contains NaN")
    if not np.isfinite(actual).all():
        raise AssertionError(f"{label}: output contains inf")
    if (diff > tol).any():
        idx = np.unravel_index(int(np.argmax(diff)), diff.shape)
        raise AssertionError(
            f"{label}: max|diff|={float(diff.max()):.2e} at {idx} "
            f"(actual={float(actual[idx]):.6g}, expected={float(expected[idx]):.6g})"
        )
    return float(diff.max())


def _expect_value_error(fn, label):
    try:
        fn()
    except ValueError:
        return
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(
            f"{label}: expected ValueError, got {type(exc).__name__}: {exc}"
        ) from exc
    raise AssertionError(f"{label}: expected ValueError, but call succeeded")


# --------------------------------------------------------------------------- #
# Hidden boundary tests (each gets the loaded implementation module)
# --------------------------------------------------------------------------- #
def t01_rmsnorm_matches_naive(mod):
    torch.manual_seed(101)
    max_diff = 0.0
    for shape, eps in (((2, 3, 4), 1e-6), ((5, 3, 7), 1e-5), ((6,), 1e-6), ((2, 2, 1, 9), 1e-4)):
        d = shape[-1]
        x = torch.randn(*shape) * 3.0
        w = torch.randn(d) + 0.5
        out = mod.rmsnorm(x, w, eps=eps)
        got = _tensor_np(out, "rmsnorm", shape)
        max_diff = max(max_diff, _close(got, _np_rmsnorm(_np(x), _np(w), eps), 2e-5, 2e-5, f"rmsnorm{shape}"))
    # all-zero input must give zeros for eps > 0
    zero = torch.zeros(2, 5)
    z_out = mod.rmsnorm(zero, torch.ones(5), eps=1e-6).detach().cpu().numpy()
    if not np.all(z_out == 0.0):
        raise AssertionError(f"rmsnorm(zero): expected exact zeros, got {z_out}")
    return f"matches naive on 4 shapes incl odd dim 7; zero -> 0; max|diff|={max_diff:.1e}"


def t02_rmsnorm_unit_rms_and_validation(mod):
    torch.manual_seed(102)
    x = torch.randn(3, 6, 8) * 10.0
    w = torch.full((8,), 2.0)
    out = mod.rmsnorm(x, w, eps=1e-6)
    got = _tensor_np(out, "rmsnorm", (3, 6, 8))
    mean_sq = np.mean(got * got, axis=-1)
    if not np.allclose(mean_sq, 4.0, atol=2e-4, rtol=0.0):
        raise AssertionError(f"rmsnorm unit-RMS: mean(out^2) should be ~4.0, got {mean_sq}")
    # scaling x by a positive constant barely changes the normalized output
    out2 = _tensor_np(mod.rmsnorm(x * 4.0, w, eps=1e-6), "rmsnorm(4x)", (3, 6, 8))
    _close(out2, got, 2e-4, 2e-4, "rmsnorm scale invariance")
    _expect_value_error(lambda: mod.rmsnorm(x, torch.ones(7)), "rmsnorm wrong weight shape")
    return "weight=2 -> mean(out^2)=4; ~scale invariant; wrong weight shape raises ValueError"


def t03_build_rope_tables_layout(mod):
    max_diff = 0.0
    for seq_len, head_dim, base in ((1, 2, 10000.0), (6, 8, 10000.0), (9, 16, 500000.0), (5, 4, 1234.5)):
        cos, sin = mod.build_rope_tables(seq_len, head_dim, base=base)
        half = head_dim // 2
        c = _tensor_np(cos, "cos", (seq_len, half))
        s = _tensor_np(sin, "sin", (seq_len, half))
        nc, ns = _np_rope_tables(seq_len, head_dim, base=base)
        max_diff = max(
            max_diff,
            _close(c, nc, 2e-6, 2e-6, f"cos(T={seq_len},d={head_dim},base={base})"),
            _close(s, ns, 2e-6, 2e-6, f"sin(T={seq_len},d={head_dim},base={base})"),
        )
        if not np.allclose(c[0], np.ones(half), atol=1e-7) or not np.allclose(s[0], np.zeros(half), atol=1e-7):
            raise AssertionError("RoPE position 0 must have cos=1, sin=0")
    # default base and keyword call
    cos0, sin0 = mod.build_rope_tables(4, 6)
    _close(_tensor_np(cos0, "cos default", (4, 3)), _np_rope_tables(4, 6)[0], 2e-6, 2e-6, "default base")
    # frequency sanity: first channel angle = position * 1.0, last channel slower than base^-1
    c6, s6 = mod.build_rope_tables(2, 8, base=10000.0)
    c6 = _tensor_np(c6, "cos", (2, 4))
    s6 = _tensor_np(s6, "sin", (2, 4))
    ang = math.atan2(float(s6[1, 0]), float(c6[1, 0]))
    if abs(ang - 1.0) > 1e-5:
        raise AssertionError(f"theta_0 for head_dim=8 should be 1.0 rad at pos 1, got {ang}")
    _expect_value_error(lambda: mod.build_rope_tables(4, 7), "odd head_dim=7")
    _expect_value_error(lambda: mod.build_rope_tables(0, 8), "seq_len=0")
    return f"split-half (T, d/2) tables; pos0 cos=1 sin=0; odd head_dim ValueError; max|diff|={max_diff:.1e}"


def t04_apply_rope_rotation_and_identity(mod):
    torch.manual_seed(104)
    T, d = 12, 8
    cos, sin = mod.build_rope_tables(T, d)
    max_diff = 0.0
    for shape in ((T, d), (2, T, d), (2, 3, T, d)):
        x = torch.randn(*shape)
        out = mod.apply_rope(x, cos, sin)
        got = _tensor_np(out, f"apply_rope{shape}", shape)
        exp = _np_apply_rope(_np(x), _np(cos), _np(sin))
        max_diff = max(max_diff, _close(got, exp, 2e-5, 2e-5, f"apply_rope{shape}"))
        # norm preservation per vector
        n_in = np.sum(_np(x) ** 2, axis=-1)
        n_out = np.sum(got ** 2, axis=-1)
        _close(n_out, n_in, 1e-4, 1e-4, "RoPE norm preservation")
    # relative-position dot product identity: q_m . k_n depends only on n - m
    torch.manual_seed(105)
    q = torch.randn(1, 1, 1, d)
    k = torch.randn(1, 1, 1, d)
    max_drift = 0.0
    for delta in range(5):
        dots = []
        for m in range(7):
            qr = mod.apply_rope(q, cos[m : m + 1], sin[m : m + 1])
            kr = mod.apply_rope(k, cos[m + delta : m + delta + 1], sin[m + delta : m + delta + 1])
            dots.append(float((qr * kr).sum().item()))
        drift = max(dots) - min(dots)
        max_drift = max(max_drift, drift)
        if drift >= 1e-4:
            raise AssertionError(f"RoPE dot product not relative for delta={delta}: drift={drift:.2e}")
    _expect_value_error(
        lambda: mod.apply_rope(torch.randn(4, 7), cos[:, :3], sin[:, :3]), "odd head_dim=7"
    )
    _expect_value_error(
        lambda: mod.apply_rope(torch.randn(4, 8), cos[:5], sin[:5]), "cos length mismatch"
    )
    return f"split-half rotation + norm preserved; relative dot drift {max_drift:.1e} (<1e-4); max|diff|={max_diff:.1e}"


def t05_repeat_kv_grouping(mod):
    torch.manual_seed(106)
    x = torch.arange(2 * 3 * 1 * 5, dtype=torch.float32).reshape(2, 3, 1, 5)
    max_diff = 0.0
    for n_rep in (1, 2, 3, 4):
        y = mod.repeat_kv(x, n_rep)
        exp_shape = (2, 3 * n_rep, 1, 5)
        got = _tensor_np(y, f"repeat_kv n_rep={n_rep}", exp_shape)
        exp = _np_repeat_kv(_np(x), n_rep)
        max_diff = max(max_diff, _close(got, exp, 0.0, 0.0, f"repeat_kv n_rep={n_rep}"))
        for h in range(3 * n_rep):
            if not np.array_equal(got[:, h], _np(x)[:, h // n_rep]):
                raise AssertionError(f"repeat_kv: output head {h} should read KV head {h // n_rep}")
    # random non-contiguous input (transposed T and dk) and T=2
    xr = torch.randn(2, 4, 3, 6).transpose(-1, -2)  # non-contiguous view, T=6, dk=3
    yr = mod.repeat_kv(xr, 3)
    got = _tensor_np(yr, "repeat_kv non-contiguous", (2, 12, 6, 3))
    _close(got, _np_repeat_kv(_np(xr), 3), 0.0, 0.0, "repeat_kv non-contiguous")
    _expect_value_error(lambda: mod.repeat_kv(x, 0), "repeat_kv n_rep=0")
    _expect_value_error(lambda: mod.repeat_kv(x, -2), "repeat_kv n_rep=-2")
    return "h -> h // n_rep for n_rep 1..4, T=1, non-contiguous; n_rep<1 raises; exact match"


def t06_sdpa_matches_naive(mod):
    torch.manual_seed(107)
    max_diff = 0.0
    for (B, H, Tq, Tk, d, causal) in (
        (2, 3, 6, 6, 5, True),
        (2, 3, 6, 6, 5, False),
        (1, 2, 1, 1, 8, True),
        (2, 4, 4, 7, 3, False),
    ):
        q = torch.randn(B, H, Tq, d)
        k = torch.randn(B, H, Tk, d)
        v = torch.randn(B, H, Tk, d)
        out = mod.scaled_dot_product_attention(q, k, v, causal=causal)
        got = _tensor_np(out, f"sdpa{ (B,H,Tq,Tk,d,causal) }", (B, H, Tq, d))
        exp = _np_sdpa(_np(q), _np(k), _np(v), causal=causal)
        max_diff = max(max_diff, _close(got, exp, 3e-5, 3e-5, f"sdpa{(B,H,Tq,Tk,d,causal)}"))
    # scale check: scaling q by 4 must sharpen softmax like the 1/sqrt(d) formula
    torch.manual_seed(108)
    q = torch.randn(1, 2, 5, 4) * 4.0
    k = torch.randn(1, 2, 5, 4) * 4.0
    v = torch.randn(1, 2, 5, 4)
    got = _tensor_np(mod.scaled_dot_product_attention(q, k, v, causal=True), "sdpa scaled", (1, 2, 5, 4))
    _close(got, _np_sdpa(_np(q), _np(k), _np(v), causal=True), 4e-5, 4e-5, "sdpa 1/sqrt(d) scaling")
    # large logits and zero logits
    ql = torch.randn(2, 2, 4, 8) * 60.0
    kl = torch.randn(2, 2, 4, 8) * 60.0
    vl = torch.randn(2, 2, 4, 8)
    gotl = _tensor_np(mod.scaled_dot_product_attention(ql, kl, vl, causal=True), "sdpa large", (2, 2, 4, 8))
    _close(gotl, _np_sdpa(_np(ql), _np(kl), _np(vl), causal=True), 5e-5, 5e-5, "sdpa large logits")
    qz = torch.zeros(1, 2, 3, 4)
    kz = torch.zeros(1, 2, 3, 4)
    vz = torch.arange(3 * 4, dtype=torch.float32).reshape(1, 1, 3, 4).expand(1, 2, 3, 4).contiguous()
    gotz = _tensor_np(mod.scaled_dot_product_attention(qz, kz, vz, causal=True), "sdpa zeros", (1, 2, 3, 4))
    _close(gotz, _np_sdpa(_np(qz), _np(kz), _np(vz), causal=True), 2e-5, 2e-5, "sdpa zero scores")
    return f"matches naive (odd d=3/5, T=1, non-causal, large/zero logits); max|diff|={max_diff:.1e}"


def t07_sdpa_causal_alignment_and_masking(mod):
    torch.manual_seed(109)
    # T_q=1, T_k=5: the single query is the newest token -> sees all 5 keys
    q = torch.randn(1, 2, 1, 4)
    k = torch.randn(1, 2, 5, 4)
    v = torch.randn(1, 2, 5, 4)
    got = _tensor_np(mod.scaled_dot_product_attention(q, k, v, causal=True), "sdpa Tq=1 Tk=5", (1, 2, 1, 4))
    _close(got, _np_sdpa(_np(q), _np(k), _np(v), causal=True), 3e-5, 3e-5, "sdpa Tq=1,Tk=5 bottom-right")
    # T_q=3, T_k=5 bottom-right: queries sit at positions 2, 3, 4
    q3 = torch.randn(1, 2, 3, 4)
    got3 = _tensor_np(mod.scaled_dot_product_attention(q3, k, v, causal=True), "sdpa Tq=3 Tk=5", (1, 2, 3, 4))
    _close(got3, _np_sdpa(_np(q3), _np(k), _np(v), causal=True), 3e-5, 3e-5, "sdpa Tq=3,Tk=5 bottom-right")
    # square causal: query 0 sees only key 0 -> output == v[:, :, 0, :] exactly,
    # even if all future keys/values are huge (masking magnitude test)
    T, d = 6, 4
    qs = torch.randn(2, 2, T, d)
    ks = torch.randn(2, 2, T, d)
    vs = torch.randn(2, 2, T, d)
    ks[:, :, 1:, :] = 1000.0
    vs[:, :, 1:, :] = -777.0
    gots = _tensor_np(mod.scaled_dot_product_attention(qs, ks, vs, causal=True), "sdpa masked magnitude", (2, 2, T, d))
    if not np.isfinite(gots).all():
        raise AssertionError("causal SDPA produced non-finite output with huge masked keys")
    _close(gots[:, :, 0, :], _np(vs)[:, :, 0, :], 1e-5, 1e-5, "query 0 must equal v[:, :, 0] (masked keys contribute 0)")
    # T_q > T_k with causal: some query rows have no visible key -> ValueError
    _expect_value_error(
        lambda: mod.scaled_dot_product_attention(torch.randn(1, 2, 5, 4), torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4), causal=True),
        "causal T_q > T_k",
    )
    # non-causal allows T_q > T_k
    qn = torch.randn(1, 2, 4, 4)
    kn = torch.randn(1, 2, 2, 4)
    vn = torch.randn(1, 2, 2, 4)
    gotn = _tensor_np(mod.scaled_dot_product_attention(qn, kn, vn, causal=False), "sdpa noncausal Tq>Tk", (1, 2, 4, 4))
    _close(gotn, _np_sdpa(_np(qn), _np(kn), _np(vn), causal=False), 3e-5, 3e-5, "non-causal Tq=4,Tk=2")
    return "bottom-right alignment (Tq=1,Tk=5 & Tq=3,Tk=5); masked keys contribute 0; Tq>Tk causal raises"


def t08_gqa_attention_variants(mod):
    torch.manual_seed(110)
    cases = (
        ("GQA H=6 G=2", 2, 6, 2, 3, 7, 7, 4, True),
        ("MQA H=3 G=1", 2, 3, 1, 3, 6, 6, 5, True),
        ("MHA H=4 G=4", 2, 4, 4, 4, 5, 5, 4, False),
        ("GQA non-square H=4 G=2", 1, 4, 2, 2, 2, 6, 3, True),
    )
    max_diff = 0.0
    for name, B, H, G, n_rep, Tq, Tk, d, causal in cases:
        q = torch.randn(B, H, Tq, d)
        k = torch.randn(B, G, Tk, d)
        v = torch.randn(B, G, Tk, d)
        out = mod.gqa_attention(q, k, v, n_kv_heads=G, causal=causal)
        got = _tensor_np(out, name, (B, H, Tq, d))
        k_rep = _np_repeat_kv(_np(k), H // G)
        v_rep = _np_repeat_kv(_np(v), H // G)
        exp = _np_sdpa(_np(q), k_rep, v_rep, causal=causal)
        max_diff = max(max_diff, _close(got, exp, 4e-5, 4e-5, name))
        # identity with user's own repeat_kv + scaled_dot_product_attention
        if causal or Tq <= Tk:
            out2 = mod.scaled_dot_product_attention(
                q, mod.repeat_kv(k, H // G), mod.repeat_kv(v, H // G), causal=causal
            )
            _close(_tensor_np(out2, name + " repeated", (B, H, Tq, d)), got, 2e-5, 2e-5, name + " repeat identity")
    # explicit head mapping: query head h must equal a single-head GQA with KV head h // n_rep
    q = torch.randn(1, 6, 5, 4)
    k = torch.randn(1, 2, 5, 4)
    v = torch.randn(1, 2, 5, 4)
    out = _tensor_np(mod.gqa_attention(q, k, v, 2, causal=True), "gqa mapping", (1, 6, 5, 4))
    for h in range(6):
        single = _np_sdpa(_np(q[:, h : h + 1]), _np(k[:, h // 3 : h // 3 + 1]), _np(v[:, h // 3 : h // 3 + 1]), causal=True)
        _close(out[:, h : h + 1], single, 4e-5, 4e-5, f"query head {h} reads KV head {h // 3}")
    # validation
    _expect_value_error(lambda: mod.gqa_attention(q, k, v, 4, causal=True), "n_kv_heads mismatch with k.shape[1]")
    _expect_value_error(lambda: mod.gqa_attention(torch.randn(1, 6, 3, 4), torch.randn(1, 4, 3, 4), torch.randn(1, 4, 3, 4), 4, causal=True), "H % G != 0")
    _expect_value_error(lambda: mod.gqa_attention(q, k, v, 0, causal=True), "n_kv_heads=0")
    _expect_value_error(lambda: mod.gqa_attention(q, k, v, 3, causal=True), "n_kv_heads > H or mismatch")
    return f"GQA(6/2), MQA(3/1 odd), MHA(4/4), non-square; head h -> h//n_rep; invalid raises; max|diff|={max_diff:.1e}"


def t09_causal_mask_and_sliding_window(mod):
    for Tq, Tk in ((1, 1), (1, 5), (3, 5), (5, 5), (4, 9), (2, 1)):
        for w in (None, 0, 1, 2, 3, 20):
            mask = mod.causal_mask(Tq, Tk, sliding_window=w)
            if not isinstance(mask, torch.Tensor):
                raise AssertionError(f"causal_mask must return torch.Tensor, got {type(mask).__name__}")
            if mask.dtype != torch.bool:
                raise AssertionError(f"causal_mask dtype must be torch.bool, got {mask.dtype}")
            if tuple(mask.shape) != (Tq, Tk):
                raise AssertionError(f"causal_mask shape {tuple(mask.shape)} != {(Tq, Tk)}")
            exp = np.zeros((Tq, Tk), dtype=bool)
            ww = None if (w is None or w <= 0) else w
            for i in range(Tq):
                pos_q = Tk - Tq + i
                for j in range(Tk):
                    allowed = j <= pos_q
                    if ww is not None and j < pos_q - ww + 1:
                        allowed = False
                    exp[i, j] = allowed
            got = mask.numpy()
            if not np.array_equal(got, exp):
                raise AssertionError(
                    f"causal_mask(Tq={Tq},Tk={Tk},w={w}) mismatch:\n{got.astype(int)}\nexpected:\n{exp.astype(int)}"
                )
    # explicit edge: Tq=3, Tk=5, w=1 -> only the self key at positions 2, 3, 4
    m1 = mod.causal_mask(3, 5, sliding_window=1).numpy()
    exp1 = np.zeros((3, 5), dtype=bool)
    for i, p in enumerate((2, 3, 4)):
        exp1[i, p] = True
    if not np.array_equal(m1, exp1):
        raise AssertionError("sliding_window=1 must allow exactly the self key")
    # Tq=1, Tk=5, w=3 -> keys 2,3,4
    _w = mod.causal_mask(1, 5, sliding_window=3).numpy()
    if not np.array_equal(_w[0], np.array([False, False, True, True, True])):
        raise AssertionError(f"Tq=1,Tk=5,w=3 mask wrong: {_w}")
    _expect_value_error(lambda: mod.causal_mask(3, 5, sliding_window=-1), "negative sliding_window")
    _expect_value_error(lambda: mod.causal_mask(0, 5), "seq_len_q=0")
    _expect_value_error(lambda: mod.causal_mask(3, 0, sliding_window=2), "seq_len_k=0")
    return "naive mask match for 6 (Tq,Tk) x 6 windows; bool (Tq,Tk); w=1 self-only; invalid raises"


def t10_qk_norm_gqa_and_validation(mod):
    torch.manual_seed(111)
    max_diff = 0.0
    for (B, Hq, Hk, Tq, Tk, d) in ((2, 6, 2, 4, 4, 8), (1, 3, 1, 1, 5, 5), (2, 4, 4, 3, 7, 16)):
        q = torch.randn(B, Hq, Tq, d) * 2.0
        k = torch.randn(B, Hk, Tk, d) * 2.0
        wq = torch.randn(d) + 1.0
        wk = torch.randn(d) + 1.0
        q_out, k_out = mod.qk_norm(q, k, wq, wk, eps=1e-6)
        qg = _tensor_np(q_out, "qk_norm q", (B, Hq, Tq, d))
        kg = _tensor_np(k_out, "qk_norm k", (B, Hk, Tk, d))
        max_diff = max(
            max_diff,
            _close(qg, _np_rmsnorm(_np(q), _np(wq), 1e-6), 2e-5, 2e-5, "qk_norm q"),
            _close(kg, _np_rmsnorm(_np(k), _np(wk), 1e-6), 2e-5, 2e-5, "qk_norm k"),
        )
        # different weights must produce different outputs (q/k weights are not shared)
        q_alt, _ = mod.qk_norm(q, k, torch.ones(d), torch.ones(d), eps=1e-6)
        if np.allclose(qg, _tensor_np(q_alt, "qk_norm q ones", (B, Hq, Tq, d)), atol=1e-3) and not np.allclose(_np(wq), 1.0, atol=1e-3):
            raise AssertionError("qk_norm ignored weight_q")
    q = torch.randn(2, 4, 3, 8)
    k = torch.randn(2, 4, 3, 8)
    _expect_value_error(lambda: mod.qk_norm(q, k, torch.ones(7), torch.ones(8)), "weight_q shape mismatch")
    _expect_value_error(lambda: mod.qk_norm(q, k, torch.ones(8), torch.ones(9)), "weight_k shape mismatch")
    return f"per-head RMSNorm on q/k (GQA 6/2, MQA, odd d=5); weight validation; max|diff|={max_diff:.1e}"


def t11_cached_decode_step_equivalence(mod):
    torch.manual_seed(112)
    B, H, G, T, d = 2, 6, 2, 9, 4
    q = torch.randn(B, H, T, d)
    k = torch.randn(B, G, T, d)
    v = torch.randn(B, G, T, d)
    # independent full-sequence reference (GQA, causal)
    full = _np_sdpa(
        _np(q), _np_repeat_kv(_np(k), H // G), _np_repeat_kv(_np(v), H // G), causal=True
    )
    # prefill P=4 tokens, then decode the rest with chunk=2 and chunk=1
    P = 4
    out_pre, cache = mod.cached_decode_step(q[:, :, :P], k[:, :, :P], v[:, :, :P], past_kv=None, position_offset=0)
    if not (isinstance(cache, tuple) and len(cache) == 2):
        raise AssertionError("cached_decode_step must return (out, (K_full, V_full))")
    k_cache, v_cache = cache
    kc = _tensor_np(k_cache, "K cache", (B, G, P, d))
    vc = _tensor_np(v_cache, "V cache", (B, G, P, d))
    _close(kc, _np(k[:, :, :P]), 0.0, 0.0, "K cache must be pre-repeat_kv and NOT re-rotated")
    _close(vc, _np(v[:, :, :P]), 0.0, 0.0, "V cache content")
    pieces = [_tensor_np(out_pre, "prefill out", (B, H, P, d))]
    # chunk = 2 tokens at a time
    pos = P
    for end in (6, 8):
        out_c, cache = mod.cached_decode_step(
            q[:, :, pos:end], k[:, :, pos:end], v[:, :, pos:end], past_kv=cache, position_offset=pos
        )
        pieces.append(_tensor_np(out_c, f"chunk out pos={pos}", (B, H, end - pos, d)))
        pos = end
    # single-token steps for the last token
    out_1, cache = mod.cached_decode_step(q[:, :, pos:], k[:, :, pos:], v[:, :, pos:], past_kv=cache, position_offset=pos)
    pieces.append(_tensor_np(out_1, "single-token last", (B, H, T - pos, d)))
    kc = _tensor_np(cache[0], "final K cache", (B, G, T, d))
    vc = _tensor_np(cache[1], "final V cache", (B, G, T, d))
    _close(kc, _np(k), 0.0, 0.0, "final K cache equals concatenated input K")
    _close(vc, _np(v), 0.0, 0.0, "final V cache equals concatenated input V")
    cat = np.concatenate(pieces, axis=2)
    diff = _close(cat, full, 5e-5, 5e-5, "cached prefill+chunk2+chunk1 vs full GQA")
    # last-token output of the cached path equals the last-token slice of full
    _close(cat[:, :, -1:, :], full[:, :, -1:, :], 5e-5, 5e-5, "last-token cached == full last token")
    return f"prefill 4 + chunk 2,2 + token 1 == full GQA causal; cache keeps {G} KV heads; max|diff|={diff:.1e}"


def t12_cached_decode_step_window_and_errors(mod):
    torch.manual_seed(113)
    B, H, G, T, d, w = 2, 4, 2, 10, 4, 3
    q = torch.randn(B, H, T, d)
    k = torch.randn(B, G, T, d)
    v = torch.randn(B, G, T, d)
    full = _np_sdpa(
        _np(q), _np_repeat_kv(_np(k), H // G), _np_repeat_kv(_np(v), H // G),
        causal=True, sliding_window=w,
    )
    P = 5
    out_pre, cache = mod.cached_decode_step(
        q[:, :, :P], k[:, :, :P], v[:, :, :P], past_kv=None, position_offset=0, sliding_window=w
    )
    pieces = [_tensor_np(out_pre, "window prefill", (B, H, P, d))]
    pos = P
    while pos < T:
        end = min(T, pos + 2)
        out_c, cache = mod.cached_decode_step(
            q[:, :, pos:end], k[:, :, pos:end], v[:, :, pos:end],
            past_kv=cache, position_offset=pos, sliding_window=w,
        )
        pieces.append(_tensor_np(out_c, f"window decode pos={pos}", (B, H, end - pos, d)))
        pos = end
    cat = np.concatenate(pieces, axis=2)
    diff = _close(cat, full, 5e-5, 5e-5, "cached window=3 decode == full window=3 attention")
    # sliding_window=1: each new token sees only itself -> output == v broadcast over heads
    q1 = torch.randn(1, 4, 4, 4)
    k1 = torch.randn(1, 2, 4, 4)
    v1 = torch.randn(1, 2, 4, 4)
    o1, _ = mod.cached_decode_step(q1, k1, v1, past_kv=None, position_offset=0, sliding_window=1)
    expected = _np_repeat_kv(_np(v1), 2)
    _close(_tensor_np(o1, "window=1", (1, 4, 4, 4)), expected, 1e-5, 1e-5, "window=1 returns own value")
    # full-cache rule: past has T_past=4 but position_offset=3 -> ValueError
    _, cache = mod.cached_decode_step(q[:, :, :4], k[:, :, :4], v[:, :, :4], past_kv=None, position_offset=0)
    _expect_value_error(
        lambda: mod.cached_decode_step(q[:, :, 4:5], k[:, :, 4:5], v[:, :, 4:5], past_kv=cache, position_offset=3),
        "T_past != position_offset",
    )
    _expect_value_error(
        lambda: mod.cached_decode_step(q[:, :, :3], k[:, :, :3], v[:, :, :3], past_kv=None, position_offset=2),
        "past_kv None with position_offset != 0",
    )
    # H=6 not divisible by G=4
    _expect_value_error(
        lambda: mod.cached_decode_step(torch.randn(1, 6, 2, 4), torch.randn(1, 4, 2, 4), torch.randn(1, 4, 2, 4)),
        "H % G != 0",
    )
    # past_kv head count mismatch (past G=3 vs new G=2)
    past_bad = (torch.randn(1, 3, 2, 4), torch.randn(1, 3, 2, 4))
    _expect_value_error(
        lambda: mod.cached_decode_step(torch.randn(1, 4, 1, 4), torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4), past_kv=past_bad, position_offset=2),
        "past_kv G mismatch",
    )
    return f"cached window=3 == full window=3; w=1 returns own V; full-cache rule + shape errors raise; max|diff|={diff:.1e}"


def t13_matches_p1_attention_conventions(mod):
    """Compose closed-book functions to reproduce P1 model.Attention exactly."""
    from model import Attention, ModelConfig  # harness-side reference, not the impl

    max_diff = 0.0
    for name, kw in (
        ("GQA+RoPE", dict(qk_norm=False, window_size=0)),
        ("GQA+QK-Norm+RoPE", dict(qk_norm=True, window_size=0)),
        ("GQA+RoPE+window4", dict(qk_norm=False, window_size=4)),
    ):
        torch.manual_seed(114)
        cfg = ModelConfig(
            vocab_size=16, n_layer=1, n_head=4, n_kv_head=2, n_embd=32, block_size=16,
            use_rope=True, rope_base=10000.0, qk_norm=kw["qk_norm"], window_size=kw["window_size"],
        )
        attn = Attention(cfg).eval()
        x = torch.randn(2, 7, cfg.n_embd)
        with torch.no_grad():
            ref_out, _ = attn(x)

        B, T, C = x.shape
        H, G, dk = cfg.n_head, cfg.n_kv_head, cfg.head_dim
        q = (x @ attn.q_proj.weight.t()).view(B, T, H, dk).transpose(1, 2)
        k = (x @ attn.k_proj.weight.t()).view(B, T, G, dk).transpose(1, 2)
        v = (x @ attn.v_proj.weight.t()).view(B, T, G, dk).transpose(1, 2)
        if cfg.qk_norm:
            q, k = mod.qk_norm(q, k, attn.q_norm.weight, attn.k_norm.weight, eps=1e-6)
        cos, sin = mod.build_rope_tables(T, dk, base=cfg.rope_base)
        q = mod.apply_rope(q, cos, sin)
        k = mod.apply_rope(k, cos, sin)
        win = cfg.window_size if cfg.window_size > 0 else None
        out, (k_full, v_full) = mod.cached_decode_step(
            q, k, v, past_kv=None, position_offset=0, sliding_window=win
        )
        got_out = _tensor_np(out, name + " out", (B, H, T, dk))
        # compare attention output before o_proj (recover via ref attention weights? instead compare full layer)
        y = out.transpose(1, 2).contiguous().view(B, T, C)
        got_proj = _tensor_np(y @ attn.o_proj.weight.t(), name + " projected", (B, T, C))
        max_diff = max(max_diff, _close(got_proj, _np(ref_out), 8e-5, 8e-5, name + " full layer"))
        # cache layout matches Attention.forward(..., return_kv=True)
        with torch.no_grad():
            _, _, ref_kv = attn(x, return_kv=True)
        rk, rv = ref_kv
        _close(_tensor_np(k_full, name + " K cache", tuple(rk.shape)), _np(rk), 8e-5, 8e-5, name + " K cache vs Attention")
        _close(_tensor_np(v_full, name + " V cache", tuple(rv.shape)), _np(rv), 8e-5, 8e-5, name + " V cache vs Attention")
        # cached path: prefill 4 then decode 3 tokens matches full Attention output
        pre, cache = mod.cached_decode_step(
            q[:, :, :4], k[:, :, :4], v[:, :, :4], past_kv=None, position_offset=0, sliding_window=win
        )
        dec, cache = mod.cached_decode_step(
            q[:, :, 4:], k[:, :, 4:], v[:, :, 4:], past_kv=cache, position_offset=4, sliding_window=win
        )
        got_pre = _tensor_np(pre, name + " prefill", (B, H, 4, dk))
        got_dec = _tensor_np(dec, name + " decode", (B, H, 3, dk))
        cat = np.concatenate([got_pre, got_dec], axis=2)
        _close(cat, got_out, 5e-5, 5e-5, name + " prefill+decode == full closed-book")
        # compare the decoded slice against the reference full output slice
        y_dec = torch.from_numpy(got_dec.astype(np.float32)).transpose(1, 2).contiguous().view(B, 3, C)
        proj_dec = _tensor_np(y_dec @ attn.o_proj.weight.t(), name + " decoded slice", (B, 3, C))
        _close(proj_dec, _np(ref_out[:, 4:]), 8e-5, 8e-5, name + " decoded slice == full reference last 3")
    return f"composed closed-book ops reproduce Attention (RoPE/QK-Norm/window) + P1 cache layout; max|diff|={max_diff:.1e}"


TESTS = (
    ("rmsnorm matches naive math", t01_rmsnorm_matches_naive),
    ("rmsnorm unit RMS, scale invariance, validation", t02_rmsnorm_unit_rms_and_validation),
    ("build_rope_tables layout and values", t03_build_rope_tables_layout),
    ("apply_rope rotation, norm, relative-dot identity", t04_apply_rope_rotation_and_identity),
    ("repeat_kv grouping and edges", t05_repeat_kv_grouping),
    ("scaled_dot_product_attention matches naive math", t06_sdpa_matches_naive),
    ("sdpa causal alignment and masking magnitudes", t07_sdpa_causal_alignment_and_masking),
    ("gqa_attention == repeated-KV MHA for GQA/MQA/MHA", t08_gqa_attention_variants),
    ("causal_mask and sliding windows", t09_causal_mask_and_sliding_window),
    ("qk_norm GQA shapes and validation", t10_qk_norm_gqa_and_validation),
    ("cached_decode_step == full forward (chunks, cache layout)", t11_cached_decode_step_equivalence),
    ("cached_decode_step sliding window and error cases", t12_cached_decode_step_window_and_errors),
    ("closed-book composition matches P1 Attention conventions", t13_matches_p1_attention_conventions),
)


# --------------------------------------------------------------------------- #
# CLI actions
# --------------------------------------------------------------------------- #
def cmd_init() -> int:
    if IMPL_PATH.exists():
        print(f"[SKIP] {IMPL_PATH} already exists; not overwriting.")
        print("Edit it, then run: python closed_book.py --check")
        return 0
    IMPL_PATH.parent.mkdir(parents=True, exist_ok=True)
    IMPL_PATH.write_text(STUB, encoding="utf-8", newline="\n")
    print(f"[OK] created stub: {IMPL_PATH}")
    print("Next:")
    print("  1. Closed-book rule: AI autocomplete off, write the functions yourself first.")
    print("  2. Allowed: torch tensor ops + math. Banned: torch.nn, torch.nn.functional,")
    print("     torch.optim, .softmax/.log_softmax shortcuts, importing model/mla_lab/etc.")
    print("  3. Run: python closed_book.py --check")
    return 0


def _load_impl(path: Path):
    spec = importlib.util.spec_from_file_location("p1_closed_book_impl_under_test", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create import spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cmd_check(impl_path: Path) -> int:
    t0 = time.perf_counter()
    print("P1 closed-book check (fixed interface, hidden boundary tests)")
    print(f"  impl: {impl_path}")
    print("  policy: no torch.nn / torch.nn.functional / torch.optim; manual softmax;")
    print("          no importing project reference modules (model, mla_lab, ...)")

    if not impl_path.exists():
        print(f"[FAIL] implementation not found: {impl_path}")
        print("Run: python closed_book.py --init")
        print("Then implement the stub functions and run: python closed_book.py --check")
        return 1

    source = impl_path.read_text(encoding="utf-8")
    violations = scan_forbidden(source)
    if violations:
        print(f"[FAIL] AST policy: {len(violations)} violation(s)")
        for v in violations:
            print(f"  - {v}")
    else:
        print("[PASS] AST policy: no banned imports/attributes")

    results = []
    ast_clean = not violations
    mod = None
    load_error = None
    try:
        mod = _load_impl(impl_path)
    except Exception as exc:  # noqa: BLE001
        load_error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()

    if mod is not None:
        for name, fn in TESTS:
            try:
                detail = fn(mod)
                results.append({"name": name, "passed": True, "detail": detail})
                print(f"  [PASS] {name} ({detail})")
            except Exception as exc:  # noqa: BLE001
                msg = f"{type(exc).__name__}: {exc}"
                results.append({"name": name, "passed": False, "error": msg})
                print(f"  [FAIL] {name}: {msg}")
    else:
        for name, _ in TESTS:
            results.append({"name": name, "passed": False, "error": f"load failed: {load_error}"})
            print(f"  [FAIL] {name}: load failed")

    n_pass = sum(1 for r in results if r["passed"])
    n_total = len(TESTS)
    all_ok = ast_clean and mod is not None and n_pass == n_total
    elapsed = time.perf_counter() - t0

    print()
    print(f"Summary: {n_pass}/{n_total} tests PASS, AST {'clean' if ast_clean else 'VIOLATIONS'}, "
          f"{'PASS' if all_ok else 'FAIL'} ({elapsed:.2f}s)")
    if all_ok:
        print("Closed-book PASS: +1 extra badge [CB closed-book implementation].")
    else:
        failed = [r["name"] for r in results if not r["passed"]]
        if failed:
            print("Failed: " + "; ".join(failed))

    payload = {
        "schema": 1,
        "passed": bool(all_ok),
        "n_pass": n_pass,
        "n_total": n_total,
        "ast_clean": bool(ast_clean),
        "ast_violations": violations,
        "impl": str(impl_path),
        "checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duration_s": round(elapsed, 3),
        "results": results,
    }
    PASS_JSON.parent.mkdir(parents=True, exist_ok=True)
    PASS_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {PASS_JSON}")
    return 0 if all_ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="P1 closed-book fixed-interface harness")
    ap.add_argument("--init", action="store_true", help="create workspace stub (never overwrites)")
    ap.add_argument("--check", action="store_true", help="AST ban check + hidden boundary tests")
    ap.add_argument("--impl", default=None, help="path to an implementation file (default: workspace stub)")
    args = ap.parse_args()
    if args.init and args.check:
        ap.error("choose either --init or --check")
    if args.init:
        return cmd_init()
    if args.check:
        path = Path(args.impl).expanduser().resolve() if args.impl else IMPL_PATH
        return cmd_check(path)
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

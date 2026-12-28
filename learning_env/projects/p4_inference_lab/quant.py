"""P4 inference lab: symmetric quantization and 6-bit packing helpers.

Works on NumPy arrays and PyTorch tensors. Torch inputs are processed on CPU
through NumPy and converted back to the original backend/device, so the same
code runs on CPU, CUDA and Apple MPS (no float64 on device).

Conventions
-----------
- symmetric quantization (zero point = 0)
- int8: q in [-127, 127], scale = max|x| / 127
- int4: q in [-7, 7], one scale per group of `group_size` elements
- 6-bit: q in [-31, 31] (63 levels), stored as unsigned code = q + 32 in
  [0, 63]; 4 codes -> 3 bytes little-endian:
      w = a | (b << 6) | (c << 12) | (d << 18)
      bytes = [w & 0xFF, (w >> 8) & 0xFF, (w >> 16) & 0xFF]
  Same packing scheme as month_03_attention_variants/QA.md Q11.
"""
from __future__ import annotations

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

SIX_BIT_OFFSET = 32
SIX_BIT_QMAX = 31


# --------------------------------------------------------------------------- #
# Backend helpers
# --------------------------------------------------------------------------- #
def _is_torch(x) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def _to_numpy(x) -> np.ndarray:
    if _is_torch(x):
        return x.detach().to("cpu", dtype=torch.float32).numpy()
    return np.asarray(x)


def _out_float(arr: np.ndarray, like) -> np.ndarray | "torch.Tensor":
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if _is_torch(like):
        return torch.from_numpy(arr).to(like.device)
    return arr


def _out_int(arr: np.ndarray, like, dtype) -> np.ndarray | "torch.Tensor":
    arr = np.ascontiguousarray(arr, dtype=dtype)
    if _is_torch(like):
        return torch.from_numpy(arr).to(like.device)
    return arr


def _scale_bytes(scale_dtype) -> int:
    return np.dtype(scale_dtype).itemsize


def _round_scale(scale: np.ndarray, scale_dtype) -> np.ndarray:
    """Store the scale in `scale_dtype` (fp16 or fp32) and keep it float32."""
    dt = np.dtype(scale_dtype)
    if dt not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise ValueError("scale_dtype must be float16 or float32")
    floor = float(np.finfo(dt).tiny)
    s = np.maximum(scale, floor).astype(dt).astype(np.float32)
    return np.maximum(s, floor).astype(np.float32)


# --------------------------------------------------------------------------- #
# int8: per-token / per-channel symmetric quantization
# --------------------------------------------------------------------------- #
def quantize_int8(x, axis: int = -1, scale_dtype: str = "float32") -> dict:
    """Per-row symmetric int8 quantization along `axis`.

    axis=-1: one scale per row (per-token for (..., D) tensors).
    axis=-2: one scale per column (per-channel for (T, D) or (B, H, T, D)).
    """
    xnp = _to_numpy(x).astype(np.float32)
    if xnp.ndim == 0:
        raise ValueError("x must have at least one dimension")
    axis = axis % xnp.ndim
    moved = np.moveaxis(xnp, axis, -1)
    lead = moved.shape[:-1]
    C = moved.shape[-1]
    mat = moved.reshape(-1, C)
    scale = np.abs(mat).max(axis=-1, keepdims=True) / 127.0
    scale = _round_scale(scale, scale_dtype)
    q = np.clip(np.rint(mat / scale), -127, 127).astype(np.int8)
    q_full = np.moveaxis(q.reshape(lead + (C,)), -1, axis)
    s_full = np.moveaxis(scale.reshape(lead + (1,)), -1, axis)
    return {
        "q": _out_int(q_full, x, np.int8),
        "scale": _out_float(s_full, x),
        "axis": axis,
        "bits": 8,
        "scale_dtype": str(np.dtype(scale_dtype)),
    }


def dequantize_int8(pkg: dict):
    q = _to_numpy(pkg["q"]).astype(np.float32)
    s = _to_numpy(pkg["scale"]).astype(np.float32)
    return _out_float(q * s, pkg["q"])


def int8_per_token(x, scale_dtype: str = "float32") -> dict:
    """One scale per token row over the last dimension."""
    return quantize_int8(x, axis=-1, scale_dtype=scale_dtype)


def int8_per_channel(x, scale_dtype: str = "float32") -> dict:
    """One scale per feature column (axis -2: tokens for 2D, time for 4D)."""
    return quantize_int8(x, axis=-2, scale_dtype=scale_dtype)


# --------------------------------------------------------------------------- #
# int4: group-wise symmetric quantization (last dimension)
# --------------------------------------------------------------------------- #
def quantize_int4_group(x, group_size: int = 32, scale_dtype: str = "float32") -> dict:
    """Symmetric int4 in [-7, 7], one scale per `group_size` elements."""
    xnp = _to_numpy(x).astype(np.float32)
    if xnp.ndim == 0:
        raise ValueError("x must have at least one dimension")
    lead = xnp.shape[:-1]
    C = xnp.shape[-1]
    if group_size <= 0 or C % group_size != 0:
        raise ValueError(f"last dim {C} must be divisible by group_size {group_size}")
    ng = C // group_size
    g = xnp.reshape(-1, ng, group_size)
    scale = np.abs(g).max(axis=-1, keepdims=True) / 7.0
    scale = _round_scale(scale, scale_dtype)
    q = np.clip(np.rint(g / scale), -7, 7).astype(np.int8)
    return {
        "q": _out_int(q.reshape(xnp.shape), x, np.int8),
        "scale": _out_float(scale.reshape(lead + (ng,)), x),
        "group_size": int(group_size),
        "bits": 4,
        "scale_dtype": str(np.dtype(scale_dtype)),
    }


def dequantize_int4_group(pkg: dict):
    q = _to_numpy(pkg["q"]).astype(np.float32)
    s = _to_numpy(pkg["scale"]).astype(np.float32)
    gs = int(pkg["group_size"])
    C = q.shape[-1]
    ng = C // gs
    g = q.reshape(-1, ng, gs) * s.reshape(-1, ng, 1)
    return _out_float(g.reshape(q.shape), pkg["q"])


# --------------------------------------------------------------------------- #
# 6-bit packing: 4 codes x 6 bit -> 3 bytes little-endian
# --------------------------------------------------------------------------- #
def pack6(codes, signed: bool = False):
    """Pack 6-bit codes (last dim multiple of 4) into bytes.

    codes: integers in [0, 63], or signed [-32, 31] with signed=True.
    Output last dim is codes.shape[-1] * 3 // 4, dtype uint8.
    """
    c = _to_numpy(codes).astype(np.int64)
    if c.ndim == 0:
        raise ValueError("codes must have at least one dimension")
    if c.shape[-1] % 4 != 0:
        raise ValueError(f"last dim {c.shape[-1]} must be a multiple of 4")
    if signed:
        c = c + SIX_BIT_OFFSET
    if c.size and (int(c.min()) < 0 or int(c.max()) > 63):
        raise ValueError("codes must be in [0, 63] (or [-32, 31] with signed=True)")
    a = c.reshape(*c.shape[:-1], -1, 4)
    w = a[..., 0] | (a[..., 1] << 6) | (a[..., 2] << 12) | (a[..., 3] << 18)
    out = np.empty(a.shape[:-1] + (3,), dtype=np.uint8)
    out[..., 0] = w & 0xFF
    out[..., 1] = (w >> 8) & 0xFF
    out[..., 2] = (w >> 16) & 0xFF
    packed = out.reshape(*c.shape[:-1], c.shape[-1] * 3 // 4)
    return _out_int(packed, codes, np.uint8)


def unpack6(packed, n_codes: int | None = None):
    """Inverse of pack6; returns uint8 codes in [0, 63]."""
    p = _to_numpy(packed)
    if p.ndim == 0 or p.shape[-1] % 3 != 0:
        raise ValueError("packed last dim must be a multiple of 3")
    b = p.reshape(*p.shape[:-1], -1, 3).astype(np.int64)
    w = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
    c0 = w & 0x3F
    c1 = (w >> 6) & 0x3F
    c2 = (w >> 12) & 0x3F
    c3 = (w >> 18) & 0x3F
    codes = np.stack([c0, c1, c2, c3], axis=-1).reshape(*p.shape[:-1], -1)
    if n_codes is not None:
        if n_codes > codes.shape[-1]:
            raise ValueError(f"n_codes {n_codes} > unpacked {codes.shape[-1]}")
        codes = codes[..., :n_codes]
    return _out_int(codes, packed, np.uint8)


def quantize_6bit(x, group_size: int | None = None, scale_dtype: str = "float16") -> dict:
    """Symmetric 6-bit quantization + packing along the last dimension.

    group_size=None -> one scale per row; otherwise one scale per group.
    Returns packed uint8 codes, float scales and metadata.
    """
    xnp = _to_numpy(x).astype(np.float32)
    if xnp.ndim == 0:
        raise ValueError("x must have at least one dimension")
    C = xnp.shape[-1]
    if C % 4 != 0:
        raise ValueError(f"last dim {C} must be a multiple of 4 for 6-bit packing")
    if group_size is None:
        gs = C
    else:
        if group_size <= 0 or C % group_size != 0:
            raise ValueError(f"last dim {C} must be divisible by group_size {group_size}")
        gs = int(group_size)
    ng = C // gs
    g = xnp.reshape(-1, ng, gs)
    scale = np.abs(g).max(axis=-1, keepdims=True) / SIX_BIT_QMAX
    scale = _round_scale(scale, scale_dtype)
    q = np.clip(np.rint(g / scale), -SIX_BIT_OFFSET, SIX_BIT_QMAX).astype(np.int64)
    codes = (q + SIX_BIT_OFFSET).astype(np.uint8).reshape(xnp.shape)
    packed_np = _to_numpy(pack6(codes))
    return {
        "packed": _out_int(packed_np, x, np.uint8),
        "scale": _out_float(scale.reshape(xnp.shape[:-1] + (ng,)), x),
        "group_size": gs,
        "n_codes": C,
        "bits": 6,
        "scale_dtype": str(np.dtype(scale_dtype)),
    }


def dequantize_6bit(pkg: dict):
    codes = _to_numpy(unpack6(pkg["packed"], pkg["n_codes"])).astype(np.float32) - SIX_BIT_OFFSET
    s = _to_numpy(pkg["scale"]).astype(np.float32)
    gs = int(pkg["group_size"])
    C = int(pkg["n_codes"])
    ng = C // gs
    g = codes.reshape(-1, ng, gs) * s.reshape(-1, ng, 1)
    return _out_float(g.reshape(codes.shape), pkg["packed"])


# --------------------------------------------------------------------------- #
# Error and storage accounting
# --------------------------------------------------------------------------- #
def quant_error(x, x_hat) -> dict:
    """Max/mean absolute error, RMSE and relative L2 error."""
    a = _to_numpy(x).astype(np.float64)
    b = _to_numpy(x_hat).astype(np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    diff = a - b
    ref_l2 = float(np.sqrt(np.sum(a * a)))
    return {
        "max_abs": float(np.max(np.abs(diff))) if diff.size else 0.0,
        "mean_abs": float(np.mean(np.abs(diff))) if diff.size else 0.0,
        "rmse": float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0,
        "rel_l2": float(np.sqrt(np.sum(diff * diff)) / max(ref_l2, 1e-30)),
    }


def int8_storage_bytes(n_elements: int, n_scales: int, scale_bytes: int = 4) -> int:
    """1 byte per quantized value + one scale per row."""
    return int(n_elements) + int(n_scales) * int(scale_bytes)


def int4_storage_bytes(n_elements: int, group_size: int, scale_bytes: int = 4) -> int:
    """0.5 byte per value (2 per byte) + one scale per group."""
    if group_size <= 0 or n_elements % group_size != 0:
        raise ValueError("n_elements must be divisible by group_size")
    return int(n_elements) // 2 + (int(n_elements) // int(group_size)) * int(scale_bytes)


def sixbit_storage_bytes(n_elements: int, n_scales: int, scale_bytes: int = 2) -> int:
    """6 bits per value (4 codes -> 3 bytes) + one scale per group/row."""
    if n_elements % 4 != 0:
        raise ValueError("n_elements must be a multiple of 4 for 6-bit packing")
    return int(n_elements) * 3 // 4 + int(n_scales) * int(scale_bytes)


# --------------------------------------------------------------------------- #
# Quick self-tests
# --------------------------------------------------------------------------- #
def _quick_tests() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((8, 32)).astype(np.float32)

    p8 = int8_per_token(x)
    e8 = quant_error(x, dequantize_int8(p8))
    assert e8["max_abs"] <= float(np.abs(x).max()) / 127.0 / 2 + 1e-6, e8
    p8c = int8_per_channel(x)
    assert dequantize_int8(p8c).shape == x.shape

    p4 = quantize_int4_group(x, group_size=8)
    e4 = quant_error(x, dequantize_int4_group(p4))
    assert e4["rel_l2"] < 0.1, e4

    codes = rng.integers(0, 64, size=(4, 72), dtype=np.uint8)
    packed = pack6(codes)
    assert packed.shape == (4, 54), packed.shape
    assert np.array_equal(unpack6(packed).astype(np.uint8), codes)

    p6 = quantize_6bit(x, group_size=16)
    e6 = quant_error(x, dequantize_6bit(p6))
    assert e6["rel_l2"] < 0.05, e6

    print(f"quant.py quick tests PASS (int8 rel_l2={e8['rel_l2']:.5f}, "
          f"int4 rel_l2={e4['rel_l2']:.5f}, 6-bit rel_l2={e6['rel_l2']:.5f})")


if __name__ == "__main__":
    _quick_tests()

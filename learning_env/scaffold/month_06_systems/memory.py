"""Month 06 scaffold: training-memory accounting.

All formulas are order-of-magnitude estimates for interviews, not allocator
simulations. The activation factor (34x) is the commonly used Transformer
estimate from the Megatron-LM line of work; real frameworks differ.

Mixed-precision Adam convention used here:
    BF16 params + BF16 grads + FP32 master weights + FP32 Adam m + FP32 Adam v
    = 2 + 2 + 4 + 4 + 4 = 16 bytes per parameter, before activations/KV cache.
"""
from __future__ import annotations

GIB = 1024 ** 3


def bytes_to_gib(n_bytes: float) -> float:
    return n_bytes / GIB


def training_state_breakdown(
    n_params: float, dtype_bytes: int = 2, master_copy: bool = True
) -> dict:
    """Parameter / gradient / optimizer bytes for the *whole model*."""
    params = n_params * dtype_bytes
    grads = n_params * dtype_bytes
    master = n_params * 4 if master_copy else 0.0
    adam_m = n_params * 4
    adam_v = n_params * 4
    return {
        "params": params,
        "grads": grads,
        "master": master,
        "adam_m": adam_m,
        "adam_v": adam_v,
        "total": params + grads + master + adam_m + adam_v,
    }


def zero_state_per_gpu(
    n_params: float,
    stage: int,
    world_size: int,
    dtype_bytes: int = 2,
    master_copy: bool = True,
) -> dict:
    """Per-GPU model-state bytes for DDP (0) / ZeRO-1 / ZeRO-2 / ZeRO-3.

    ZeRO-1 shards optimizer state, ZeRO-2 also shards gradients, ZeRO-3 also
    shards parameters. world_size is the data-parallel group size.
    """
    if stage not in (0, 1, 2, 3):
        raise ValueError("stage must be 0, 1, 2, or 3")
    b = training_state_breakdown(n_params, dtype_bytes, master_copy)
    opt = b["master"] + b["adam_m"] + b["adam_v"]
    w = world_size
    if stage == 0:
        total = b["total"]
    elif stage == 1:
        total = b["params"] + b["grads"] + opt / w
    elif stage == 2:
        total = b["params"] + (b["grads"] + opt) / w
    else:  # stage 3 / FSDP
        total = b["total"] / w
    return {
        "stage": stage,
        "world_size": w,
        "params": b["params"] if stage < 3 else b["params"] / w,
        "grads": b["grads"] if stage < 2 else b["grads"] / w,
        "optimizer": opt if stage == 0 else opt / w,
        "total": total,
    }


def activation_bytes(
    batch: int,
    seq_len: int,
    hidden: int,
    n_layers: int,
    dtype_bytes: int = 2,
    checkpointing: bool = False,
) -> float:
    """Rough activation memory.

    factor 34: no activation checkpointing (Megatron-style estimate)
    factor 2 : activation checkpointing (store layer inputs, recompute inside)
    Both are approximations; sequence parallelism and fused kernels change them.
    """
    factor = 2 if checkpointing else 34
    return factor * batch * seq_len * hidden * n_layers * dtype_bytes


def kv_cache_bytes(
    batch: int,
    seq_len: int,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    dtype_bytes: int = 2,
) -> float:
    """K and V for every layer and KV head."""
    return 2 * batch * seq_len * n_layers * n_kv_heads * head_dim * dtype_bytes


def memory_report(
    *,
    n_params: float,
    n_layers: int,
    hidden: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    batch: int,
    seq_len: int,
    world_size: int,
    stage: int = 0,
    dtype_bytes: int = 2,
    checkpointing: bool = False,
    master_copy: bool = True,
) -> dict:
    state = zero_state_per_gpu(n_params, stage, world_size, dtype_bytes, master_copy)
    act = activation_bytes(batch, seq_len, hidden, n_layers, dtype_bytes, checkpointing)
    kv = kv_cache_bytes(batch, seq_len, n_layers, n_kv_heads, head_dim, dtype_bytes)
    total = state["total"] + act + kv
    return {
        "state_gib": bytes_to_gib(state["total"]),
        "activations_gib": bytes_to_gib(act),
        "kv_cache_gib": bytes_to_gib(kv),
        "total_gib": bytes_to_gib(total),
        "state_breakdown": state,
    }

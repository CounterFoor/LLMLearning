"""Month 06 scaffold: a deliberately rough parallel-plan enumerator.

Given a model, a cluster size and a GPU memory budget, enumerate (TP, PP, DP)
combinations and estimate per-GPU memory. This is a teaching tool: it ignores
fragmentation, CUDA context, communication buffers and recomputation scheduling
details. Always leave headroom (>10-20%) on real hardware.
"""
from __future__ import annotations

from memory import GIB, activation_bytes, kv_cache_bytes, zero_state_per_gpu


def pp_bubble_ratio(pp: int, microbatches: int) -> float:
    """Fraction of pipeline slots that are idle in a GPipe-style schedule.

    bubble = (PP - 1) / (PP + M - 1). 1F1B has the same asymptotic bubble but
    lower peak activation memory; see month_06_systems/simulations/pipeline_1f1b.py.
    """
    if pp <= 1:
        return 0.0
    if microbatches < 1:
        raise ValueError("microbatches must be >= 1")
    return (pp - 1) / (pp + microbatches - 1)


def estimate_config(
    *,
    n_params: float,
    n_layers: int,
    hidden: int,
    n_kv_heads: int,
    head_dim: int,
    batch: int,
    seq_len: int,
    world_size: int,
    tp: int,
    pp: int,
    stage: int = 3,
    checkpointing: bool = True,
    dtype_bytes: int = 2,
    master_copy: bool = True,
    microbatches: int = 8,
) -> dict:
    if world_size % (tp * pp) != 0:
        raise ValueError("world_size must be divisible by tp * pp")
    dp = world_size // (tp * pp)

    state = zero_state_per_gpu(
        n_params, stage=stage, world_size=dp,
        dtype_bytes=dtype_bytes, master_copy=master_copy,
    )
    state_per_gpu = state["total"] / tp

    act = activation_bytes(
        batch=batch, seq_len=seq_len, hidden=hidden, n_layers=n_layers,
        dtype_bytes=dtype_bytes, checkpointing=checkpointing,
    )
    # TP splits activations; PP holds ~1/pp of layers at a time.
    act_per_gpu = act / tp / pp
    # TP can split at most n_kv_heads ways; beyond that KV is replicated.
    # Compute the *total* KV once, then divide by the number of KV shards.
    # Dividing n_kv_heads inside kv_cache_bytes AND by TP again double-counts
    # the split (a bug caught by the curriculum audit).
    kv_total = kv_cache_bytes(
        batch=batch, seq_len=seq_len, n_layers=n_layers,
        n_kv_heads=n_kv_heads, head_dim=head_dim, dtype_bytes=dtype_bytes,
    )
    kv_per_gpu = kv_total / min(tp, n_kv_heads)
    total = state_per_gpu + act_per_gpu + kv_per_gpu
    return {
        "tp": tp,
        "pp": pp,
        "dp": dp,
        "stage": stage,
        "state_gib": state_per_gpu / GIB,
        "activations_gib": act_per_gpu / GIB,
        "kv_cache_gib": kv_per_gpu / GIB,
        "total_gib": total / GIB,
        "bubble_ratio": pp_bubble_ratio(pp, microbatches),
    }


def enumerate_plans(
    *,
    n_params: float,
    n_layers: int,
    hidden: int,
    n_kv_heads: int,
    head_dim: int,
    batch: int,
    seq_len: int,
    world_size: int,
    gpu_mem_gib: float,
    stage: int = 3,
    checkpointing: bool = True,
    tp_options=(1, 2, 4, 8),
    pp_options=(1, 2, 4, 8),
    headroom: float = 0.9,
):
    """Return all feasible plans, smallest estimated memory first."""
    out = []
    for tp in tp_options:
        for pp in pp_options:
            if world_size % (tp * pp) != 0:
                continue
            r = estimate_config(
                n_params=n_params, n_layers=n_layers, hidden=hidden,
                n_kv_heads=n_kv_heads, head_dim=head_dim,
                batch=batch, seq_len=seq_len, world_size=world_size,
                tp=tp, pp=pp, stage=stage, checkpointing=checkpointing,
            )
            r["fits"] = r["total_gib"] <= gpu_mem_gib * headroom
            out.append(r)
    out.sort(key=lambda r: (not r["fits"], r["total_gib"], r["bubble_ratio"]))
    return out

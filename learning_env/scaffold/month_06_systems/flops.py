"""Month 06 scaffold: FLOPs, training time, and MFU back-of-the-envelope math.

The standard estimate for a dense Transformer is 6 * N * D FLOPs, where N is
the number of parameters and D is the number of training tokens:
    forward  2 * N * D  (multiply-add counted as 2 FLOPs)
    backward 4 * N * D  (twice the forward cost)
Attention's S^2 term is added separately when you pass the sequence shape.
"""
from __future__ import annotations


def training_flops(
    n_params: float,
    tokens: float,
    n_layers: int | None = None,
    hidden: int | None = None,
    seq_len: int | None = None,
) -> dict:
    """Return model-only, attention-only, and total training FLOPs.

    attention term: 12 * n_layers * hidden * tokens * seq_len
    Derivation sketch: per layer per step, QK^T and AV cost 4*B*S^2*hidden
    forward; backward ~2x; total ~12*L*B*S^2*hidden. Multiply by steps
    (tokens/(B*S)) -> 12*L*hidden*tokens*S.
    """
    model = 6.0 * n_params * tokens
    attention = 0.0
    if n_layers is not None and hidden is not None and seq_len is not None:
        attention = 12.0 * n_layers * hidden * tokens * seq_len
    return {
        "model_flops": model,
        "attention_flops": attention,
        "total_flops": model + attention,
    }


def training_time_seconds(
    flops: float, n_gpus: int, peak_flops_per_gpu: float, mfu: float
) -> float:
    """Ideal wall-clock time; mfu = achieved / peak (0-1)."""
    if mfu <= 0:
        raise ValueError("mfu must be positive")
    return flops / (n_gpus * peak_flops_per_gpu * mfu)


def gpu_hours(flops: float, peak_flops_per_gpu: float, mfu: float) -> float:
    """GPU-hours = total work / (one GPU's achieved FLOPs per second * 3600)."""
    return flops / (peak_flops_per_gpu * mfu * 3600.0)


def tokens_for_chinchilla(n_params: float, tokens_per_param: float = 20.0) -> float:
    """Chinchilla-style compute-optimal token count (rough rule of thumb)."""
    return n_params * tokens_per_param


def mfu_from_time(
    flops: float, n_gpus: int, peak_flops_per_gpu: float, seconds: float
) -> float:
    return flops / (n_gpus * peak_flops_per_gpu * seconds)


def human_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}min"
    if seconds < 86400:
        return f"{seconds / 3600:.2f}h"
    return f"{seconds / 86400:.2f}d"

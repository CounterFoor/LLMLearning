"""Model presets for the Month 08 pretraining lab.

The tiny preset is the default: it must run a training loop on CPU in seconds.
The 100M preset is a realistic starting point for a single GPU; it is NOT
trained by selfcheck.py.
"""
from __future__ import annotations

from model import ModelConfig

PRESETS = {
    # CPU smoke test / overfit sanity check
    "tiny": ModelConfig(
        vocab_size=64, n_layer=2, n_head=4, n_kv_head=2,
        n_embd=64, block_size=64, dropout=0.0, tie_weights=True,
    ),
    # A slightly larger debugging model (~1M params)
    "debug_1m": ModelConfig(
        vocab_size=256, n_layer=4, n_head=4, n_kv_head=2,
        n_embd=128, block_size=128, dropout=0.0, tie_weights=True,
    ),
    # ~100M total parameters (embedding included); suitable for 0.05B-scale ablations
    "small_100m": ModelConfig(
        vocab_size=32000, n_layer=12, n_head=12, n_kv_head=4,
        n_embd=768, block_size=1024, dropout=0.0, tie_weights=True,
    ),
    # ~300M total parameters; closer to the upper end of the suggested 0.05B-0.5B range
    "medium_300m": ModelConfig(
        vocab_size=32000, n_layer=24, n_head=16, n_kv_head=4,
        n_embd=1024, block_size=1024, dropout=0.0, tie_weights=True,
    ),
}


def get_preset(name: str) -> ModelConfig:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    return PRESETS[name]


if __name__ == "__main__":
    from model import GPT

    for name, cfg in PRESETS.items():
        m = GPT(cfg)
        print(
            f"{name:12s} params={m.num_params()/1e6:8.2f}M "
            f"non_emb={m.num_params(non_embedding=True)/1e6:8.2f}M "
            f"layers={cfg.n_layer} heads={cfg.n_head} kv={cfg.n_kv_head} "
            f"d_model={cfg.n_embd} block={cfg.block_size}"
        )

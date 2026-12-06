"""Self-check for the Month 02 (MHA) scaffold.

Runs the backward finite-difference check and a reference forward shape test.
It does NOT require the learner's attention_scratch.py to be implemented.

    python selfcheck.py
"""
from __future__ import annotations

import sys

import numpy as np

from backward_lab import run_check
from reference_attention import ReferenceAttention


def check_reference_forward() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(0, 0.1, (2, 8, 16))
    ref = ReferenceAttention(d_model=16, n_heads=4, seed=0)
    out, attn = ref.forward(X, causal=True, position=True)
    assert out.shape == (2, 8, 16), out.shape
    assert attn.shape == (2, 4, 8, 8), attn.shape
    assert np.allclose(attn.sum(axis=-1), 1.0), "attention rows must sum to 1"
    # Causal: position 0 cannot attend to the future.
    assert np.allclose(attn[:, :, 0, 1:], 0.0), "causal mask failed"


def main() -> int:
    print("Month 02 scaffold self-check")
    try:
        check_reference_forward()
        print("  [PASS] reference forward shapes / causal mask")
    except Exception as exc:  # noqa: BLE001
        print(f"  [FAIL] reference forward: {exc}")
        return 1
    ok = run_check(seed=0)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

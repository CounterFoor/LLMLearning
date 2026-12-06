"""Self-check for the Month 07 FlashAttention lab.

    python selfcheck.py
"""
from __future__ import annotations

import sys

import numpy as np

from flash_attention import flash_attention_forward, naive_attention


def check_equivalence() -> None:
    rng = np.random.default_rng(0)
    B, H, T, dk = 2, 4, 48, 16
    Q = rng.normal(0, 0.2, (B, H, T, dk))
    K = rng.normal(0, 0.2, (B, H, T, dk))
    V = rng.normal(0, 0.2, (B, H, T, dk))
    for causal in (True, False):
        ref, _ = naive_attention(Q, K, V, causal=causal)
        for block in (8, 16, 32, 48):
            out = flash_attention_forward(Q, K, V, block_size=block, causal=causal)
            err = float(np.max(np.abs(out - ref)))
            assert err < 1e-10, (causal, block, err)


def check_causal_blocking() -> None:
    rng = np.random.default_rng(1)
    B, H, T, dk = 1, 2, 32, 8
    Q = rng.normal(0, 0.2, (B, H, T, dk))
    K = rng.normal(0, 0.2, (B, H, T, dk))
    V = rng.normal(0, 0.2, (B, H, T, dk))
    ref, _ = naive_attention(Q, K, V, causal=True)
    out = flash_attention_forward(Q, K, V, block_size=8, causal=True)
    assert float(np.max(np.abs(out - ref))) < 1e-10

    # Perturb only the last (future) value; earlier outputs must not change.
    V2 = V.copy()
    V2[:, :, -1] += 10.0
    out2 = flash_attention_forward(Q, K, V2, block_size=8, causal=True)
    assert np.allclose(out[:, :, :-1], out2[:, :, :-1], atol=1e-12)


def main() -> int:
    print("Month 07 synthesis self-check")
    for name, fn in [
        ("tiled attention == naive attention", check_equivalence),
        ("causal blocking", check_causal_blocking),
    ]:
        try:
            fn()
            print(f"  [PASS] {name}")
        except Exception as exc:  # noqa: BLE001
            print(f"  [FAIL] {name}: {exc}")
            return 1
    print("\nAll checks PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

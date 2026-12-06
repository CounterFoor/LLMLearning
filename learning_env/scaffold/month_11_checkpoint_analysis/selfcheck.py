"""Self-check for the Month 11 checkpoint analysis."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from analyze import compare_seeds, find_inflection, make_demo, read_csv, summarize

HERE = Path(__file__).resolve().parent


def main() -> int:
    print("Month 11 checkpoint-analysis self-check")
    path, rows = make_demo(HERE / "artifacts", seed=0)
    steps = [r["step"] for r in rows]
    vals = [r["capability"] for r in rows]
    inf = find_inflection(steps, vals)
    assert 40 <= inf["step"] <= 60, inf
    print(f"  [PASS] demo inflection near step 50 (got {inf['step']})")

    summary = summarize(steps, vals)
    assert summary["end"] > summary["start"], summary
    print("  [PASS] capability grows over training")

    curves = []
    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed)
        curves.append(np.array([1 / (1 + np.exp(-(s - 50) / 6.0)) + rng.normal(0, 0.02) for s in steps]))
    comp = compare_seeds(curves)
    assert comp["effect_to_noise_end"] > 3, comp
    print(f"  [PASS] effect/noise at end = {comp['effect_to_noise_end']:.1f}")

    steps2, vals2, _ = read_csv(path, "capability")
    assert steps2 == steps and len(vals2) == len(vals)
    print("  [PASS] CSV round-trip")
    print("\nAll checks PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

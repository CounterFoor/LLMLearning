"""Self-check for the Month 14 scaling fit."""
from __future__ import annotations

import sys

import numpy as np

from fit_scaling import fit_power_law, predict, ten_x_plan


def main() -> int:
    print("Month 14 scaling self-check")
    rng = np.random.default_rng(0)
    N = np.array([0.05e9, 0.1e9, 0.2e9, 0.4e9, 0.8e9])
    L = 0.5 + 2.0 * N ** (-0.3)  # noiseless: parameters should be identifiable
    fit = fit_power_law(N, L)
    assert abs(fit["alpha"] - 0.3) < 0.02, fit
    assert abs(fit["c"] - 0.5) < 0.02, fit
    assert fit["rmse"] < 1e-4, fit
    print(f"  [PASS] recovered alpha={fit['alpha']:.3f}, c={fit['c']:.3f}, rmse={fit['rmse']:.2e}")

    # With few noisy points, the parameters are poorly identifiable; the fit can
    # still interpolate well. This is the lesson, not a bug.
    Ln = L + rng.normal(0, 0.003, len(N))
    fitn = fit_power_law(N, Ln)
    assert fitn["rmse"] < 0.01, fitn
    print(f"  [PASS] noisy fit rmse={fitn['rmse']:.4f} (parameters may not be unique)")

    p_current = float(predict(fit, 0.1e9))
    p_10x = float(predict(fit, 1.0e9))
    assert p_10x < p_current, (p_current, p_10x)
    assert p_10x > fit["c"], (p_10x, fit["c"])
    print(f"  [PASS] 10x prediction {p_current:.4f} -> {p_10x:.4f} (above floor {fit['c']:.3f})")

    plan = ten_x_plan(fit, current_N=0.1e9, current_tokens=2e9, current_gpuh=10)
    assert plan["plan"]["gpuh"] == 100
    assert len(plan["risks"]) >= 3
    print("  [PASS] 10x plan has assumptions/risks")

    try:
        fit_power_law([1, 2], [1, 2])
    except ValueError:
        print("  [PASS] <3 points rejected")
    else:
        print("  [FAIL] <3 points accepted")
        return 1
    print("\nAll checks PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

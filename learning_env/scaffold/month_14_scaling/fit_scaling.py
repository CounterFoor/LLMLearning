"""Simple scaling-law fitting for the Month 14 lab.

Model: L(N) = c + a * N^(-alpha). We grid-search c, then fit a straight line
in log-log space. This is deliberately simple; real work should fit with
uncertainty and validate at an intermediate scale.

    python fit_scaling.py --demo
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def fit_power_law(N, L):
    """Return dict(c, a, alpha, rmse, predictions). N and L are 1-D arrays.

    For each candidate alpha, the model L = c + a*N^(-alpha) is linear in (c,a);
    solve it with least squares and keep the alpha with the lowest RMSE.
    """
    N = np.asarray(N, dtype=float)
    L = np.asarray(L, dtype=float)
    if len(N) < 3:
        raise ValueError("need at least 3 points")
    order = np.argsort(N)
    N, L = N[order], L[order]
    best = None
    for alpha in np.linspace(0.01, 2.0, 2000):
        X = np.column_stack([np.ones_like(N), N ** (-alpha)])
        coef, *_ = np.linalg.lstsq(X, L, rcond=None)
        c, a = float(coef[0]), float(coef[1])
        pred = X @ coef
        rmse = float(np.sqrt(np.mean((pred - L) ** 2)))
        if best is None or rmse < best["rmse"]:
            best = {"c": c, "a": a, "alpha": float(alpha),
                    "rmse": rmse, "predictions": pred.tolist()}
    if best is None:
        raise ValueError("fit failed")
    return best


def predict(fit: dict, N):
    N = np.asarray(N, dtype=float)
    return fit["c"] + fit["a"] * N ** (-fit["alpha"])


def ten_x_plan(fit: dict, current_N: float, current_tokens: float, current_gpuh: float):
    """Very rough 10x-compute plan; explicitly lists assumptions."""
    ten_x_gpuh = current_gpuh * 10
    # Chinchilla-style: scale N and D roughly together for a 10x compute budget.
    scale = 10 ** 0.5
    plan_N = current_N * scale
    plan_tokens = current_tokens * scale
    return {
        "assumptions": ["same architecture/data distribution", "hyperparameters scale by rule",
                        "no data bottleneck", "MFU roughly unchanged"],
        "current": {"N": current_N, "tokens": current_tokens, "gpuh": current_gpuh},
        "plan": {"N": plan_N, "tokens": plan_tokens, "gpuh": ten_x_gpuh},
        "predicted_loss": float(predict(fit, plan_N)),
        "risks": ["data repetition / quality ceiling", "LR/schedule not re-tuned",
                  "evaluation contamination", "architecture changes invalidate fit"],
    }


def demo():
    rng = np.random.default_rng(0)
    N = np.array([0.05e9, 0.1e9, 0.2e9, 0.4e9, 0.8e9])
    L = 0.5 + 2.0 * N ** (-0.3) + rng.normal(0, 0.005, len(N))
    fit = fit_power_law(N, L)
    print("fit:", json.dumps({k: fit[k] for k in ("c", "a", "alpha", "rmse")}, indent=2))
    for n, l, p in zip(N, L, fit["predictions"]):
        print(f"N={n/1e9:5.2f}B  observed={l:.4f}  pred={p:.4f}")
    plan = ten_x_plan(fit, current_N=0.1e9, current_tokens=2e9, current_gpuh=10)
    print("10x plan:", json.dumps(plan, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    demo()
    return 0


if __name__ == "__main__":
    sys.exit(main())

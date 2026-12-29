"""Scaling-law fitting and compute-optimal allocation (NumPy only).

Model (Chinchilla Approach 3 form):

    L(N, D) = E + A / N^alpha + B / D^beta

For fixed (alpha, beta) the model is LINEAR in (E, A, B), so we grid-search
(alpha, beta) and solve a 3-variable least-squares problem at every grid point
(variable projection), then refine locally around the best grid point.  No
SciPy, no randomness, fully deterministic.

Also provides the closed-form compute-optimal allocation:

    C = 6 N D,   minimize L(N, D) s.t. 6ND = C
    N_opt = G * (C/6)^a,  G = (alpha*A / (beta*B))^(1/(alpha+beta)),  a = beta/(alpha+beta)
    D_opt = C / (6 N_opt)

and a data-driven heuristic for suggesting lr / batch / warmup at the target
scale from the student's own query log (see `suggest_hyperparams`).
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

MIN_FIT_POINTS = 10          # minimum number of runs for a well-posed fit
ALPHA_BOUNDS = (0.05, 0.80)
BETA_BOUNDS = (0.05, 0.80)
COARSE_STEP = 0.02
REFINE_ROUNDS = 4


def predict_loss(fit: dict, n: float, d: float) -> float:
    """Evaluate a fitted L(N, D) = E + A/N^alpha + B/D^beta."""
    return float(
        fit["E"] + fit["A"] * float(n) ** (-fit["alpha"]) + fit["B"] * float(d) ** (-fit["beta"])
    )


def compute_optimal(fit: dict, compute_flops: float) -> dict:
    """Closed-form compute-optimal (N_opt, D_opt) for a budget of `compute_flops`.

    Uses C = 6 N D.  Exact for the unconstrained Chinchilla-form surface with
    positive A, B, alpha, beta.
    """
    a, b = float(fit["alpha"]), float(fit["beta"])
    A, B = float(fit["A"]), float(fit["B"])
    if not (a > 0 and b > 0 and A > 0 and B > 0 and compute_flops > 0):
        raise ValueError("compute_optimal needs positive A, B, alpha, beta, compute_flops")
    c6 = float(compute_flops) / 6.0
    g = (a * A / (b * B)) ** (1.0 / (a + b))
    n_opt = g * c6 ** (b / (a + b))
    d_opt = c6 / n_opt
    loss = predict_loss(fit, n_opt, d_opt)
    return {
        "n_opt": float(n_opt),
        "d_opt": float(d_opt),
        "loss": float(loss),
        "tokens_per_param": float(d_opt / n_opt),
        "compute_flops": float(compute_flops),
    }


def _solve_linear(n: np.ndarray, d: np.ndarray, y: np.ndarray, alpha: float, beta: float):
    """Least squares for (E, A, B) at fixed (alpha, beta)."""
    x1 = n ** (-alpha)
    x2 = d ** (-beta)
    X = np.column_stack([np.ones_like(y), x1, x2])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    resid = y - pred
    rmse = float(np.sqrt(np.mean(resid * resid)))
    return coef, pred, resid, rmse


def fit_chinchilla(
    n: Iterable[float],
    d: Iterable[float],
    loss: Iterable[float],
    alpha_bounds: Sequence[float] = ALPHA_BOUNDS,
    beta_bounds: Sequence[float] = BETA_BOUNDS,
    coarse_step: float = COARSE_STEP,
    refine_rounds: int = REFINE_ROUNDS,
) -> dict:
    """Fit L(N, D) = E + A/N^alpha + B/D^beta by variable projection.

    Returns a dict with E, A, alpha, B, beta, rmse, r2, predictions, residuals,
    n_points.  Raises ValueError if fewer than 5 finite points are given.
    """
    n = np.asarray(list(n), dtype=float)
    d = np.asarray(list(d), dtype=float)
    y = np.asarray(list(loss), dtype=float)
    if not (len(n) == len(d) == len(y)):
        raise ValueError("n, d, loss must have the same length")
    mask = np.isfinite(n) & np.isfinite(d) & np.isfinite(y) & (n > 0) & (d > 0)
    n, d, y = n[mask], d[mask], y[mask]
    if len(y) < 5:
        raise ValueError(f"need at least 5 finite points to fit 5 parameters, got {len(y)}")

    a_lo, a_hi = alpha_bounds
    b_lo, b_hi = beta_bounds
    best = None

    def consider(alpha: float, beta: float) -> None:
        nonlocal best
        coef, pred, resid, rmse = _solve_linear(n, d, y, alpha, beta)
        e, a_, b_ = float(coef[0]), float(coef[1]), float(coef[2])
        if not (a_ > 0 and b_ > 0 and e > 0):
            return
        if best is None or rmse < best["rmse"]:
            best = {
                "E": e,
                "A": a_,
                "alpha": float(alpha),
                "B": b_,
                "beta": float(beta),
                "rmse": rmse,
                "predictions": pred,
                "residuals": resid,
            }

    alphas = np.arange(a_lo, a_hi + 1e-9, coarse_step)
    betas = np.arange(b_lo, b_hi + 1e-9, coarse_step)
    for alpha in alphas:
        for beta in betas:
            consider(float(alpha), float(beta))
    if best is None:
        raise ValueError("no valid positive fit found on the alpha/beta grid")

    # Local refinement around the coarse optimum (shrinking box).
    radius = float(coarse_step)
    for _ in range(refine_rounds):
        a_c, b_c = best["alpha"], best["beta"]
        grid_a = np.linspace(max(a_lo, a_c - radius), min(a_hi, a_c + radius), 9)
        grid_b = np.linspace(max(b_lo, b_c - radius), min(b_hi, b_c + radius), 9)
        for alpha in grid_a:
            for beta in grid_b:
                consider(float(alpha), float(beta))
        radius /= 4.0

    sst = float(np.sum((y - y.mean()) ** 2))
    sse = float(np.sum(best["residuals"] ** 2))
    r2 = 1.0 - sse / sst if sst > 0 else float("nan")
    return {
        "E": best["E"],
        "A": best["A"],
        "alpha": best["alpha"],
        "B": best["B"],
        "beta": best["beta"],
        "rmse": float(best["rmse"]),
        "r2": float(r2),
        "n_points": int(len(y)),
        "predictions": [float(v) for v in best["predictions"]],
        "residuals": [float(v) for v in best["residuals"]],
    }


def fit_quality_gate(fit: dict, n_points: int) -> tuple[bool, str]:
    """Statistical well-posedness gate used by L2 (does NOT peek at hidden truth).

    Requires enough runs, real spread in BOTH N and D, sane exponents and a
    tight fit.  Thresholds are teaching thresholds calibrated on the demo plan.
    """
    if fit is None:
        return False, "no fit yet"
    if n_points < MIN_FIT_POINTS:
        return False, f"only {n_points} usable runs (need >= {MIN_FIT_POINTS})"
    if not (0.05 <= fit["alpha"] <= 0.8 and 0.05 <= fit["beta"] <= 0.8):
        return False, f"exponents out of range: alpha={fit['alpha']:.3f}, beta={fit['beta']:.3f}"
    if not (fit["E"] > 0 and fit["A"] > 0 and fit["B"] > 0):
        return False, "non-positive E/A/B"
    if fit["r2"] < FIT_R2_MIN:
        return False, f"R2 {fit['r2']:.4f} < {FIT_R2_MIN}"
    if fit["rmse"] > FIT_RMSE_MAX:
        return False, f"RMSE {fit['rmse']:.4f} > {FIT_RMSE_MAX}"
    return True, f"R2={fit['r2']:.4f}, RMSE={fit['rmse']:.4f}, n={n_points}"


# Teaching thresholds for the L2 statistical gate (calibrated, see README).
FIT_R2_MIN = 0.995
FIT_RMSE_MAX = 0.020
MIN_N_SPREAD = 5.0   # max(N)/min(N) among fitted runs
MIN_D_SPREAD = 5.0   # max(D)/min(D) among fitted runs


def spread_gate(n: Sequence[float], d: Sequence[float]) -> tuple[bool, str]:
    n = np.asarray(list(n), dtype=float)
    d = np.asarray(list(d), dtype=float)
    if len(n) == 0:
        return False, "no runs"
    n_spread = float(n.max() / n.min())
    d_spread = float(d.max() / d.min())
    ok = n_spread >= MIN_N_SPREAD and d_spread >= MIN_D_SPREAD
    detail = (
        f"N spread x{n_spread:.1f} (need >={MIN_N_SPREAD:.0f}), "
        f"D spread x{d_spread:.1f} (need >={MIN_D_SPREAD:.0f})"
    )
    return ok, detail


def extract_points(queries: Sequence[dict], exclude: Sequence[int] | None = None) -> list[dict]:
    """Pick (n, d, loss) points from the query log, dropping excluded ids."""
    excluded = {int(i) for i in (exclude or [])}
    pts = []
    for q in queries:
        if int(q["id"]) in excluded:
            continue
        pts.append(q)
    return pts


def suggest_hyperparams(
    queries: Sequence[dict],
    target_n: float,
    default_lr: float,
    default_batch: int,
    default_warmup: float,
) -> dict:
    """Data-derived lr/batch/warmup suggestion for a target model size N.

    Heuristic: group runs by N (exact-ish), take the lowest-loss run in each
    group as that N's empirical best, then log-log regress lr and batch against
    N across groups; warmup is the median of the per-group best warmups.
    This is a heuristic read of the student's own data, not the hidden truth.
    """
    groups: dict[float, dict] = {}
    for q in queries:
        key = float(f"{float(q['n']):.6g}")
        cur = groups.get(key)
        if cur is None or q["loss"] < cur["loss"]:
            groups[key] = q
    if not groups:
        return {
            "lr": float(default_lr),
            "batch": int(default_batch),
            "warmup": float(default_warmup),
            "method": "defaults (no queries yet)",
            "n_scales": 0,
        }
    best_runs = [groups[k] for k in sorted(groups)]
    ln_n = np.log([r["n"] for r in best_runs])
    ln_lr = np.log([r["lr"] for r in best_runs])
    ln_b = np.log([float(r["batch"]) for r in best_runs])
    tn = math.log(float(target_n))

    if len(best_runs) >= 2 and float(np.ptp(ln_n)) > 1e-6:
        # Least-squares line ln(y) = c0 + slope * ln(N); falls back to slope 0
        # when every best run used the same lr / batch.
        A = np.column_stack([np.ones_like(ln_n), ln_n])
        c_lr, *_ = np.linalg.lstsq(A, ln_lr, rcond=None)
        c_b, *_ = np.linalg.lstsq(A, ln_b, rcond=None)
        lr_hat = float(math.exp(c_lr[0] + c_lr[1] * tn))
        batch_hat = float(math.exp(c_b[0] + c_b[1] * tn))
        method = f"log-log trend over {len(best_runs)} N-scales"
        lr_slope, batch_slope = float(c_lr[1]), float(c_b[1])
    else:
        last = best_runs[0]
        lr_hat, batch_hat = float(last["lr"]), float(last["batch"])
        method = "single N-scale best run"
        lr_slope, batch_slope = 0.0, 0.0

    warmups = sorted(float(r["warmup"]) for r in best_runs)
    warmup_hat = float(np.median(warmups))
    lr_hat = float(min(max(lr_hat, 1e-5), 1e-2))
    batch_hat = int(min(max(round(batch_hat), 8), 65536))
    warmup_hat = float(min(max(warmup_hat, 0.0), 0.5))
    return {
        "lr": lr_hat,
        "batch": batch_hat,
        "warmup": warmup_hat,
        "method": method,
        "n_scales": len(best_runs),
        "lr_slope": lr_slope,
        "batch_slope": batch_slope,
    }

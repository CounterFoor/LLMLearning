"""Example query strategy for P6 Scaling Budget Lab (the `--demo` plan).

It only uses information a student has: the public defaults, a coarse
hyperparameter probe, three isoFLOP levels centred on the textbook 20
tokens/param rule, and generic extrapolation rules of thumb
(lr ~ N^-0.25, batch ~ N^+0.25).  No hidden constant is used.

Plan (efficient mode, default; spends ~48% of the 24-unit budget):
    1. Probe lr / batch / warmup at N=5e7, D=5e8 (0.125 units per run):
       lr in {1.5e-4, 3e-4, 6e-4, 1.2e-3, 2.4e-3}, batch in {128, 256, 512},
       warmup in {0.0, 0.02, 0.10}.  Identical configs hit the cache (cost 0).
    2. Three isoFLOP levels C in {0.3, 0.6, 1.2} units, 5 N points each
       (16x span, D = C/(6N)), hyperparameters scaled by the rules of thumb.
    3. Fit L(N,D)=E+A/N^alpha+B/D^beta on the runs with sensible hyperparameters
       (the probe runs that were deliberately off-optimum are excluded).
    4. Predict the compute-optimal config at the 96-unit target, read lr/batch
       from the log-log trend of the per-N best runs, and submit.

`--mode full` uses bigger probe and isoFLOP runs {0.5, 1.0, 2.0} units and spends
the leftover budget on one confirmation run near the predicted optimum.

    python example_strategy.py                 # efficient plan, resets state
    python example_strategy.py --mode full
    python example_strategy.py --state-dir /tmp/p6_demo
"""
from __future__ import annotations

import argparse
import math
import tempfile

import api_sim as A
import milestones as M
import scaling_fit as F

LR_GRID = (1.5e-4, 3.0e-4, 6.0e-4, 1.2e-3, 2.4e-3)
BATCH_GRID = (128, 256, 512)
WARMUP_GRID = (0.0, 0.02, 0.10)
ASSUMED_RATIO = 20.0          # textbook Chinchilla headline (tokens/param)
LR_SCALE_EXP = -0.25          # rule of thumb: lr*(N) ~ N^-0.25
BATCH_SCALE_EXP = 0.25        # rule of thumb: batch*(N) ~ N^+0.25

MODES = {
    "efficient": {
        "probe_n": 5.0e7, "probe_d": 5.0e8,
        "levels": (0.3, 0.6, 1.2), "points": 5, "confirm": False,
    },
    "full": {
        "probe_n": 5.0e7, "probe_d": 1.0e9,
        "levels": (0.5, 1.0, 2.0), "points": 5, "confirm": True,
    },
}


def _log(msg: str) -> None:
    print(msg)


def _probe(st: dict, state_dir, n: float, d: float, verbose: bool) -> dict:
    """Coordinate-wise probe of lr, then batch, then warmup at one small scale."""
    probe_ids: list[int] = []
    best = None  # (loss, lr, batch, warmup, qid)

    def run(lr, batch, warmup, tag):
        nonlocal best
        res = A.query(st, state_dir, n, d, lr=lr, batch=batch, warmup=warmup)
        probe_ids.append(res["query_id"])
        if verbose:
            cached = " [cached]" if res["cached"] else ""
            _log(
                f"  [probe {tag:<6}] N={n:.2e} D={d:.2e} lr={lr:.2e} batch={batch:<4d} "
                f"warmup={warmup:.3f} -> loss={res['loss']:.5f} cost={res['cost_units']:.3f} "
                f"rem={res['remaining_units']:.3f}{cached}"
            )
        if best is None or res["loss"] < best[0]:
            best = (res["loss"], lr, batch, warmup, res["query_id"])
        return res

    if verbose:
        _log(f"Step 1: hyperparameter probe at N={n:.2e}, D={d:.2e}")
    for lr in LR_GRID:
        run(lr, A.DEFAULT_BATCH, A.DEFAULT_WARMUP, "lr")
    lr0 = best[1]
    for batch in BATCH_GRID:
        run(lr0, batch, A.DEFAULT_WARMUP, "batch")
    b0 = best[2]
    for warmup in WARMUP_GRID:
        run(lr0, b0, warmup, "warm")
    w0 = best[3]
    if verbose:
        _log(f"  -> probe winner: lr={lr0:.2e}, batch={b0}, warmup={w0} (loss {best[0]:.5f})")
    return {
        "lr": lr0,
        "batch": b0,
        "warmup": w0,
        "best_qid": best[4],
        "exclude": sorted(set(probe_ids) - {best[4]}),
    }


def _isoflop_sweeps(st: dict, state_dir, hparams: dict, probe_n: float,
                    levels, points: int, verbose: bool) -> None:
    if verbose:
        _log(f"Step 2: isoFLOP sweeps at levels {list(levels)} units x {points} N-points (assumed D/N={ASSUMED_RATIO:g})")
    for level in levels:
        c_flops = level * A.UNIT_FLOPS
        n_center = math.sqrt(c_flops / (6.0 * ASSUMED_RATIO))
        half = (points - 1) // 2
        for k in range(-half, half + 1):
            n = n_center * (2.0 ** k)
            d = c_flops / (6.0 * n)
            lr = hparams["lr"] * (n / probe_n) ** LR_SCALE_EXP
            batch = int(round(hparams["batch"] * (n / probe_n) ** BATCH_SCALE_EXP))
            res = A.query(st, state_dir, n, d, lr=lr, batch=batch, warmup=hparams["warmup"])
            if verbose:
                _log(
                    f"  [iso L={level:<4g}] N={n:.2e} D={d:.2e} lr={lr:.2e} batch={batch:<4d} "
                    f"-> loss={res['loss']:.5f} cost={res['cost_units']:.3f} rem={res['remaining_units']:.3f}"
                )


def _fit_and_predict(st: dict, state_dir, verbose: bool) -> tuple[dict, dict, dict]:
    fit = A.fit_from_state(st)
    if fit is None:
        raise RuntimeError("not enough runs to fit")
    st["last_fit"] = {
        k: fit[k] for k in ("E", "A", "alpha", "B", "beta", "rmse", "r2", "n_points", "used_ids")
    }
    opt = F.compute_optimal(fit, st["target_units"] * A.UNIT_FLOPS)
    used = set(fit["used_ids"])
    clean = [q for q in st["queries"] if int(q["id"]) in used]
    sug = F.suggest_hyperparams(clean, opt["n_opt"], A.DEFAULT_LR, A.DEFAULT_BATCH, A.DEFAULT_WARMUP)
    A.save_state(st, state_dir)
    if verbose:
        _log(
            f"  fit (n={fit['n_points']}): E={fit['E']:.4f} A={fit['A']:.2f} alpha={fit['alpha']:.4f} "
            f"B={fit['B']:.2f} beta={fit['beta']:.4f} | R2={fit['r2']:.5f} RMSE={fit['rmse']:.5f}"
        )
        _log(
            f"  predict @ {st['target_units']:g} units: N_opt={opt['n_opt']:.4e} D_opt={opt['d_opt']:.4e} "
            f"(D/N={opt['tokens_per_param']:.1f}) loss={opt['loss']:.5f}"
        )
        _log(
            f"  suggested: lr={sug['lr']:.3e} batch={sug['batch']} warmup={sug['warmup']:.4g} "
            f"({sug['method']}; lr slope {sug.get('lr_slope', 0.0):+.2f}, batch slope {sug.get('batch_slope', 0.0):+.2f})"
        )
    return fit, opt, sug


def run_demo(
    state_dir: str | None = None,
    mode: str = "efficient",
    reset: bool = True,
    verbose: bool = True,
) -> dict:
    """Run the full demo plan and return the submission record."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {sorted(MODES)}")
    plan = MODES[mode]
    if reset:
        A.reset_state(state_dir)
        if verbose:
            _log(
                f"State reset: query budget {A.DEFAULT_BUDGET_UNITS:g} units, "
                f"target run {A.DEFAULT_TARGET_UNITS:g} units (C = 6ND). Plan: {mode}."
            )
    st = A.load_state(state_dir)

    hp = _probe(st, state_dir, plan["probe_n"], plan["probe_d"], verbose)
    _isoflop_sweeps(st, state_dir, hp, plan["probe_n"], plan["levels"], plan["points"], verbose)

    # Only runs with sensible hyperparameters belong in the scaling-law fit.
    st["fit_settings"]["exclude"] = hp["exclude"]
    A.save_state(st, state_dir)
    if verbose:
        _log(f"Step 3: fit on runs excluding probe outliers {hp['exclude']} (spent {st['spent_units']:.3f} units)")
    fit, opt, sug = _fit_and_predict(st, state_dir, verbose)

    if plan["confirm"]:
        rem = A.remaining_units(st)
        if rem > 0.05:
            n_c = opt["n_opt"]
            d_c = rem * A.UNIT_FLOPS / (6.0 * n_c)
            lr_c = hp["lr"] * (n_c / plan["probe_n"]) ** LR_SCALE_EXP
            b_c = int(round(hp["batch"] * (n_c / plan["probe_n"]) ** BATCH_SCALE_EXP))
            if verbose:
                _log(f"Step 4: confirmation run at predicted N_opt using remaining {rem:.3f} units")
            res = A.query(st, state_dir, n_c, d_c, lr=lr_c, batch=b_c, warmup=hp["warmup"])
            if verbose:
                _log(
                    f"  [confirm] N={n_c:.2e} D={d_c:.2e} lr={lr_c:.2e} batch={b_c} -> "
                    f"loss={res['loss']:.5f} cost={res['cost_units']:.3f} rem={res['remaining_units']:.3f}"
                )
            fit, opt, sug = _fit_and_predict(st, state_dir, verbose)

    if verbose:
        _log("Step 5: submit the predicted compute-optimal config at the target budget")
    rec = A.submit(
        st, state_dir, opt["n_opt"], lr=sug["lr"], batch=sug["batch"], warmup=sug["warmup"]
    )
    if verbose:
        pred_txt = f"{rec['predicted_loss']:.5f}" if rec["predicted_loss"] is not None else "n/a"
        pred_err_txt = f"{rec['pred_error']:.5f}" if rec["pred_error"] is not None else "n/a"
        _log(f"Submission: N={rec['n']:.4e} D={rec['d']:.4e} lr={rec['lr']:.3e} batch={rec['batch']} warmup={rec['warmup']:.4g}")
        _log(f"  realized loss = {rec['loss']:.5f}   predicted = {pred_txt}   prediction error = {pred_err_txt}")
        _log(
            f"  oracle optimum = {rec['oracle']['loss_clean']:.5f} (N_opt={rec['oracle']['n_opt']:.4e}, "
            f"D_opt={rec['oracle']['d_opt']:.4e}, D/N={rec['oracle']['tokens_per_param']:.1f})"
        )
        _log(
            f"  gap vs oracle = {rec['gap']:+.5f} ({rec['rel_gap'] * 100:+.2f}% of headroom above E)   "
            f"budget used = {rec['budget_spent_at_submit']:.3f}/{st['budget_units']:.1f} units "
            f"({rec['budget_frac_at_submit'] * 100:.1f}%)"
        )
        status = M.check_milestones(state_dir=state_dir)
        _log(M.format_report(status))
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="P6 example query strategy (demo)")
    ap.add_argument("--mode", choices=sorted(MODES), default="efficient")
    ap.add_argument("--state-dir", default=None, help="directory holding state.json (default: ./artifacts)")
    ap.add_argument("--no-reset", action="store_true", help="keep existing state (not recommended for a clean demo)")
    ap.add_argument("--quiet", action="store_true", help="only print the final scoreboard")
    args = ap.parse_args(argv)
    try:
        run_demo(state_dir=args.state_dir, mode=args.mode, reset=not args.no_reset, verbose=not args.quiet)
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

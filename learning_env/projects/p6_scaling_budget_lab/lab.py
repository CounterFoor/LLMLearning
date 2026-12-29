"""CLI for P6 Scaling Budget Lab.

Actions (pick exactly one):
    --status    remaining budget, query log, submission summary
    --query     run a simulated training run: --n --d [--lr --batch --warmup]
    --fit       fit L(N,D)=E+A/N^alpha+B/D^beta from queried runs [--exclude ids]
    --predict   recommend compute-optimal N, D, loss, lr/batch for the target budget
    --submit    submit the final target-budget config (--n, optional --d, lr, batch, warmup)
    --reset     clear state (optionally --budget / --target-units)
    --reveal    print the hidden ground truth (only after submitting!)
    --demo      run example_strategy.run_demo()

Run from the repo root or from this directory. Examples:
    python learning_env/projects/p6_scaling_budget_lab/lab.py --status
    python learning_env/projects/p6_scaling_budget_lab/lab.py --query --n 5e7 --d 5e8 --lr 6e-4
    python learning_env/projects/p6_scaling_budget_lab/lab.py --fit
    python learning_env/projects/p6_scaling_budget_lab/lab.py --predict
    python learning_env/projects/p6_scaling_budget_lab/lab.py --submit --n 7.8e8 --lr 3e-4 --batch 512
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import api_sim as A
import scaling_fit as F

PASS_THRESH = {"gap": 0.010, "pred_err": 0.020}  # mirrored in milestones.py


def _fmt_sci(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}e}"


def _parse_exclude(text: str | None) -> list[int] | None:
    if text is None:
        return None
    text = text.strip()
    if text == "" or text.lower() == "none":
        return []
    out = []
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.append(int(part))
        except ValueError as exc:
            raise ValueError(f"--exclude expects comma-separated query ids, got {part!r}") from exc
    return out


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------
def action_status(state_dir=None) -> int:
    st = A.load_state(state_dir)
    info = A.status(st)
    print("P6 Scaling Budget Lab · status  (simulated training API, deterministic)")
    print(
        f"  query budget : {info['budget_units']:.3f} units   spent {info['spent_units']:.3f}   "
        f"remaining {info['remaining_units']:.3f}"
    )
    c_target = info["target_units"] * A.UNIT_FLOPS
    print(
        f"  target run   : {info['target_units']:.1f} units = {c_target:.3e} FLOPs   "
        f"(1 unit = {A.UNIT_FLOPS:.1e} FLOPs = 6*1e8*2e9; C = 6ND)"
    )
    print(f"  queries      : {info['n_queries']}")
    if info["queries"]:
        print("    id  N            D            lr         batch  warmup  steps   loss      cost    remaining")
        for q in info["queries"]:
            rem = info["budget_units"] - sum(x["cost_units"] for x in info["queries"] if x["id"] <= q["id"])
            print(
                f"    {q['id']:<3d} {q['n']:<12.4e} {q['d']:<12.4e} {q['lr']:<10.3e} "
                f"{q['batch']:<6d} {q['warmup']:<7.4f} {q['steps']:<7.0f} {q['loss']:<9.5f} "
                f"{q['cost_units']:<7.3f} {rem:.3f}"
            )
    excl = st.get("fit_settings", {}).get("exclude", [])
    if excl:
        print(f"  fit exclude  : {excl}")
    sub = info["submission"]
    if sub is None:
        print("  submission   : none yet")
    else:
        print(
            f"  submission   : N={sub['n']:.4e} D={sub['d']:.4e} lr={sub['lr']:.3e} "
            f"batch={sub['batch']} warmup={sub['warmup']:.4f}"
        )
        print(
            f"                 loss={sub['loss']:.5f} predicted={sub['predicted_loss']} "
            f"gap={sub['gap']:+.5f} pred_err={sub['pred_error']} "
            f"budget_frac={sub['budget_frac_at_submit']:.3f}"
        )
    return 0


def action_query(args, state_dir=None) -> int:
    if args.n is None or args.d is None:
        print("[ERROR] --query needs --n and --d (e.g. --n 5e7 --d 5e8)")
        return 1
    st = A.load_state(state_dir)
    res = A.query(st, state_dir, args.n, args.d, lr=args.lr, batch=args.batch, warmup=args.warmup)
    cfg = res["config"]
    tag = " (cached, cost 0)" if res["cached"] else ""
    print(
        f"query #{res['query_id']}{tag}: N={cfg['n']:.4e} D={cfg['d']:.4e} lr={cfg['lr']:.3e} "
        f"batch={cfg['batch']} warmup={cfg['warmup']:.4f} steps={cfg['steps']:.0f}"
    )
    print(
        f"  val_loss = {res['loss']:.6f}   cost = {res['cost_units']:.4f} units   "
        f"remaining = {res['remaining_units']:.4f} / {res['budget_units']:.3f} units"
    )
    if res["cached"]:
        print(f"  note: {res['message']}")
    return 0


def _print_fit(fit: dict, st: dict, exclude: list[int]) -> None:
    print("Fit  L(N,D) = E + A/N^alpha + B/D^beta   (grid over alpha,beta; linear least squares for E,A,B)")
    print(f"  E     = {fit['E']:.4f}")
    print(f"  A     = {fit['A']:.2f}      alpha = {fit['alpha']:.4f}")
    print(f"  B     = {fit['B']:.2f}      beta  = {fit['beta']:.4f}")
    print(f"  R2    = {fit['r2']:.5f}   RMSE = {fit['rmse']:.5f}   points = {fit['n_points']}")
    used = set(fit["used_ids"])
    by_id = {int(q["id"]): q for q in st["queries"]}
    res_by_id = dict(zip(fit["used_ids"], fit["residuals"]))
    pred_by_id = dict(zip(fit["used_ids"], fit["predictions"]))
    print("  id   N            D            loss      pred      resid     note")
    outliers = []
    for q in st["queries"]:
        qid = int(q["id"])
        if qid in used:
            r = res_by_id[qid]
            note = "OUTLIER?" if abs(r) > 0.03 else ""
            if abs(r) > 0.03:
                outliers.append(qid)
            print(
                f"  {qid:<4d} {q['n']:<12.4e} {q['d']:<12.4e} {q['loss']:<9.5f} "
                f"{pred_by_id[qid]:<9.5f} {r:+8.5f}  {note}"
            )
        else:
            reason = "excluded" if qid in exclude else "not used"
            print(f"  {qid:<4d} {q['n']:<12.4e} {q['d']:<12.4e} {q['loss']:<9.5f} {'-':<9} {'-':<8}  {reason}")
    if outliers:
        print(
            f"  hint: runs {outliers} deviate by > 0.03 in loss; often lr/batch/warmup are far from "
            f"optimal there. Re-run --fit --exclude <ids> to leave them out."
        )
    else:
        print("  outliers (|resid| > 0.03): none")
    pts = F.extract_points(st["queries"], exclude)
    sp_ok, sp_detail = F.spread_gate([p["n"] for p in pts], [p["d"] for p in pts])
    print(f"  spread: {sp_detail} -> {'OK' if sp_ok else 'TOO NARROW'}")
    q_ok, q_detail = F.fit_quality_gate(fit, fit["n_points"])
    print(f"  L2 fit gate: {'PASS' if (q_ok and sp_ok) else 'NOT YET'} | {q_detail}; {sp_detail}")
    if not (q_ok and sp_ok):
        print("  next: widen the N/D grid (more isoFLOP levels / points), tune lr-batch-warmup, or --exclude outliers")


def action_fit(args, state_dir=None) -> int:
    st = A.load_state(state_dir)
    excl = _parse_exclude(args.exclude)
    if excl is not None:
        st["fit_settings"]["exclude"] = excl
    else:
        excl = list(st.get("fit_settings", {}).get("exclude", []))
    fit = A.fit_from_state(st, exclude=excl)
    if fit is None:
        n_avail = len(F.extract_points(st["queries"], excl))
        print(f"[ERROR] need at least 5 usable runs to fit, have {n_avail}. Query more runs first.")
        return 1
    st["last_fit"] = {
        k: fit[k] for k in ("E", "A", "alpha", "B", "beta", "rmse", "r2", "n_points", "used_ids")
    }
    A.save_state(st, state_dir)
    out_dir = Path(state_dir) if state_dir is not None else A.DEFAULT_STATE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fit.json").write_text(json.dumps(st["last_fit"], indent=2, ensure_ascii=False), encoding="utf-8")
    _print_fit(fit, st, excl)
    return 0


def _prediction_payload(st: dict, target_units: float):
    fit = A.fit_from_state(st)
    if fit is None:
        return None, None, None
    c_flops = target_units * A.UNIT_FLOPS
    opt = F.compute_optimal(fit, c_flops)
    used = set(fit["used_ids"])
    clean_queries = [q for q in st["queries"] if int(q["id"]) in used]
    sug = F.suggest_hyperparams(clean_queries, opt["n_opt"], A.DEFAULT_LR, A.DEFAULT_BATCH, A.DEFAULT_WARMUP)
    return fit, opt, sug


def action_predict(args, state_dir=None) -> int:
    st = A.load_state(state_dir)
    target_units = float(args.target_units) if args.target_units is not None else float(st["target_units"])
    if target_units <= 0:
        print("[ERROR] --target-units must be positive")
        return 1
    fit, opt, sug = _prediction_payload(st, target_units)
    if fit is None:
        print("[ERROR] not enough runs to fit; run --status / --query / --fit first (need >= 5 usable runs)")
        return 1
    c_flops = target_units * A.UNIT_FLOPS
    n_20 = math.sqrt(c_flops / (6.0 * 20.0))
    print(
        f"Predicted compute-optimal config @ {target_units:g} units "
        f"(C = {c_flops:.3e} FLOPs, C = 6ND)"
    )
    print(
        f"  N_opt = {opt['n_opt']:.4e} params    D_opt = {opt['d_opt']:.4e} tokens    "
        f"D/N = {opt['tokens_per_param']:.1f}"
    )
    print(
        f"  predicted loss = {opt['loss']:.5f}    "
        f"[fit: R2={fit['r2']:.5f}, RMSE={fit['rmse']:.5f}, n={fit['n_points']}, "
        f"E={fit['E']:.3f}, alpha={fit['alpha']:.4f}, beta={fit['beta']:.4f}]"
    )
    print(
        f"  suggested lr = {sug['lr']:.3e}   batch = {sug['batch']}   warmup = {sug['warmup']:.4g}   "
        f"({sug['method']}; lr slope {sug.get('lr_slope', 0.0):+.2f}, batch slope {sug.get('batch_slope', 0.0):+.2f})"
    )
    print(
        f"  rule-of-thumb check: 20 tokens/param -> N = {n_20:.4e}, D = {20.0 * n_20:.4e} "
        f"(D/N = 20); compare its fit loss = {F.predict_loss(fit, n_20, 20.0 * n_20):.5f}"
    )
    print(
        f"  notes: lr/batch suggestion is a heuristic read of your own runs, not a law fit; "
        f"if the lr/batch slope looks noisy, probe one more N-scale."
    )
    print("  to submit:")
    print(
        f"    python lab.py --submit --n {opt['n_opt']:.4e} --lr {sug['lr']:.3e} "
        f"--batch {sug['batch']} --warmup {sug['warmup']:.4g}"
    )
    payload = {
        "target_units": target_units,
        "compute_flops": c_flops,
        "n_opt": opt["n_opt"],
        "d_opt": opt["d_opt"],
        "loss_pred": opt["loss"],
        "tokens_per_param": opt["tokens_per_param"],
        "suggested": sug,
        "fit": {k: fit[k] for k in ("E", "A", "alpha", "B", "beta", "rmse", "r2", "n_points")},
    }
    st["last_prediction"] = payload
    A.save_state(st, state_dir)
    out_dir = Path(state_dir) if state_dir is not None else A.DEFAULT_STATE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "prediction.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


def action_submit(args, state_dir=None) -> int:
    if args.n is None:
        print("[ERROR] --submit needs --n (pass --d too, or omit --d to auto-fill D = C_target/(6N))")
        return 1
    st = A.load_state(state_dir)
    try:
        rec = A.submit(
            st, state_dir, args.n, args.d, lr=args.lr, batch=args.batch, warmup=args.warmup, force=args.force
        )
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return 1
    pred_txt = f"{rec['predicted_loss']:.5f}" if rec["predicted_loss"] is not None else "n/a (no fit)"
    pred_err_txt = f"{rec['pred_error']:.5f}" if rec["pred_error"] is not None else "n/a"
    print(f"Submission recorded (target {rec['compute_units']:.1f} units = {rec['compute_units'] * A.UNIT_FLOPS:.3e} FLOPs)")
    print(
        f"  N = {rec['n']:.4e}   D = {rec['d']:.4e}   (tokens/param = {rec['tokens_per_param']:.1f})   "
        f"lr = {rec['lr']:.3e}  batch = {rec['batch']}  warmup = {rec['warmup']:.4g}"
    )
    print(f"  realized val loss  = {rec['loss']:.5f}")
    print(f"  predicted loss     = {pred_txt}   (fit at submit: RMSE={rec['fit_rmse_at_submit']}, n={rec['fit_n_points']})")
    print(
        f"  oracle optimum     = {rec['oracle']['loss_clean']:.5f}   "
        f"(N_opt = {rec['oracle']['n_opt']:.4e}, D_opt = {rec['oracle']['d_opt']:.4e}, "
        f"D/N = {rec['oracle']['tokens_per_param']:.1f})"
    )
    print(
        f"  gap vs oracle      = {rec['gap']:+.5f}   ({rec['rel_gap'] * 100:+.2f}% of the headroom above E; "
        f"N/N_opt = {rec['n_over_opt']:.3f}, D/D_opt = {rec['d_over_opt']:.3f})"
    )
    print(
        f"  prediction error   = {pred_err_txt}   (|predicted - realized| at the submitted config)"
    )
    print(
        f"  budget used        = {rec['budget_spent_at_submit']:.3f} / {st['budget_units']:.3f} units "
        f"({rec['budget_frac_at_submit'] * 100:.1f}%)"
    )
    gap_ok = rec["gap"] <= PASS_THRESH["gap"]
    pred_ok = rec["pred_error"] is not None and rec["pred_error"] <= PASS_THRESH["pred_err"]
    print(
        f"  L3 checks: gap <= {PASS_THRESH['gap']:.3f} -> {'PASS' if gap_ok else 'FAIL'}   "
        f"pred_error <= {PASS_THRESH['pred_err']:.3f} -> {'PASS' if pred_ok else 'FAIL'}"
    )
    if rec["budget_frac_at_submit"] <= 0.60:
        print("  efficiency bonus: submitted using <= 60% of the query budget (L4 efficiency path)")
    try:
        import milestones

        status = milestones.check_milestones(state_dir=state_dir)
        print(milestones.format_report(status))
    except Exception as exc:  # noqa: BLE001 - scoreboard is feedback, never fatal
        print(f"  (scoreboard unavailable: {exc})")
    return 0


def action_reset(args, state_dir=None) -> int:
    budget = float(args.budget) if args.budget is not None else A.DEFAULT_BUDGET_UNITS
    target = float(args.target_units) if args.target_units is not None else A.DEFAULT_TARGET_UNITS
    A.reset_state(state_dir, budget, target)
    print(f"state reset: budget = {budget:g} units, target run = {target:g} units, queries = 0")
    return 0


def action_reveal(args=None, state_dir=None) -> int:
    rev = A.reveal()
    h = rev["hidden_surface"]
    print("Hidden ground truth (use only AFTER you have submitted; this is a teaching simulation)")
    print(f"  L(N,D) = E + A/N^alpha + B/D^beta + pen_lr + pen_batch + pen_warmup + noise")
    print(f"  E = {h['E']}, A = {h['A']}, alpha = {h['alpha']}, B = {h['B']}, beta = {h['beta']}")
    print(
        f"  lr*(N)    = {h['lr_ref']:.1e} * (N/{h['lr_ref_n']:.0e})^(-{h['lr_exp']})   "
        f"[c_lr={h['c_lr']}, c_lr_hi={h['c_lr_hi']}, c_lr_div={h['c_lr_div']}, div at {h['lr_div_mult']}x]"
    )
    print(
        f"  batch*(N) = {h['batch_ref']:.0f} * (N/{h['batch_ref_n']:.0e})^({h['batch_exp']}) sequences   "
        f"[c_batch={h['c_batch']}, c_batch_hi={h['c_batch_hi']}]"
    )
    print(f"  warmup*   = {h['warmup_opt']}  [c_warmup={h['c_warmup']}, eps={h['warmup_eps']}]")
    print(f"  noise     = +-{h['noise_scale']} deterministic, keyed by sha256(secret | config)")
    print(f"  penalties: {json.dumps(rev['penalty_formulas'], ensure_ascii=False)}")
    orc = rev["oracle_default_target"]
    print(
        f"  oracle @ {orc['target_units']:g} units: N_opt={orc['n_opt']:.4e}, D_opt={orc['d_opt']:.4e}, "
        f"loss_clean={orc['loss_clean']:.5f}, loss_realized={orc['loss_realized']:.5f}, "
        f"D/N={orc['tokens_per_param']:.1f}, lr*={orc['lr_opt']:.3e}, batch*={orc['batch_opt']}, warmup*={orc['warmup_opt']}"
    )
    return 0


def action_demo(args, state_dir=None) -> int:
    import example_strategy

    mode = args.mode or "efficient"
    rec = example_strategy.run_demo(state_dir=state_dir, mode=mode, reset=not args.no_reset)
    return 0 if rec is not None else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="P6 Scaling Budget Lab: simulated training API + Chinchilla isoFLOP fitting CLI"
    )
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--status", action="store_true", help="show budget, query log, submission")
    g.add_argument("--query", action="store_true", help="run a simulated training run (costs 6ND/1.2e18 units)")
    g.add_argument("--fit", action="store_true", help="fit scaling law from queried runs")
    g.add_argument("--predict", action="store_true", help="recommend compute-optimal N, D, loss, lr/batch")
    g.add_argument("--submit", action="store_true", help="submit final config for the target budget")
    g.add_argument("--reset", action="store_true", help="reset state (budget / target back to defaults)")
    g.add_argument("--reveal", action="store_true", help="print hidden ground truth (after submitting!)")
    g.add_argument("--demo", action="store_true", help="run example_strategy (efficient plan by default)")
    ap.add_argument("--n", type=float, default=None, help="model parameters N")
    ap.add_argument("--d", type=float, default=None, help="training tokens D")
    ap.add_argument("--lr", type=float, default=None, help=f"learning rate (default {A.DEFAULT_LR:g})")
    ap.add_argument("--batch", type=int, default=None, help=f"sequences/step, seq_len=2048 (default {A.DEFAULT_BATCH})")
    ap.add_argument("--warmup", type=float, default=None, help=f"warmup fraction (default {A.DEFAULT_WARMUP})")
    ap.add_argument("--exclude", default=None, help="--fit: comma-separated query ids to exclude (or 'none')")
    ap.add_argument("--target-units", type=float, default=None, help="target compute in API units (default 96; --reset sets it)")
    ap.add_argument("--budget", type=float, default=None, help="--reset: query budget in API units (default 24)")
    ap.add_argument("--force", action="store_true", help="--submit: overwrite an existing submission")
    ap.add_argument("--mode", choices=("efficient", "full"), default=None, help="--demo: strategy variant")
    ap.add_argument("--no-reset", action="store_true", help="--demo: keep existing state instead of resetting")
    ap.add_argument("--state-dir", default=None, help="directory holding state.json (default: ./artifacts)")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        if args.demo:
            return action_demo(args, args.state_dir)
        if args.reset:
            return action_reset(args, args.state_dir)
        if args.status:
            return action_status(args.state_dir)
        if args.query:
            return action_query(args, args.state_dir)
        if args.fit:
            return action_fit(args, args.state_dir)
        if args.predict:
            return action_predict(args, args.state_dir)
        if args.submit:
            return action_submit(args, args.state_dir)
        if args.reveal:
            return action_reveal(args, args.state_dir)
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

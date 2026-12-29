"""Self-check for P6 Scaling Budget Lab.

Runs offline on CPU (no torch needed, only numpy + stdlib) in a few seconds.
Exits 0 when every check passes (prints "All checks PASS"), exits 1 otherwise.
Writes artifacts/selfcheck.json (read by milestones.py for L1).

Checks are grouped:
    [1] simulated API: budget, cache, surface, noise, penalties, oracle
    [2] fitting: synthetic recovery, noisy isoFLOP grid, gates
    [3] strategies, submission scoring, persistence, milestones
    [4] CLI smoke tests (subprocess)
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

import api_sim as A
import example_strategy as E
import milestones as M
import scaling_fit as F

HERE = Path(__file__).resolve().parent
SELFCHECK_OUT = HERE / "artifacts" / "selfcheck.json"


def _close(a: float, b: float, rel: float = 1e-9, abs_tol: float = 0.0) -> bool:
    return abs(a - b) <= max(abs_tol, rel * max(abs(a), abs(b)))


def _opt_cfg(n: float, d: float) -> dict:
    """Config with hyperparameters exactly at the hidden optimum for size N."""
    return A.validate_config(
        n, d, lr=A.hidden_lr_opt(n), batch=int(round(A.hidden_batch_opt(n))),
        warmup=A.hidden_warmup_opt(),
    )


def _sweep_points(levels=(0.3, 0.6, 1.2), points: int = 5, ratio: float = 20.0) -> list[tuple[float, float]]:
    out = []
    for level in levels:
        c = level * A.UNIT_FLOPS
        n_center = math.sqrt(c / (6.0 * ratio))
        half = (points - 1) // 2
        for k in range(-half, half + 1):
            n = n_center * (2.0 ** k)
            out.append((n, c / (6.0 * n)))
    return out


# ---------------------------------------------------------------------------
# [1] simulated API
# ---------------------------------------------------------------------------
def check_budget_and_cache() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        st = A.reset_state(tmp)
        assert st["budget_units"] == A.DEFAULT_BUDGET_UNITS and st["spent_units"] == 0.0
        r1 = A.query(st, tmp, 1e8, 2e9, lr=6e-4, batch=256, warmup=0.02)
        assert not r1["cached"] and r1["query_id"] == 1
        cost = 6.0 * 1e8 * 2e9 / A.UNIT_FLOPS
        assert _close(r1["cost_units"], cost, 1e-12) and _close(cost, 1.0, 1e-12), r1["cost_units"]
        assert _close(st["spent_units"], 1.0, 1e-12) and _close(A.remaining_units(st), 23.0, 1e-12)
        # identical config (even via different float spelling) is cached: cost 0, no new run
        r2 = A.query(st, tmp, 1.0e8, 2.0e9, lr=6.0e-4, batch=256, warmup=0.02)
        assert r2["cached"] and r2["query_id"] == 1 and r2["cost_units"] == 0.0
        assert r2["loss"] == r1["loss"], "cached loss must be identical"
        assert len(st["queries"]) == 1 and _close(st["spent_units"], 1.0, 1e-12)
        # over-budget run is refused and state is untouched
        try:
            A.query(st, tmp, 1e9, 2e10, lr=3e-4, batch=512, warmup=0.02)  # 100 units
            raise AssertionError("over-budget query should have been refused")
        except ValueError as exc:
            assert "insufficient budget" in str(exc)
        assert len(st["queries"]) == 1 and _close(st["spent_units"], 1.0, 1e-12)
        # invalid configs are refused without charging
        for kwargs in (
            dict(n=1e3, d=1e9),           # N too small
            dict(n=1e8, d=1e5),           # D < one step
            dict(n=1e8, d=2e9, lr=-1.0),  # bad lr
            dict(n=1e8, d=2e9, batch=0),  # bad batch
        ):
            try:
                A.query(st, tmp, kwargs.pop("n"), kwargs.pop("d"), **kwargs)
                raise AssertionError(f"invalid config accepted: {kwargs}")
            except ValueError:
                pass
        assert len(st["queries"]) == 1 and _close(st["spent_units"], 1.0, 1e-12)
        # reload from disk: state persisted
        st2 = A.load_state(tmp)
        assert st2["queries"] == st["queries"] and _close(st2["spent_units"], 1.0, 1e-12)
        return (
            f"6ND/1.2e18: N=1e8,D=2e9 costs {cost:.2f} unit; cached re-query costs 0 and keeps "
            f"query #1 + loss {r1['loss']:.4f}; over-budget/invalid refused, state intact"
        )


def check_surface_monotonic() -> str:
    d_fixed = 2e10
    ns = [1e7, 3e7, 1e8, 3e8, 1e9, 3e9, 1e10]
    base = [A.chinchilla_term(n, d_fixed) for n in ns]
    clean = [A.clean_loss(_opt_cfg(n, d_fixed)) for n in ns]
    assert all(b > a for b, a in zip(base, base[1:])), f"chinchilla term not decreasing in N: {base}"
    assert all(b > a for b, a in zip(clean, clean[1:])), f"clean loss not decreasing in N: {clean}"
    n_fixed = 1e8
    ds = [1e8, 3e8, 1e9, 3e9, 1e10, 3e10, 1e11]
    base_d = [A.chinchilla_term(n_fixed, d) for d in ds]
    clean_d = [A.clean_loss(_opt_cfg(n_fixed, d)) for d in ds]
    assert all(b > a for b, a in zip(base_d, base_d[1:])), "chinchilla term not decreasing in D"
    assert all(b > a for b, a in zip(clean_d, clean_d[1:])), "clean loss not decreasing in D"
    # asymptotic floor: with huge N and D the loss approaches E from above
    floor = A.chinchilla_term(1e30, 1e30)
    assert floor > A._HIDDEN["E"] and floor - A._HIDDEN["E"] < 1e-5
    return (
        f"clean loss strictly falls: N 1e7->1e10 with D=2e10 {clean[0]:.3f}->{clean[-1]:.3f}; "
        f"D 1e8->1e11 with N=1e8 {clean_d[0]:.3f}->{clean_d[-1]:.3f}; floor -> E={A._HIDDEN['E']}"
    )


def check_noise_determinism() -> str:
    cfg = A.validate_config(1e8, 2e9, lr=6e-4, batch=256, warmup=0.02)
    e1, e2 = A.evaluate(cfg), A.evaluate(cfg)
    assert e1["loss"] == e2["loss"] and e1["noise"] == e2["noise"]
    assert abs(e1["noise"]) <= A._HIDDEN["noise_scale"] + 1e-15
    cfg_b = A.validate_config(1e8, 2.01e9, lr=6e-4, batch=256, warmup=0.02)
    cfg_c = A.validate_config(1e8, 2e9, lr=6.01e-4, batch=256, warmup=0.02)
    assert A.noise_for(cfg_b) != A.noise_for(cfg) and A.noise_for(cfg_c) != A.noise_for(cfg)
    # noise is keyed by the config, not by query order or query history
    with tempfile.TemporaryDirectory() as tmp:
        st_a = A.reset_state(tmp + "/a")
        r_first = A.query(st_a, tmp + "/a", 1e8, 2e9, lr=6e-4, batch=256, warmup=0.02)
        st_b = A.reset_state(tmp + "/b")
        A.query(st_b, tmp + "/b", 5e7, 5e8, lr=6e-4, batch=256, warmup=0.02)
        A.query(st_b, tmp + "/b", 3e7, 3e8, lr=1.2e-3, batch=128, warmup=0.0)
        r_later = A.query(st_b, tmp + "/b", 1e8, 2e9, lr=6e-4, batch=256, warmup=0.02)
        assert r_first["loss"] == r_later["loss"], (r_first["loss"], r_later["loss"])
        # deterministic across separate process-independent re-evaluations
        vals = [A.evaluate(cfg)["noise"] for _ in range(3)]
        assert len(set(vals)) == 1
    assert abs(e1["loss"] - (e1["clean_loss"] + e1["noise"])) < 1e-12
    return (
        f"noise in [-{A._HIDDEN['noise_scale']}, +{A._HIDDEN['noise_scale']}], same config -> same loss "
        f"regardless of query order (noise={e1['noise']:+.5f}); loss = clean + noise"
    )


def check_penalties() -> str:
    n, d = 1e8, 2e9
    lr_star, b_star, w_star = A.hidden_lr_opt(n), int(round(A.hidden_batch_opt(n))), A.hidden_warmup_opt()
    good = A.validate_config(n, d, lr=lr_star, batch=b_star, warmup=w_star)
    p_good = A.penalties_for(good)["total"]   # batch is rounded to an integer -> ~1e-4
    assert p_good < 2e-3, p_good
    p_lr_hi = A.penalties_for(A.validate_config(n, d, lr=4 * lr_star, batch=b_star, warmup=w_star))["total"]
    p_lr_lo = A.penalties_for(A.validate_config(n, d, lr=lr_star / 4, batch=b_star, warmup=w_star))["total"]
    p_lr_10x = A.penalties_for(A.validate_config(n, d, lr=10 * lr_star, batch=b_star, warmup=w_star))["total"]
    p_batch = A.penalties_for(A.validate_config(n, d, lr=lr_star, batch=8 * b_star, warmup=w_star))["total"]
    p_w0 = A.penalties_for(A.validate_config(n, d, lr=lr_star, batch=b_star, warmup=0.0))["total"]
    p_w50 = A.penalties_for(A.validate_config(n, d, lr=lr_star, batch=b_star, warmup=0.5))["total"]
    assert p_lr_hi > 0.10 and p_lr_lo > 0.02 and p_lr_10x > p_lr_hi
    assert p_batch > 0.05 and p_w0 > 0.03 and p_w50 > 0.03
    # the public defaults are NOT optimal at small N: tuning the LR matters there
    p_default_small = A.penalties_for(A.validate_config(2e7, 1e9))["total"]
    p_opt_small = A.penalties_for(_opt_cfg(2e7, 1e9))["total"]
    assert p_default_small > 0.03 and p_default_small > 20 * p_opt_small, (p_default_small, p_opt_small)
    # ... but LR optimum moves down with N: default lr is optimal near 1e9
    assert abs(math.log(A.DEFAULT_LR / A.hidden_lr_opt(1e9))) < 1e-9
    return (
        f"at N=1e8 (opt lr={lr_star:.2e}, batch={b_star}): pen lr x4={p_lr_hi:.3f}, lr /4={p_lr_lo:.3f}, "
        f"lr x10={p_lr_10x:.3f}, batch x8={p_batch:.3f}, warmup 0={p_w0:.3f}, warmup 0.5={p_w50:.3f}; "
        f"defaults at N=2e7 pen={p_default_small:.3f} vs tuned {p_opt_small:.1e}"
    )


def check_oracle_isoflop() -> str:
    c_flops = 96.0 * A.UNIT_FLOPS
    orc = A.oracle(96.0)
    assert _close(6.0 * orc["n_opt"] * orc["d_opt"], c_flops, 1e-9)
    # numeric 1D search along the isoFLOP curve D = C/(6N) in log space
    ln_n = np.linspace(math.log(1e7), math.log(1e10), 6000)
    ns = np.exp(ln_n)
    ds = c_flops / (6.0 * ns)
    losses = np.array([A.chinchilla_term(n, d) for n, d in zip(ns, ds)])
    i_min = int(np.argmin(losses))
    assert _close(ns[i_min], orc["n_opt"], rel=2e-3), (ns[i_min], orc["n_opt"])
    assert losses[i_min] >= orc["loss_clean"] - 1e-12
    assert orc["loss_clean"] <= losses[i_min] + 1e-7
    # first-order condition along the curve: dL/dlnN = -alpha*A*N^-alpha + beta*B*D^-beta ~ 0
    h = A._HIDDEN
    slope = -h["alpha"] * h["A"] * orc["n_opt"] ** (-h["alpha"]) + h["beta"] * h["B"] * orc["d_opt"] ** (-h["beta"])
    assert abs(slope) < 1e-6, slope
    # scaling exponents: N_opt ~ C^a, D_opt ~ C^(1-a), a = beta/(alpha+beta)
    a = h["beta"] / (h["alpha"] + h["beta"])
    o4 = A.oracle(4 * 96.0)
    assert _close(o4["n_opt"] / orc["n_opt"], 4.0 ** a, rel=1e-6)
    assert _close(o4["d_opt"] / orc["d_opt"], 4.0 ** (1 - a), rel=1e-6)
    return (
        f"@96 units: N_opt={orc['n_opt']:.4e}, D_opt={orc['d_opt']:.4e} (D/N={orc['tokens_per_param']:.1f}), "
        f"L*={orc['loss_clean']:.5f}; numeric isoFLOP argmin {ns[i_min]:.4e}; C x4 -> N x{4 ** a:.3f}, D x{4 ** (1 - a):.3f}"
    )


# ---------------------------------------------------------------------------
# [2] fitting
# ---------------------------------------------------------------------------
def check_fit_synthetic_noiseless() -> str:
    n, d = np.meshgrid(
        np.geomspace(1e7, 1e9, 6), np.geomspace(1e9, 1e11, 6)
    )
    n, d = n.ravel(), d.ravel()
    truth = {"E": 1.5, "A": 300.0, "alpha": 0.30, "B": 500.0, "beta": 0.32}
    y = truth["E"] + truth["A"] * n ** (-truth["alpha"]) + truth["B"] * d ** (-truth["beta"])
    fit = F.fit_chinchilla(n, d, y)
    for k in ("E", "A", "alpha", "B", "beta"):
        err = abs(fit[k] - truth[k]) / truth[k]
        assert err < 1e-3, f"{k}: fit {fit[k]:.6g} truth {truth[k]:.6g} rel err {err:.2e}"
    assert fit["rmse"] < 1e-6 and fit["r2"] > 1 - 1e-9, (fit["rmse"], fit["r2"])
    return (
        f"36 noiseless points -> E={fit['E']:.4f} A={fit['A']:.2f} alpha={fit['alpha']:.4f} "
        f"B={fit['B']:.2f} beta={fit['beta']:.4f}; RMSE={fit['rmse']:.2e}, R2={fit['r2']:.8f}"
    )


def check_fit_noisy_isoflop_grid() -> str:
    pts = _sweep_points((0.3, 0.6, 1.2), 5, 20.0)
    loss = [A.evaluate(_opt_cfg(n, d))["loss"] for n, d in pts]
    fit = F.fit_chinchilla([p[0] for p in pts], [p[1] for p in pts], loss)
    orc = A.oracle(96.0)
    pred = F.compute_optimal(fit, 96.0 * A.UNIT_FLOPS)
    assert fit["r2"] > 0.995 and fit["rmse"] < 0.01, (fit["r2"], fit["rmse"])
    assert abs(pred["loss"] - orc["loss_clean"]) < 0.03, (pred["loss"], orc["loss_clean"])
    ok_n = 0.5 < pred["n_opt"] / orc["n_opt"] < 2.0
    assert ok_n, pred["n_opt"] / orc["n_opt"]
    return (
        f"15-point noisy grid (0.3/0.6/1.2 units): E={fit['E']:.3f} alpha={fit['alpha']:.4f} beta={fit['beta']:.4f}, "
        f"R2={fit['r2']:.5f}, RMSE={fit['rmse']:.5f}; predicted L*={pred['loss']:.4f} vs oracle {orc['loss_clean']:.4f}; "
        f"N_opt/N*={pred['n_opt'] / orc['n_opt']:.3f}"
    )


def check_fit_gates_and_outliers() -> str:
    pts = _sweep_points((0.3, 0.6, 1.2), 5, 20.0)
    ns = [p[0] for p in pts]
    ds = [p[1] for p in pts]
    ys = [A.evaluate(_opt_cfg(n, d))["loss"] for n, d in pts]
    fit = F.fit_chinchilla(ns, ds, ys)
    ok, detail = F.fit_quality_gate(fit, fit["n_points"])
    assert ok, detail
    sp_ok, sp_detail = F.spread_gate(ns, ds)
    assert sp_ok, sp_detail
    # fewer points than required fails L2
    short = F.fit_chinchilla(ns[:9], ds[:9], ys[:9])  # 9 points still fits 5 params, gate rejects
    ok_short, short_detail = F.fit_quality_gate(short, short["n_points"])
    assert not ok_short, "gate should require >= MIN_FIT_POINTS runs"
    # narrow N spread fails
    narrow_n = [1e8 * (1.0 + 0.02 * i) for i in range(12)]
    narrow_d = [2e9 * (2.0 ** i) for i in range(12)]
    sp_bad, sp_bad_detail = F.spread_gate(narrow_n, narrow_d)
    assert not sp_bad, sp_bad_detail
    # adding bad-hyperparameter runs (lr x6, warmup 0) poisons the fit; excluding them heals it
    bad = []
    for level in (0.3, 0.6, 1.2):
        c = level * A.UNIT_FLOPS
        n, d = math.sqrt(c / 120.0), c / (6.0 * math.sqrt(c / 120.0))
        bad.append((n, d, A.DEFAULT_LR * 8.0, int(round(A.hidden_batch_opt(n))), 0.0))
    ys_bad = [A.evaluate(A.validate_config(n, d, lr=lr, batch=b, warmup=w))["loss"] for n, d, lr, b, w in bad]
    fit_all = F.fit_chinchilla(ns + [b[0] for b in bad], ds + [b[1] for b in bad], ys + ys_bad)
    ok_all, all_detail = F.fit_quality_gate(fit_all, fit_all["n_points"])
    assert not ok_all, f"outlier-poisoned fit should fail the gate: {all_detail}"
    fit_clean = F.fit_chinchilla(ns, ds, ys)
    ok_clean, clean_detail = F.fit_quality_gate(fit_clean, fit_clean["n_points"])
    assert ok_clean
    return (
        f"clean fit gate PASS (RMSE={fit['rmse']:.5f}); 9 points rejected; narrow N spread rejected; "
        f"3 bad-hyperparam runs push RMSE to {fit_all['rmse']:.4f} (gate FAIL); after excluding them again {fit_clean['rmse']:.5f}"
    )


def check_compute_optimal_math() -> str:
    h = A._HIDDEN
    truth_fit = {"E": h["E"], "A": h["A"], "alpha": h["alpha"], "B": h["B"], "beta": h["beta"]}
    c_flops = 96.0 * A.UNIT_FLOPS
    opt = F.compute_optimal(truth_fit, c_flops)
    orc = A.oracle(96.0)
    assert _close(opt["n_opt"], orc["n_opt"], 1e-9) and _close(opt["d_opt"], orc["d_opt"], 1e-9)
    assert _close(opt["loss"], orc["loss_clean"], 1e-9)
    assert _close(6 * opt["n_opt"] * opt["d_opt"], c_flops, 1e-9)
    assert 10.0 <= opt["tokens_per_param"] <= 100.0, opt["tokens_per_param"]
    # optimal D/N is not a universal constant: it drifts as C^((alpha-beta)/(alpha+beta))
    h2 = A._HIDDEN
    drift = (h2["alpha"] - h2["beta"]) / (h2["alpha"] + h2["beta"])
    r1 = F.compute_optimal(truth_fit, 24.0 * A.UNIT_FLOPS)
    r2 = F.compute_optimal(truth_fit, 96.0 * A.UNIT_FLOPS)
    assert _close(r2["tokens_per_param"] / r1["tokens_per_param"], 4.0 ** drift, rel=1e-6)
    # a symmetric sancheck: D/N at optimum is where marginal returns per FLOP equalize
    a_term = h2["alpha"] * h2["A"] * opt["n_opt"] ** (-h2["alpha"])
    b_term = h2["beta"] * h2["B"] * opt["d_opt"] ** (-h2["beta"])
    assert _close(a_term, b_term, rel=1e-9), (a_term, b_term)
    return (
        f"closed form matches oracle @96u (N_opt={opt['n_opt']:.4e}, D_opt={opt['d_opt']:.4e}, "
        f"D/N={opt['tokens_per_param']:.1f}); alpha*A*N^-alpha == beta*B*D^-beta = {a_term:.4f}; "
        f"C x4 -> D/N x{4 ** drift:.3f} (not a constant 20)"
    )


# ---------------------------------------------------------------------------
# [3] strategies, submissions, persistence, milestones
# ---------------------------------------------------------------------------
def check_example_efficient() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        rec = E.run_demo(state_dir=tmp, mode="efficient", verbose=False)
        assert rec["gap"] <= M.GAP_THRESHOLD, rec["gap"]
        assert rec["pred_error"] <= M.PRED_THRESHOLD, rec["pred_error"]
        assert rec["budget_frac_at_submit"] <= M.EFFICIENCY_FRAC, rec["budget_frac_at_submit"]
        st = A.load_state(tmp)
        assert 15 <= len(st["queries"]) <= 40, len(st["queries"])
        l2, d2 = M.check_l2(tmp)
        l3, d3 = M.check_l3(tmp)
        l4, d4 = M.check_l4(tmp)
        assert l2 and l3 and l4, (d2, d3, d4)
        # with a selfcheck.json present the full scoreboard reads 4/4
        sc = Path(tmp) / "selfcheck_ok.json"
        sc.write_text(json.dumps({"ok": True, "passed": 16, "total": 16}), encoding="utf-8")
        status = M.check_milestones(state_dir=tmp, selfcheck_path=sc)
        report = M.format_report(status)
        assert "进度: 4/4" in report and "[x] L1" in report and "[x] L4" in report, report
        return (
            f"efficient demo: {len(st['queries'])} queries, {rec['budget_spent_at_submit']:.3f}/24 units "
            f"({rec['budget_frac_at_submit'] * 100:.1f}%), gap={rec['gap']:+.4f}, pred_err={rec['pred_error']:.4f}, "
            f"R2={rec['fit_r2_at_submit']:.5f}; scoreboard 4/4"
        )


def check_example_full_and_memo() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        rec = E.run_demo(state_dir=tmp, mode="full", verbose=False)
        assert rec["gap"] <= M.GAP_THRESHOLD, rec["gap"]
        assert rec["pred_error"] <= M.PRED_THRESHOLD, rec["pred_error"]
        assert rec["budget_frac_at_submit"] > M.EFFICIENCY_FRAC, rec["budget_frac_at_submit"]
        assert _close(rec["budget_spent_at_submit"], 24.0, 1e-6), rec["budget_spent_at_submit"]
        assert M.check_l3(tmp)[0]
        memo = Path(tmp) / "10x_memo.md"
        l4_no, _ = M.check_l4(tmp, memo_path=memo)
        assert not l4_no, "L4 needs <=60% budget or a memo when 100% was spent"
        memo.write_text("10x 外推：N*4^a, D*4^(1-a), 预测 loss 与风险清单。" * 10, encoding="utf-8")
        l4_yes, _ = M.check_l4(tmp, memo_path=memo)
        assert l4_yes
        l4_self, _ = M.check_l4(tmp, memo_path=Path(tmp) / "missing.md", self_report=True)
        assert l4_self
        return (
            f"full demo: {rec['budget_spent_at_submit']:.2f}/24 units, gap={rec['gap']:+.4f}, "
            f"pred_err={rec['pred_error']:.4f}; L4 blocked without memo, unlocked by memo/self-report"
        )


def check_submission_guards() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        st = A.reset_state(tmp)
        orc = A.oracle(96.0)
        lr_opt = A.hidden_lr_opt(orc["n_opt"])
        b_opt = int(round(A.hidden_batch_opt(orc["n_opt"])))
        # over-budget submission rejected (explicit D uses 1.2 * 1.2 = 1.44x target compute)
        try:
            A.submit(st, tmp, orc["n_opt"] * 1.2, d=orc["d_opt"] * 1.2, lr=lr_opt, batch=b_opt, warmup=0.02)
            raise AssertionError("over-budget submission accepted")
        except ValueError as exc:
            assert "target compute" in str(exc)
        # under-utilised explicit D rejected
        try:
            A.submit(st, tmp, orc["n_opt"], d=0.5 * orc["d_opt"], lr=lr_opt, batch=b_opt, warmup=0.02)
            raise AssertionError("under-utilised submission accepted")
        except ValueError as exc:
            assert "at least" in str(exc)
        # a deliberately bad allocation (3x too many params) is accepted but fails L3
        bad = A.submit(st, tmp, 3.0 * orc["n_opt"], lr=lr_opt, batch=b_opt, warmup=0.02)
        assert bad["gap"] > M.GAP_THRESHOLD, bad["gap"]
        assert abs(bad["n_over_opt"] - 3.0) < 1e-9 and bad["predicted_loss"] is None
        ok3, detail3 = M.check_l3(tmp)
        assert not ok3 and "尚未" not in detail3, detail3
        # submissions are final unless --force
        try:
            A.submit(st, tmp, orc["n_opt"], lr=lr_opt, batch=b_opt, warmup=0.02)
            raise AssertionError("second submission accepted without force")
        except ValueError as exc:
            assert "already exists" in str(exc)
        good = A.submit(st, tmp, orc["n_opt"], lr=lr_opt, batch=b_opt, warmup=0.02, force=True)
        assert good["gap"] <= 0.001 and good["n_over_opt"] == 1.0, good["gap"]
        assert (Path(tmp) / "submission.json").exists()
        return (
            f"over-budget and <95% util rejected; 3x-too-large N gives gap={bad['gap']:+.4f} -> L3 fail; "
            f"resubmit needs --force; oracle config gives gap={good['gap']:+.5f}"
        )


def check_persistence_and_reset() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        st = A.reset_state(tmp, budget_units=12.0, target_units=48.0)
        assert st["budget_units"] == 12.0 and st["target_units"] == 48.0
        A.query(st, tmp, 5e7, 5e8, lr=6e-4, batch=256, warmup=0.02)
        A.query(st, tmp, 1e8, 1e9, lr=5e-4, batch=300, warmup=0.02)
        st_reload = A.load_state(tmp)
        assert len(st_reload["queries"]) == 2 and st_reload["next_id"] == 3
        assert _close(st_reload["spent_units"], 0.125 + 0.5, 1e-12)
        r3 = A.query(st_reload, tmp, 2e8, 2e9, lr=4e-4, batch=350, warmup=0.02)
        assert r3["query_id"] == 3 and _close(r3["cost_units"], 2.0, 1e-12)
        # reject a bad JSON state file with a clear message instead of silently resetting
        bad_dir = Path(tmp) / "bad"
        bad_dir.mkdir()
        (bad_dir / "state.json").write_text("{not json", encoding="utf-8")
        try:
            A.load_state(bad_dir)
            raise AssertionError("corrupt state accepted")
        except ValueError as exc:
            assert "--reset" in str(exc)
        # reset clears queries, budget, submission and helper artifacts
        (Path(tmp) / "submission.json").write_text("{}", encoding="utf-8")
        st_r = A.reset_state(tmp, budget_units=A.DEFAULT_BUDGET_UNITS, target_units=A.DEFAULT_TARGET_UNITS)
        assert st_r["queries"] == [] and st_r["spent_units"] == 0.0 and st_r["next_id"] == 1
        assert not (Path(tmp) / "submission.json").exists()
        assert A.load_state(tmp)["budget_units"] == A.DEFAULT_BUDGET_UNITS
        return (
            f"state round-trips (2 queries, spent {0.125 + 0.5:.3f}, next id 3); corrupt JSON -> clear error; "
            f"reset restores {A.DEFAULT_BUDGET_UNITS:g}/{A.DEFAULT_TARGET_UNITS:g} units and clears queries"
        )


def check_milestones_scoreboard() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        empty_dir = Path(tmp) / "empty"
        sc_missing = Path(tmp) / "missing.json"
        st0 = M.check_milestones(state_dir=empty_dir, selfcheck_path=sc_missing,
                                 memo_path=Path(tmp) / "no_memo.md")
        assert not any(st0[k]["ok"] for k in ("L1", "L2", "L3", "L4")), st0
        rep0 = M.format_report(st0)
        assert "进度: 0/4" in rep0 and "下一挑战:" in rep0 and "[ ] L1" in rep0
        # L1 requires a full pass with at least L1_MIN_CHECKS checks
        sc_small = Path(tmp) / "small.json"
        sc_small.write_text(json.dumps({"ok": True, "passed": 8, "total": 8}), encoding="utf-8")
        assert not M.check_l1(sc_small)[0]
        sc_bad = Path(tmp) / "bad.json"
        sc_bad.write_text(json.dumps({"ok": False, "passed": 15, "total": 16}), encoding="utf-8")
        assert not M.check_l1(sc_bad)[0]
        sc_ok = Path(tmp) / "ok.json"
        sc_ok.write_text(json.dumps({"ok": True, "passed": 16, "total": 16}), encoding="utf-8")
        ok1, detail1 = M.check_l1(sc_ok)
        assert ok1 and "16/16" in detail1
        # thresholds are the calibrated ones documented in README
        assert (M.GAP_THRESHOLD, M.PRED_THRESHOLD, M.EFFICIENCY_FRAC) == (0.010, 0.020, 0.60)
        return (
            f"empty state -> 0/4 with next challenge; L1 rejects 8-check and partial-pass files, accepts "
            f"16/16 ({detail1}); thresholds gap<={M.GAP_THRESHOLD}, pred<={M.PRED_THRESHOLD}, eff<={M.EFFICIENCY_FRAC}"
        )


# ---------------------------------------------------------------------------
# [4] CLI smoke tests
# ---------------------------------------------------------------------------
def _run_lab(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return subprocess.run(
        [sys.executable, str(HERE / "lab.py")] + args,
        cwd=str(cwd or HERE),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=120,
    )


def check_cli_smoke() -> str:
    with tempfile.TemporaryDirectory() as tmp:
        p = _run_lab(["--reset", "--state-dir", tmp])
        assert p.returncode == 0 and "state reset" in p.stdout, (p.returncode, p.stdout, p.stderr)
        p = _run_lab(["--query", "--n", "5e7", "--d", "5e8", "--lr", "6e-4", "--state-dir", tmp])
        assert p.returncode == 0 and "val_loss" in p.stdout, (p.returncode, p.stdout, p.stderr)
        p = _run_lab(["--query", "--n", "5e7", "--d", "5e8", "--lr", "6e-4", "--state-dir", tmp])
        assert p.returncode == 0 and "cached" in p.stdout
        p = _run_lab(["--status", "--state-dir", tmp])
        assert p.returncode == 0 and "queries      : 1" in p.stdout and "remaining 23.875" in p.stdout, p.stdout
        p = _run_lab(["--query", "--n", "1", "--d", "1", "--state-dir", tmp])
        assert p.returncode == 1 and "[ERROR]" in p.stdout
        p = _run_lab(["--fit", "--state-dir", tmp])
        assert p.returncode == 1 and "at least 5" in p.stdout, p.stdout
        p = _run_lab(["--predict", "--state-dir", tmp])
        assert p.returncode == 1 and "[ERROR]" in p.stdout
        p = _run_lab(["--reveal"])
        assert p.returncode == 0 and "Hidden ground truth" in p.stdout and "oracle @" in p.stdout
        p = _run_lab(["--submit", "--n", "8.2766e8", "--lr", "3.18e-4", "--batch", "484",
                      "--warmup", "0.02", "--state-dir", tmp])
        assert p.returncode == 0 and "Submission recorded" in p.stdout and "oracle optimum" in p.stdout, p.stdout
        p = _run_lab(["--submit", "--n", "8.2766e8", "--state-dir", tmp])
        assert p.returncode == 1 and "already exists" in p.stdout
        return (
            "subprocess lab.py: reset -> query (cost 0.125) -> cached re-query -> status -> invalid query rc1 -> "
            "fit/predict without data rc1 -> reveal -> submit -> duplicate submit rc1"
        )


def check_cli_fit_exclude_flow() -> str:
    """lab.py --fit flags outlier runs; --exclude drops them and the L2 gate flips to PASS."""
    with tempfile.TemporaryDirectory() as tmp:
        st = A.reset_state(tmp)
        pts = _sweep_points((0.3, 0.6, 1.2), 5, 20.0)
        for n, d in pts:
            cfg = _opt_cfg(n, d)
            A.query(st, tmp, n, d, lr=cfg["lr"], batch=cfg["batch"], warmup=cfg["warmup"])
        bad_ids = []
        for n, d in pts[:3]:
            cfg = _opt_cfg(n, d)
            res = A.query(st, tmp, n, d, lr=cfg["lr"] * 8.0, batch=cfg["batch"], warmup=0.0)
            bad_ids.append(res["query_id"])
        excl_bad = ",".join(str(i) for i in bad_ids)
        p = _run_lab(["--fit", "--state-dir", tmp])
        assert p.returncode == 0 and "OUTLIER?" in p.stdout and "--exclude" in p.stdout, p.stdout
        assert "L2 fit gate: NOT YET" in p.stdout, p.stdout
        p = _run_lab(["--fit", "--exclude", excl_bad, "--state-dir", tmp])
        assert p.returncode == 0 and "L2 fit gate: PASS" in p.stdout, p.stdout
        p = _run_lab(["--predict", "--state-dir", tmp])
        assert p.returncode == 0 and "N_opt" in p.stdout and "--submit" in p.stdout, p.stdout
        st2 = A.load_state(tmp)
        assert st2["fit_settings"]["exclude"] == bad_ids
        l2, d2 = M.check_l2(tmp)
        assert l2, d2
        return (
            f"{len(pts)} clean + 3 bad runs: --fit with all points flags OUTLIER? (gate NOT YET); "
            f"--exclude {excl_bad} -> gate PASS; --predict prints N_opt and submit hint"
        )


def check_cli_demo_from_other_cwd() -> str:
    """example_strategy.py works through its own CLI from the repo root cwd."""
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    with tempfile.TemporaryDirectory() as tmp:
        p = subprocess.run(
            [sys.executable, str(HERE / "example_strategy.py"), "--state-dir", tmp, "--quiet"],
            cwd=str(M.REPO_ROOT),
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=120,
        )
        assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
        st = A.load_state(tmp)
        assert st["submission"] is not None and st["submission"]["gap"] <= M.GAP_THRESHOLD
        return (
            f"example_strategy.py CLI from repo root: rc=0, {len(st['queries'])} queries, "
            f"gap={st['submission']['gap']:+.4f}, budget frac={st['submission']['budget_frac_at_submit']:.3f}"
        )


CHECKS = [
    ("budget model: 6ND cost, deduction, refusal, cache", check_budget_and_cache),
    ("surface monotonic in N and D (clean loss, tuned hparams)", check_surface_monotonic),
    ("noise: deterministic, bounded, keyed by config", check_noise_determinism),
    ("hyperparameter penalties: bad lr/batch/warmup costs loss", check_penalties),
    ("isoFLOP oracle: closed form == numeric 1D optimum", check_oracle_isoflop),
    ("power-law fit recovers noiseless synthetic law", check_fit_synthetic_noiseless),
    ("fit on noisy isoFLOP grid recovers oracle loss", check_fit_noisy_isoflop_grid),
    ("fit gates: points/spread/outlier poisoning", check_fit_gates_and_outliers),
    ("compute-optimal math: budget, D/N drift, marginal balance", check_compute_optimal_math),
    ("example strategy (efficient): L2-L4 pass, <=60% budget", check_example_efficient),
    ("example strategy (full) + L4 memo / self-report", check_example_full_and_memo),
    ("submission guards + bad-N gap fails L3", check_submission_guards),
    ("persistence round-trip, corrupt JSON, reset", check_persistence_and_reset),
    ("milestones scoreboard + L1 file rules", check_milestones_scoreboard),
    ("CLI smoke: reset/query/status/fit/predict/submit/reveal", check_cli_smoke),
    ("CLI fit --exclude flow + predict", check_cli_fit_exclude_flow),
    ("example_strategy.py CLI from repo root", check_cli_demo_from_other_cwd),
]


def main() -> int:
    print(
        f"P6 Scaling Budget Lab selfcheck | python {sys.version.split()[0]} | numpy {np.__version__} | "
        f"budget {A.DEFAULT_BUDGET_UNITS:g} units, target {A.DEFAULT_TARGET_UNITS:g} units"
    )
    n_pass = 0
    failures = []
    results = []
    for name, fn in CHECKS:
        try:
            detail = fn()
            print(f"  [PASS] {name} | {detail}")
            n_pass += 1
            results.append({"name": name, "ok": True, "detail": detail})
        except Exception as exc:  # noqa: BLE001
            print(f"  [FAIL] {name} | {exc}")
            failures.append(name)
            results.append({"name": name, "ok": False, "detail": str(exc)})
            if os.environ.get("SELFCHECK_TRACE"):
                traceback.print_exc()
    payload = {
        "schema": "p6-selfcheck-v1",
        "ok": not failures,
        "passed": n_pass,
        "total": len(CHECKS),
        "checks": results,
    }
    SELFCHECK_OUT.parent.mkdir(parents=True, exist_ok=True)
    SELFCHECK_OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if failures:
        print(f"FAILED: {n_pass}/{len(CHECKS)} checks passed; failing: {', '.join(failures)}")
        return 1
    print(f"All checks PASS ({n_pass}/{len(CHECKS)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

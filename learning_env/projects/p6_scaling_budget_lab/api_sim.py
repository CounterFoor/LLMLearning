"""Simulated training API for P6 Scaling Budget Lab (offline, deterministic, CPU).

IMPORTANT: this is a *teaching simulation*, not a real trainer.  The "API" has a
hidden ground-truth validation-loss surface of the Chinchilla form

    L(N, D) = E + A / N^alpha + B / D^beta  +  penalty(lr, batch, warmup)  +  tiny noise

with parameters stored in `_HIDDEN` below.  Treat them as hidden while you are
working: query the API, fit the law from your own runs, then use
`--reveal` / `reveal()` only AFTER you have submitted, to check yourself.

Budget model
------------
Each query costs `6 * N * D / UNIT_FLOPS` "API units".  One API unit equals
1.2e18 FLOPs ~= a 100M-parameter x 2B-token run (6 * 1e8 * 2e9).  The default
query budget is 24 units and the target (submission) run uses 96 units, i.e.
the query budget is 25% of the target run (same ratio as 12 B200-hours vs a
48 B200-hour target run in the CS336 Spring 2026 scaling-law assignment).

The hidden surface penalizes learning rate, batch size and warmup that are far
from the size-dependent optimum, so a fit is only clean if hyperparameters are
chosen sensibly (small models want larger LR and smaller batch).

State lives in `artifacts/state.json` (override with `state_dir`).  Identical
configs are cached: re-querying the same config returns the same loss, costs 0
and does not add a new run.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from scaling_fit import compute_optimal, extract_points, fit_chinchilla, predict_loss

HERE = Path(__file__).resolve().parent
DEFAULT_STATE_DIR = HERE / "artifacts"
STATE_FILENAME = "state.json"
SCHEMA = "p6-state-v1"

# ---------------------------------------------------------------------------
# Public budget / API constants (not hidden)
# ---------------------------------------------------------------------------
UNIT_FLOPS = 1.2e18            # 1 API unit = 6 * 1e8 * 2e9 FLOPs
DEFAULT_BUDGET_UNITS = 24.0    # query budget (25% of target, like 12 vs 48 B200-h)
DEFAULT_TARGET_UNITS = 96.0    # compute of the final submission run (4x budget)
SEQ_LEN = 2048                 # tokens per sequence (fixed)
DEFAULT_LR = 3.0e-4
DEFAULT_BATCH = 256            # sequences per step (x 2048 tokens)
DEFAULT_WARMUP = 0.02          # fraction of steps in linear warmup

N_MIN, N_MAX = 1.0e6, 1.0e11
D_MIN, D_MAX = 1.0e7, 1.0e13
LR_MIN, LR_MAX = 1.0e-6, 1.0e-1
BATCH_MIN, BATCH_MAX = 1, 65536
WARMUP_MIN, WARMUP_MAX = 0.0, 1.0
MIN_SUBMIT_UTIL = 0.95         # submission must use at least 95% of target compute

# ---------------------------------------------------------------------------
# Hidden ground truth (do not read before submitting; use --reveal afterwards)
# ---------------------------------------------------------------------------
_HIDDEN = {
    # L(N, D) = E + A/N^alpha + B/D^beta, constants near Chinchilla Approach 3
    "E": 1.72,
    "A": 395.0,
    "alpha": 0.335,
    "B": 430.0,
    "beta": 0.285,
    # optimal LR(N) = lr_ref * (N / lr_ref_n) ^ (-lr_exp)
    "lr_ref": 3.0e-4,
    "lr_ref_n": 1.0e9,
    "lr_exp": 0.30,
    # optimal batch(N) = batch_ref * (N / batch_ref_n) ^ batch_exp  (sequences)
    "batch_ref": 512.0,
    "batch_ref_n": 1.0e9,
    "batch_exp": 0.30,
    # optimal warmup fraction (constant)
    "warmup_opt": 0.02,
    "warmup_eps": 0.002,
    # penalty weights (loss units)
    "c_lr": 0.040,
    "c_lr_hi": 0.025,
    "c_lr_div": 0.50,
    "lr_div_mult": 5.0,
    "c_batch": 0.015,
    "c_batch_hi": 0.005,
    "c_warmup": 0.012,
    # deterministic noise amplitude (+- noise_scale, keyed by config)
    "noise_scale": 0.005,
    "noise_secret": "p6-scaling-budget-lab-v1",
}


# ---------------------------------------------------------------------------
# Config validation and forward model
# ---------------------------------------------------------------------------
def _as_batch_int(batch) -> int:
    try:
        bf = float(batch)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"batch must be an integer, got {batch!r}") from exc
    if not math.isfinite(bf) or bf != int(bf):
        raise ValueError(f"batch must be an integer (sequences per step), got {batch!r}")
    return int(bf)


def validate_config(n, d, lr=None, batch=None, warmup=None) -> dict:
    """Normalize and validate a training config. Raises ValueError with reason."""
    try:
        n = float(n)
        d = float(d)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"N and D must be numbers, got N={n!r}, D={d!r}") from exc
    lr = DEFAULT_LR if lr is None else float(lr)
    batch = DEFAULT_BATCH if batch is None else _as_batch_int(batch)
    warmup = DEFAULT_WARMUP if warmup is None else float(warmup)

    if not (math.isfinite(n) and N_MIN <= n <= N_MAX):
        raise ValueError(f"N={n:g} out of supported range [{N_MIN:g}, {N_MAX:g}] params")
    if not (math.isfinite(d) and D_MIN <= d <= D_MAX):
        raise ValueError(f"D={d:g} out of supported range [{D_MIN:g}, {D_MAX:g}] tokens")
    if not (math.isfinite(lr) and LR_MIN <= lr <= LR_MAX):
        raise ValueError(f"lr={lr:g} out of supported range [{LR_MIN:g}, {LR_MAX:g}]")
    if not (BATCH_MIN <= batch <= BATCH_MAX):
        raise ValueError(f"batch={batch} out of supported range [{BATCH_MIN}, {BATCH_MAX}]")
    if not (math.isfinite(warmup) and WARMUP_MIN <= warmup <= WARMUP_MAX):
        raise ValueError(f"warmup={warmup:g} out of supported range [{WARMUP_MIN}, {WARMUP_MAX}]")
    steps = d / (batch * SEQ_LEN)
    if steps < 1.0:
        raise ValueError(
            f"D={d:g} tokens is less than one step ({batch} seqs x {SEQ_LEN} tokens = "
            f"{batch * SEQ_LEN} tokens); need D >= {batch * SEQ_LEN}"
        )
    return {
        "n": n,
        "d": d,
        "lr": lr,
        "batch": int(batch),
        "warmup": warmup,
        "steps": float(steps),
    }


def config_key(cfg: dict) -> str:
    """Canonical cache key for a normalized config."""
    return (
        f"n={cfg['n']:.12g};d={cfg['d']:.12g};lr={cfg['lr']:.8g};"
        f"b={cfg['batch']};w={cfg['warmup']:.8g}"
    )


def run_cost_units(n: float, d: float) -> float:
    """API cost of a run: 6ND / UNIT_FLOPS."""
    return 6.0 * float(n) * float(d) / UNIT_FLOPS


def hidden_lr_opt(n: float) -> float:
    h = _HIDDEN
    return h["lr_ref"] * (float(n) / h["lr_ref_n"]) ** (-h["lr_exp"])


def hidden_batch_opt(n: float) -> float:
    h = _HIDDEN
    return h["batch_ref"] * (float(n) / h["batch_ref_n"]) ** h["batch_exp"]


def hidden_warmup_opt() -> float:
    return _HIDDEN["warmup_opt"]


def noise_for(cfg: dict) -> float:
    """Tiny deterministic noise in [-scale, +scale] keyed by the config itself."""
    key = _HIDDEN["noise_secret"] + "|" + config_key(cfg)
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    u = int.from_bytes(digest[:8], "big") / float(1 << 64)          # [0, 1)
    return _HIDDEN["noise_scale"] * (2.0 * u - 1.0)


def penalties_for(cfg: dict) -> dict:
    """Hyperparameter penalties (loss units) for a normalized config."""
    h = _HIDDEN
    n, lr, batch, warmup = cfg["n"], cfg["lr"], cfg["batch"], cfg["warmup"]
    lr_star = hidden_lr_opt(n)
    batch_star = hidden_batch_opt(n)
    delta_lr = math.log(lr / lr_star)
    p_lr = h["c_lr"] * delta_lr * delta_lr
    if delta_lr > 0:
        p_lr += h["c_lr_hi"] * delta_lr * delta_lr
        excess = delta_lr - math.log(h["lr_div_mult"])
        if excess > 0:
            p_lr += h["c_lr_div"] * excess * excess
    delta_b = math.log(batch / batch_star)
    p_batch = h["c_batch"] * delta_b * delta_b
    if delta_b > 0:
        p_batch += h["c_batch_hi"] * delta_b * delta_b
    delta_w = math.log((warmup + h["warmup_eps"]) / h["warmup_opt"])
    p_warmup = h["c_warmup"] * delta_w * delta_w
    return {
        "lr": p_lr,
        "batch": p_batch,
        "warmup": p_warmup,
        "total": p_lr + p_batch + p_warmup,
    }


def chinchilla_term(n: float, d: float) -> float:
    """Intrinsic Chinchilla part of the hidden surface: E + A/N^alpha + B/D^beta."""
    h = _HIDDEN
    return float(h["E"] + h["A"] * float(n) ** (-h["alpha"]) + h["B"] * float(d) ** (-h["beta"]))


def clean_loss(cfg: dict) -> float:
    """Noise-free loss: Chinchilla term + hyperparameter penalties."""
    return float(chinchilla_term(cfg["n"], cfg["d"]) + penalties_for(cfg)["total"])


def evaluate(cfg: dict) -> dict:
    """Full forward evaluation of a normalized config (internal / selfcheck)."""
    pen = penalties_for(cfg)
    noise = noise_for(cfg)
    clean = clean_loss(cfg)
    return {
        "clean_loss": float(clean),
        "penalty_total": float(pen["total"]),
        "penalties": pen,
        "noise": float(noise),
        "loss": float(clean + noise),
    }


# ---------------------------------------------------------------------------
# Hidden oracle
# ---------------------------------------------------------------------------
def oracle(target_units: float = DEFAULT_TARGET_UNITS) -> dict:
    """True compute-optimal config and loss for a target compute budget."""
    h = _HIDDEN
    c_flops = float(target_units) * UNIT_FLOPS
    opt = compute_optimal(
        {"E": h["E"], "A": h["A"], "alpha": h["alpha"], "B": h["B"], "beta": h["beta"]},
        c_flops,
    )
    cfg = validate_config(
        opt["n_opt"], opt["d_opt"], hidden_lr_opt(opt["n_opt"]),
        round(hidden_batch_opt(opt["n_opt"])), h["warmup_opt"],
    )
    ev = evaluate(cfg)
    return {
        "target_units": float(target_units),
        "compute_flops": float(c_flops),
        "n_opt": float(opt["n_opt"]),
        "d_opt": float(opt["d_opt"]),
        "loss_clean": float(opt["loss"]),
        "loss_realized": float(ev["loss"]),
        "tokens_per_param": float(opt["tokens_per_param"]),
        "lr_opt": float(hidden_lr_opt(opt["n_opt"])),
        "batch_opt": int(round(hidden_batch_opt(opt["n_opt"]))),
        "warmup_opt": float(h["warmup_opt"]),
        "headroom_above_E": float(opt["loss"] - h["E"]),
    }


def reveal() -> dict:
    """Reveal the hidden surface parameters. Use only after you have submitted."""
    h = dict(_HIDDEN)
    out = {
        "hidden_surface": h,
        "formula": "L(N,D) = E + A/N^alpha + B/D^beta + pen_lr + pen_batch + pen_warmup + noise",
        "penalty_formulas": {
            "pen_lr": "c_lr*d^2 [+ c_lr_hi*d^2 if d>0] [+ c_lr_div*max(0, d-ln(lr_div_mult))^2], d=ln(lr/lr*(N))",
            "lr_star(N)": "lr_ref * (N/lr_ref_n)^(-lr_exp)",
            "pen_batch": "c_batch*d^2 [+ c_batch_hi*d^2 if d>0], d=ln(batch/batch*(N))",
            "batch_star(N)": "batch_ref * (N/batch_ref_n)^batch_exp  (sequences of SEQ_LEN tokens)",
            "pen_warmup": "c_warmup * (ln((warmup+warmup_eps)/warmup_opt))^2",
            "noise": "noise_scale * (2u-1), u from sha256(noise_secret|config_key)",
        },
        "oracle_default_target": oracle(DEFAULT_TARGET_UNITS),
    }
    return out


# ---------------------------------------------------------------------------
# State persistence
# ---------------------------------------------------------------------------
def state_path(state_dir: str | Path | None = None) -> Path:
    base = Path(state_dir) if state_dir is not None else DEFAULT_STATE_DIR
    return base / STATE_FILENAME


def new_state(
    budget_units: float = DEFAULT_BUDGET_UNITS,
    target_units: float = DEFAULT_TARGET_UNITS,
) -> dict:
    if budget_units <= 0 or target_units <= 0:
        raise ValueError("budget_units and target_units must be positive")
    return {
        "schema": SCHEMA,
        "budget_units": float(budget_units),
        "target_units": float(target_units),
        "spent_units": 0.0,
        "queries": [],
        "next_id": 1,
        "fit_settings": {"exclude": []},
        "last_fit": None,
        "last_prediction": None,
        "submission": None,
        "n_submissions": 0,
    }


def save_state(state: dict, state_dir: str | Path | None = None) -> Path:
    # Keep spent_units consistent with the query log.
    state["spent_units"] = float(sum(q["cost_units"] for q in state["queries"]))
    p = state_path(state_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def load_state(state_dir: str | Path | None = None) -> dict:
    p = state_path(state_dir)
    if not p.exists():
        return new_state()
    try:
        state = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{p} is not valid JSON ({exc}); run --reset to start over") from exc
    if state.get("schema") != SCHEMA:
        raise ValueError(f"{p} has unexpected schema {state.get('schema')!r}; run --reset")
    state.setdefault("fit_settings", {"exclude": []})
    state.setdefault("last_fit", None)
    state.setdefault("last_prediction", None)
    state.setdefault("submission", None)
    state.setdefault("n_submissions", 0)
    state.setdefault("next_id", 1 + max((q["id"] for q in state.get("queries", [])), default=0))
    return state


def reset_state(
    state_dir: str | Path | None = None,
    budget_units: float = DEFAULT_BUDGET_UNITS,
    target_units: float = DEFAULT_TARGET_UNITS,
) -> dict:
    state = new_state(budget_units, target_units)
    save_state(state, state_dir)
    for extra in ("submission.json", "fit.json", "prediction.json"):
        p = (Path(state_dir) if state_dir is not None else DEFAULT_STATE_DIR) / extra
        if p.exists():
            p.unlink()
    return state


# ---------------------------------------------------------------------------
# Public API operations
# ---------------------------------------------------------------------------
def remaining_units(state: dict) -> float:
    return float(state["budget_units"] - state["spent_units"])


def query(
    state: dict,
    state_dir: str | Path | None,
    n,
    d,
    lr=None,
    batch=None,
    warmup=None,
) -> dict:
    """Run one simulated training run; charge its compute; cache identical configs."""
    cfg = validate_config(n, d, lr, batch, warmup)
    key = config_key(cfg)
    for q in state["queries"]:
        if q["key"] == key:
            return {
                "cached": True,
                "query_id": q["id"],
                "loss": q["loss"],
                "cost_units": 0.0,
                "remaining_units": remaining_units(state),
                "budget_units": state["budget_units"],
                "message": f"cached: identical config to query #{q['id']}, cost 0",
                "config": cfg,
            }
    cost = run_cost_units(cfg["n"], cfg["d"])
    if cost > remaining_units(state) + 1e-9:
        raise ValueError(
            f"insufficient budget: this run costs {cost:.4f} units, "
            f"only {remaining_units(state):.4f} remaining"
        )
    ev = evaluate(cfg)
    qid = int(state["next_id"])
    state["next_id"] = qid + 1
    rec = {
        "id": qid,
        "key": key,
        "n": cfg["n"],
        "d": cfg["d"],
        "lr": cfg["lr"],
        "batch": cfg["batch"],
        "warmup": cfg["warmup"],
        "steps": cfg["steps"],
        "loss": float(ev["loss"]),
        "cost_units": float(cost),
    }
    state["queries"].append(rec)
    save_state(state, state_dir)
    return {
        "cached": False,
        "query_id": qid,
        "loss": rec["loss"],
        "cost_units": float(cost),
        "remaining_units": remaining_units(state),
        "budget_units": state["budget_units"],
        "message": f"query #{qid} done",
        "config": cfg,
    }


def fit_from_state(state: dict, exclude: list[int] | None = None) -> dict | None:
    """Fit the scaling law from the state's query log (excluding given ids).

    Returns the fit dict extended with used_ids, or None if fewer than 5 points.
    """
    if exclude is None:
        exclude = state.get("fit_settings", {}).get("exclude", [])
    pts = extract_points(state["queries"], exclude)
    if len(pts) < 5:
        return None
    fit = fit_chinchilla([p["n"] for p in pts], [p["d"] for p in pts], [p["loss"] for p in pts])
    fit["used_ids"] = [int(p["id"]) for p in pts]
    return fit


def submit(
    state: dict,
    state_dir: str | Path | None,
    n,
    d=None,
    lr=None,
    batch=None,
    warmup=None,
    force: bool = False,
) -> dict:
    """Submit the final target-budget config; score = loss gap vs oracle optimum."""
    if state.get("submission") is not None and not force:
        raise ValueError(
            "a submission already exists; submissions are final (use --force to overwrite "
            "or --reset to start a fresh run)"
        )
    target_units = float(state["target_units"])
    c_flops = target_units * UNIT_FLOPS
    n = float(n)
    if d is None:
        d = c_flops / (6.0 * n)
    cfg = validate_config(n, d, lr, batch, warmup)
    util = 6.0 * cfg["n"] * cfg["d"] / c_flops
    if util > 1.0005:
        raise ValueError(
            f"submission uses {util * 100:.1f}% of the target compute ({target_units:g} units); "
            f"must be <= 100%"
        )
    if util < MIN_SUBMIT_UTIL:
        raise ValueError(
            f"submission uses only {util * 100:.1f}% of target compute; "
            f"must use at least {MIN_SUBMIT_UTIL * 100:.0f}% (leave D empty to auto-fill D = C/(6N))"
        )
    ev = evaluate(cfg)
    loss = float(ev["loss"])
    orc = oracle(target_units)

    fit = fit_from_state(state)
    predicted_loss = None
    predicted_opt = None
    if fit is not None:
        predicted_loss = predict_loss(fit, cfg["n"], cfg["d"])
        opt = compute_optimal(fit, c_flops)
        predicted_opt = {"n": opt["n_opt"], "d": opt["d_opt"], "loss": opt["loss"]}

    gap = loss - orc["loss_clean"]
    rec = {
        "n": cfg["n"],
        "d": cfg["d"],
        "lr": cfg["lr"],
        "batch": cfg["batch"],
        "warmup": cfg["warmup"],
        "steps": cfg["steps"],
        "compute_units": target_units,
        "compute_utilization": util,
        "loss": loss,
        "predicted_loss": None if predicted_loss is None else float(predicted_loss),
        "predicted_opt": predicted_opt,
        "oracle": {
            "n_opt": orc["n_opt"],
            "d_opt": orc["d_opt"],
            "loss_clean": orc["loss_clean"],
            "tokens_per_param": orc["tokens_per_param"],
        },
        "gap": float(gap),
        "rel_gap": float(gap / orc["headroom_above_E"]),
        "pred_error": None if predicted_loss is None else float(abs(predicted_loss - loss)),
        "n_over_opt": float(cfg["n"] / orc["n_opt"]),
        "d_over_opt": float(cfg["d"] / orc["d_opt"]),
        "tokens_per_param": float(cfg["d"] / cfg["n"]),
        "budget_spent_at_submit": float(state["spent_units"]),
        "budget_frac_at_submit": float(state["spent_units"] / state["budget_units"]),
        "fit_rmse_at_submit": None if fit is None else float(fit["rmse"]),
        "fit_r2_at_submit": None if fit is None else float(fit["r2"]),
        "fit_n_points": None if fit is None else int(fit["n_points"]),
    }
    state["submission"] = rec
    state["n_submissions"] = int(state.get("n_submissions", 0)) + 1
    save_state(state, state_dir)
    out_dir = Path(state_dir) if state_dir is not None else DEFAULT_STATE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "submission.json").write_text(
        json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return rec


def status(state: dict) -> dict:
    """Compact summary of budget, queries and submission."""
    return {
        "budget_units": float(state["budget_units"]),
        "target_units": float(state["target_units"]),
        "spent_units": float(state["spent_units"]),
        "remaining_units": remaining_units(state),
        "n_queries": len(state["queries"]),
        "queries": list(state["queries"]),
        "has_submission": state.get("submission") is not None,
        "submission": state.get("submission"),
    }

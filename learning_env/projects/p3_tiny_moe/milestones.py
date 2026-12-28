"""Milestone levels and scoreboard for P3 tiny MoE.

Levels:
  L1 selfcheck : python selfcheck.py passes all checks
  L2 moe_run   : a MoE training run finishes with finite loss drop and logs
                 expert utilization / entropy / imbalance
  L3 balance   : aux-loss-free (bias) run has clearly lower imbalance than a
                 same-signature `none` run, without blowing up validation loss
  L4 frontier  : python analysis.py reproduces the frontier config table and
                 all-to-all arithmetic

Artifacts read (all under artifacts/):
  selfcheck.json  written by selfcheck.py
  progress.json   written by train.py
  frontier.json   written by analysis.py
"""
from __future__ import annotations

import json
import math
import os

LEVELS = [
    {
        "id": "L1",
        "key": "selfcheck",
        "title": "selfcheck 全绿：路由/共享专家/bias/参数量/训练均通过",
        "challenge": "运行 python selfcheck.py，确认每一行都是 [PASS]",
    },
    {
        "id": "L2",
        "key": "moe_run",
        "title": "跑通一次 MoE 训练，记录 loss 与专家利用率/熵/不均衡因子",
        "challenge": "运行 python train.py --preset smoke --balance none",
    },
    {
        "id": "L3",
        "key": "balance",
        "title": "aux-loss-free bias 明显降低专家不均衡，且 loss 保持合理",
        "challenge": "运行 python train.py --preset smoke --balance bias，与同配置 --balance none 对比",
    },
    {
        "id": "L4",
        "key": "frontier",
        "title": "前沿 MoE 配置表、激活参数占比与 all-to-all 估算复现",
        "challenge": "运行 python analysis.py，核对配置表与字节/时间算术",
    },
]

ALL_DONE_CHALLENGE = (
    "全部里程碑达成：试 --preset mac 或 --n_experts 8 --top_k 2，"
    "比较 --balance aux 与 --balance bias 的 loss/不均衡权衡，并写进 workspace 复盘"
)

# L3 thresholds (kept explicit so they can be argued about).
L3_IMBALANCE_RATIO = 0.90   # bias.imbalance <= 0.90 * none.imbalance (>=10% lower)
L3_IMBALANCE_MAX = 1.05     # bias.imbalance <= 1.05x (close to balanced)
L3_LOSS_MARGIN = 0.25       # bias.final_val_ce <= none.final_val_ce + 0.25 nats

SIGNATURE_KEYS = (
    "preset", "seed", "steps", "batch_size", "learning_rate",
    "n_layer", "n_embd", "n_head", "d_ff", "block_size",
    "n_experts", "top_k", "shared_experts", "tie_weights", "vocab_size",
)


def signature_key(signature: dict) -> tuple:
    return tuple(signature.get(k) for k in SIGNATURE_KEYS)


def _is_moe(run: dict) -> bool:
    return int(run.get("config", {}).get("n_experts", 0)) > 1


def _usage_logged(run: dict) -> bool:
    cfg = run.get("config", {})
    m = run.get("metrics", {})
    util = m.get("utilization")
    if not isinstance(util, list) or len(util) != int(cfg.get("n_experts", 0)):
        return False
    if abs(sum(float(u) for u in util) - 1.0) > 1e-5:
        return False
    for key in ("entropy", "norm_entropy", "imbalance", "final_val_ce", "initial_val_ce"):
        val = m.get(key)
        if val is None or not math.isfinite(float(val)):
            return False
    return True


def _check_l2(runs: list[dict]):
    moe_runs = [r for r in runs if _is_moe(r) and _usage_logged(r)]
    if not moe_runs:
        return False, "尚无记录完整利用率指标的 MoE run"
    learned = [
        r for r in moe_runs
        if float(r["metrics"]["final_val_ce"]) < float(r["metrics"]["initial_val_ce"])
    ]
    if not learned:
        latest = moe_runs[-1]
        m = latest["metrics"]
        return False, (
            f"MoE run 已记录利用率，但 val CE 未下降 "
            f"({float(m['initial_val_ce']):.3f}->{float(m['final_val_ce']):.3f})"
        )
    run = learned[-1]
    m = run["metrics"]
    return True, (
        f"{run.get('run_id', 'run')}: val CE "
        f"{float(m['initial_val_ce']):.3f}->{float(m['final_val_ce']):.3f}, "
        f"imbalance={float(m['imbalance']):.2f}x, H_norm={float(m['norm_entropy']):.3f}"
    )


def _check_l3(runs: list[dict]):
    none_by_key: dict[tuple, dict] = {}
    bias_by_key: dict[tuple, dict] = {}
    for run in runs:
        if not _is_moe(run):
            continue
        key = signature_key(run.get("signature", {}))
        balance = run.get("balance")
        if balance == "none" and _usage_logged(run):
            none_by_key[key] = run
        elif balance == "bias" and _usage_logged(run):
            bias_by_key[key] = run
    if not bias_by_key:
        if none_by_key:
            return False, "已有 none 基线；还缺同配置的 --balance bias run"
        return False, "需要同配置的 none 与 bias 两次 run"
    shared_keys = [k for k in bias_by_key if k in none_by_key]
    if not shared_keys:
        return False, "有 bias run，但缺少同签名（配置/seed/steps）的 none 基线"

    best_pass = None
    best_fail = None
    for key in shared_keys:
        none_run = none_by_key[key]
        bias_run = bias_by_key[key]
        nm, bm = none_run["metrics"], bias_run["metrics"]
        none_imb = float(nm["imbalance"])
        bias_imb = float(bm["imbalance"])
        none_ce = float(nm["final_val_ce"])
        bias_ce = float(bm["final_val_ce"])
        ratio = bias_imb / none_imb if none_imb > 0 else float("inf")
        loss_ok = bias_ce <= none_ce + L3_LOSS_MARGIN
        imb_ok = ratio <= L3_IMBALANCE_RATIO and bias_imb <= L3_IMBALANCE_MAX
        summary = (
            f"none: imb {none_imb:.2f}x val {none_ce:.3f} | "
            f"bias: imb {bias_imb:.2f}x val {bias_ce:.3f} "
            f"(ratio {ratio:.2f}, delta_ce {bias_ce - none_ce:+.3f})"
        )
        if imb_ok and loss_ok:
            if best_pass is None or ratio < best_pass[0]:
                best_pass = (ratio, summary)
        else:
            if best_fail is None or ratio < best_fail[0]:
                best_fail = (ratio, summary)
    if best_pass is not None:
        return True, best_pass[1]
    return False, (
        f"未达阈值（ratio<={L3_IMBALANCE_RATIO:.2f}, bias_imb<={L3_IMBALANCE_MAX:.2f}, "
        f"delta_ce<={L3_LOSS_MARGIN:+.2f}）: " + best_fail[1]
    )


def evaluate(progress: dict | None, selfcheck_ok: bool, analysis_ok: bool):
    """Return (achieved dict keyed by level key, details dict)."""
    progress = progress or {}
    runs = progress.get("runs", []) if isinstance(progress, dict) else []
    achieved = {"selfcheck": bool(selfcheck_ok)}
    details = {"selfcheck": "selfcheck.py 全部 PASS" if selfcheck_ok else "尚未通过 selfcheck.py"}

    achieved["moe_run"], details["moe_run"] = _check_l2(runs)
    achieved["balance"], details["balance"] = _check_l3(runs)
    achieved["frontier"] = bool(analysis_ok)
    details["frontier"] = "analysis.py 配置表与 all-to-all 算术通过" if analysis_ok else "尚未通过 analysis.py"
    return achieved, details


def next_challenge(achieved: dict) -> str:
    for level in LEVELS:
        if not achieved.get(level["key"], False):
            return level["challenge"]
    return ALL_DONE_CHALLENGE


def format_report(achieved: dict, details: dict | None = None) -> str:
    """Plain-text scoreboard with PASS/TODO marks and a next challenge."""
    details = details or {}
    lines = ["Milestone scoreboard (P3 tiny MoE)"]
    for level in LEVELS:
        ok = bool(achieved.get(level["key"], False))
        mark = "PASS" if ok else "TODO"
        line = f"  [{mark}] {level['id']} {level['title']}"
        if details.get(level["key"]):
            line += f"\n         -> {details[level['key']]}"
        lines.append(line)
    lines.append(f"  Next challenge: {next_challenge(achieved)}")
    return "\n".join(lines)


def _load_json(path: str):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def report_from_artifacts(artifacts_dir: str) -> str:
    selfcheck = _load_json(os.path.join(artifacts_dir, "selfcheck.json"))
    progress = _load_json(os.path.join(artifacts_dir, "progress.json"))
    frontier = _load_json(os.path.join(artifacts_dir, "frontier.json"))
    selfcheck_ok = bool(selfcheck and selfcheck.get("ok"))
    analysis_ok = bool(frontier and frontier.get("ok"))
    achieved, details = evaluate(progress, selfcheck_ok, analysis_ok)
    return format_report(achieved, details)


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    print(report_from_artifacts(os.path.join(here, "artifacts")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

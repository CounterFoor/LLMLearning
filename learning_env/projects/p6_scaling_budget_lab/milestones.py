"""Milestone tracker for P6 Scaling Budget Lab (ASCII scoreboard, no emojis).

Levels and badges (mirrored in TASK.md §6):
    L1  自检通过（selfcheck.py 全部 PASS，artifacts/selfcheck.json）
    L2  拟合质量达标：用真实查询记录重算 L(N,D)=E+A/N^alpha+B/D^beta，
        >=10 个点、N/D 跨度足够、R^2 与 RMSE 过阈值
    L3  提交目标预算配置：loss gap <= GAP_THRESHOLD 且预测误差 <= PRED_THRESHOLD
    L4  10x 外推 + 效率：L3 通过且（提交时用量 <= 60% 预算，或写了 10x_memo.md）

CLI:
    python milestones.py                  # show scoreboard + next challenge
    python milestones.py --state-dir DIR  # use another state directory
    python milestones.py --memo PATH --selfcheck PATH
    python milestones.py --self-report-l4 # accept L4 by self-report
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import api_sim as A
import scaling_fit as F

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]  # p6 dir -> projects -> learning_env -> repo root
WORKSPACE_DIR = REPO_ROOT / "workspace" / "projects" / "p6_scaling_budget_lab"
DEFAULT_MEMO = WORKSPACE_DIR / "10x_memo.md"
DEFAULT_SELFCHECK = HERE / "artifacts" / "selfcheck.json"

# Teaching thresholds, calibrated on the demo strategy (see README "本机实测结果").
GAP_THRESHOLD = 0.010        # |submitted loss - oracle optimum|
PRED_THRESHOLD = 0.020       # |predicted loss at submitted config - realized loss|
EFFICIENCY_FRAC = 0.60       # L4 efficiency path: submit using <= 60% of query budget
MIN_MEMO_CHARS = 300
L1_MIN_CHECKS = 12

LEVELS = (
    ("L1", "selfcheck 全部 PASS", "自检徽章"),
    ("L2", "幂律拟合质量达标（真实查询记录）", "拟合徽章"),
    ("L3", "目标预算提交：gap 与预测误差过线", "预算预言家"),
    ("L4", "10x 外推 + 效率（<=60% 预算或 memo）", "外推研究员"),
)

CHALLENGES = {
    "L1": "运行 python learning_env/projects/p6_scaling_budget_lab/selfcheck.py，直到输出 All checks PASS",
    "L2": "按 example_strategy.py 的思路做超参探测 + 3 档 isoFLOP 扫描，然后 python lab.py --fit（剔除坏超参点）",
    "L3": "python lab.py --predict 看推荐配置，再 python lab.py --submit --n <N_opt> --lr <lr> --batch <batch>",
    "L4": "两条路任选：提交时用量 <= 60% 查询预算（example_strategy.py 默认计划），或在 workspace/projects/p6_scaling_budget_lab/10x_memo.md 写 10x 外推 memo",
}
ALL_DONE_CHALLENGE = (
    "4 关全部完成：带着拟合参数、提交结果与 10x memo 进入 Month 15（Memo 与追问），"
    "把「预算—查询—拟合—外推—提交」讲成 2 分钟故事"
)


def _state(state_dir=None) -> dict:
    return A.load_state(state_dir)


def check_l1(selfcheck_path: str | Path | None = None) -> tuple[bool, str]:
    p = Path(selfcheck_path) if selfcheck_path else DEFAULT_SELFCHECK
    if not p.exists():
        return False, f"未找到 {p}；先运行 python selfcheck.py"
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return False, f"{p.name} 无法解析: {exc}"
    passed = int(payload.get("passed", 0))
    total = int(payload.get("total", 0))
    ok = bool(payload.get("ok")) and total >= L1_MIN_CHECKS and passed == total
    if ok:
        return True, f"selfcheck {passed}/{total} PASS"
    return False, f"selfcheck {passed}/{total}（需全部 PASS 且总数 >= {L1_MIN_CHECKS}）"


def check_l2(state_dir=None) -> tuple[bool, str]:
    try:
        st = _state(state_dir)
    except ValueError as exc:
        return False, str(exc)
    if not st["queries"]:
        return False, "还没有查询记录；先运行 lab.py --query 或 example_strategy.py"
    fit = A.fit_from_state(st)
    if fit is None:
        n_avail = len(F.extract_points(st["queries"], st.get("fit_settings", {}).get("exclude", [])))
        return False, f"可用查询点 {n_avail} < 5，无法拟合"
    used = set(int(i) for i in fit["used_ids"])
    pts = [q for q in st["queries"] if int(q["id"]) in used]
    sp_ok, sp_detail = F.spread_gate([p["n"] for p in pts], [p["d"] for p in pts])
    q_ok, q_detail = F.fit_quality_gate(fit, fit["n_points"])
    ok = sp_ok and q_ok
    detail = (
        f"n={fit['n_points']}，R2={fit['r2']:.5f}，RMSE={fit['rmse']:.5f}，"
        f"alpha={fit['alpha']:.4f}，beta={fit['beta']:.4f}，{sp_detail}"
    )
    if ok:
        return True, detail
    reasons = []
    if not q_ok:
        reasons.append(q_detail)
    if not sp_ok:
        reasons.append(sp_detail)
    return False, detail + " | 未过: " + "; ".join(reasons)


def _submission_eval(state_dir=None):
    """Recompute submission loss / oracle / prediction error from state.json."""
    st = _state(state_dir)
    sub = st.get("submission")
    if sub is None:
        return None
    cfg = A.validate_config(sub["n"], sub["d"], sub["lr"], sub["batch"], sub["warmup"])
    loss = A.evaluate(cfg)["loss"]
    target_units = float(sub.get("compute_units", st["target_units"]))
    orc = A.oracle(target_units)
    gap = loss - orc["loss_clean"]
    fit = A.fit_from_state(st)
    pred = F.predict_loss(fit, cfg["n"], cfg["d"]) if fit is not None else None
    pred_err = abs(pred - loss) if pred is not None else None
    return {
        "state": st,
        "sub": sub,
        "loss": loss,
        "oracle": orc,
        "gap": gap,
        "fit": fit,
        "pred": pred,
        "pred_err": pred_err,
        "budget_frac": float(sub.get("budget_frac_at_submit", 0.0)),
    }


def check_l3(state_dir=None) -> tuple[bool, str]:
    try:
        ev = _submission_eval(state_dir)
    except ValueError as exc:
        return False, str(exc)
    if ev is None:
        return False, "尚未提交；运行 python lab.py --predict 后 --submit"
    gap_ok = ev["gap"] <= GAP_THRESHOLD
    pred_ok = ev["pred_err"] is not None and ev["pred_err"] <= PRED_THRESHOLD
    pred_txt = "n/a（提交时没有可用拟合）" if ev["pred_err"] is None else f"{ev['pred_err']:.4f}"
    detail = (
        f"gap={ev['gap']:+.4f}（阈值 <= {GAP_THRESHOLD:.3f}），pred_err={pred_txt}"
        f"（阈值 <= {PRED_THRESHOLD:.3f}），N/N_opt={ev['sub']['n'] / ev['oracle']['n_opt']:.3f}，"
        f"D/N={ev['sub']['d'] / ev['sub']['n']:.1f}"
    )
    if gap_ok and pred_ok:
        return True, detail
    return False, detail + " | 未过: " + "; ".join(
        reason for reason, bad in (
            (f"gap 超阈值（提交的 N/D 离最优太远或 lr/batch/warmup 惩罚偏大）", not gap_ok),
            (f"预测误差超阈值（拟合外推不准或没有拟合）", not pred_ok),
        ) if bad
    )


def check_l4(
    state_dir=None,
    memo_path: str | Path | None = None,
    self_report: bool = False,
    l3_result: tuple[bool, str] | None = None,
) -> tuple[bool, str]:
    if l3_result is None:
        l3_result = check_l3(state_dir)
    if not l3_result[0]:
        return False, "需先通过 L3（提交的 gap 与预测误差过线）"
    ev = _submission_eval(state_dir)
    frac = ev["budget_frac"] if ev else 1.0
    if frac <= EFFICIENCY_FRAC:
        return True, f"效率路径：提交时只用了 {frac * 100:.1f}% 查询预算（<= {EFFICIENCY_FRAC * 100:.0f}%）"
    if self_report:
        return True, "自报完成（--self-report-l4）"
    p = Path(memo_path) if memo_path else DEFAULT_MEMO
    if p.exists():
        try:
            text = p.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError as exc:
            return False, f"无法读取 {p}: {exc}"
        if len(text) >= MIN_MEMO_CHARS:
            return True, f"{p.name}（{len(text)} 字符，提交预算占比 {frac * 100:.1f}%）"
        return False, f"{p.name} 仅 {len(text)} 字符（需 >= {MIN_MEMO_CHARS}）；或把提交预算压到 <= 60%"
    return (
        False,
        f"提交时用了 {frac * 100:.1f}% 查询预算（> {EFFICIENCY_FRAC * 100:.0f}%），且未找到 "
        f"{p}；写 10x memo 或用 <= 60% 预算重跑",
    )


def check_milestones(
    state_dir=None,
    memo_path: str | Path | None = None,
    selfcheck_path: str | Path | None = None,
    self_report_l4: bool = False,
) -> dict:
    """Return {level: {"ok": bool, "detail": str}} for L1..L4."""
    l1 = check_l1(selfcheck_path)
    try:
        l2 = check_l2(state_dir)
    except Exception as exc:  # noqa: BLE001
        l2 = (False, f"L2 检查失败: {exc}")
    try:
        l3 = check_l3(state_dir)
    except Exception as exc:  # noqa: BLE001
        l3 = (False, f"L3 检查失败: {exc}")
    try:
        l4 = check_l4(state_dir, memo_path, self_report_l4, l3_result=l3)
    except Exception as exc:  # noqa: BLE001
        l4 = (False, f"L4 检查失败: {exc}")
    out = {}
    for key, (ok, detail) in zip(("L1", "L2", "L3", "L4"), (l1, l2, l3, l4)):
        out[key] = {"ok": bool(ok), "detail": detail}
    return out


def format_report(status: dict, next_challenge: str | None = None) -> str:
    """ASCII scoreboard (no emojis) + the next concrete challenge."""
    lines = ["P6 Scaling Budget Lab 里程碑"]
    for key, title, badge in LEVELS:
        item = status.get(key, {"ok": False, "detail": "未检查"})
        mark = "[x]" if item["ok"] else "[ ]"
        lines.append(f"  {mark} {key} {title} -> 徽章「{badge}」 | {item['detail']}")
    done = sum(1 for key, _, _ in LEVELS if status.get(key, {}).get("ok"))
    lines.append(f"  进度: {done}/{len(LEVELS)}")
    if next_challenge is None:
        next_challenge = next(
            (CHALLENGES[key] for key, _, _ in LEVELS if not status.get(key, {}).get("ok")),
            ALL_DONE_CHALLENGE,
        )
    lines.append(f"下一挑战: {next_challenge}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="P6 Scaling Budget Lab milestone scoreboard")
    ap.add_argument("--state-dir", default=None, help="directory holding state.json (default: ./artifacts)")
    ap.add_argument("--memo", default=None, help="path to 10x_memo.md")
    ap.add_argument("--selfcheck", default=None, help="path to artifacts/selfcheck.json")
    ap.add_argument("--self-report-l4", action="store_true", help="accept L4 by self-report")
    args = ap.parse_args(argv)
    status = check_milestones(args.state_dir, args.memo, args.selfcheck, args.self_report_l4)
    print(format_report(status))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

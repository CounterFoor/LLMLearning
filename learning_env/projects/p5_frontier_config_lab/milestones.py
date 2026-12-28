"""Milestone tracker for P5 Frontier Config Lab (ASCII scoreboard, no emojis).

Levels and badges (mirrored in TASK.md §6):
    L1  config 表通过校验 + 公式自检              -> 徽章「config 表校对员」
    L2  估算表官方数字命中 >= L2_HIT_THRESHOLD    -> 徽章「官方数字命中 x/y」
    L3  微型消融完成，且有预测 vs 观察判定         -> 徽章「消融预言家」
    L4  1 页「前沿架构选型」笔记（文件或自报）     -> 徽章「架构选型官」

CLI:
    python milestones.py                  # show scoreboard + next challenge
    python milestones.py --self-report-l4 # accept L4 by self-report
    python milestones.py --artifact PATH --memo PATH
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]  # p5 dir -> projects -> learning_env -> repo root
WORKSPACE_DIR = REPO_ROOT / "workspace" / "projects" / "p5_frontier_config_lab"
DEFAULT_MEMO = WORKSPACE_DIR / "selection_memo.md"
L2_HIT_THRESHOLD = 6
MIN_MEMO_CHARS = 300

LEVELS = (
    ("L1", "config 表校验 + 公式自检", "config 表校对员"),
    ("L2", f"估算表官方数字命中 >= {L2_HIT_THRESHOLD}", "官方数字命中"),
    ("L3", "微型消融完成，预测 vs 观察有判定", "消融预言家"),
    ("L4", "1 页「前沿架构选型」笔记", "架构选型官"),
)

CHALLENGES = {
    "L1": "运行 python selfcheck.py，修复所有 [FAIL]，直到输出 All checks PASS",
    "L2": "运行 python estimate.py，核对命中表；先手算 Llama-3-8B cache 与 Mixtral 46.7B/12.9B 再看答案",
    "L3": "运行 python micro_ablation.py --preset smoke，并写下预测 vs 观察判定",
    "L4": "在 workspace/projects/p5_frontier_config_lab/selection_memo.md 写 1 页「前沿架构选型」笔记（或 python milestones.py --self-report-l4 自报）",
}
ALL_DONE_CHALLENGE = "4 关全部完成：进入 Month 08 预训练立项，把 P5 的估算与消融模板带过去"


def check_l1() -> tuple[bool, str]:
    """Configs validate + the three core formula anchors (fast, pure Python)."""
    from configs import CONFIGS, validate_configs
    from estimate import kv_cache_bytes_per_token, training_flops

    issues = validate_configs()
    formula_ok = 0
    if kv_cache_bytes_per_token(32, n_kv_heads=8, head_dim=128, dtype_bytes=2) == 128 * 1024:
        formula_ok += 1
    if kv_cache_bytes_per_token(60, mla_latent_dim=512, mla_rope_dim=64, dtype_bytes=2) == 576 * 60 * 2:
        formula_ok += 1
    if abs(training_flops(0.1e9, 20e9) - 1.2e19) / 1.2e19 < 1e-9:
        formula_ok += 1
    ok = (len(issues) == 0) and formula_ok == 3
    detail = f"configs={len(CONFIGS)}，校验问题={len(issues)}，公式检查 {formula_ok}/3（完整自检见 selfcheck.py）"
    return ok, detail


def check_l2(threshold: int = L2_HIT_THRESHOLD) -> tuple[bool, str]:
    from estimate import compute_hits

    hits, n_hit, n_total = compute_hits()
    return n_hit >= threshold, f"官方数字命中 {n_hit}/{n_total}（阈值 >={threshold}）"


def _default_artifact_candidates() -> list[Path]:
    candidates = [WORKSPACE_DIR / "ablation_smoke.json", WORKSPACE_DIR / "ablation_full.json"]
    candidates.append(HERE / "artifacts" / "ablation_smoke.json")
    candidates.append(HERE / "artifacts" / "ablation_full.json")
    if (HERE / "artifacts").is_dir():
        candidates.extend(sorted((HERE / "artifacts").glob("ablation_*.json")))
    return candidates


def find_artifact(artifact_path: str | Path | None = None) -> Path | None:
    if artifact_path:
        p = Path(artifact_path)
        return p if p.exists() else None
    for p in _default_artifact_candidates():
        if p.exists():
            return p
    return None


def check_l3(artifact_path: str | Path | None = None) -> tuple[bool, str]:
    p = find_artifact(artifact_path)
    if p is None:
        return False, "未找到 ablation_*.json；运行 python micro_ablation.py --preset smoke"
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return False, f"{p.name} 无法解析: {exc}"
    arms = payload.get("arms")
    if not isinstance(arms, list) or len(arms) < 2:
        return False, f"{p.name} 里 arm 少于 2 个"
    names = [a.get("arm") for a in arms if isinstance(a, dict)]
    if "baseline" not in names:
        return False, f"{p.name} 缺少 baseline arm"
    for a in arms:
        if not isinstance(a, dict):
            return False, f"{p.name} arm 记录格式错误"
        for key in ("loss_last", "eval_loss"):
            val = a.get(key)
            if not isinstance(val, (int, float)) or not math.isfinite(val):
                return False, f"{p.name} arm {a.get('arm')!r} 的 {key} 非有限数值"
        if not a.get("prediction") or not a.get("verdict"):
            return False, f"{p.name} arm {a.get('arm')!r} 缺少 prediction/verdict"
    verdicts = [a for a in arms if a.get("arm") != "baseline"]
    if not verdicts:
        return False, f"{p.name} 只有 baseline，没有可判定的对照 arm"
    detail = f"{len(arms)} arms（{p.name}）；" + ", ".join(f"{a['arm']}={a['verdict']}" for a in verdicts)
    return True, detail


def check_l4(memo_path: str | Path | None = None, self_report: bool = False) -> tuple[bool, str]:
    if self_report:
        return True, "自报完成（--self-report-l4）"
    p = Path(memo_path) if memo_path else DEFAULT_MEMO
    if not p.exists():
        return False, f"未找到 {p}；写 1 页前沿架构选型笔记"
    try:
        text = p.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError as exc:
        return False, f"无法读取 {p}: {exc}"
    if len(text) < MIN_MEMO_CHARS:
        return False, f"{p.name} 仅 {len(text)} 字符（需 >={MIN_MEMO_CHARS}）"
    return True, f"{p.name}（{len(text)} 字符）"


def check_milestones(
    artifact_path: str | Path | None = None,
    memo_path: str | Path | None = None,
    self_report_l4: bool = False,
) -> dict[str, dict]:
    """Return {level: {"ok": bool, "detail": str}} for L1..L4."""
    checks = {
        "L1": check_l1(),
        "L2": check_l2(),
        "L3": check_l3(artifact_path),
        "L4": check_l4(memo_path, self_report_l4),
    }
    return {key: {"ok": bool(ok), "detail": detail} for key, (ok, detail) in checks.items()}


def format_report(status: dict[str, dict], next_challenge: str | None = None) -> str:
    """ASCII scoreboard (no emojis) + the next concrete challenge."""
    lines = ["P5 Frontier Config Lab 里程碑"]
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
    ap = argparse.ArgumentParser(description="P5 Frontier Config Lab milestone scoreboard")
    ap.add_argument("--artifact", default=None, help="path to ablation JSON artifact")
    ap.add_argument("--memo", default=None, help="path to selection memo markdown")
    ap.add_argument("--self-report-l4", action="store_true", help="accept L4 by self-report")
    args = ap.parse_args(argv)
    status = check_milestones(args.artifact, args.memo, args.self_report_l4)
    print(format_report(status))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

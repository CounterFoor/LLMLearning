"""Milestones, result loading and scoreboard for the P2 post-training project.

Four levels:
    L1  selfcheck passes (losses, data, tiny model, milestone helper)
    L2  SFT validation exact-match reaches SFT_VAL_ACC_MIN
    L3  DPO validation preference accuracy and implicit-reward margin rise
    L4  GRPO validation exact-match + reward gain, plus one group-size/KL/
        variant ablation (two GRPO runs with different configs in history)

Results are plain JSON files under `artifacts/`:
    selfcheck.json       written by selfcheck.py
    sft_result.json      written by train.py --stage sft
    dpo_result.json      written by train.py --stage dpo
    grpo_history.jsonl   appended by train.py --stage grpo (one line per run)

No emojis anywhere; PASS marks are plain ASCII so logs stay copy-pasteable.
"""
from __future__ import annotations

import json
import os

# Calibrated on the default smoke preset (seed 0, CPU). See README.md.
SFT_VAL_ACC_MIN = 0.70
DPO_PREF_ACC_MIN = 0.80
DPO_MARGIN_MIN = 1.0
GRPO_VAL_ACC_MIN = 0.85
GRPO_REWARD_GAIN_MIN = 0.05

LEVELS = (
    {"id": "L1", "name": "自检通过", "goal": "selfcheck: losses + data + tiny model + milestones"},
    {"id": "L2", "name": "SFT 学会加法", "goal": f"SFT val exact-match >= {SFT_VAL_ACC_MIN:.2f}"},
    {"id": "L3", "name": "DPO 偏好对齐", "goal": f"DPO val 偏好准确率 >= {DPO_PREF_ACC_MIN:.2f} 且 margin >= {DPO_MARGIN_MIN:.2f}"},
    {"id": "L4", "name": "GRPO 规则奖励", "goal": f"GRPO val exact-match >= {GRPO_VAL_ACC_MIN:.2f}, reward 增益 >= {GRPO_REWARD_GAIN_MIN:.2f} + 1 次消融"},
)


def _read_json(path: str):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    rows = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    except (OSError, json.JSONDecodeError):
        return rows
    return rows


def save_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def append_jsonl(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def grpo_config_signature(run: dict) -> tuple:
    """The fields that distinguish a GRPO ablation arm."""
    return (
        int(run.get("group_size", 8)),
        round(float(run.get("beta", 0.0)), 6),
        str(run.get("adv_norm", "std")),
        str(run.get("clip_variant", "standard")),
    )


def summarize_ablation(runs: list[dict]):
    """Return an ablation summary if history has >= 2 distinct GRPO configs."""
    if not runs:
        return None
    distinct = {}
    for run in runs:
        sig = grpo_config_signature(run)
        if sig not in distinct:
            distinct[sig] = run
    if len(distinct) < 2:
        return None
    configs = []
    for sig, run in distinct.items():
        configs.append({
            "group_size": sig[0], "beta": sig[1], "adv_norm": sig[2],
            "clip_variant": sig[3],
            "val_acc": float(run.get("val_acc", 0.0)),
            "reward_end": float(run.get("reward_end", 0.0)),
            "reward_gain": float(run.get("reward_gain", 0.0)),
        })
    parts = [
        f"g={c['group_size']}/beta={c['beta']:g}/{c['adv_norm']}/{c['clip_variant']}: "
        f"val_acc {c['val_acc']:.3f}, reward {c['reward_gain']:+.3f}"
        for c in configs
    ]
    return {"n_configs": len(configs), "configs": configs, "insight": " | ".join(parts)}


def best_grpo_run(runs: list[dict]):
    if not runs:
        return None
    return max(runs, key=lambda r: (float(r.get("reward_gain", 0.0)), float(r.get("val_acc", 0.0))))


def load_results(out_dir: str) -> dict:
    """Assemble a results dict from artifact JSON files in out_dir."""
    results: dict = {}
    sc = _read_json(os.path.join(out_dir, "selfcheck.json"))
    results["selfcheck"] = bool(sc and sc.get("passed"))
    if sc:
        results["selfcheck_detail"] = f"{sc.get('passed_count', 0)}/{sc.get('total', 0)} checks"
    sft = _read_json(os.path.join(out_dir, "sft_result.json"))
    if sft:
        results["sft"] = sft
    dpo = _read_json(os.path.join(out_dir, "dpo_result.json"))
    if dpo:
        results["dpo"] = dpo
    runs = _read_jsonl(os.path.join(out_dir, "grpo_history.jsonl"))
    if runs:
        results["grpo_runs"] = runs
        results["grpo"] = best_grpo_run(runs)
        ab = summarize_ablation(runs)
        if ab:
            results["ablation"] = ab
    return results


def grade(results: dict) -> list[dict]:
    """Evaluate all four levels against a results dict."""
    out = []

    # L1: selfcheck
    l1 = bool(results.get("selfcheck"))
    detail1 = results.get("selfcheck_detail") or ("未运行 python selfcheck.py" if not l1 else "PASS")
    out.append({"id": "L1", "name": "自检通过", "passed": l1, "detail": detail1})

    # L2: SFT
    sft = results.get("sft")
    if not sft:
        out.append({"id": "L2", "name": "SFT 学会加法", "passed": False,
                    "detail": "未运行 python train.py --stage sft"})
    else:
        acc = float(sft.get("val_em", 0.0))
        out.append({"id": "L2", "name": "SFT 学会加法", "passed": acc >= SFT_VAL_ACC_MIN,
                    "detail": f"val exact-match {acc:.3f} (门槛 {SFT_VAL_ACC_MIN:.2f})"})

    # L3: DPO
    dpo = results.get("dpo")
    if not dpo:
        out.append({"id": "L3", "name": "DPO 偏好对齐", "passed": False,
                    "detail": "未运行 python train.py --stage dpo"})
    else:
        acc = float(dpo.get("val_pref_acc", 0.0))
        margin = float(dpo.get("val_margin", 0.0))
        ok = acc >= DPO_PREF_ACC_MIN and margin >= DPO_MARGIN_MIN
        out.append({"id": "L3", "name": "DPO 偏好对齐", "passed": ok,
                    "detail": f"val 偏好准确率 {acc:.3f} (门槛 {DPO_PREF_ACC_MIN:.2f}), "
                              f"margin {margin:.2f} (门槛 {DPO_MARGIN_MIN:.2f})"})

    # L4: GRPO + ablation
    grpo = results.get("grpo")
    if not grpo:
        out.append({"id": "L4", "name": "GRPO 规则奖励", "passed": False,
                    "detail": "未运行 python train.py --stage grpo"})
    else:
        acc = float(grpo.get("val_acc", 0.0))
        gain = float(grpo.get("reward_gain", 0.0))
        metrics_ok = acc >= GRPO_VAL_ACC_MIN and gain >= GRPO_REWARD_GAIN_MIN
        ablation = results.get("ablation")
        if not metrics_ok:
            out.append({"id": "L4", "name": "GRPO 规则奖励", "passed": False,
                        "detail": f"val exact-match {acc:.3f} (门槛 {GRPO_VAL_ACC_MIN:.2f}), "
                                  f"reward 增益 {gain:+.3f} (门槛 {GRPO_REWARD_GAIN_MIN:.2f})"})
        elif not ablation:
            out.append({"id": "L4", "name": "GRPO 规则奖励", "passed": False,
                        "detail": "指标达标；还差一次消融：换 --group_size 或 --beta 再跑一次 grpo"})
        else:
            out.append({"id": "L4", "name": "GRPO 规则奖励", "passed": True,
                        "detail": f"val exact-match {acc:.3f}, reward 增益 {gain:+.3f}; "
                                  f"消融 {ablation['n_configs']} 个配置"})
    return out


def next_challenge(results: dict) -> str:
    """One concrete next action for the first unfinished level."""
    graded = grade(results)
    if all(item["passed"] for item in graded):
        return "四关全部通过：把预测记录与消融结论写入 workspace/projects/p2_post_training_tiny/。"
    lid = next(item["id"] for item in graded if not item["passed"])
    if lid == "L1":
        return "先跑 python selfcheck.py，确认 losses/data/tiny model 全部 PASS。"
    if lid == "L2":
        return "跑 python train.py --stage sft，看 val exact-match 从 0 升到门槛以上。"
    if lid == "L3":
        return "跑 python train.py --stage dpo，看 val margin 从 0 上升、偏好准确率从 0.50 上升。"
    grpo = results.get("grpo")
    if grpo and float(grpo.get("val_acc", 0.0)) >= GRPO_VAL_ACC_MIN \
            and float(grpo.get("reward_gain", 0.0)) >= GRPO_REWARD_GAIN_MIN:
        return "指标已达标：换 --group_size 2 或 --beta 0.1 再跑一次 grpo，点亮 L4 消融。"
    return "跑 python train.py --stage grpo；再换 --group_size 2 或 --beta 0.1 跑一次做消融。"


def format_report(results: dict) -> str:
    """Plain-text scoreboard with PASS marks and the next challenge."""
    graded = grade(results)
    n_pass = sum(1 for g in graded if g["passed"])
    lines = [f"Milestone scoreboard (P2 post-training tiny): {n_pass}/{len(graded)} PASS"]
    for item in graded:
        mark = "PASS" if item["passed"] else "    "
        lines.append(f"  [{mark}] {item['id']} {item['name']} - {item['detail']}")
    ablation = results.get("ablation")
    if ablation:
        lines.append(f"  Ablation: {ablation['insight']}")
    lines.append(f"Next challenge: {next_challenge(results)}")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Print the P2 milestone scoreboard from artifacts.")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts"))
    cli_args = ap.parse_args()
    print(format_report(load_results(os.path.abspath(cli_args.out))))

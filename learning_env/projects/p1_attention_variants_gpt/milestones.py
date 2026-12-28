"""Milestone ladder / scoreboard for P1 (attention variants GPT).

Four levels, each with a concrete, checkable criterion:

    L1  reference runs: selfcheck.py exits 0 (RoPE, GQA/MQA shapes, QK-Norm,
        sliding window, MLA lab, tiny training step)
    L2  cached decode matches a full-sequence forward to < 1e-5 for MHA and
        GQA (single-token and multi-token chunks)
    L3  numbers on the board: cache reduction (GQA 4x, MQA 32x on the 8B-style
        config) and a measured cached-decode speedup on this device
    L4  frontier modification: ran train.py with --qk_norm 1 or
        --window_size > 0 (or an MLA / RoPE ablations) and recorded the result

No emojis: plain ASCII check boxes so the output is readable everywhere.

CLI:
    python milestones.py                      # show ladder + next challenge
    python milestones.py --l1 --l2 --l3       # mark levels as done
"""
from __future__ import annotations

import argparse

LEVELS = (
    {
        "id": "L1",
        "title": "跑通参考：GQA/MQA/RoPE 前向、QK-Norm、MLA lab、训练一步",
        "hint": "运行 python selfcheck.py，看到 All checks PASS。",
    },
    {
        "id": "L2",
        "title": "Cache 等价：cached decode 与全序列 logits 一致 (< 1e-5)",
        "hint": "运行 python selfcheck.py，或自己写脚本对比 prefill + 逐 token decode。",
    },
    {
        "id": "L3",
        "title": "用数字说话：cache 缩减倍数 + decode 加速倍数",
        "hint": "运行 python bench.py，记下 cache B/token 表与 cached vs no-cache 的 ms/token。",
    },
    {
        "id": "L4",
        "title": "前沿改装：QK-Norm / sliding window / RoPE / MLA cache 实验并记录",
        "hint": "运行 python train.py --qk_norm 1 或 --window_size 4 做对照，写 5 行观察。",
    },
)


def next_challenge(levels: dict[str, bool]) -> str:
    for lv in LEVELS:
        if not levels.get(lv["id"], False):
            return f"{lv['id']} — {lv['hint']}"
    return "4/4 全部通过：把 4 关的输出和一次消融观察写进 workspace，再进入 Month 04。"


def format_report(levels: dict[str, bool], details: dict[str, str] | None = None) -> str:
    """Return a plain-text scoreboard for ``levels`` (L1..L4 -> bool)."""
    details = details or {}
    passed = sum(1 for lv in LEVELS if levels.get(lv["id"], False))
    lines = ["P1 里程碑记分板 (attention variants GPT)"]
    for lv in LEVELS:
        mark = "x" if levels.get(lv["id"], False) else " "
        detail = details.get(lv["id"])
        suffix = f" ({detail})" if detail else ""
        lines.append(f"  [{mark}] {lv['id']} {lv['title']}{suffix}")
    lines.append(f"得分: {passed}/{len(LEVELS)}")
    lines.append(f"下一关: {next_challenge(levels)}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    for lv in LEVELS:
        ap.add_argument(f"--{lv['id'].lower()}", action="store_true", help=lv["title"])
    args = ap.parse_args()
    levels = {lv["id"]: bool(getattr(args, lv["id"].lower())) for lv in LEVELS}
    print(format_report(levels))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

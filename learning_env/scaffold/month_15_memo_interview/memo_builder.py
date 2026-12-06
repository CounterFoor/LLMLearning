"""Build a 2-3 page technical memo skeleton for the Month 15 lab.

    python memo_builder.py --init --out artifacts/memo.md
    python memo_builder.py --demo
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SECTIONS = ["问题与动机", "方法与实验设计", "结果", "机制解释与替代解释", "失败与边界", "下一步"]


def build(project: str = "项目名", claims: str = "") -> str:
    lines = [
        f"# {project} · 技术 memo",
        "",
        "> 2–3 页；每个 claim 标注证据强度（强/中/弱）与实验编号。",
        "",
    ]
    for i, sec in enumerate(SECTIONS, 1):
        lines += [f"## {i}. {sec}", "", "（待填）", ""]
    lines += [
        "## Claim—证据表",
        "",
        "| claim | 实验编号 | 强度（强/中/弱） | 边界条件 |",
        "| --- | --- | --- | --- |",
        "| | | | |",
        "",
        "## 20 个追问",
        "",
        "见 `questions.md`；每个回答写成“假设—证据—下一步”。",
        "",
    ]
    if claims:
        lines += ["## 备注", "", claims, ""]
    return "\n".join(lines)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--out", default=str(HERE / "artifacts" / "memo.md"))
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--project", default="小规模预训练消融")
    args = ap.parse_args()
    text = build(args.project)
    if args.demo:
        print(text)
        return 0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Failure-attribution log for the Month 13 lab.

Every failed/ineffective experiment gets a record with:
    id, hypothesis, expected, observed, category, evidence, next_step

Categories: hypothesis | implementation | evaluation | budget.

    python failure_log.py --demo
    python failure_log.py --list
    python failure_log.py --add --id exp-03 --hypothesis "..." ...
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG = HERE / "artifacts" / "failure_log.jsonl"
CATEGORIES = {"hypothesis", "implementation", "evaluation", "budget"}
REQUIRED = ["id", "hypothesis", "expected", "observed", "category", "evidence", "next_step"]


def validate(rec: dict) -> None:
    missing = [k for k in REQUIRED if not rec.get(k)]
    if missing:
        raise ValueError(f"missing fields: {missing}")
    if rec["category"] not in CATEGORIES:
        raise ValueError(f"category must be one of {sorted(CATEGORIES)}")


def add_record(rec: dict, path: Path = LOG) -> None:
    validate(rec)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load(path: Path = LOG) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(records: list[dict]) -> dict:
    counts = Counter(r["category"] for r in records)
    unresolved = [r["id"] for r in records if not r.get("next_step")]
    return {"n": len(records), "by_category": dict(counts), "unresolved": unresolved}


def demo(path: Path = LOG) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    examples = [
        {"id": "exp-01", "hypothesis": "配比 A 更好", "expected": "A 的 loss 低 5%",
         "observed": "A 与 baseline 差异 < 噪声", "category": "evaluation",
         "evidence": "3 seeds；差值 0.01，seed 标准差 0.03", "next_step": "增加 eval 敏感度"},
        {"id": "exp-02", "hypothesis": "高 lr 更快", "expected": "高 lr 收敛更快",
         "observed": "高 lr 前期快、后期 spike", "category": "hypothesis",
         "evidence": "loss 曲线在 60% 处 spike", "next_step": "改为 warmup + 更低峰值"},
        {"id": "exp-03", "hypothesis": "数据顺序影响相变", "expected": "打乱后相变延后",
         "observed": "没有变化", "category": "budget",
         "evidence": "只跑了 1 个 seed，token 预算不足", "next_step": "加 seed/延长训练"},
    ]
    for e in examples:
        add_record(e, path)
    print(json.dumps(summarize(load(path)), ensure_ascii=False, indent=2))
    print(f"wrote {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--path", default=str(LOG))
    ap.add_argument("--add", action="store_true")
    for k in REQUIRED:
        ap.add_argument(f"--{k.replace('_', '-')}", default=None)
    args = ap.parse_args()
    path = Path(args.path)
    if args.demo:
        demo(path)
        return 0
    if args.list:
        recs = load(path)
        print(json.dumps(summarize(recs), ensure_ascii=False, indent=2))
        for r in recs:
            print(f"- {r['id']} [{r['category']}] {r['hypothesis']} -> {r['next_step']}")
        return 0
    if args.add:
        rec = {}
        for k in REQUIRED:
            v = getattr(args, k.replace("-", "_"))
            if v:
                rec[k] = v
        try:
            add_record(rec, path)
        except ValueError as e:
            print(f"[FAIL] {e}")
            return 1
        print(f"added {rec['id']}")
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

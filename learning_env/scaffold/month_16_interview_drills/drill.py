"""Interview drill runner for Month 16-18.

Examples:
    python drill.py --list
    python drill.py --category systems --n 5
    python drill.py --category posttrain --n 3 --reveal
    python drill.py --check

By default each question waits for Enter before revealing the answer, which
forces a recall attempt. Use --reveal for a non-interactive printout.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
BANK = HERE / "questions.json"
REQUIRED = {"id", "category", "difficulty", "question", "answer"}


def load_bank():
    with BANK.open(encoding="utf-8") as f:
        data = json.load(f)
    questions = data.get("questions", [])
    for q in questions:
        missing = REQUIRED - set(q)
        if missing:
            raise ValueError(f"question {q.get('id')} missing fields: {sorted(missing)}")
    ids = [q["id"] for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids")
    return questions


def cmd_list(questions):
    counts = Counter(q["category"] for q in questions)
    print(f"{len(questions)} questions")
    for cat, n in sorted(counts.items()):
        print(f"  {cat:14s} {n}")


def cmd_check(questions):
    cats = Counter(q["category"] for q in questions)
    assert questions, "empty question bank"
    for cat in ("fundamentals", "transformer", "attention", "posttrain",
                "moe", "systems", "scaling", "research"):
        if cats[cat] < 3:
            raise AssertionError(f"category {cat} has only {cats[cat]} questions")
    for q in questions:
        if not q["question"].strip() or not q["answer"].strip():
            raise AssertionError(f"empty question/answer: {q['id']}")
        if q["difficulty"] not in (1, 2, 3):
            raise AssertionError(f"bad difficulty: {q['id']}")
    print(f"OK: {len(questions)} questions across {len(cats)} categories")


def run(questions, args):
    pool = questions
    if args.category:
        pool = [q for q in pool if q["category"] == args.category]
        if not pool:
            raise SystemExit(f"no questions in category {args.category!r}")
    rng = random.Random(args.seed)
    rng.shuffle(pool)
    chosen = pool[: args.n]
    for i, q in enumerate(chosen, 1):
        print(f"\n[{i}/{len(chosen)}] ({q['category']}, difficulty {q['difficulty']})")
        print(q["question"])
        if args.reveal:
            print(f"  -> {q['answer']}")
        else:
            try:
                input("  [Enter] 先回忆，再显示答案... ")
            except EOFError:
                print("\n  (non-interactive input: use --reveal to print answers)")
                return
            print(f"  -> {q['answer']}")
    print(f"\nDone: {len(chosen)} question(s).")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="list categories and counts")
    ap.add_argument("--check", action="store_true", help="validate the question bank")
    ap.add_argument("--category", default=None)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reveal", action="store_true", help="print answers without waiting")
    args = ap.parse_args()

    questions = load_bank()
    if args.list:
        cmd_list(questions)
        return 0
    if args.check:
        cmd_check(questions)
        return 0
    if args.n < 1:
        raise SystemExit("--n must be >= 1")
    run(questions, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Self-check for the Month 13 failure log."""
from __future__ import annotations

import sys
from pathlib import Path

from failure_log import CATEGORIES, add_record, demo, load, summarize, validate

HERE = Path(__file__).resolve().parent


def main() -> int:
    print("Month 13 failure-attribution self-check")
    path = HERE / "artifacts" / "failure_log_check.jsonl"
    if path.exists():
        path.unlink()
    demo(path)
    recs = load(path)
    assert len(recs) == 3, recs
    s = summarize(recs)
    assert s["n"] == 3 and set(s["by_category"]).issubset(CATEGORIES)
    print("  [PASS] demo records + summary")

    try:
        add_record({"id": "bad", "hypothesis": "x", "expected": "y", "observed": "z",
                    "category": "wrong", "evidence": "e", "next_step": "n"}, path)
    except ValueError:
        print("  [PASS] invalid category rejected")
    else:
        print("  [FAIL] invalid category accepted")
        return 1

    try:
        validate({"id": "bad"})
    except ValueError:
        print("  [PASS] missing fields rejected")
    else:
        print("  [FAIL] missing fields accepted")
        return 1
    print("\nAll checks PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

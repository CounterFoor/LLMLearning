"""Score and plan the Month 18 full mock interview.

    python mock.py --check
    python mock.py --plan
    python mock.py --score 4 3 4 3 3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIMS = ["推导", "估算", "项目", "表达", "品味"]
PASS_AVG = 3.5
PASS_MIN = 3.0


def scores_ok(scores: list[float]) -> dict:
    if len(scores) != len(DIMS):
        raise ValueError(f"need {len(DIMS)} scores, got {len(scores)}")
    if any(s < 0 or s > 5 for s in scores):
        raise ValueError("scores must be 0-5")
    avg = sum(scores) / len(scores)
    passed = avg >= PASS_AVG and min(scores) >= PASS_MIN
    return {"scores": dict(zip(DIMS, scores)), "average": round(avg, 2), "passed": passed}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--score", nargs=5, type=float, default=None)
    ap.add_argument("--out", default=str(HERE / "artifacts" / "mock_score.json"))
    args = ap.parse_args()

    if args.check:
        # A minimum sanity check of the rubric constants.
        assert len(DIMS) == 5 and PASS_AVG == 3.5 and PASS_MIN == 3.0
        print("OK: 5 dimensions, pass >=3.5 avg and each >=3")
        return 0
    if args.plan:
        print("4h mock plan:")
        print("  0:00-1:30  closed-book derivations + estimates")
        print("  1:30-3:00  project proposal / follow-up defense")
        print("  3:00-4:00  review + error log")
        return 0
    if args.score is not None:
        try:
            res = scores_ok(args.score)
        except ValueError as e:
            print(f"[FAIL] {e}")
            return 1
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        print("PASS" if res["passed"] else "NOT PASS (average >=3.5 and each >=3)")
        return 0 if res["passed"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

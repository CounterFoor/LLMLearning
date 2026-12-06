"""Self-check for the Month 12 fair-comparison auditor."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from compare import audit

HERE = Path(__file__).resolve().parent


def main() -> int:
    print("Month 12 ablation-round2 self-check")
    cfg = json.loads((HERE / "configs.json").read_text(encoding="utf-8"))
    problems = audit(cfg)
    assert not problems, problems
    print("  [PASS] demo config has one factor per arm")

    bad = {
        "common": {"steps": 120},
        "arms": [
            {"name": "baseline", "lr": 0.003, "weight_decay": 0.1},
            {"name": "confounded", "lr": 0.001, "weight_decay": 0.0},
        ],
    }
    problems = audit(bad)
    assert problems, "confounded config should be flagged"
    print("  [PASS] confounded config is rejected")

    bad2 = {"common": {}, "arms": [{"name": "baseline"}]}
    problems = audit(bad2)
    assert problems, "missing budget/seed should be flagged"
    print("  [PASS] missing budget/seed is rejected")
    print("\nAll checks PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

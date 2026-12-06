"""Fair-comparison checker for the Month 12 second-round ablation.

It validates that arms differ from the baseline in exactly one factor and that
the common token/seed/eval settings are fixed. Optionally compares results from
the Month 10 runner.

    python compare.py --config configs.json
    python compare.py --config configs.json --results ../month_10_ablation_round1/artifacts/ablation_results.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
IGNORE = {"name"}


def audit(cfg: dict) -> list[str]:
    problems = []
    common = cfg.get("common", {})
    arms = cfg.get("arms", [])
    if len(arms) < 2:
        problems.append("need at least 2 arms")
    if "steps" not in common and "tokens" not in common:
        problems.append("common must fix steps or tokens")
    if "seed" not in common and any("seed" not in a for a in arms):
        problems.append("seed must be fixed in common or per arm")
    if not arms:
        return problems
    base = arms[0]
    for arm in arms[1:]:
        diffs = [k for k in set(base) | set(arm) if k not in IGNORE and base.get(k) != arm.get(k)]
        if len(diffs) != 1:
            problems.append(f"arm {arm.get('name')} differs in {diffs}; change exactly one factor")
    return problems


def compare(results_path: Path):
    data = json.loads(results_path.read_text(encoding="utf-8"))
    rows = data["results"]
    base = next((r for r in rows if r.get("mean_ce") is not None), None)
    if base is None:
        return
    print(f"\n{'arm':20s} {'mean_ce':>10s} {'delta':>10s}")
    for r in rows:
        if r.get("mean_ce") is None:
            print(f"{r['name']:20s} {'ERROR':>10s}")
            continue
        print(f"{r['name']:20s} {r['mean_ce']:10.4f} {r['mean_ce'] - base['mean_ce']:10.4f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "configs.json"))
    ap.add_argument("--results", default=None)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    problems = audit(cfg)
    print("config:", args.config)
    if problems:
        for p in problems:
            print("  [FAIL]", p)
    else:
        print("  [PASS] one factor per arm; common settings present")
    if args.results:
        compare(Path(args.results))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

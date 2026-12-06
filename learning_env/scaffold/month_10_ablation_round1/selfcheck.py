"""Self-check for the Month 10 ablation runner.

    python selfcheck.py

Runs the tiny 3-arm demo (CPU/GPU seconds) and validates the result file.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "artifacts" / "ablation_results.json"


def main() -> int:
    print("Month 10 ablation self-check (running tiny demo)")
    proc = subprocess.run(
        [sys.executable, str(HERE / "run_ablation.py"), "--demo"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        print(proc.stdout[-1000:])
        print(proc.stderr[-1000:])
        return 1
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    results = data["results"]
    assert len(results) == 3, results
    assert all(r.get("mean_ce") is not None for r in results), results
    print(f"  [PASS] 3 arms, mean_ce: " + ", ".join(f"{r['mean_ce']:.4f}" for r in results))
    print("\nAll checks PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

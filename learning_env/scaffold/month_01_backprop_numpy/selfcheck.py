"""Self-check for the Month 01 scaffold.

Runs the tool self-check (reference implementation vs numerical gradients).
It does not require the learner's implementation to be finished.

    python selfcheck.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    print("Month 01 backprop self-check")
    proc = subprocess.run(
        [sys.executable, str(HERE / "gradient_check.py")],
        capture_output=True, text=True,
    )
    out = proc.stdout + proc.stderr
    ok = proc.returncode == 0 and "Reference self-check: PASS" in out
    print("  [PASS] reference implementation passes numerical gradients"
          if ok else "  [FAIL] reference self-check")
    if not ok:
        print(out[-1000:])
        return 1
    print("\nAll checks PASS (learner implementation is checked separately by gradient_check.py)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Self-check for the Month 15 memo scaffold."""
from __future__ import annotations

import re
import sys
from pathlib import Path

from memo_builder import SECTIONS, build

HERE = Path(__file__).resolve().parent


def main() -> int:
    print("Month 15 memo self-check")
    text = build("demo")
    missing = [s for s in SECTIONS if s not in text]
    assert not missing, missing
    print("  [PASS] memo has all sections")
    q = (HERE / "questions.md").read_text(encoding="utf-8")
    n = len(re.findall(r"^\d+\.", q, flags=re.M))
    assert n >= 20, n
    print(f"  [PASS] {n} follow-up questions")
    print("\nAll checks PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

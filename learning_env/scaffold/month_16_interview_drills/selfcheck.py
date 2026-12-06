"""Self-check for the Month 16 interview drill bank."""
from __future__ import annotations

import sys

from drill import load_bank


def main() -> int:
    print("Month 16 interview-drills self-check")
    questions = load_bank()
    assert len(questions) >= 40, len(questions)
    cats = {q["category"] for q in questions}
    assert len(cats) >= 8, cats
    print(f"  [PASS] {len(questions)} questions across {len(cats)} categories")
    print("\nAll checks PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

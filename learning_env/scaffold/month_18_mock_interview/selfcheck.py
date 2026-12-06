"""Self-check for the Month 18 mock scorer."""
from __future__ import annotations

import sys

from mock import scores_ok


def main() -> int:
    print("Month 18 mock-interview self-check")
    ok = scores_ok([4, 4, 4, 3, 3])
    assert ok["passed"] and ok["average"] >= 3.5, ok
    print(f"  [PASS] passing example: average {ok['average']}")
    bad = scores_ok([4, 2, 4, 4, 4])
    assert not bad["passed"], bad
    print("  [PASS] below-min score is rejected")
    try:
        scores_ok([1, 2])
    except ValueError:
        print("  [PASS] wrong number of scores rejected")
    else:
        print("  [FAIL] wrong number accepted")
        return 1
    print("\nAll checks PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

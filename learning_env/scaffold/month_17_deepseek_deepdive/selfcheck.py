"""Self-check for the Month 17 DeepSeek cards."""
from __future__ import annotations

import sys

from quiz import load


def main() -> int:
    print("Month 17 DeepSeek-cards self-check")
    cards = load()
    assert len(cards) >= 10, len(cards)
    for c in cards:
        for layer in ("layer1", "layer2", "layer3"):
            assert c.get(layer), (c["topic"], layer)
    print(f"  [PASS] {len(cards)} cards, 3 layers each")
    print("\nAll checks PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

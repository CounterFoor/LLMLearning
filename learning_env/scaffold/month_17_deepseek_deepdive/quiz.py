"""Three-layer DeepSeek design-choice drill.

    python quiz.py --check
    python quiz.py --layer 1
    python quiz.py --layer 3 --topic MLA
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CARDS = HERE / "cards.json"


def load():
    data = json.loads(CARDS.read_text(encoding="utf-8"))
    cards = data["cards"]
    required = {"topic", "layer1", "layer2", "layer3", "answer", "source"}
    for c in cards:
        missing = required - set(c)
        if missing:
            raise ValueError(f"{c.get('topic')} missing {sorted(missing)}")
    return cards


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--layer", type=int, choices=(1, 2, 3), default=None)
    ap.add_argument("--topic", default=None)
    ap.add_argument("--answer", action="store_true")
    args = ap.parse_args()
    cards = load()
    if args.check:
        print(f"OK: {len(cards)} cards")
        return 0
    selected = [c for c in cards if args.topic is None or c["topic"] == args.topic]
    if not selected:
        print(f"no card for topic {args.topic!r}")
        return 1
    for c in selected:
        print(f"\n## {c['topic']}")
        print(c.get(f"layer{args.layer}") if args.layer else
              "\n".join(c[f"layer{i}"] for i in (1, 2, 3)))
        if args.answer:
            print(f"  -> {c['answer']}")
            print(f"  source: {c['source']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

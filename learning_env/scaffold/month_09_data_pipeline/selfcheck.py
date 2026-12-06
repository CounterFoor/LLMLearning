"""Self-check for the Month 09 data pipeline.

    python selfcheck.py
"""
from __future__ import annotations

import sys

from pipeline import (
    build_demo,
    contamination_rate,
    dedup_docs,
    ngram_set,
    pack_tokens,
    split_by_hash,
    tokenize_bytes,
)


def check_dedup() -> None:
    docs = ["a", "b", "a", "c", "b"]
    out, removed = dedup_docs(docs)
    assert out == ["a", "b", "c"], out
    assert removed == 2, removed


def check_split_deterministic() -> None:
    docs = [f"doc-{i}" for i in range(200)]
    tr1, va1 = split_by_hash(docs, 0.8, salt="s")
    tr2, va2 = split_by_hash(docs, 0.8, salt="s")
    assert tr1 == tr2 and va1 == va2
    assert set(tr1).isdisjoint(set(va1)), "a document leaked across split"
    assert len(tr1) + len(va1) == len(docs)


def check_packing() -> None:
    tokens = list(range(10))
    chunks = pack_tokens(tokens, 4, pad_id=0)
    assert len(chunks) == 3
    assert chunks[0] == [0, 1, 2, 3]
    assert chunks[-1] == [8, 9, 0, 0]
    assert sum(len(c) for c in chunks) == 12


def check_contamination() -> None:
    train = "the quick brown fox jumps over the lazy dog " * 5
    clean = "completely unrelated eval text about something else"
    dirty = train[:80] + " " + clean
    assert contamination_rate(train, clean, n=13) == 0.0
    assert contamination_rate(train, dirty, n=13) > 0.0
    assert ngram_set("abcdef", 3) == {"abc", "bcd", "cde", "def"}


def check_demo() -> None:
    card = build_demo()
    assert card["train_tokens"] > 0 and card["val_tokens"] > 0
    assert card["dedup_removed"] >= 10
    assert card["train_sequences"] > 0
    assert "split_salt" in card


def main() -> int:
    print("Month 09 data-pipeline self-check")
    checks = [
        ("exact dedup", check_dedup),
        ("hash split is deterministic and disjoint", check_split_deterministic),
        ("packing length/padding", check_packing),
        ("n-gram contamination", check_contamination),
        ("demo artifacts/data card", check_demo),
    ]
    for name, fn in checks:
        try:
            fn()
            print(f"  [PASS] {name}")
        except Exception as exc:  # noqa: BLE001
            print(f"  [FAIL] {name}: {exc}")
            return 1
    print("\nAll checks PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

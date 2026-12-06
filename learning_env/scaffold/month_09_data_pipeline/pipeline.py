"""A small, reproducible text-data pipeline for the Month 09 lab.

What it demonstrates:
- byte-level tokenization (swap in a real tokenizer later),
- exact dedup + deterministic split by content hash,
- weighted source mixing,
- fixed-length packing,
- n-gram contamination checks.

Run:
    python pipeline.py --demo
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"


def tokenize_bytes(text: str) -> list[int]:
    """Byte-level tokenizer; vocab 0..255. Replace with BPE later."""
    return list(text.encode("utf-8"))


def doc_hash(text: str, salt: str = "") -> str:
    return hashlib.sha256((salt + text).encode("utf-8")).hexdigest()


def dedup_docs(docs: list[str]) -> tuple[list[str], int]:
    seen = set()
    out = []
    for d in docs:
        h = doc_hash(d)
        if h in seen:
            continue
        seen.add(h)
        out.append(d)
    return out, len(docs) - len(out)


def split_by_hash(docs: list[str], train_frac: float = 0.8, salt: str = "v1"):
    """Assign each *document* to train/val by hash, so near-duplicates don't leak."""
    train, val = [], []
    threshold = int(train_frac * (2 ** 64))
    for d in docs:
        h = int(doc_hash(d, salt)[:16], 16)
        (train if h < threshold else val).append(d)
    return train, val


def mix_sources(sources: dict[str, list[str]], weights: dict[str, float],
                target_docs: int, seed: int = 0) -> list[str]:
    names = list(sources)
    probs = np.array([weights.get(n, 1.0) for n in names], dtype=float)
    probs = probs / probs.sum()
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(target_docs):
        name = rng.choice(names, p=probs)
        docs = sources[name]
        out.append(docs[int(rng.integers(0, len(docs)))])
    return out


def pack_tokens(tokens: list[int], seq_len: int, pad_id: int = 0):
    """Split a flat token stream into fixed-length sequences, padding the tail."""
    chunks = []
    for i in range(0, len(tokens), seq_len):
        chunk = tokens[i : i + seq_len]
        if len(chunk) < seq_len:
            chunk = chunk + [pad_id] * (seq_len - len(chunk))
        chunks.append(chunk)
    return chunks


def ngram_set(text: str, n: int = 13) -> set[str]:
    return {text[i : i + n] for i in range(max(0, len(text) - n + 1))}


def contamination_rate(train_text: str, eval_text: str, n: int = 13) -> float:
    ev = ngram_set(eval_text, n)
    if not ev:
        return 0.0
    tr = ngram_set(train_text, n)
    return len(ev & tr) / len(ev)


def write_bin(path: Path, tokens: list[int]) -> None:
    arr = np.asarray(tokens, dtype=np.uint16)
    arr.tofile(path)


def build_demo(outdir: Path = ART, seed: int = 0) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    # Two synthetic sources with overlap and exact duplicates.
    base = [f"doc {i:03d}: the quick brown fox jumps over the lazy dog. " * 3 for i in range(40)]
    extra = [f"doc {i:03d}: attention is all you need; scaled dot product. " * 2 for i in range(20)]
    docs = base + extra + base[:10]  # exact duplicates
    deduped, removed = dedup_docs(docs)
    train_docs, val_docs = split_by_hash(deduped, train_frac=0.8, salt=f"seed{seed}")
    mixed = mix_sources(
        {"base": [d for d in train_docs if d.startswith("doc 0")],
         "extra": [d for d in train_docs if "attention" in d]},
        {"base": 0.7, "extra": 0.3},
        target_docs=30,
        seed=seed,
    )
    train_tokens = [t for d in mixed for t in tokenize_bytes(d)]
    val_tokens = [t for d in val_docs for t in tokenize_bytes(d)]

    seq_len = 64
    train_packed = pack_tokens(train_tokens, seq_len)
    val_packed = pack_tokens(val_tokens, seq_len)
    write_bin(outdir / "train.bin", [t for chunk in train_packed for t in chunk])
    write_bin(outdir / "val.bin", [t for chunk in val_packed for t in chunk])

    # Deliberately inject one val doc's prefix into train to trigger the check.
    contaminated = " ".join(train_docs)[:200] + " " + " ".join(val_docs[:1])
    rate = contamination_rate(" ".join(train_docs), contaminated, n=13)

    card = {
        "tokenizer": "byte-level-v1",
        "sources": ["base", "extra"],
        "weights": {"base": 0.7, "extra": 0.3},
        "raw_docs": len(docs),
        "dedup_removed": removed,
        "train_docs": len(train_docs),
        "val_docs": len(val_docs),
        "train_tokens": len(train_tokens),
        "val_tokens": len(val_tokens),
        "seq_len": seq_len,
        "train_sequences": len(train_packed),
        "val_sequences": len(val_packed),
        "split_salt": f"seed{seed}",
        "contamination_rate_demo": rate,
    }
    (outdir / "data_card.json").write_text(
        json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return card


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--out", default=str(ART))
    args = ap.parse_args()
    card = build_demo(Path(args.out))
    print(json.dumps(card, ensure_ascii=False, indent=2))
    print(f"\nwrote {Path(args.out) / 'train.bin'} and val.bin")
    return 0


if __name__ == "__main__":
    sys.exit(main())

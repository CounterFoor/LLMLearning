"""MinHash + Locality-Sensitive Hashing (LSH) near-duplicate detection.

Pure NumPy/Python, deterministic.  Documents are represented as sets of
normalized word n-gram shingles, compressed to MinHash signatures, bucketed
by banded LSH, and finally verified with exact Jaccard similarity.
"""
from __future__ import annotations

import re
import unicodedata
import zlib
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

# Mersenne prime used for universal hashing: (a*x + b) % P fits in int64.
_PRIME = (1 << 31) - 1


def normalize_text(text: str) -> str:
    """Lowercase, NFD-strip accents, drop punctuation, collapse whitespace."""
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def word_shingles(text: str, n: int = 5) -> frozenset[str]:
    """Set of normalized word n-gram shingles (single shingle if shorter)."""
    words = normalize_text(text).split()
    if not words:
        return frozenset()
    if len(words) < n:
        return frozenset([" ".join(words)])
    return frozenset(" ".join(words[i:i + n]) for i in range(len(words) - n + 1))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


class MinHasher:
    """k independent universal hash functions over 32-bit shingle hashes."""

    def __init__(self, num_hashes: int = 128, seed: int = 0) -> None:
        self.num_hashes = num_hashes
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, _PRIME, size=num_hashes, dtype=np.int64)
        self.b = rng.integers(0, _PRIME, size=num_hashes, dtype=np.int64)

    def signature(self, shingles: frozenset[str]) -> np.ndarray:
        if not shingles:
            return np.zeros(self.num_hashes, dtype=np.int64)
        x = np.fromiter(
            (zlib.crc32(s.encode("utf-8")) % _PRIME for s in shingles),
            dtype=np.int64, count=len(shingles),
        )
        vals = (self.a[:, None] * x[None, :] + self.b[:, None]) % _PRIME
        return vals.min(axis=1)


def compute_signatures(docs: list[str], num_hashes: int = 128, shingle_size: int = 5,
                       seed: int = 0) -> tuple[np.ndarray, list[frozenset[str]]]:
    hasher = MinHasher(num_hashes=num_hashes, seed=seed)
    shingle_sets = [word_shingles(d, shingle_size) for d in docs]
    sigs = np.stack([hasher.signature(s) for s in shingle_sets]) if shingle_sets else np.zeros((0, num_hashes), dtype=np.int64)
    return sigs, shingle_sets


def jaccard_estimate(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    return float(np.mean(sig_a == sig_b))


def lsh_candidates(sigs: np.ndarray, bands: int, rows: int) -> set[tuple[int, int]]:
    """Candidate duplicate pairs sharing at least one band bucket."""
    n, k = sigs.shape
    if bands * rows != k:
        raise ValueError(f"bands*rows ({bands}*{rows}) must equal num_hashes ({k})")
    buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
    for band in range(bands):
        block = sigs[:, band * rows:(band + 1) * rows]
        for i in range(n):
            buckets[(band, block[i].tobytes())].append(i)
    pairs: set[tuple[int, int]] = set()
    for ids in buckets.values():
        for a_i in range(len(ids)):
            for b_i in range(a_i + 1, len(ids)):
                x, y = ids[a_i], ids[b_i]
                pairs.add((x, y) if x < y else (y, x))
    return pairs


@dataclass
class MinHashResult:
    kept_indices: list[int]
    removed_indices: list[int]
    clusters: list[list[int]]
    pairs: list[dict]
    num_hashes: int
    bands: int
    rows: int
    shingle_size: int
    threshold: float
    num_candidate_pairs: int
    candidate_pairs_full: list[tuple[int, int]]


def minhash_dedup(docs: list[str], num_hashes: int = 128, bands: int = 16,
                  shingle_size: int = 5, threshold: float = 0.7,
                  seed: int = 0) -> MinHashResult:
    """Cluster near-duplicates (true Jaccard >= threshold) and keep one per cluster.

    Returns the indices to keep (smallest index of each cluster) and to remove,
    plus per-pair true/estimated Jaccard values for diagnostics.
    """
    if num_hashes % bands != 0:
        raise ValueError("num_hashes must be divisible by bands")
    rows = num_hashes // bands
    sigs, shingle_sets = compute_signatures(docs, num_hashes, shingle_size, seed)
    n = len(docs)
    candidates = lsh_candidates(sigs, bands, rows) if n else set()
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[max(rx, ry)] = min(rx, ry)

    pairs: list[dict] = []
    for i, j in sorted(candidates):
        true_j = jaccard(shingle_sets[i], shingle_sets[j])
        est_j = jaccard_estimate(sigs[i], sigs[j])
        is_dup = true_j >= threshold
        pairs.append({
            "i": i, "j": j,
            "true_jaccard": round(float(true_j), 4),
            "est_jaccard": round(float(est_j), 4),
            "duplicate": bool(is_dup),
        })
        if is_dup:
            union(i, j)

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    clusters = [sorted(g) for g in groups.values() if len(g) > 1]
    clusters.sort()
    removed = sorted(i for g in clusters for i in g[1:])
    removed_set = set(removed)
    kept = [i for i in range(n) if i not in removed_set]
    return MinHashResult(
        kept_indices=kept,
        removed_indices=removed,
        clusters=clusters,
        pairs=pairs,
        num_hashes=num_hashes,
        bands=bands,
        rows=rows,
        shingle_size=shingle_size,
        threshold=threshold,
        num_candidate_pairs=len(candidates),
        candidate_pairs_full=sorted(candidates),
    )

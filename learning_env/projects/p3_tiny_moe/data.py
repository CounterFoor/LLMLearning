"""Deterministic offline procedural corpus and character tokenizer for P3.

No downloads and no external data: a small grammar-based generator produces
English-like sentences over a compact lowercase alphabet. It is rich enough
that a tiny character-level LM shows a visible loss drop within a few hundred
steps, while keeping the vocabulary small (about 28 tokens).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

# Word banks. All words are lowercase so the char vocabulary stays compact.
SUBJECTS = ("cat", "dog", "fox", "owl", "bear", "deer", "frog", "bird")
ADJECTIVES = ("small", "quick", "quiet", "brave", "calm", "clever", "happy", "silly")
VERBS = ("sees", "likes", "follows", "wakes", "finds", "watches", "chases", "helps")
PLACES = ("garden", "forest", "river", "meadow", "valley", "harbor")

# Every template is a complete sentence ending in " .".
TEMPLATES = (
    "the {adj} {noun} {verb} the {adj} {noun} .",
    "the {adj} {noun} {verb} the {adj} {noun} in the {place} .",
    "the {noun} {verb} a {adj} {noun} near the {place} .",
    "a {adj} {noun} {verb} the {noun} in the {place} .",
    "in the {place} the {adj} {noun} {verb} the {adj} {noun} .",
)


def make_corpus(n_sentences: int = 800, seed: int = 0) -> str:
    """Generate a deterministic English-like corpus of n_sentences sentences."""
    if n_sentences < 1:
        raise ValueError("n_sentences must be >= 1")
    rng = np.random.default_rng(seed)

    def pick(words):
        return words[int(rng.integers(0, len(words)))]

    sentences = []
    for _ in range(n_sentences):
        template = TEMPLATES[int(rng.integers(0, len(TEMPLATES)))]
        sentence = template.format(
            adj=pick(ADJECTIVES),
            noun=pick(SUBJECTS),
            verb=pick(VERBS),
            place=pick(PLACES),
        )
        sentences.append(sentence)
    return "\n".join(sentences) + "\n"


class CharTokenizer:
    """Character-level tokenizer: token id <-> single character."""

    def __init__(self, vocab):
        self.itos = list(vocab)
        self.stoi = {ch: i for i, ch in enumerate(self.itos)}
        if len(self.stoi) != len(self.itos):
            raise ValueError("vocab contains duplicate characters")

    @classmethod
    def fit(cls, text: str) -> "CharTokenizer":
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        out = []
        for ch in text:
            if ch not in self.stoi:
                raise ValueError(f"character {ch!r} is not in the tokenizer vocabulary")
            out.append(self.stoi[ch])
        return out

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)


class CharDataset:
    """Random contiguous crops from a 1-D token id array (next-token targets)."""

    def __init__(self, token_ids, seq_len: int, seed: int = 0):
        self.data = np.asarray(token_ids, dtype=np.int64)
        self.seq_len = int(seq_len)
        if len(self.data) <= self.seq_len + 1:
            raise ValueError(
                f"corpus has {len(self.data)} tokens; need > seq_len + 1 = {self.seq_len + 2}"
            )
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.data)

    def get_batch(self, batch_size: int, device="cpu"):
        max_start = len(self.data) - self.seq_len - 1
        starts = self.rng.integers(0, max_start + 1, size=batch_size)
        x = np.stack([self.data[s : s + self.seq_len] for s in starts])
        y = np.stack([self.data[s + 1 : s + 1 + self.seq_len] for s in starts])
        return (
            torch.from_numpy(x).to(device),
            torch.from_numpy(y).to(device),
        )


@dataclass
class DataBundle:
    tokenizer: CharTokenizer
    train: CharDataset
    val: CharDataset
    info: dict


def make_datasets(
    seq_len: int = 48,
    seed: int = 0,
    n_sentences: int = 800,
    val_fraction: float = 0.1,
) -> DataBundle:
    """Build tokenizer + train/val datasets deterministically from a seed.

    Sentences are generated once; the last val_fraction of sentences is held
    out for validation. The tokenizer is fit on the train split and every val
    character is checked to be in its vocabulary.
    """
    corpus = make_corpus(n_sentences=n_sentences, seed=seed)
    sentences = corpus.splitlines()
    n_val = max(1, int(round(len(sentences) * val_fraction)))
    if n_val >= len(sentences):
        raise ValueError("not enough sentences for a train/val split")
    train_text = "\n".join(sentences[:-n_val]) + "\n"
    val_text = "\n".join(sentences[-n_val:]) + "\n"

    tokenizer = CharTokenizer.fit(train_text)
    missing = sorted(set(val_text) - set(tokenizer.itos))
    if missing:
        raise ValueError(f"validation split has characters outside train vocab: {missing}")

    train_ids = tokenizer.encode(train_text)
    val_ids = tokenizer.encode(val_text)
    train_ds = CharDataset(train_ids, seq_len=seq_len, seed=seed)
    val_ds = CharDataset(val_ids, seq_len=seq_len, seed=seed + 10007)

    info = {
        "vocab_size": tokenizer.vocab_size,
        "alphabet": "".join(tokenizer.itos),
        "n_sentences": len(sentences),
        "n_train_sentences": len(sentences) - n_val,
        "n_val_sentences": n_val,
        "train_chars": len(train_ids),
        "val_chars": len(val_ids),
        "seq_len": seq_len,
        "sample_sentence": sentences[0],
    }
    return DataBundle(tokenizer=tokenizer, train=train_ds, val=val_ds, info=info)


if __name__ == "__main__":
    bundle = make_datasets(seq_len=48, seed=0)
    info = bundle.info
    print(f"vocab_size={info['vocab_size']} alphabet={info['alphabet']!r}")
    print(f"train_chars={info['train_chars']} val_chars={info['val_chars']}")
    print(f"sample: {info['sample_sentence']}")
    x, y = bundle.train.get_batch(2)
    print("batch x shape:", tuple(x.shape), "y shape:", tuple(y.shape))
    print("decoded x[0]:", repr(bundle.tokenizer.decode(x[0].tolist())))

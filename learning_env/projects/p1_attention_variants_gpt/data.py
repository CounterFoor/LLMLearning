"""Deterministic offline procedural corpus + character tokenizer for P1.

The corpus is a tiny English-like template grammar ("the red cat sees the
fish ."). It is generated locally with a seeded NumPy Generator, so every
machine sees the same text and the same train/val split. The grammar has
irreducible choice entropy (which animal / verb / food), which gives the tiny
GPT a real, learnable signal well below the uniform baseline ln(vocab_size).
"""
from __future__ import annotations

import numpy as np
import torch

COLORS = ("red", "blue", "green", "gold")
ANIMALS = ("cat", "dog", "fox", "owl")
VERBS = ("sees", "likes", "finds", "chases")
FOODS = ("fish", "milk", "corn", "cake")

TEMPLATES = (
    "the {color} {animal} {verb} the {food} .",
    "a {color} {animal} {verb} a {food} .",
    "{animal} {verb} {food} .",
    "the {animal} {verb} the {color} {food} .",
    "the {color} {animal} {verb} a {food} .",
)


def _sentence(rng: np.random.Generator) -> str:
    tpl = TEMPLATES[int(rng.integers(len(TEMPLATES)))]
    return tpl.format(
        color=COLORS[int(rng.integers(len(COLORS)))],
        animal=ANIMALS[int(rng.integers(len(ANIMALS)))],
        verb=VERBS[int(rng.integers(len(VERBS)))],
        food=FOODS[int(rng.integers(len(FOODS)))],
    )


def build_corpus(n_sentences: int = 3000, seed: int = 0) -> str:
    """Return ``n_sentences`` newline-separated sentences (deterministic)."""
    rng = np.random.default_rng(seed)
    return "\n".join(_sentence(rng) for _ in range(n_sentences))


class CharTokenizer:
    """Minimal character tokenizer: vocab = sorted unique chars of the text."""

    def __init__(self, text: str):
        self.chars = sorted(set(text))
        if len(self.chars) < 2:
            raise ValueError("text is too short to build a char vocabulary")
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        return [self.stoi[c] for c in text]

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)

    def __repr__(self) -> str:  # pragma: no cover - debug only
        return f"CharTokenizer(vocab_size={self.vocab_size})"


class CharDataset:
    """Train/val char-level next-token dataset with reproducible batches.

    Train and val use separate NumPy Generators, so evaluating val never
    shifts the train batch order. Call ``reset(split)`` to replay a split.
    """

    def __init__(self, n_sentences: int = 3000, seed: int = 0, val_frac: float = 0.1):
        text = build_corpus(n_sentences=n_sentences, seed=seed)
        self.tokenizer = CharTokenizer(text)
        self.vocab_size = self.tokenizer.vocab_size
        lines = text.split("\n")
        n_val = max(1, int(len(lines) * val_frac))
        train_text = "\n".join(lines[:-n_val])
        val_text = "\n".join(lines[-n_val:])
        self.train_ids = np.array(self.tokenizer.encode(train_text), dtype=np.int64)
        self.val_ids = np.array(self.tokenizer.encode(val_text), dtype=np.int64)
        self._base_seed = seed
        self._rngs = self._fresh_rngs()

    def _fresh_rngs(self) -> dict:
        return {
            "train": np.random.default_rng(self._base_seed + 1000),
            "val": np.random.default_rng(self._base_seed + 2000),
        }

    def reset(self, split: str | None = None) -> None:
        if split is None:
            self._rngs = self._fresh_rngs()
        elif split in self._rngs:
            offset = 1000 if split == "train" else 2000
            self._rngs[split] = np.random.default_rng(self._base_seed + offset)
        else:
            raise ValueError(f"unknown split: {split}")

    def get_batch(self, batch_size: int, seq_len: int, split: str = "train", device="cpu"):
        ids = self.train_ids if split == "train" else self.val_ids
        if ids.shape[0] <= seq_len + 1:
            raise ValueError(f"{split} split has {ids.shape[0]} tokens; need > {seq_len + 1}")
        starts = self._rngs[split].integers(0, ids.shape[0] - seq_len - 1, size=batch_size)
        x = np.stack([ids[s : s + seq_len] for s in starts])
        y = np.stack([ids[s + 1 : s + 1 + seq_len] for s in starts])
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


if __name__ == "__main__":
    ds = CharDataset()
    print(f"vocab_size={ds.vocab_size} chars={''.join(ds.tokenizer.chars)!r}")
    print(f"train tokens={len(ds.train_ids)} val tokens={len(ds.val_ids)}")
    x, y = ds.get_batch(2, 48)
    print("sample x:", repr(ds.tokenizer.decode(x[0].tolist())))
    print("sample y:", repr(ds.tokenizer.decode(y[0].tolist())))

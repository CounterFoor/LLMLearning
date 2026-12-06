"""Data loaders for the Month 08 pretraining lab.

- SyntheticData: a periodic token pattern, useful for a CPU smoke test.
- BinDataset: a memmap of uint16 token ids (nanoGPT-style train.bin/val.bin).

The synthetic task is intentionally learnable: a correct training loop should
drive loss well below log(vocab_size) in a few hundred steps.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class SyntheticData:
    def __init__(self, vocab_size: int = 64, seq_len: int = 64, seed: int = 0):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)
        self.pattern = np.arange(vocab_size, dtype=np.int64)

    def get_batch(self, batch_size: int, device="cpu"):
        # Random phase into a periodic sequence; target is the next token.
        starts = self.rng.integers(0, self.vocab_size, size=batch_size)
        offsets = np.arange(self.seq_len + 1)
        seq = (starts[:, None] + offsets[None, :]) % self.vocab_size
        x = torch.from_numpy(seq[:, :-1].astype(np.int64)).to(device)
        y = torch.from_numpy(seq[:, 1:].astype(np.int64)).to(device)
        return x, y


class BinDataset:
    def __init__(self, path: str | Path, seq_len: int, seed: int = 0):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self.data = np.memmap(self.path, dtype=np.uint16, mode="r")
        if len(self.data) < seq_len + 2:
            raise ValueError(f"{self.path} has {len(self.data)} tokens; need > {seq_len}")
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)

    def get_batch(self, batch_size: int, device="cpu"):
        max_start = len(self.data) - self.seq_len - 1
        starts = self.rng.integers(0, max_start, size=batch_size)
        x = np.stack([self.data[s : s + self.seq_len] for s in starts]).astype(np.int64)
        y = np.stack([self.data[s + 1 : s + 1 + self.seq_len] for s in starts]).astype(np.int64)
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def make_dataset(path: str | None, vocab_size: int, seq_len: int, seed: int = 0):
    if path:
        return BinDataset(path, seq_len, seed)
    return SyntheticData(vocab_size, seq_len, seed)

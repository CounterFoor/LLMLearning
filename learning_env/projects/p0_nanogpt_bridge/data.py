"""Character-level data for P0: deterministic mini-English corpus + tokenizer.

Everything is offline and deterministic (seeded numpy Generator). The default
corpus is generated from a small template grammar, so a tiny char GPT can show
readable words and phrases within a few hundred CPU steps. Pass --data PATH to
train.py to train on any local UTF-8 text file instead (the char vocabulary is
then built from that file, so checkpoints are only valid for the same vocab).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

# Fixed char vocabulary for mini-English: newline, space, a-z, period -> 29 chars.
MINI_CHARS = "\n abcdefghijklmnopqrstuvwxyz."

DETS = ("the", "the", "the", "the", "a")
ADJS = ("red", "big", "small", "old", "warm", "soft")
NOUNS = ("cat", "dog", "fox", "bird", "fish", "frog", "sun", "moon")
VERBS = ("sees", "likes", "chases", "finds")
PLACES = ("in the park", "by the lake", "on the hill")
ADVERBS = ("today", "again")

# Every word that can appear in a generated sentence (used for readability checks).
MINI_LEXICON = frozenset(
    DETS
    + ADJS
    + NOUNS
    + VERBS
    + ADVERBS
    + ("is", "and", "in", "by", "on", "park", "lake", "hill")
)

_WORD_RE = re.compile(r"[A-Za-z]+")


def _mini_sentence(rng: np.random.Generator) -> str:
    """One template sentence, e.g. 'the cat sees the red fish.' (deterministic given rng)."""
    det = lambda: DETS[int(rng.integers(len(DETS)))]  # noqa: E731
    adj = lambda: ADJS[int(rng.integers(len(ADJS)))]  # noqa: E731
    noun = lambda: NOUNS[int(rng.integers(len(NOUNS)))]  # noqa: E731
    verb = lambda: VERBS[int(rng.integers(len(VERBS)))]  # noqa: E731
    place = lambda: PLACES[int(rng.integers(len(PLACES)))]  # noqa: E731
    adv = lambda: ADVERBS[int(rng.integers(len(ADVERBS)))]  # noqa: E731

    r = float(rng.random())
    if r < 0.30:
        return f"{det()} {noun()} {verb()} {det()} {noun()}."
    if r < 0.50:
        return f"{det()} {adj()} {noun()} {verb()} {det()} {noun()}."
    if r < 0.68:
        return f"{det()} {noun()} {verb()} {det()} {adj()} {noun()}."
    if r < 0.80:
        return f"{det()} {noun()} is {adj()} and {adj()}."
    if r < 0.90:
        return f"{det()} {adj()} {noun()} {verb()} {det()} {adj()} {noun()} {place()}."
    if r < 0.95:
        return f"{adv()} {det()} {noun()} {verb()} {det()} {noun()}."
    return f"{det()} {noun()} {verb()} {det()} {noun()} {place()}."


def build_mini_english(n_chars: int = 60000, seed: int = 0) -> str:
    """Deterministic mini-English text of at least n_chars characters."""
    rng = np.random.default_rng(seed)
    parts: list[str] = []
    total = 0
    while total < n_chars:
        s = _mini_sentence(rng) + "\n"
        parts.append(s)
        total += len(s)
    return "".join(parts)


class CharTokenizer:
    """Minimal character tokenizer: char <-> integer id."""

    def __init__(self, chars: str):
        if len(set(chars)) != len(chars):
            raise ValueError("chars contains duplicate characters")
        self.chars = chars
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls("".join(sorted(set(text))))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        try:
            return [self.stoi[ch] for ch in text]
        except KeyError as exc:
            raise ValueError(
                f"character {exc.args[0]!r} is not in the tokenizer vocabulary "
                f"(vocab size {self.vocab_size})"
            ) from None

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)


@dataclass
class Corpus:
    train_text: str
    val_text: str
    tokenizer: CharTokenizer
    lexicon: frozenset[str]
    source: str


def build_corpus(
    data_path: str | Path | None = None,
    corpus_chars: int = 60000,
    seed: int = 0,
) -> Corpus:
    """Build train/val text + tokenizer + lexicon.

    Without data_path: deterministic mini-English (train seed=seed, val seed=seed+10000).
    With data_path: read a local UTF-8 text file and split 90/10 on a line/char boundary.
    """
    if data_path:
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"data file not found: {path}")
        raw = path.read_text(encoding="utf-8", errors="replace")
        text = raw.replace("\r\n", "\n").replace("\r", "\n")
        if len(text) < 400:
            raise ValueError(
                f"{path} is too small ({len(text)} chars); need at least 400 chars "
                "and ideally >= 10 KB for visible learning"
            )
        cut = int(len(text) * 0.9)
        nl = text.find("\n", cut)
        if nl != -1 and nl != len(text) - 1:
            cut = nl + 1
        train_text, val_text = text[:cut], text[cut:]
        tokenizer = CharTokenizer.from_text(text)
        lexicon = frozenset(w.lower() for w in _WORD_RE.findall(text))
        return Corpus(train_text, val_text, tokenizer, lexicon, str(path))

    train_text = build_mini_english(corpus_chars, seed)
    val_text = build_mini_english(max(2000, corpus_chars // 10), seed + 10000)
    return Corpus(train_text, val_text, CharTokenizer(MINI_CHARS), MINI_LEXICON, "mini-english")


def encode_corpus(tokenizer: CharTokenizer, text: str) -> np.ndarray:
    """Encode text to an int64 token array (raises ValueError on unknown chars)."""
    try:
        ids = [tokenizer.stoi[ch] for ch in text]
    except KeyError as exc:
        raise ValueError(
            f"corpus character {exc.args[0]!r} is not in the tokenizer vocabulary"
        ) from None
    return np.asarray(ids, dtype=np.int64)


def get_batch(
    data: np.ndarray,
    batch_size: int,
    block_size: int,
    rng: np.random.Generator,
    device: str | torch.device = "cpu",
):
    """Sample (x, y) where y is x shifted by one position (next-token targets)."""
    if len(data) <= block_size + 1:
        raise ValueError(f"data has {len(data)} tokens; need > block_size + 1 ({block_size + 1})")
    starts = rng.integers(0, len(data) - block_size - 1, size=batch_size)
    x = np.stack([data[s : s + block_size] for s in starts])
    y = np.stack([data[s + 1 : s + 1 + block_size] for s in starts])
    x_t = torch.from_numpy(x.astype(np.int64)).to(device)
    y_t = torch.from_numpy(y.astype(np.int64)).to(device)
    return x_t, y_t


if __name__ == "__main__":
    corpus = build_corpus(seed=0)
    data = encode_corpus(corpus.tokenizer, corpus.train_text)
    print(f"source={corpus.source} vocab={corpus.tokenizer.vocab_size} "
          f"baseline=ln({corpus.tokenizer.vocab_size})={np.log(corpus.tokenizer.vocab_size):.4f}")
    print(f"train chars={len(corpus.train_text)} val chars={len(corpus.val_text)} lexicon={len(corpus.lexicon)}")
    print(f"first 160 chars: {corpus.train_text[:160]!r}")
    print(f"encoded shape={data.shape} dtype={data.dtype} min={data.min()} max={data.max()}")

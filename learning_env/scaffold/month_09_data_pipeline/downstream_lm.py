"""Tiny deterministic downstream LM + contamination checks for the data lab.

Not a Transformer: an interpolated (Dirichlet-smoothed) trigram word model over
a small deterministic tokenizer.  Its only job is to give an honest, fast,
CPU-only signal of whether filtering the training corpus helps held-out
perplexity on a fixed clean eval set, and to measure eval n-gram contamination.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[^\sA-Za-z0-9]")
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"


def lm_tokenize(text: str) -> list[str]:
    """Lowercased word/number/symbol tokens (CJK chars fall out one by one)."""
    return TOKEN_RE.findall(text.lower())


class TinyInterpolatedLM:
    """Trigram model with hierarchical Dirichlet interpolation to bigram/unigram."""

    def __init__(self, alpha: float = 0.5, beta: float = 5.0) -> None:
        self.alpha = alpha
        self.beta = beta
        self.vocab: dict[str, int] = {}
        self.unk_id = 0
        self.unigram: np.ndarray | None = None
        self.bigram: dict[int, Counter] = {}
        self.trigram: dict[tuple[int, int], Counter] = {}
        self.bi_ctx: Counter = Counter()
        self.tri_ctx: Counter = Counter()
        self.total_tokens = 0

    def fit(self, docs: list[str], min_count: int = 1) -> "TinyInterpolatedLM":
        counts: Counter[str] = Counter()
        for d in docs:
            counts.update(lm_tokenize(d))
        vocab = {BOS: 0, EOS: 1, UNK: 2}
        for tok, c in sorted(counts.items()):
            if c >= min_count:
                vocab[tok] = len(vocab)
        self.vocab = vocab
        self.unk_id = vocab[UNK]
        v_size = len(vocab)
        uni = [0] * v_size
        bigram: dict[int, Counter] = defaultdict(Counter)
        trigram: dict[tuple[int, int], Counter] = defaultdict(Counter)
        bi_ctx: Counter = Counter()
        tri_ctx: Counter = Counter()
        total = 0
        bos_id, eos_id = vocab[BOS], vocab[EOS]
        for d in docs:
            toks = [vocab.get(t, self.unk_id) for t in lm_tokenize(d)]
            seq = [bos_id, bos_id] + toks + [eos_id]
            for i in range(2, len(seq)):
                w = seq[i]
                h1 = seq[i - 1]
                h2 = (seq[i - 2], seq[i - 1])
                uni[w] += 1
                bigram[h1][w] += 1
                trigram[h2][w] += 1
                bi_ctx[h1] += 1
                tri_ctx[h2] += 1
                total += 1
        self.unigram = (np.asarray(uni, dtype=np.float64) + self.alpha) / (
            total + self.alpha * v_size
        )
        self.bigram = dict(bigram)
        self.trigram = dict(trigram)
        self.bi_ctx = bi_ctx
        self.tri_ctx = tri_ctx
        self.total_tokens = total
        return self

    def _p_unigram(self, w: int) -> float:
        return float(self.unigram[w])

    def _p_bigram(self, h1: int, w: int) -> float:
        num = self.bigram.get(h1, {}).get(w, 0) + self.beta * self._p_unigram(w)
        den = self.bi_ctx.get(h1, 0) + self.beta
        return num / den

    def _p_trigram(self, h2: tuple[int, int], w: int) -> float:
        num = self.trigram.get(h2, {}).get(w, 0) + self.beta * self._p_bigram(h2[1], w)
        den = self.tri_ctx.get(h2, 0) + self.beta
        return num / den

    def evaluate(self, docs: list[str]) -> dict:
        bos_id, eos_id = self.vocab[BOS], self.vocab[EOS]
        nll = 0.0
        n_tokens = 0
        n_unk = 0
        n_oov_positions = 0
        for d in docs:
            toks = lm_tokenize(d)
            oov = sum(1 for t in toks if t not in self.vocab)
            n_oov_positions += oov
            ids = [self.vocab.get(t, self.unk_id) for t in toks]
            seq = [bos_id, bos_id] + ids + [eos_id]
            for i in range(2, len(seq)):
                w = seq[i]
                if w == self.unk_id:
                    n_unk += 1
                p = max(self._p_trigram((seq[i - 2], seq[i - 1]), w), 1e-300)
                nll -= math.log(p)
                n_tokens += 1
        loss = nll / max(1, n_tokens)
        return {
            "loss_nats_per_token": float(loss),
            "perplexity": float(math.exp(min(loss, 50.0))),
            "eval_tokens": int(n_tokens),
            "eval_unk_tokens": int(n_unk),
            "eval_oov_positions": int(n_oov_positions),
            "vocab_size": len(self.vocab),
        }

    def corpus_tokens(self, docs: list[str]) -> int:
        return sum(len(lm_tokenize(d)) for d in docs)


# ---------------------------------------------------------------------------
# Contamination (word n-gram overlap with a fixed eval set)
# ---------------------------------------------------------------------------

def ngram_set(tokens: list[str], n: int = 13) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def eval_ngrams(eval_docs: list[str], n: int = 13) -> set[tuple[str, ...]]:
    out: set[tuple[str, ...]] = set()
    for d in eval_docs:
        out |= ngram_set(lm_tokenize(d), n)
    return out


def contamination_rate(train_docs: list[str], eval_docs: list[str], n: int = 13) -> float:
    ev = eval_ngrams(eval_docs, n)
    if not ev:
        return 0.0
    tr: set[tuple[str, ...]] = set()
    for d in train_docs:
        tr |= ngram_set(lm_tokenize(d), n)
    return len(ev & tr) / len(ev)


def doc_overlap(doc: str, eval_set: set[tuple[str, ...]], n: int = 13) -> tuple[int, int, float]:
    grams = ngram_set(lm_tokenize(doc), n)
    if not grams:
        return 0, 0, 0.0
    matched = len(grams & eval_set)
    return matched, len(grams), matched / len(grams)


def decontaminate(docs: list[str], eval_docs: list[str], n: int = 13,
                  min_matches: int = 5, min_fraction: float = 0.5
                  ) -> tuple[list[str], list[dict]]:
    """Drop docs that mostly overlap the eval n-gram set (verbatim leaks)."""
    ev = eval_ngrams(eval_docs, n)
    kept: list[str] = []
    removed: list[dict] = []
    for idx, d in enumerate(docs):
        matched, total, frac = doc_overlap(d, ev, n)
        if matched >= min_matches and frac >= min_fraction:
            removed.append({"index": idx, "matched_13grams": matched, "doc_13grams": total,
                            "overlap_fraction": round(frac, 4)})
        else:
            kept.append(d)
    return kept, removed


def evaluate_downstream(raw_docs: list[str], filtered_docs: list[str],
                        eval_docs: list[str], n: int = 13,
                        raw_decontaminated_docs: list[str] | None = None) -> dict:
    """Train the tiny LM on raw vs filtered text and compare on fixed eval.

    ``raw_decontaminated_docs`` (optional) is the raw corpus after removing
    eval-overlapping documents; it isolates the filter/dedup effect from the
    (unfair) advantage of having leaked eval text in the raw training corpus.
    """
    def _arm(docs: list[str]) -> dict:
        lm = TinyInterpolatedLM().fit(docs)
        return {"docs": len(docs), "tokens": int(lm.corpus_tokens(docs)), **lm.evaluate(eval_docs),
                "contamination_rate": float(contamination_rate(docs, eval_docs, n))}

    raw_arm = _arm(raw_docs)
    filt_arm = _arm(filtered_docs)
    out = {
        "eval_docs": len(eval_docs),
        "raw": raw_arm,
        "filtered": filt_arm,
        "token_retention": float(filt_arm["tokens"] / max(1, raw_arm["tokens"])),
        "loss_delta_raw_minus_filtered": float(
            raw_arm["loss_nats_per_token"] - filt_arm["loss_nats_per_token"]
        ),
    }
    if raw_decontaminated_docs is not None:
        decon_arm = _arm(raw_decontaminated_docs)
        out["raw_decontaminated"] = decon_arm
        out["loss_delta_raw_decontaminated_minus_filtered"] = float(
            decon_arm["loss_nats_per_token"] - filt_arm["loss_nats_per_token"]
        )
    return out

"""Rule-based web filters + hashed-feature quality classifier (NumPy only).

All functions are deterministic, offline, and dependency-free beyond the
standard library and NumPy.
"""
from __future__ import annotations

import math
import re
import zlib
from collections import Counter
from html.parser import HTMLParser

import numpy as np

from synthetic_web import HARMFUL_KEYWORDS

# ---------------------------------------------------------------------------
# 1. HTML -> text
# ---------------------------------------------------------------------------

_BLOCK_TAGS = {
    "p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6",
    "table", "tr", "td", "th", "section", "article", "aside", "header",
    "footer", "nav", "main", "title", "blockquote", "pre", "hr", "figure",
    "figcaption", "form",
}
_SKIP_TAGS = {"script", "style", "noscript", "template", "svg"}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:  # noqa: ANN001
        tag = tag.lower()
        if tag in _SKIP_TAGS:
            self.skip_depth += 1
        elif tag in _BLOCK_TAGS and self.skip_depth == 0:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _SKIP_TAGS:
            self.skip_depth = max(0, self.skip_depth - 1)
        elif tag in _BLOCK_TAGS and self.skip_depth == 0:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self.skip_depth == 0:
            self.parts.append(data)


def extract_text(html: str) -> str:
    """Strip tags/scripts/styles, decode entities, collapse whitespace per line."""
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    raw = "".join(parser.parts).replace("\xa0", " ")
    lines = []
    for line in raw.split("\n"):
        line = re.sub(r"[ \t\r\f\v]+", " ", line).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Language identification heuristic (en / zh / fr / es / unknown)
# ---------------------------------------------------------------------------

EN_STOP = {
    "the", "and", "of", "to", "is", "that", "for", "it", "with", "was", "be",
    "by", "this", "are", "at", "from", "have", "not", "but", "they", "their",
    "which", "has", "can", "will", "would", "there", "been", "more", "when",
    "who", "also", "than", "these", "into", "other", "such", "its", "were",
    "could", "should", "about", "each", "many", "most", "often", "some",
    "during", "over", "between", "after", "before", "under", "while", "where",
    "how", "what", "all", "any", "only", "very", "both", "then", "them", "we",
    "you", "he", "she", "his", "her", "our", "your", "my", "one", "two",
    "three", "first", "new", "used", "may", "might", "must", "does", "did",
    "do", "so", "if", "or", "an", "as", "up", "out", "no", "nor", "too", "own",
    "same", "just", "now", "here", "why", "once", "again", "further",
}
FR_STOP = {
    "les", "des", "est", "une", "dans", "pour", "avec", "sont", "sur", "pas",
    "qui", "que", "plus", "mais", "comme", "tout", "bien", "leur", "leurs",
    "entre", "sans", "sous", "aussi", "aux", "cette", "ces", "nous", "vous",
    "été", "être", "deux", "trois", "chaque", "selon", "pendant", "contre",
    "vers", "chez", "très", "du", "au", "par", "se", "ne", "ce", "sont",
    "était", "aussi", "encore", "toujours", "jamais", "après", "avant",
}
ES_STOP = {
    "los", "las", "una", "por", "para", "con", "del", "que", "es", "son",
    "como", "pero", "más", "este", "esta", "estos", "muy", "sin", "sobre",
    "también", "cuando", "donde", "todo", "todos", "hay", "fue", "ser",
    "entre", "hasta", "desde", "lo", "al", "sus", "cada", "según", "durante",
    "contra", "hacia", "tres", "dos", "porque", "aunque", "mientras", "ya",
    "solo", "tiene", "tienen", "hace", "puede", "después", "antes",
}


def identify_language(text: str) -> tuple[str, float]:
    """Return (language_code, confidence in [0, 1]).

    Heuristic: CJK character ratio first, then English vs Romance stop-word
    ratios over alphabetic tokens.  This is a teaching stand-in for fastText.
    """
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return "unknown", 0.0
    cjk = sum(1 for ch in letters if "\u4e00" <= ch <= "\u9fff")
    cjk_ratio = cjk / len(letters)
    if cjk_ratio >= 0.20:
        return "zh", float(min(1.0, 0.5 + 0.5 * cjk_ratio))

    words = re.findall(r"[^\W\d_]+", text.lower(), flags=re.UNICODE)
    n = len(words)
    if n == 0:
        return "unknown", 0.0
    en_ratio = sum(1 for w in words if w in EN_STOP) / n
    fr_ratio = sum(1 for w in words if w in FR_STOP) / n
    es_ratio = sum(1 for w in words if w in ES_STOP) / n
    other_ratio = fr_ratio + es_ratio
    margin = en_ratio - other_ratio
    if margin >= 0.05 and en_ratio >= 0.08:
        return "en", float(min(1.0, 0.5 + 2.0 * margin))
    if fr_ratio + es_ratio >= 0.05:
        lang = "fr" if fr_ratio >= es_ratio else "es"
        conf = min(1.0, 0.5 + 2.0 * (max(fr_ratio, es_ratio) - en_ratio))
        return lang, float(max(0.5, conf))
    return "unknown", float(min(1.0, 0.5 + abs(margin)))


# ---------------------------------------------------------------------------
# 3. PII masking (emails, IPv4, US-style phone numbers)
# ---------------------------------------------------------------------------

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+")
_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
IPV4_RE = re.compile(
    rf"(?<![\d.])(?:{_OCTET}\.){{3}}{_OCTET}(?!\d|\.\d)"
)
PHONE_RE = re.compile(
    r"(?<![\w.])(?:\+?1[\s.\-]?)?(?:\(\d{3}\)|\d{3})[\s.\-]\d{3}[\s.\-]\d{4}(?![\w.])"
)
PLACEHOLDERS = {
    "email": "|||EMAIL_ADDRESS|||",
    "ip": "|||IP_ADDRESS|||",
    "phone": "|||PHONE_NUMBER|||",
}


def mask_pii(text: str) -> tuple[str, dict[str, int]]:
    """Replace emails, IPv4 addresses and phone-like strings; return counts."""
    counts: dict[str, int] = {}
    out, n_email = EMAIL_RE.subn(PLACEHOLDERS["email"], text)
    out, n_ip = IPV4_RE.subn(PLACEHOLDERS["ip"], out)
    out, n_phone = PHONE_RE.subn(PLACEHOLDERS["phone"], out)
    counts["email"] = int(n_email)
    counts["phone"] = int(n_phone)
    counts["ip"] = int(n_ip)
    return out, counts


# ---------------------------------------------------------------------------
# 4. Harmful-content keyword filter
# ---------------------------------------------------------------------------

_HARMFUL_PATTERNS = [
    (kw, re.compile(r"(?<![a-z])" + re.escape(kw) + r"(?![a-z])")) for kw in HARMFUL_KEYWORDS
]


def harmful_score(text: str) -> dict:
    low = text.lower()
    matched: list[str] = []
    hits = 0
    for kw, pat in _HARMFUL_PATTERNS:
        n = len(pat.findall(low))
        if n:
            hits += n
            matched.append(kw)
    n_words = max(1, len(text.split()))
    per_100 = 100.0 * hits / n_words
    return {
        "harmful": bool(hits >= 3),
        "hits": int(hits),
        "per_100_words": float(per_100),
        "matched": matched,
    }


# ---------------------------------------------------------------------------
# 5. Gopher-style quality rules (subset + stop-word presence)
# ---------------------------------------------------------------------------

def _strip_punct(token: str) -> str:
    return token.strip(".,;:!?\"'()[]{}")


def gopher_quality(text: str) -> tuple[bool, list[str], dict]:
    tokens = text.split()
    n_words = len(tokens)
    reasons: list[str] = []
    if n_words < 50:
        reasons.append("word_count<50")
    if n_words > 100000:
        reasons.append("word_count>100000")
    if n_words:
        mean_len = sum(len(t) for t in tokens) / n_words
        longest = max(len(t) for t in tokens)
    else:
        mean_len, longest = 0.0, 0
    if n_words == 0 or not (3.0 <= mean_len <= 10.0):
        reasons.append("mean_word_length_not_in_[3,10]")
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    ellipsis_ratio = (sum(1 for ln in lines if ln.endswith("...")) / len(lines)) if lines else 1.0
    if ellipsis_ratio > 0.30:
        reasons.append("ellipsis_lines>30%")
    alpha_ratio = (
        sum(1 for t in tokens if any(ch.isalpha() for ch in t)) / n_words if n_words else 0.0
    )
    if alpha_ratio < 0.80:
        reasons.append("alpha_word_ratio<80%")
    stop_hits = sum(1 for t in tokens if _strip_punct(t.lower()) in EN_STOP)
    if stop_hits < 2:
        reasons.append("too_few_english_stopwords")
    stats = {
        "words": n_words,
        "mean_word_length": round(mean_len, 3),
        "longest_word": longest,
        "ellipsis_line_ratio": round(ellipsis_ratio, 3),
        "alpha_word_ratio": round(alpha_ratio, 3),
        "stopword_hits": stop_hits,
    }
    return (len(reasons) == 0), reasons, stats


# ---------------------------------------------------------------------------
# 6. Exact line deduplication (corpus-wide, hash keys)
# ---------------------------------------------------------------------------

def exact_line_dedup(docs: list[str], min_chars: int = 20) -> tuple[list[str | None], dict]:
    """Keep only lines that occur exactly once in the whole corpus.

    Lines are keyed by SHA-256 over the stripped line so the counter does not
    store full line text.  Documents with fewer than ``min_chars`` characters
    remaining are dropped (returned as None).
    """
    import hashlib

    split_docs = [[ln.strip() for ln in d.split("\n") if ln.strip()] for d in docs]
    counts: Counter[str] = Counter()
    for lines in split_docs:
        for ln in lines:
            counts[hashlib.sha256(ln.encode("utf-8")).hexdigest()] += 1
    outputs: list[str | None] = []
    lines_total = 0
    lines_removed = 0
    lines_kept = 0
    docs_dropped = 0
    for lines in split_docs:
        kept_lines = []
        for ln in lines:
            lines_total += 1
            if counts[hashlib.sha256(ln.encode("utf-8")).hexdigest()] == 1:
                kept_lines.append(ln)
            else:
                lines_removed += 1
        text = "\n".join(kept_lines)
        if len(text.strip()) < min_chars:
            outputs.append(None)
            docs_dropped += 1
        else:
            outputs.append(text)
            lines_kept += len(kept_lines)
    stats = {
        "lines_total": lines_total,
        "line_occurrences_removed": lines_removed,
        "lines_kept": lines_kept,
        "docs_dropped": docs_dropped,
        "docs_kept": len(docs) - docs_dropped,
        "unique_line_keys": len(counts),
    }
    return outputs, stats
# ---------------------------------------------------------------------------
# 7. Quality classifier: hashed unigram/bigram features + logistic regression
# ---------------------------------------------------------------------------

HASH_DIM = 512
DENSE_NAMES = [
    "log_words", "mean_word_len", "alpha_ratio", "stop_ratio", "ttr",
    "ellipsis_ratio", "n_lines", "digit_ratio",
]
FEATURE_DIM = HASH_DIM + len(DENSE_NAMES)


def _hash_key(key: str, dim: int = HASH_DIM) -> tuple[int, float]:
    h = zlib.crc32(key.encode("utf-8"))
    return h % dim, (1.0 if (h >> 16) & 1 else -1.0)


def quality_features(text: str) -> np.ndarray:
    """Signed hashed bag-of-words (unigrams + bigrams) plus 8 dense stats."""
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())
    vec = np.zeros(FEATURE_DIM, dtype=np.float64)
    for tok in tokens:
        idx, sign = _hash_key(tok)
        vec[idx] += sign
    for a, b in zip(tokens, tokens[1:]):
        idx, sign = _hash_key(a + "_" + b)
        vec[idx] += sign
    vec[:HASH_DIM] /= math.sqrt(max(1, len(tokens)))
    n_words = len(text.split())
    alpha_ratio = (
        sum(1 for t in text.split() if any(ch.isalpha() for ch in t)) / n_words if n_words else 0.0
    )
    digit_ratio = sum(ch.isdigit() for ch in text) / max(1, len(text))
    stop_ratio = (
        sum(1 for t in text.split() if _strip_punct(t.lower()) in EN_STOP) / max(1, n_words)
    )
    ttr = len(set(tokens)) / max(1, len(tokens))
    lines = [ln for ln in text.split("\n") if ln.strip()]
    ellipsis_ratio = sum(1 for ln in lines if ln.strip().endswith("...")) / max(1, len(lines))
    mean_word_len = sum(len(t) for t in tokens) / max(1, len(tokens))
    dense = np.array([
        math.log1p(n_words) / 5.0,
        mean_word_len / 10.0,
        alpha_ratio,
        stop_ratio,
        ttr,
        ellipsis_ratio,
        len(lines) / 10.0,
        digit_ratio * 5.0,
    ], dtype=np.float64)
    vec[HASH_DIM:] = dense
    return vec


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


class HashedLogisticRegression:
    """Binary logistic regression trained with full-batch gradient descent."""

    def __init__(self, dim: int = FEATURE_DIM, lr: float = 0.5, epochs: int = 600,
                 l2: float = 1e-3) -> None:
        self.dim = dim
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.w = np.zeros(dim, dtype=np.float64)
        self.b = 0.0
        self.history: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HashedLogisticRegression":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n = len(y)
        w = np.zeros(self.dim, dtype=np.float64)
        b = 0.0
        for _ in range(self.epochs):
            p = _sigmoid(X @ w + b)
            diff = p - y
            gw = X.T @ diff / n + self.l2 * w
            gb = float(diff.mean())
            w -= self.lr * gw
            b -= self.lr * gb
            eps = 1e-12
            loss = -np.mean(y * np.log(np.clip(p, eps, 1.0)) + (1 - y) * np.log(np.clip(1 - p, eps, 1.0)))
            self.history.append(float(loss))
        self.w, self.b = w, float(b)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _sigmoid(np.asarray(X, dtype=np.float64) @ self.w + self.b)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(np.int64)


def train_quality_classifier(pool: list[dict] | None = None,
                             **kwargs) -> tuple[HashedLogisticRegression, dict]:
    """Train on the labelled pool; return model and train/val metrics."""
    if pool is None:
        from synthetic_web import build_quality_pool
        pool = build_quality_pool()
    train = [d for d in pool if d["split"] == "train"]
    val = [d for d in pool if d["split"] == "val"]

    def _xy(items: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        X = np.stack([quality_features(d["text"]) for d in items])
        y = np.array([d["label"] for d in items], dtype=np.float64)
        return X, y

    X_tr, y_tr = _xy(train)
    X_va, y_va = _xy(val)
    model = HashedLogisticRegression(**kwargs).fit(X_tr, y_tr)
    p_tr = model.predict(X_tr)
    p_va = model.predict(X_va)
    eps = 1e-12
    probs_va = np.clip(model.predict_proba(X_va), eps, 1 - eps)
    val_logloss = -float(np.mean(y_va * np.log(probs_va) + (1 - y_va) * np.log(1 - probs_va)))

    def _by_kind(items: list[dict], preds: np.ndarray) -> dict:
        out: dict[str, list[int]] = {}
        for d, p in zip(items, preds):
            out.setdefault(d["kind"], [0, 0])
            out[d["kind"]][1] += 1
            if int(p) == int(d["label"]):
                out[d["kind"]][0] += 1
        return {k: {"correct": v[0], "total": v[1]} for k, v in sorted(out.items())}

    report = {
        "n_train": len(train),
        "n_val": len(val),
        "feature_dim": FEATURE_DIM,
        "hash_dim": HASH_DIM,
        "train_acc": float((p_tr == y_tr).mean()),
        "val_acc": float((p_va == y_va).mean()),
        "val_logloss": val_logloss,
        "val_by_kind": _by_kind(val, p_va),
        "final_train_loss": model.history[-1] if model.history else None,
        "hyperparams": {"lr": model.lr, "epochs": model.epochs, "l2": model.l2},
    }
    return model, report


def classify_quality(model: HashedLogisticRegression, text: str) -> dict:
    prob = float(model.predict_proba(quality_features(text)[None, :])[0])
    return {
        "label": "high-quality" if prob >= 0.5 else "low-quality",
        "prob_high": prob,
        "confidence": float(max(prob, 1.0 - prob)),
    }

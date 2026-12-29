"""Month 11 evaluation audit harness (CS336 evaluation practices, synthetic demo).

Borrowed from Stanford CS336 Spring 2026 lecture 12 / A4 evaluation practices:
fixed eval-set fingerprint, domain slices, n-gram contamination checks,
the unbiased pass@k estimator, grader agreement/consistency, multiple-seed
95% confidence intervals, and coverage/retention checks.

Everything here is deterministic, pure Python/NumPy, and CPU-only. The demo
builds a *synthetic* eval suite to exercise the audit logic; it is NOT
evidence about any real model. Replace the synthetic inputs with real eval
items, real train text, real grader labels, and real multi-seed runs.

Run:
    python eval_audit.py --check
    python eval_audit.py --demo --out artifacts/eval_audit_demo.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"

# ---------------------------------------------------------------------------
# Fixed eval set: canonical serialization, fingerprint, coverage, retention
# ---------------------------------------------------------------------------

DOMAINS = ("web", "code", "math", "wiki", "dialogue")
DOMAIN_WORDS = {
    "web": ["page", "link", "html", "browser", "server", "cookie", "header", "script", "domain", "fetch"],
    "code": ["def", "return", "import", "class", "array", "loop", "index", "cache", "stack", "parse"],
    "math": ["sum", "proof", "prime", "matrix", "vector", "limit", "graph", "angle", "ratio", "set"],
    "wiki": ["history", "river", "empire", "century", "science", "island", "city", "museum", "author", "treaty"],
    "dialogue": ["hello", "thanks", "please", "question", "answer", "today", "agree", "sorry", "ready", "maybe"],
}
TRAIN_WORDS = [
    "river", "mountain", "recipe", "market", "movie", "music", "travel", "weather",
    "sport", "story", "photo", "garden", "coffee", "window", "planet", "camera",
]
DOMAIN_PASS_RATE = {"web": 0.55, "code": 0.40, "math": 0.30, "wiki": 0.50, "dialogue": 0.45}
DOMAIN_SEED_SPECS = {
    # domain: (baseline_mean, treatment_mean, seed_sigma)
    "web": (0.500, 0.545, 0.012),
    "code": (0.400, 0.450, 0.012),
    "math": (0.300, 0.304, 0.010),
    "wiki": (0.480, 0.495, 0.010),
    "dialogue": (0.420, 0.438, 0.010),
}


def canonical_json(obj) -> str:
    """Deterministic JSON used for hashing and equality checks."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def fingerprint_items(items: list[dict]) -> str:
    """SHA-256 over the eval set sorted by item id (content-addressed version)."""
    rows = sorted(items, key=lambda r: str(r["id"]))
    payload = "\n".join(canonical_json(row) for row in rows)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_synthetic_suite(
    seed: int = 0,
    domains=DOMAINS,
    items_per_domain: int = 12,
    version: str = "v1",
) -> dict:
    """Synthetic fixed eval set: 5 domain slices x 12 items by default."""
    rng = random.Random(seed)
    items = []
    for dom in domains:
        words = DOMAIN_WORDS[dom]
        for i in range(items_per_domain):
            marker = f"{dom}_{i:03d}"
            body = " ".join(rng.choice(words) for _ in range(12))
            items.append(
                {
                    "id": f"{dom}-{i:03d}",
                    "domain": dom,
                    "prompt": f"{marker} {body}",
                    "answer": f"ans {dom} {i:03d}",
                    "version": version,
                }
            )
    return {"version": version, "domains": list(domains), "items": items}


def revise_suite(suite: dict, remove_ids=(), add_items=()) -> dict:
    """Return a new eval-set version with items removed and/or added."""
    drop = set(remove_ids)
    new_items = [dict(it) for it in suite["items"] if it["id"] not in drop]
    existing = {it["id"] for it in new_items}
    for it in add_items:
        if it["id"] in existing:
            raise ValueError(f"duplicate item id: {it['id']}")
        new_items.append(dict(it))
    return {"version": f"{suite['version']}-next", "domains": list(suite["domains"]), "items": new_items}


def coverage_report(items: list[dict], declared_domains, min_items_per_domain: int = 1) -> dict:
    """Every declared domain must be present with at least N items."""
    declared = list(declared_domains)
    counts = {d: 0 for d in declared}
    for it in items:
        if it["domain"] in counts:
            counts[it["domain"]] += 1
    unknown = sorted({it["domain"] for it in items} - set(declared))
    missing = [d for d in declared if counts[d] == 0]
    thin = [d for d in declared if 0 < counts[d] < min_items_per_domain]
    covered = [d for d in declared if counts[d] >= min_items_per_domain]
    return {
        "declared_domains": declared,
        "counts": counts,
        "total_items": len(items),
        "min_items_per_domain": min_items_per_domain,
        "missing_domains": missing,
        "low_coverage_domains": thin,
        "unknown_domains": unknown,
        "coverage_fraction": len(covered) / len(declared) if declared else 0.0,
        "pass": not missing and not thin and not unknown,
    }


def retention_report(items_v1: list[dict], items_v2: list[dict], min_retention: float = 0.9) -> dict:
    """Fraction of frozen eval item ids retained across two eval-set versions."""
    ids1 = [it["id"] for it in items_v1]
    ids2 = [it["id"] for it in items_v2]
    if len(ids1) != len(set(ids1)) or len(ids2) != len(set(ids2)):
        raise ValueError("duplicate item ids")
    s1, s2 = set(ids1), set(ids2)
    kept = s1 & s2
    rate = len(kept) / len(s1) if s1 else 0.0
    return {
        "n_v1": len(s1),
        "n_v2": len(s2),
        "retained": len(kept),
        "removed_ids": sorted(s1 - s2),
        "added_ids": sorted(s2 - s1),
        "retention_rate": rate,
        "min_retention": min_retention,
        "fingerprint_changed": fingerprint_items(items_v1) != fingerprint_items(items_v2),
        "pass": rate >= min_retention,
    }


# ---------------------------------------------------------------------------
# n-gram contamination check
# ---------------------------------------------------------------------------

def tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def ngram_set(tokens: list[str], n: int) -> set[tuple]:
    if n < 1:
        raise ValueError("n must be >= 1")
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def contamination_report(eval_items: list[dict], train_documents: list[str], n: int = 4) -> dict:
    """Item-level and n-gram-level overlap between train docs and eval items."""
    if n < 1:
        raise ValueError("n must be >= 1")
    train_index: set[tuple] = set()
    for doc in train_documents:
        train_index |= ngram_set(tokenize_words(doc), n)
    per_item = []
    total_ngrams = 0
    matched_ngrams = 0
    for it in sorted(eval_items, key=lambda r: str(r["id"])):
        toks = tokenize_words(f"{it['prompt']} {it.get('answer', '')}")
        egs = ngram_set(toks, n)
        hits = egs & train_index
        total_ngrams += len(egs)
        matched_ngrams += len(hits)
        per_item.append(
            {
                "id": it["id"],
                "domain": it["domain"],
                "n_eval_ngrams": len(egs),
                "matched_ngrams": len(hits),
                "contaminated": bool(hits),
                "examples": [" ".join(g) for g in sorted(hits)[:3]],
            }
        )
    flagged = [r["id"] for r in per_item if r["contaminated"]]
    n_items = len(eval_items)
    return {
        "ngram_n": n,
        "n_eval_items": n_items,
        "contaminated_items": len(flagged),
        "contamination_rate": (len(flagged) / n_items) if n_items else 0.0,
        "matched_ngram_fraction": (matched_ngrams / total_ngrams) if total_ngrams else 0.0,
        "flagged_ids": flagged,
        "per_item": per_item,
    }


def make_train_documents(suite: dict, seed: int = 0, leak_ids=(), n_docs: int = 40, words_per_doc: int = 20) -> list[str]:
    """Unrelated synthetic train docs plus optional leaked eval prefixes."""
    rng = random.Random(seed + 777)
    docs = [" ".join(rng.choice(TRAIN_WORDS) for _ in range(words_per_doc)) for _ in range(n_docs)]
    by_id = {it["id"]: it for it in suite["items"]}
    for lid in leak_ids:
        if lid not in by_id:
            raise ValueError(f"unknown leak id: {lid}")
        leaked_prefix = " ".join(by_id[lid]["prompt"].split()[:10])
        filler = " ".join(rng.choice(TRAIN_WORDS) for _ in range(5))
        docs.append(f"{filler} {leaked_prefix}")
    return docs


# ---------------------------------------------------------------------------
# pass@k unbiased estimator
# ---------------------------------------------------------------------------

def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k: 1 - C(n-c, k) / C(n, k) (Chen et al., 2021)."""
    if not all(isinstance(v, int) for v in (n, c, k)):
        raise TypeError("n, c, k must be ints")
    if n < 1 or k < 1 or k > n or c < 0 or c > n:
        raise ValueError(f"invalid (n={n}, c={c}, k={k})")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def simulate_samples(suite: dict, seed: int = 0, n_samples: int = 10, pass_rates=None) -> dict:
    """Synthetic per-item pass/fail draws (n_samples per problem)."""
    rates = pass_rates or DOMAIN_PASS_RATE
    rng = np.random.default_rng(seed + 11)
    out = {}
    for it in suite["items"]:
        base = rates[it["domain"]]
        p = float(min(max(base + rng.normal(0.0, 0.05), 0.02), 0.98))
        out[it["id"]] = [bool(x) for x in (rng.random(n_samples) < p)]
    return out


def pass_at_k_report(suite: dict, samples: dict, ks=(1, 5, 10)) -> dict:
    """Average per-problem unbiased pass@k overall and per domain slice."""
    ids = [it["id"] for it in suite["items"]]
    if not ids:
        raise ValueError("empty suite")
    n = len(samples[ids[0]])
    if n < max(ks):
        raise ValueError("n_samples must be >= max(k)")

    def _mean_pass(ids_subset):
        counts = {i: sum(samples[i]) for i in ids_subset}
        return {
            f"pass@{k}": float(np.mean([pass_at_k(n, counts[i], k) for i in ids_subset]))
            for k in ks
        }

    by_domain = {}
    for dom in suite["domains"]:
        sub = [it["id"] for it in suite["items"] if it["domain"] == dom]
        if not sub:
            continue
        row = _mean_pass(sub)
        row["n_items"] = len(sub)
        row["mean_success_rate"] = float(np.mean([sum(samples[i]) / n for i in sub]))
        by_domain[dom] = row
    report = {"n_samples": n, "k_values": list(ks), "overall": _mean_pass(ids), "by_domain": by_domain}
    return report


# ---------------------------------------------------------------------------
# Grader agreement and repeat consistency
# ---------------------------------------------------------------------------

def cohen_kappa(labels_a, labels_b) -> dict:
    """Cohen's kappa for two raters on categorical labels."""
    a = list(labels_a)
    b = list(labels_b)
    if len(a) != len(b):
        raise ValueError("label lists must have the same length")
    if not a:
        raise ValueError("need at least one item")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    labels = set(ca) | set(cb)
    expected = sum((ca[l] / n) * (cb[l] / n) for l in labels)
    if abs(1.0 - expected) < 1e-12:
        kappa = 1.0 if observed == 1.0 else 0.0
    else:
        kappa = (observed - expected) / (1.0 - expected)
    return {
        "n": n,
        "agreement": float(observed),
        "expected_agreement": float(expected),
        "kappa": float(kappa),
    }


def simulate_grader_labels(
    suite: dict,
    pass_counts: dict,
    threshold: int = 5,
    salt: str | None = None,
    flip_mod: int | None = None,
) -> list[int]:
    """Deterministic simulated grader; optional salted flips model rater noise."""
    labels = []
    for it in sorted(suite["items"], key=lambda r: str(r["id"])):
        label = 1 if pass_counts[it["id"]] >= threshold else 0
        if salt is not None and flip_mod:
            digest = hashlib.sha256(f"{it['id']}|{salt}".encode("utf-8")).hexdigest()
            if int(digest[:8], 16) % flip_mod == 0:
                label = 1 - label
        labels.append(label)
    return labels


# ---------------------------------------------------------------------------
# Seed variance, 95% CIs, and delta with uncertainty
# ---------------------------------------------------------------------------

_T95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
    15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056,
    27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def t_critical_95(df: float) -> float:
    """Two-sided 95% t critical value; normal 1.96 approximation above 30 df."""
    if df < 1:
        raise ValueError("df must be >= 1")
    d = int(math.floor(df))
    return _T95[d] if d <= 30 else 1.96


def mean_ci_95(values) -> dict:
    """Mean, sample std (ddof=1), and two-sided 95% t interval."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n < 2:
        raise ValueError("need at least 2 values for a t interval")
    mean = float(arr.mean())
    std = float(arr.std(ddof=1))
    se = std / math.sqrt(n)
    tcrit = t_critical_95(n - 1)
    half = tcrit * se
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "se": float(se),
        "t_critical": float(tcrit),
        "ci_low": mean - half,
        "ci_high": mean + half,
        "ci_half_width": float(half),
    }


def welch_delta_ci(treatment, baseline) -> dict:
    """Difference in means (treatment - baseline) with Welch 95% t interval."""
    t = np.asarray(treatment, dtype=float)
    b = np.asarray(baseline, dtype=float)
    nt, nb = len(t), len(b)
    if nt < 2 or nb < 2:
        raise ValueError("need at least 2 seeds per arm")
    mt, mb = float(t.mean()), float(b.mean())
    vt, vb = float(t.var(ddof=1)), float(b.var(ddof=1))
    diff = mt - mb
    se2 = vt / nt + vb / nb
    se = math.sqrt(se2)
    if se == 0.0:
        df = float(nt + nb - 2)
        half = 0.0
    else:
        den = (vt / nt) ** 2 / (nt - 1) + (vb / nb) ** 2 / (nb - 1)
        df = (se2 ** 2) / den if den > 0 else float(nt + nb - 2)
        half = t_critical_95(df) * se
    low, high = diff - half, diff + half
    return {
        "n_treatment": nt,
        "n_baseline": nb,
        "mean_treatment": mt,
        "mean_baseline": mb,
        "delta": float(diff),
        "se": float(se),
        "df": float(df),
        "ci_low": float(low),
        "ci_high": float(high),
        "ci_half_width": float(half),
        "excludes_zero": bool(low > 0 or high < 0),
    }


def seed_variance_report(seed: int = 0, n_seeds: int = 5) -> dict:
    """Synthetic multi-seed arm comparison, overall and per domain slice."""
    if n_seeds < 2:
        raise ValueError("need at least 2 seeds")
    rng = np.random.default_rng(seed + 2026)
    baseline = rng.normal(0.415, 0.006, n_seeds)
    treatment = rng.normal(0.455, 0.006, n_seeds)
    overall = {
        "baseline": mean_ci_95(baseline),
        "treatment": mean_ci_95(treatment),
        "delta": welch_delta_ci(treatment, baseline),
    }
    by_domain = {}
    for dom in DOMAINS:
        b_mean, t_mean, sigma = DOMAIN_SEED_SPECS[dom]
        b = rng.normal(b_mean, sigma, n_seeds)
        t = rng.normal(t_mean, sigma, n_seeds)
        by_domain[dom] = {
            "baseline": mean_ci_95(b),
            "treatment": mean_ci_95(t),
            "delta": welch_delta_ci(t, b),
        }
    return {"n_seeds": n_seeds, "overall": overall, "by_domain": by_domain}


# ---------------------------------------------------------------------------
# Demo audit + report
# ---------------------------------------------------------------------------

def audit_demo(seed: int = 0) -> dict:
    """Run the full synthetic evaluation audit and return a JSON-able report."""
    suite = build_synthetic_suite(seed=seed)
    suite_rebuilt = build_synthetic_suite(seed=seed)
    fp_v1 = fingerprint_items(suite["items"])
    fp_rebuilt = fingerprint_items(suite_rebuilt["items"])

    # v2 drops one item and adds one new item to exercise retention reporting.
    v2_added = {
        "id": "dialogue-012",
        "domain": "dialogue",
        "prompt": "dialogue_012 extra sample dialogue prompt words today maybe",
        "answer": "ans dialogue 012",
        "version": "v2",
    }
    suite_v2 = revise_suite(suite, remove_ids=("dialogue-011",), add_items=(v2_added,))
    retention = retention_report(suite["items"], suite_v2["items"])
    coverage = coverage_report(suite["items"], suite["domains"], min_items_per_domain=8)
    coverage_v2 = coverage_report(suite_v2["items"], suite_v2["domains"], min_items_per_domain=8)

    # Inject two leaked eval prompts into an otherwise disjoint train corpus.
    leak_ids = ("math-002", "code-004")
    train_docs = make_train_documents(suite, seed=seed, leak_ids=leak_ids)
    contam = contamination_report(suite["items"], train_docs, n=4)

    # Sampling metrics: n=10 samples per problem, unbiased pass@k.
    samples = simulate_samples(suite, seed=seed, n_samples=10)
    passk = pass_at_k_report(suite, samples, ks=(1, 5, 10))

    # Two simulated graders + one repeated annotation run.
    pass_counts = {i: sum(v) for i, v in samples.items()}
    grader_a = simulate_grader_labels(suite, pass_counts, threshold=5)
    grader_b_r1 = simulate_grader_labels(suite, pass_counts, threshold=5, salt="repeat1", flip_mod=23)
    grader_b_r2 = simulate_grader_labels(suite, pass_counts, threshold=5, salt="repeat2", flip_mod=23)
    grader = {
        "n_items": len(grader_a),
        "grader_a_vs_b": cohen_kappa(grader_a, grader_b_r1),
        "grader_b_repeat": cohen_kappa(grader_b_r1, grader_b_r2),
    }

    seed_var = seed_variance_report(seed=seed, n_seeds=5)
    warnings = []
    if contam["contaminated_items"] > 0:
        warnings.append(f"contamination flagged {contam['contaminated_items']} item(s): {contam['flagged_ids']}")
    if grader["grader_a_vs_b"]["kappa"] < 0.6:
        warnings.append("grader A vs B kappa below 0.6: inspect the rubric")
    if grader["grader_b_repeat"]["agreement"] < 0.9:
        warnings.append("grader B repeat agreement below 0.9: rater noise is high")
    if not (coverage["pass"] and retention["pass"]):
        warnings.append("coverage or retention check failed")
    if not seed_var["overall"]["delta"]["excludes_zero"]:
        warnings.append("overall treatment-baseline delta CI includes zero")
    nonsig_domains = [d for d, row in seed_var["by_domain"].items() if not row["delta"]["excludes_zero"]]

    report = {
        "meta": {
            "tool": "month_11_eval_audit",
            "version": "1.0",
            "synthetic": True,
            "seed": seed,
            "notes": "Synthetic demo only; real audits need real eval data, train corpus, graders and seeds.",
        },
        "eval_set": {
            "v1": {
                "version": suite["version"],
                "fingerprint": fp_v1,
                "n_items": len(suite["items"]),
                "n_domains": len(suite["domains"]),
            },
            "rebuilt_fingerprint_matches": fp_v1 == fp_rebuilt,
            "v2": {
                "version": suite_v2["version"],
                "fingerprint": fingerprint_items(suite_v2["items"]),
                "n_items": len(suite_v2["items"]),
            },
            "retention": retention,
            "coverage": coverage,
            "coverage_v2": coverage_v2,
        },
        "contamination": contam,
        "pass_at_k": passk,
        "grader": grader,
        "seed_variance": seed_var,
        "summary": {
            "warnings": warnings,
            "n_warnings": len(warnings),
            "nonsignificant_domain_deltas": sorted(nonsig_domains),
            "overall_delta_excludes_zero": seed_var["overall"]["delta"]["excludes_zero"],
        },
    }
    return report


def _fmt_ci(row: dict) -> str:
    return f"{row['mean']:.3f} +/- {row['ci_half_width']:.3f}"


def format_report(report: dict) -> str:
    """Concise human-readable summary of the audit JSON."""
    es = report["eval_set"]
    contam = report["contamination"]
    pk = report["pass_at_k"]
    gr = report["grader"]
    sv = report["seed_variance"]["overall"]
    dom_delta = report["seed_variance"]["by_domain"]
    lines = []
    lines.append(f"Evaluation audit (synthetic demo, seed={report['meta']['seed']})")
    lines.append(
        f"eval_set: v1={es['v1']['n_items']} items, "
        f"fingerprint={es['v1']['fingerprint'][:12]}..., rebuilt_match={es['rebuilt_fingerprint_matches']}, "
        f"v2_fingerprint={es['v2']['fingerprint'][:12]}..."
    )
    cov = es["coverage"]
    lines.append(
        f"coverage: {cov['coverage_fraction']:.0%} of declared domains, min={min(cov['counts'].values())} items/slice, "
        f"counts={cov['counts']}"
    )
    ret = es["retention"]
    lines.append(
        f"retention v1->v2: {ret['retained']}/{ret['n_v1']} items ({ret['retention_rate']:.1%}), "
        f"removed={ret['removed_ids']}, added={ret['added_ids']}"
    )
    lines.append(
        f"contamination: {contam['contaminated_items']}/{contam['n_eval_items']} items "
        f"({contam['contamination_rate']:.1%}), n={contam['ngram_n']} word n-grams, "
        f"flagged={contam['flagged_ids']}, ngram_overlap={contam['matched_ngram_fraction']:.4f}"
    )
    o = pk["overall"]
    lines.append(
        f"pass@k (n={pk['n_samples']} samples/problem): pass@1={o['pass@1']:.3f}, "
        f"pass@5={o['pass@5']:.3f}, pass@10={o['pass@10']:.3f}"
    )
    dom_pk = ", ".join(f"{d}:{row['pass@1']:.3f}" for d, row in pk["by_domain"].items())
    lines.append(f"pass@1 by domain: {dom_pk}")
    lines.append(
        f"grader: A-vs-B agreement={gr['grader_a_vs_b']['agreement']:.3f}, "
        f"kappa={gr['grader_a_vs_b']['kappa']:.3f}; "
        f"B-repeat agreement={gr['grader_b_repeat']['agreement']:.3f}, "
        f"kappa={gr['grader_b_repeat']['kappa']:.3f}"
    )
    d = sv["delta"]
    lines.append(
        f"seed variance (n={report['seed_variance']['n_seeds']} seeds): "
        f"baseline={_fmt_ci(sv['baseline'])}, treatment={_fmt_ci(sv['treatment'])}, "
        f"delta={d['delta']:+.3f} 95% CI [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] "
        f"(excludes zero: {d['excludes_zero']})"
    )
    dom_parts = []
    for name, row in dom_delta.items():
        dd = row["delta"]
        dom_parts.append(
            f"{name}:{dd['delta']:+.3f}[{dd['ci_low']:+.3f},{dd['ci_high']:+.3f}]"
            f"{'*' if dd['excludes_zero'] else ''}"
        )
    lines.append("domain deltas (95% CI, *=CI excludes 0): " + ", ".join(dom_parts))
    lines.append(f"warnings: {report['summary']['n_warnings']}")
    for w in report["summary"]["warnings"]:
        lines.append(f"  - {w}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# --check: deterministic PASS tests
# ---------------------------------------------------------------------------

def run_checks() -> int:
    fails = []

    def check(name, fn):
        try:
            fn()
            print(f"  [PASS] {name}")
        except Exception as exc:  # noqa: BLE001
            fails.append((name, exc))
            print(f"  [FAIL] {name}: {exc}")

    def test_fingerprint_stable_and_sensitive():
        a = build_synthetic_suite(0)
        b = build_synthetic_suite(0)
        c = build_synthetic_suite(1)
        fa = fingerprint_items(a["items"])
        assert fa == fingerprint_items(b["items"]), "same suite must hash the same"
        assert fa != fingerprint_items(c["items"]), "different seed must change hash"
        reordered = list(reversed(a["items"]))
        assert fingerprint_items(reordered) == fa, "item order must not affect fingerprint"
        mutated = [dict(it) for it in a["items"]]
        mutated[0]["prompt"] += " extra"
        assert fingerprint_items(mutated) != fa, "content mutation must change hash"
        assert len(fa) == 64

    def test_domain_slices_and_passk_report():
        suite = build_synthetic_suite(0)
        samples = simulate_samples(suite, seed=0, n_samples=10)
        rep = pass_at_k_report(suite, samples, ks=(1, 5, 10))
        assert sum(len([it for it in suite["items"] if it["domain"] == d]) for d in suite["domains"]) == 60
        assert rep["n_samples"] == 10
        assert set(rep["by_domain"]) == set(DOMAINS)
        assert all(row["n_items"] == 12 for row in rep["by_domain"].values())
        o = rep["overall"]
        assert 0.0 <= o["pass@1"] <= o["pass@5"] <= o["pass@10"] <= 1.0
        domain_pass1 = np.mean([row["pass@1"] for row in rep["by_domain"].values()])
        assert abs(domain_pass1 - o["pass@1"]) < 1e-12

    def test_coverage_checks():
        suite = build_synthetic_suite(0)
        cov = coverage_report(suite["items"], suite["domains"], min_items_per_domain=8)
        assert cov["pass"] and cov["coverage_fraction"] == 1.0
        assert cov["counts"] == {d: 12 for d in DOMAINS}
        # Drop a whole domain -> missing, fail.
        no_math = [it for it in suite["items"] if it["domain"] != "math"]
        cov2 = coverage_report(no_math, suite["domains"], min_items_per_domain=1)
        assert not cov2["pass"] and cov2["missing_domains"] == ["math"]
        # Thin slice -> low coverage, fail.
        thin = [it for it in suite["items"] if it["domain"] != "wiki" or it["id"].endswith(("000", "001"))]
        cov3 = coverage_report(thin, suite["domains"], min_items_per_domain=3)
        assert not cov3["pass"] and cov3["low_coverage_domains"] == ["wiki"]
        # Unknown domain is flagged.
        extra = list(suite["items"]) + [dict(suite["items"][0], id="x-1", domain="other")]
        cov4 = coverage_report(extra, suite["domains"], min_items_per_domain=1)
        assert cov4["unknown_domains"] == ["other"] and not cov4["pass"]

    def test_retention_checks():
        a = build_synthetic_suite(0)
        same = retention_report(a["items"], [dict(it) for it in a["items"]])
        assert same["retention_rate"] == 1.0 and same["pass"] and not same["fingerprint_changed"]
        new_item = {
            "id": "web-012", "domain": "web", "prompt": "web_012 new item text",
            "answer": "ans web 012", "version": "v2",
        }
        b = revise_suite(a, remove_ids=("dialogue-011",), add_items=(new_item,))
        ret = retention_report(a["items"], b["items"])
        assert ret["retained"] == 59 and ret["n_v1"] == 60 and ret["n_v2"] == 60
        assert ret["removed_ids"] == ["dialogue-011"] and ret["added_ids"] == ["web-012"]
        assert abs(ret["retention_rate"] - 59 / 60) < 1e-12
        assert ret["fingerprint_changed"] and ret["pass"]
        strict = retention_report(a["items"], b["items"], min_retention=0.99)
        assert not strict["pass"]

    def test_ngram_contamination():
        items = [
            {"id": "a-1", "domain": "web", "prompt": "alpha beta gamma delta epsilon", "answer": "zeta eta"},
            {"id": "b-1", "domain": "code", "prompt": "one two three four five", "answer": "six seven"},
            {"id": "c-1", "domain": "math", "prompt": "red green blue yellow", "answer": "black white"},
        ]
        clean_docs = ["train words totally unrelated river mountain recipe market"]
        rep0 = contamination_report(items, clean_docs, n=4)
        assert rep0["contaminated_items"] == 0 and rep0["flagged_ids"] == []
        leaky = clean_docs + ["filler filler alpha beta gamma delta epsilon tail"]
        rep1 = contamination_report(items, leaky, n=4)
        assert rep1["flagged_ids"] == ["a-1"], rep1["flagged_ids"]
        assert rep1["contaminated_items"] == 1
        assert abs(rep1["contamination_rate"] - 1 / 3) < 1e-12
        assert rep1["matched_ngram_fraction"] > 0.0
        # Too-short text: n larger than token count gives no n-grams.
        rep2 = contamination_report([{"id": "z-1", "domain": "web", "prompt": "one two", "answer": ""}], leaky, n=5)
        assert rep2["contaminated_items"] == 0
        for bad in (0, -2):
            try:
                ngram_set(["a", "b"], bad)
                raise AssertionError("expected ValueError")
            except ValueError:
                pass

    def test_pass_at_k_known_values():
        assert abs(pass_at_k(5, 2, 1) - 0.4) < 1e-12
        assert abs(pass_at_k(5, 2, 3) - 0.9) < 1e-12
        assert abs(pass_at_k(5, 2, 5) - 1.0) < 1e-12
        assert abs(pass_at_k(4, 2, 2) - 5 / 6) < 1e-12
        assert pass_at_k(10, 0, 1) == 0.0 and pass_at_k(10, 0, 10) == 0.0
        assert pass_at_k(10, 10, 3) == 1.0 and pass_at_k(10, 1, 10) == 1.0
        for args in [(5, 2, 0), (5, 2, 6), (5, 6, 1), (-1, 0, 1)]:
            try:
                pass_at_k(*args)
                raise AssertionError(f"expected ValueError for {args}")
            except ValueError:
                pass

    def test_pass_at_k_unbiased_identity():
        import itertools
        for n in range(3, 7):
            for c in range(0, n + 1):
                correct = set(range(c))
                prev = -1.0
                for k in range(1, n + 1):
                    est = pass_at_k(n, c, k)
                    hits = sum(1 for sub in itertools.combinations(range(n), k) if correct & set(sub))
                    total = math.comb(n, k)
                    exact = hits / total
                    assert abs(est - exact) < 1e-12, (n, c, k, est, exact)
                    assert est >= prev - 1e-12
                    prev = est
                assert abs(pass_at_k(n, c, 1) - c / n) < 1e-12

    def test_cohen_kappa():
        assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0])["kappa"] == 1.0
        assert cohen_kappa([1, 1, 1, 1], [1, 1, 1, 1])["kappa"] == 1.0
        a = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
        b = [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
        r = cohen_kappa(a, b)
        assert abs(r["agreement"] - 0.9) < 1e-12
        assert abs(r["expected_agreement"] - 0.54) < 1e-12
        assert abs(r["kappa"] - (0.9 - 0.54) / (1 - 0.54)) < 1e-12
        assert abs(cohen_kappa(a, b)["kappa"] - cohen_kappa(b, a)["kappa"]) < 1e-12
        assert abs(cohen_kappa([0, 0, 1, 1], [1, 1, 0, 0])["kappa"] + 1.0) < 1e-12
        for bad in [([1, 0], [1]), ([], [])]:
            try:
                cohen_kappa(*bad)
                raise AssertionError("expected ValueError")
            except ValueError:
                pass

    def test_grader_consistency():
        suite = build_synthetic_suite(0)
        counts = {it["id"]: (int(hashlib.sha256(it["id"].encode()).hexdigest()[:2], 16) % 11) for it in suite["items"]}
        a = simulate_grader_labels(suite, counts, threshold=5)
        b1 = simulate_grader_labels(suite, counts, threshold=5, salt="repeat1", flip_mod=23)
        b2 = simulate_grader_labels(suite, counts, threshold=5, salt="repeat1", flip_mod=23)
        b_diff = simulate_grader_labels(suite, counts, threshold=5, salt="repeat2", flip_mod=23)
        assert b1 == b2, "same salt must give identical labels"
        assert cohen_kappa(b1, b2)["kappa"] == 1.0
        r = cohen_kappa(a, b1)
        assert abs(r["agreement"] - sum(x == y for x, y in zip(a, b1)) / len(a)) < 1e-12
        assert abs(r["kappa"] - cohen_kappa(b1, a)["kappa"]) < 1e-12
        assert 0.0 <= cohen_kappa(b1, b_diff)["agreement"] <= 1.0

    def test_mean_ci():
        vals = [1, 2, 3, 4, 5]
        r = mean_ci_95(vals)
        assert r["n"] == 5 and abs(r["mean"] - 3.0) < 1e-12
        assert abs(r["std"] - math.sqrt(2.5)) < 1e-12
        assert abs(r["se"] - math.sqrt(2.5) / math.sqrt(5)) < 1e-12
        assert abs(r["t_critical"] - 2.776) < 1e-12
        assert abs(r["ci_half_width"] - 2.776 * math.sqrt(2.5 / 5)) < 1e-12
        assert r["ci_low"] < r["mean"] < r["ci_high"]
        same = mean_ci_95([0.4, 0.4, 0.4])
        assert same["ci_half_width"] < 1e-12, same["ci_half_width"]
        assert t_critical_95(1) == 12.706 and t_critical_95(4) == 2.776 and t_critical_95(100) == 1.96
        for bad in ([1.0], []):
            try:
                mean_ci_95(bad)
                raise AssertionError("expected ValueError")
            except ValueError:
                pass

    def test_welch_delta_ci():
        base = np.array([0.40, 0.41, 0.39, 0.42, 0.40])
        same = welch_delta_ci(base, base)
        assert abs(same["delta"]) < 1e-12 and not same["excludes_zero"]
        assert same["ci_low"] < 0 < same["ci_high"]
        treat = base + 0.5
        shifted = welch_delta_ci(treat, base)
        assert abs(shifted["delta"] - 0.5) < 1e-12
        # equal variances and equal n: Welch df = 2 * (n - 1) = 8
        assert abs(shifted["df"] - 8.0) < 1e-9
        assert abs(shifted["ci_half_width"] - 2.306 * math.sqrt(2 * (base.var(ddof=1) / 5))) < 1e-9
        assert shifted["excludes_zero"], "a 0.5 shift with se 0.0072 excludes zero"
        lo = [0.40, 0.40, 0.40, 0.40, 0.40]
        hi = [0.45, 0.45, 0.45, 0.45, 0.45]
        sig = welch_delta_ci(hi, lo)
        assert sig["excludes_zero"] and abs(sig["delta"] - 0.05) < 1e-12
        assert sig["ci_half_width"] < 1e-12, sig["ci_half_width"]

    def test_demo_deterministic_and_bounded():
        t0 = time.perf_counter()
        r1 = audit_demo(seed=0)
        r2 = audit_demo(seed=0)
        elapsed = time.perf_counter() - t0
        assert canonical_json(r1) == canonical_json(r2), "demo must be deterministic"
        assert elapsed < 15.0, f"demo too slow: {elapsed:.2f}s"
        assert r1["eval_set"]["rebuilt_fingerprint_matches"]
        assert r1["contamination"]["contaminated_items"] == 2, r1["contamination"]["flagged_ids"]
        assert r1["eval_set"]["coverage"]["pass"] and r1["eval_set"]["retention"]["pass"]
        roundtrip = json.loads(json.dumps(r1, ensure_ascii=False))
        assert roundtrip == r1, "report must be JSON round-trip safe"

    print("Month 11 evaluation-audit checks")
    check("fixed eval-set fingerprint is stable, order-insensitive, content-sensitive", test_fingerprint_stable_and_sensitive)
    check("domain slices and pass@k aggregate consistently", test_domain_slices_and_passk_report)
    check("coverage catches missing, thin, and unknown domains", test_coverage_checks)
    check("retention reports retained/removed/added items and hash change", test_retention_checks)
    check("n-gram contamination flags leaked items only", test_ngram_contamination)
    check("pass@k known values and argument validation", test_pass_at_k_known_values)
    check("pass@k equals exact combinatorial probability (unbiased)", test_pass_at_k_unbiased_identity)
    check("Cohen's kappa known values, symmetry, edge cases", test_cohen_kappa)
    check("grader labels deterministic; agreement/kappa consistent", test_grader_consistency)
    check("mean 95% CI uses sample std and t critical values", test_mean_ci)
    check("Welch delta CI formula and significance flag", test_welch_delta_ci)
    check("demo audit deterministic, JSON-safe, and fast (<15s)", test_demo_deterministic_and_bounded)
    if fails:
        print(f"\n{len(fails)} check(s) FAILED")
        return 1
    print(f"\nAll {12} checks PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Month 11 evaluation audit (synthetic demo + self-checks)")
    ap.add_argument("--check", action="store_true", help="run deterministic self-checks")
    ap.add_argument("--demo", action="store_true", help="build synthetic audit report (default)")
    ap.add_argument("--out", default=str(ART / "eval_audit_demo.json"), help="JSON report path")
    ap.add_argument("--seed", type=int, default=0, help="demo RNG seed")
    args = ap.parse_args()

    if args.check:
        return run_checks()

    report = audit_demo(seed=args.seed)
    print(format_report(report))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

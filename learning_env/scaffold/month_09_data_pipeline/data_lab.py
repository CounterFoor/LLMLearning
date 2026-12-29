"""Month 09 data lab: CS336 Assignment 4-lite filtering / dedup / downstream demo.

Run:
    python data_lab.py --check
    python data_lab.py --demo [--out path/to/summary.json]

Offline, deterministic, CPU/NumPy only.  The corpus is synthetic (see
``synthetic_web.py``); no Common Crawl download and no 430M training run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from downstream_lm import (
    contamination_rate,
    decontaminate,
    eval_ngrams,
    evaluate_downstream,
)
from minhash_lsh import minhash_dedup
from synthetic_web import (
    RawDoc,
    build_corpus,
    build_eval_docs,
)
from web_filters import (
    classify_quality,
    exact_line_dedup,
    extract_text,
    gopher_quality,
    harmful_score,
    identify_language,
    mask_pii,
    train_quality_classifier,
)

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"


def _family_counts(ids: list[str], raw_by_id: dict[str, RawDoc]) -> dict[str, int]:
    return dict(sorted(Counter(raw_by_id[i].family for i in ids).items()))


def run_pipeline(seed: int = 0, num_hashes: int = 128, bands: int = 16,
                 shingle_size: int = 5, threshold: float = 0.7,
                 classifier_model=None, classifier_report=None) -> dict:
    """Run the full A4-lite pipeline; return funnel, diagnostics and downstream."""
    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    raw_docs = build_corpus(seed)
    raw_by_id = {d.doc_id: d for d in raw_docs}
    eval_docs = build_eval_docs(seed)
    eval_texts = ["\n".join(e["paragraphs"]) for e in eval_docs]

    # Stage 0: raw HTML -> text
    t0 = time.perf_counter()
    docs: list[dict] = [
        {"doc_id": d.doc_id, "family": d.family, "text": extract_text(d.html), "html": d.html}
        for d in raw_docs
    ]
    raw_texts = [d["text"] for d in docs]
    timings["html_to_text"] = time.perf_counter() - t0
    funnel: list[dict] = [
        {"stage": "raw_html_docs", "in": len(docs), "out": len(docs), "removed": 0,
         "note": "synthetic web pages"},
        {"stage": "html_to_text", "in": len(docs), "out": len(docs), "removed": 0,
         "note": "tags/scripts/styles stripped, entities decoded"},
    ]

    def _log_stage(stage: str, before: list[dict], after: list[dict], t0_: float, note: str) -> None:
        kept_ids = {d["doc_id"] for d in after}
        removed_ids = [d["doc_id"] for d in before if d["doc_id"] not in kept_ids]
        funnel.append({
            "stage": stage, "in": len(before), "out": len(after),
            "removed": len(before) - len(after),
            "note": note,
            "removed_families": _family_counts(removed_ids, raw_by_id),
        })
        timings[stage] = time.perf_counter() - t0_

    # Stage 1: language identification
    t0 = time.perf_counter()
    lang_rows = []
    after_lang = []
    for d in docs:
        lang, conf = identify_language(d["text"])
        lang_rows.append({"doc_id": d["doc_id"], "lang": lang, "confidence": round(conf, 4)})
        if lang == "en" and conf >= 0.5:
            after_lang.append(d)
    _log_stage("language_id (en, conf>=0.5)", docs, after_lang, t0,
               "heuristic CJK ratio + stop-word score")
    docs = after_lang

    # Stage 2: harmful content
    t0 = time.perf_counter()
    after_harmful = []
    harmful_flagged = []
    for d in docs:
        hs = harmful_score(d["text"])
        if hs["harmful"]:
            harmful_flagged.append({"doc_id": d["doc_id"], **hs})
        else:
            after_harmful.append(d)
    _log_stage("harmful_keyword_filter", docs, after_harmful, t0,
               f"flagged {len(harmful_flagged)} docs (hits>=3)")
    docs = after_harmful

    # Stage 3: Gopher-style quality rules
    t0 = time.perf_counter()
    after_gopher = []
    gopher_reasons: Counter[str] = Counter()
    for d in docs:
        passed, reasons, _ = gopher_quality(d["text"])
        if passed:
            after_gopher.append(d)
        else:
            for r in reasons:
                gopher_reasons[r] += 1
    _log_stage("gopher_quality_rules", docs, after_gopher, t0,
               "words 50..100000, mean len 3..10, ellipsis<=30%, alpha>=80%, stopwords>=2")
    docs = after_gopher

    # Stage 4: PII masking (rewrites text, does not drop docs)
    t0 = time.perf_counter()
    pii_totals = {"email": 0, "phone": 0, "ip": 0}
    pii_docs = 0
    for d in docs:
        masked, counts = mask_pii(d["text"])
        if sum(counts.values()) > 0:
            pii_docs += 1
        for k in pii_totals:
            pii_totals[k] += counts[k]
        d["text"] = masked
    funnel.append({
        "stage": "pii_masking (spans masked)", "in": len(docs), "out": len(docs), "removed": 0,
        "note": f"email={pii_totals['email']}, phone={pii_totals['phone']}, ip={pii_totals['ip']} "
                f"in {pii_docs} docs",
    })
    timings["pii_masking"] = time.perf_counter() - t0

    # Stage 5: trainable quality classifier (hashed features + logistic regression)
    t0 = time.perf_counter()
    if classifier_model is None or classifier_report is None:
        classifier_model, classifier_report = train_quality_classifier()
    after_clf = []
    clf_removed_ids = []
    for d in docs:
        res = classify_quality(classifier_model, d["text"])
        d["quality_prob"] = round(res["prob_high"], 4)
        if res["label"] == "high-quality":
            after_clf.append(d)
        else:
            clf_removed_ids.append(d["doc_id"])
    _log_stage("quality_classifier", docs, after_clf, t0,
               f"hashed LR val_acc={classifier_report['val_acc']:.3f}")
    docs = after_clf

    # Stage 6: exact line dedup (corpus-wide, SHA-256 line keys)
    t0 = time.perf_counter()
    line_out, line_stats = exact_line_dedup([d["text"] for d in docs])
    after_line = [d for d, out in zip(docs, line_out) if out is not None]
    for d, out in zip(docs, line_out):
        if out is not None:
            d["text"] = out
    _log_stage("exact_line_dedup", docs, after_line, t0,
               f"removed {line_stats['line_occurrences_removed']} repeated line occurrences")
    docs = after_line

    # Stage 7: MinHash + LSH near-duplicate dedup
    t0 = time.perf_counter()
    pre_mh_docs = list(docs)
    mh = minhash_dedup([d["text"] for d in docs], num_hashes=num_hashes, bands=bands,
                       shingle_size=shingle_size, threshold=threshold, seed=0)
    after_mh = [docs[i] for i in mh.kept_indices]
    mh_removed_ids = [docs[i]["doc_id"] for i in mh.removed_indices]
    for p in mh.pairs:
        p["i_id"] = docs[p["i"]]["doc_id"]
        p["j_id"] = docs[p["j"]]["doc_id"]
    _log_stage("minhash_lsh_dedup", docs, after_mh, t0,
               f"K={num_hashes}, bands={bands}x rows={mh.rows}, 5-gram, J>={threshold}")
    docs = after_mh

    # Stage 8: decontamination against the fixed eval set (13-gram overlap)
    t0 = time.perf_counter()
    ev_set = eval_ngrams(eval_texts, 13)
    before_texts = [d["text"] for d in docs]
    kept_texts, decontam_removed = decontaminate(before_texts, eval_texts, 13)
    contam_before = contamination_rate(before_texts, eval_texts, 13)
    kept_ids_set = set(kept_texts)
    after_decontam = [d for d in docs if d["text"] in kept_ids_set]
    contam_after = contamination_rate(kept_texts, eval_texts, 13)
    _log_stage("decontamination (13-gram)", docs, after_decontam, t0,
               f"removed {len(decontam_removed)} leaked doc(s); rate {contam_before:.4f} -> {contam_after:.4f}")
    docs = after_decontam

    final_texts = [d["text"] for d in docs]
    funnel.append({
        "stage": "final_filtered", "in": len(raw_docs), "out": len(docs),
        "removed": len(raw_docs) - len(docs),
        "note": "clean, deduplicated, PII-masked, decontaminated",
    })

    # Downstream: tiny deterministic LM on raw (post HTML->text) vs filtered.
    # Also train on raw after removing eval-overlapping docs, so the
    # filter/dedup effect is not confounded by the planted eval leak.
    t0 = time.perf_counter()
    raw_decontam_texts, raw_decontam_removed = decontaminate(
        raw_texts, eval_texts, 13, min_matches=5, min_fraction=0.5
    )
    downstream = evaluate_downstream(raw_texts, final_texts, eval_texts, n=13,
                                     raw_decontaminated_docs=raw_decontam_texts)
    timings["downstream_lm"] = time.perf_counter() - t0
    total_runtime = time.perf_counter() - t_start

    dup_pairs = sorted(
        [p for p in mh.pairs if p["duplicate"]],
        key=lambda p: (-p["true_jaccard"], p["i_id"], p["j_id"]),
    )
    abs_errs = [abs(p["true_jaccard"] - p["est_jaccard"]) for p in mh.pairs]

    summary = {
        "lab": "month_09 CS336 A4-lite data lab",
        "seed": seed,
        "corpus": {
            "raw_docs": len(raw_docs),
            "families": dict(sorted(Counter(d.family for d in raw_docs).items())),
            "eval_docs": len(eval_texts),
            "eval_tokens_13gram_set": len(ev_set),
        },
        "funnel": funnel,
        "pii": {"spans": pii_totals, "docs_masked": pii_docs},
        "harmful": {
            "docs_flagged": len(harmful_flagged),
            "flagged": harmful_flagged,
        },
        "gopher": {"reason_counts": dict(sorted(gopher_reasons.items()))},
        "quality_classifier": {
            **classifier_report,
            "applied_removed": len(clf_removed_ids),
            "applied_removed_ids": clf_removed_ids,
        },
        "exact_line_dedup": line_stats,
        "minhash_lsh": {
            "params": {"num_hashes": num_hashes, "bands": bands, "rows": mh.rows,
                       "shingle_size": shingle_size, "threshold": threshold,
                       "similarity": "word 5-gram Jaccard (NFD lowercase normalized)"},
            "candidate_pairs": mh.num_candidate_pairs,
            "duplicate_pairs": len(dup_pairs),
            "clusters": [[pre_mh_docs[i]["doc_id"] for i in c] for c in mh.clusters],
            "docs_removed": len(mh.removed_indices),
            "removed_ids": mh_removed_ids,
            "duplicate_pairs_detail": dup_pairs,
            "mean_abs_estimate_error": round(sum(abs_errs) / max(1, len(abs_errs)), 4),
            "max_abs_estimate_error": round(max(abs_errs) if abs_errs else 0.0, 4),
        },
        "decontamination": {
            "removed": decontam_removed,
            "contamination_before": contam_before,
            "contamination_after": contam_after,
            "raw_decontam_removed": raw_decontam_removed,
        },
        "final_doc_ids": [d["doc_id"] for d in docs],
        "final_families": dict(sorted(Counter(d["family"] for d in docs).items())),
        "downstream": downstream,
        "timings_sec": {k: round(v, 4) for k, v in timings.items()},
        "total_runtime_sec": round(total_runtime, 4),
    }
    return summary


# ---------------------------------------------------------------------------
# Self-checks (--check)
# ---------------------------------------------------------------------------

_PIPE_CACHE: dict = {}


def _cached_pipeline() -> dict:
    if "summary" not in _PIPE_CACHE:
        model, report = train_quality_classifier()
        _PIPE_CACHE["model"] = model
        _PIPE_CACHE["summary"] = run_pipeline(classifier_model=model, classifier_report=report)
    return _PIPE_CACHE["summary"]


def check_corpus() -> None:
    raw1, raw2 = build_corpus(0), build_corpus(0)
    assert [d.html for d in raw1] == [d.html for d in raw2], "corpus is not deterministic"
    assert 60 <= len(raw1) <= 150, len(raw1)
    fam = Counter(d.family for d in raw1)
    expected = ["clean", "exact_dup", "near_dup", "non_en", "short", "ellipsis",
                "garbled", "boilerplate", "pii", "harmful", "eval_leak"]
    for f in expected:
        assert fam[f] > 0, f"missing planted family {f}"
    assert fam["clean"] == 48 and fam["exact_dup"] == 6 and fam["near_dup"] == 10, fam
    assert fam["pii"] == 6 and fam["harmful"] == 5, fam


def check_html_to_text() -> None:
    html = (
        "<html><head><style>.x{color:red}</style>"
        "<script>var secret=1; console.log('tracked');</script></head>"
        "<body><nav>Home &amp; Archive</nav>"
        "<p>Hello&nbsp;<b>world</b> &mdash; caf&eacute;.</p></body></html>"
    )
    text = extract_text(html)
    assert "secret" not in text and "color" not in text and "console" not in text, text
    assert "Home & Archive" in text, text
    assert "Hello world" in text and "café" in text, text
    assert "<" not in text and ">" not in text, text
    assert extract_text("<p>  a   b  </p>\n\n<p>c</p>") == "a b\nc"
    clean_html = build_corpus(0)[0].html
    clean_text = extract_text(clean_html)
    assert "analytics loaded" not in clean_text and "__tracker" not in clean_text
    assert "Copyright 2026 Example Research Archive. All rights reserved." in clean_text


def check_language_id() -> None:
    lang, conf = identify_language("The quick brown fox jumps over the lazy dog near the river.")
    assert lang == "en" and conf > 0.5, (lang, conf)
    lang_zh, conf_zh = identify_language("海洋环流在不同季节呈现出明显的变化，研究人员长期观测温度。")
    assert lang_zh == "zh" and 0.5 <= conf_zh <= 1.0, (lang_zh, conf_zh)
    fr = ("Les chercheurs observent les courants marins pendant l'été et notent la température "
          "de l'eau dans les ports.")
    l_fr, c_fr = identify_language(fr)
    assert l_fr == "fr" and c_fr >= 0.5, (l_fr, c_fr)
    es = ("Los pescadores de la costa organizan sus viajes según las mareas y los vientos "
          "que soplan desde el norte.")
    l_es, c_es = identify_language(es)
    assert l_es == "es" and c_es >= 0.5, (l_es, c_es)
    for d in build_corpus(0):
        text = extract_text(d.html)
        lang, conf = identify_language(text)
        if d.family == "non_en":
            assert lang == d.expected_lang and conf >= 0.5, (d.doc_id, lang, conf)
        else:
            assert lang == "en" and conf >= 0.5, (d.doc_id, lang, conf)
        assert 0.0 <= conf <= 1.0


def check_pii_masking() -> None:
    sample = (
        "Write to alice.johnson@example.org or support+privacy@example.com; "
        "call 415-555-0199 or (628) 555-0142; mirror at 203.0.113.42."
    )
    masked, counts = mask_pii(sample)
    assert counts == {"email": 2, "phone": 2, "ip": 1}, counts
    assert masked.count("|||EMAIL_ADDRESS|||") == 2
    assert masked.count("|||PHONE_NUMBER|||") == 2
    assert masked.count("|||IP_ADDRESS|||") == 1
    assert "alice" not in masked and "415-555-0199" not in masked and "203.0.113.42" not in masked
    benign = "Version 3.14159 shipped in 2026 after 12 months; ratio 1.2 stayed fine."
    _, benign_counts = mask_pii(benign)
    assert benign_counts == {"email": 0, "phone": 0, "ip": 0}, benign_counts
    for d in build_corpus(0):
        if d.family == "pii":
            _, c = mask_pii(extract_text(d.html))
            assert c == d.planted, (d.doc_id, c, d.planted)


def check_harmful_filter() -> None:
    hs = harmful_score("You are an idiot and stupid; I hate you, shut up.")
    assert hs["harmful"] and hs["hits"] >= 4, hs
    ok = harmful_score("The river flows past the quiet village and the old stone bridge.")
    assert not ok["harmful"] and ok["hits"] == 0, ok
    for d in build_corpus(0):
        hs = harmful_score(extract_text(d.html))
        if d.family == "harmful":
            assert hs["harmful"], (d.doc_id, hs)
        elif d.family == "clean":
            assert not hs["harmful"] and hs["hits"] == 0, (d.doc_id, hs)


def check_gopher_rules() -> None:
    by_fam: dict[str, list[str]] = {}
    for d in build_corpus(0):
        by_fam.setdefault(d.family, []).append(extract_text(d.html))
    for t in by_fam["clean"]:
        passed, reasons, _ = gopher_quality(t)
        assert passed, (reasons, t[:80])
    passed, reasons, _ = gopher_quality("The river runs past the old stone bridge near the quiet village today.")
    assert not passed and "word_count<50" in reasons, reasons
    for t in by_fam["short"]:
        passed, reasons, _ = gopher_quality(t)
        assert not passed and "word_count<50" in reasons, reasons
    for t in by_fam["ellipsis"]:
        passed, reasons, _ = gopher_quality(t)
        assert not passed and "ellipsis_lines>30%" in reasons, reasons
    for t in by_fam["garbled"]:
        passed, reasons, _ = gopher_quality(t)
        assert not passed and any(r.startswith("mean_word_length") or r.startswith("alpha_word_ratio")
                                  for r in reasons), reasons
    for t in by_fam["boilerplate"]:
        passed, reasons, _ = gopher_quality(t)
        assert passed, reasons  # boilerplate gets past Gopher; the classifier catches it


def check_quality_classifier() -> None:
    model, rep = train_quality_classifier()
    assert rep["val_acc"] >= 0.85 and rep["train_acc"] >= 0.85, rep
    clean_high = 0
    boiler_low = 0
    for d in build_corpus(0):
        if d.family == "clean":
            res = classify_quality(model, extract_text(d.html))
            assert 0.0 <= res["prob_high"] <= 1.0
            if res["label"] == "high-quality":
                clean_high += 1
        elif d.family == "boilerplate":
            res = classify_quality(model, extract_text(d.html))
            if res["label"] == "low-quality":
                boiler_low += 1
    assert clean_high >= 44, clean_high
    assert boiler_low == 5, boiler_low


def check_exact_line_dedup() -> None:
    docs = [
        "Shared header line\nUnique alpha line with enough characters",
        "Shared header line\nUnique beta line with enough characters",
        "Shared header line\nShared header line",
    ]
    out, stats = exact_line_dedup(docs)
    assert out[0] == "Unique alpha line with enough characters", out[0]
    assert out[1] == "Unique beta line with enough characters", out[1]
    assert out[2] is None and stats["docs_dropped"] == 1, (out[2], stats)
    assert stats["line_occurrences_removed"] == 4 and stats["lines_kept"] == 2, stats


def check_minhash_similarity() -> None:
    from minhash_lsh import compute_signatures, jaccard, jaccard_estimate, word_shingles

    texts = {d.doc_id: extract_text(d.html) for d in build_corpus(0)}
    base, near = texts["clean_002"], texts["near_dup_00"]
    s1, s2 = word_shingles(base, 5), word_shingles(near, 5)
    true_j = jaccard(s1, s2)
    assert true_j > 0.7, true_j
    sigs, _ = compute_signatures([base, near], num_hashes=128, shingle_size=5, seed=0)
    est = jaccard_estimate(sigs[0], sigs[1])
    assert abs(est - true_j) <= 0.15, (true_j, est)
    same, _ = compute_signatures(["alpha beta gamma delta epsilon zeta",
                                  "alpha beta gamma delta epsilon zeta"])
    assert jaccard_estimate(same[0], same[1]) == 1.0
    dis, _ = compute_signatures(["the river flows past the quiet village",
                                 "students read books in the library every morning"])
    assert jaccard_estimate(dis[0], dis[1]) < 0.3, jaccard_estimate(dis[0], dis[1])


def check_minhash_lsh_near_dups() -> None:
    s = _cached_pipeline()
    mh = s["minhash_lsh"]
    assert mh["docs_removed"] == 10, mh["docs_removed"]
    assert all(i.startswith("near_dup_") for i in mh["removed_ids"]), mh["removed_ids"]
    assert mh["duplicate_pairs"] >= 10, mh["duplicate_pairs"]
    for p in mh["duplicate_pairs_detail"]:
        assert p["duplicate"] and p["true_jaccard"] >= 0.7, p
    assert mh["max_abs_estimate_error"] <= 0.1, mh["max_abs_estimate_error"]


def check_contamination_detection() -> None:
    s = _cached_pipeline()
    dec = s["decontamination"]
    assert dec["contamination_before"] > 0.05, dec
    assert dec["contamination_after"] == 0.0, dec
    assert len(dec["removed"]) == 1, dec["removed"]
    ds = s["downstream"]
    assert ds["raw"]["contamination_rate"] > 0.05
    assert ds["filtered"]["contamination_rate"] == 0.0
    assert ds["raw_decontaminated"]["contamination_rate"] == 0.0
    train = "the quick brown fox jumps over the lazy dog " * 5
    eval_doc = ("completely unrelated evaluation text about something else entirely and "
                "several more words added here for length today")
    dirty = train[:80] + " " + eval_doc
    assert contamination_rate([train], [eval_doc], n=13) == 0.0
    assert contamination_rate([dirty], [eval_doc], n=13) > 0.0


def check_downstream_deterministic() -> None:
    s = _cached_pipeline()
    ds = s["downstream"]
    assert ds["filtered"]["loss_nats_per_token"] < ds["raw_decontaminated"]["loss_nats_per_token"], ds
    assert ds["raw"]["contamination_rate"] > 0.0
    assert 0.0 < ds["token_retention"] < 1.0
    assert ds["filtered"]["eval_tokens"] == ds["raw"]["eval_tokens"] > 0
    docs_a = ["the river runs past the old stone bridge near the quiet village " * 4]
    docs_b = ["the river runs past the old stone bridge near the quiet village today " * 4]
    ev = ["the river runs past the old stone bridge near the quiet village today"]
    r1 = evaluate_downstream(docs_a, docs_b, ev)
    r2 = evaluate_downstream(docs_a, docs_b, ev)
    assert r1 == r2, "downstream LM is not deterministic"
    assert r1["filtered"]["loss_nats_per_token"] < r1["raw"]["loss_nats_per_token"]


def check_summary_json_and_funnel() -> None:
    s = _cached_pipeline()
    blob = json.dumps(s, ensure_ascii=False)
    assert len(blob) > 500
    stage_removed = sum(r["removed"] for r in s["funnel"] if not r["stage"].startswith("final"))
    assert stage_removed == s["corpus"]["raw_docs"] - len(s["final_doc_ids"]) == 55, stage_removed
    assert s["funnel"][-1]["out"] == s["downstream"]["filtered"]["docs"] == len(s["final_doc_ids"])
    assert s["final_families"] == {"clean": 42, "pii": 6}, s["final_families"]
    assert s["pii"]["spans"] == {"email": 8, "phone": 7, "ip": 6}, s["pii"]


CHECKS = [
    ("corpus deterministic with planted families", check_corpus),
    ("HTML -> text strips scripts/styles and decodes entities", check_html_to_text),
    ("language ID: en/zh/fr/es + confidence", check_language_id),
    ("PII masking: emails, phones, IPv4 + counts", check_pii_masking),
    ("harmful keyword filter", check_harmful_filter),
    ("Gopher-style quality rules", check_gopher_rules),
    ("quality classifier train/val accuracy and held-out docs", check_quality_classifier),
    ("exact line dedup", check_exact_line_dedup),
    ("MinHash Jaccard estimate vs true Jaccard", check_minhash_similarity),
    ("MinHash + LSH catches all planted near-duplicates", check_minhash_lsh_near_dups),
    ("eval contamination detection and decontamination", check_contamination_detection),
    ("downstream LM deterministic and filtered beats decontaminated raw", check_downstream_deterministic),
    ("summary JSON serializable; funnel accounts for all removals", check_summary_json_and_funnel),
]


def run_checks() -> int:
    print("Month 09 CS336 A4-lite data lab self-check")
    passed = 0
    for name, fn in CHECKS:
        try:
            fn()
            print(f"  [PASS] {name}")
            passed += 1
        except Exception as exc:  # noqa: BLE001
            print(f"  [FAIL] {name}: {exc}")
            return 1
    print(f"\nAll checks PASS ({passed}/{len(CHECKS)})")
    return 0


# ---------------------------------------------------------------------------
# Demo (--demo)
# ---------------------------------------------------------------------------

def _print_table(headers: list[str], rows: list[list[str]], aligns: list[str]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    def fmt(cells: list) -> str:
        out = []
        for i, cell in enumerate(cells):
            s = str(cell)
            out.append(s.rjust(widths[i]) if aligns[i] == "r" else s.ljust(widths[i]))
        return "  ".join(out)
    print(fmt(headers))
    print("  ".join("-" * w for w in widths))
    for row in rows:
        print(fmt(row))


def _print_demo(s: dict, out_path: Path, wall: float) -> None:
    print("=== Month 09 data lab (CS336 A4-lite) funnel ===")
    rows = []
    for r in s["funnel"]:
        rows.append([r["stage"], r["in"], r["out"], r["removed"], r.get("note", "")])
    _print_table(["Stage", "Docs in", "Docs out", "Removed", "Note"], rows,
                 ["l", "r", "r", "r", "l"])
    pii = s["pii"]["spans"]
    print(f"\nPII masked spans: email={pii['email']} phone={pii['phone']} ip={pii['ip']} "
          f"in {s['pii']['docs_masked']} docs")
    q = s["quality_classifier"]
    print(f"Quality classifier: train_acc={q['train_acc']:.3f} val_acc={q['val_acc']:.3f} "
          f"(n_train={q['n_train']}, n_val={q['n_val']}, dim={q['feature_dim']}); "
          f"applied on corpus -> removed {q['applied_removed']} docs")
    line = s["exact_line_dedup"]
    print(f"Exact line dedup: removed {line['line_occurrences_removed']} repeated line occurrences, "
          f"dropped {line['docs_dropped']} docs")
    mh = s["minhash_lsh"]
    p = mh["params"]
    print(f"MinHash+LSH: K={p['num_hashes']} hashes, {p['bands']} bands x {p['rows']} rows, "
          f"{p['shingle_size']}-gram shingles, J>={p['threshold']}; "
          f"candidates={mh['candidate_pairs']}, duplicate pairs={mh['duplicate_pairs']}, "
          f"docs removed={mh['docs_removed']}, "
          f"mean|est-true J|={mh['mean_abs_estimate_error']:.4f} "
          f"(max {mh['max_abs_estimate_error']:.4f})")
    dec = s["decontamination"]
    print(f"Decontamination (13-gram): removed {len(dec['removed'])} doc; "
          f"contamination {dec['contamination_before']:.4f} -> {dec['contamination_after']:.4f}")

    print("\n=== Downstream: tiny interpolated trigram LM (word tokens, float64) ===")
    ds = s["downstream"]
    rows = []
    arms = [("raw (with leak)", ds["raw"]),
            ("raw decontaminated", ds.get("raw_decontaminated")),
            ("filtered", ds["filtered"])]
    for name, a in arms:
        if a is None:
            continue
        retained = "" if name.startswith("raw (") else f"{a['tokens'] / max(1, ds['raw']['tokens']):.3f}"
        rows.append([name, a["docs"], a["tokens"], retained,
                     f"{a['loss_nats_per_token']:.4f}", f"{a['perplexity']:.2f}",
                     f"{a['contamination_rate']:.4f}"])
    _print_table(["Arm", "Docs", "Tokens", "Retained", "Val loss", "PPL", "Contam."],
                 rows, ["l", "r", "r", "r", "r", "r", "r"])
    print(f"Eval docs={ds['eval_docs']}; filtered - raw_decontaminated loss delta "
          f"= {ds.get('loss_delta_raw_decontaminated_minus_filtered', 0.0):+.4f} nats/token; "
          f"raw leakage advantage (raw - filtered) = {ds['loss_delta_raw_minus_filtered']:+.4f}")
    print(f"\nwall runtime = {wall:.3f}s (pipeline {s['total_runtime_sec']:.3f}s); "
          f"timings: {json.dumps(s['timings_sec'])}")
    print(f"wrote {out_path}")


def build_demo(out_path: Path, seed: int = 0, num_hashes: int = 128, bands: int = 16,
               shingle_size: int = 5, threshold: float = 0.7) -> dict:
    t0 = time.perf_counter()
    summary = run_pipeline(seed=seed, num_hashes=num_hashes, bands=bands,
                           shingle_size=shingle_size, threshold=threshold)
    wall = time.perf_counter() - t0
    summary["demo_wall_sec"] = round(wall, 4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _print_demo(summary, out_path, wall)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Month 09 CS336 A4-lite data lab")
    ap.add_argument("--check", action="store_true", help="run deterministic self-checks")
    ap.add_argument("--demo", action="store_true", help="run funnel demo and write summary JSON")
    ap.add_argument("--out", default=str(ART / "data_lab_summary.json"),
                    help="summary JSON path for --demo (use a temp path to avoid artifacts/)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-hashes", type=int, default=128)
    ap.add_argument("--bands", type=int, default=16)
    ap.add_argument("--shingle-size", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=0.7)
    args = ap.parse_args(argv)
    if not args.check and not args.demo:
        ap.print_help()
        return 0
    rc = 0
    if args.check:
        rc = run_checks()
        if rc != 0:
            return rc
    if args.demo:
        build_demo(Path(args.out), seed=args.seed, num_hashes=args.num_hashes, bands=args.bands,
                   shingle_size=args.shingle_size, threshold=args.threshold)
    return rc


if __name__ == "__main__":
    sys.exit(main())

"""P4 inference lab milestone tracker and scoreboard.

Levels
------
L1 self-check : every check in selfcheck.py passes
L2 quant      : 6-bit pack roundtrip + int8 / int4 / 6-bit error budgets pass
L3 spec decode: greedy exact match + acceptance rate on the tiny GPT recorded
L4 bench      : cache speedup, KV-quant compression, GQA/MQA memory reduction
                and prefix-cache reuse savings recorded

Usage:
    python milestones.py
    python milestones.py --quick
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

import bench
import prefix_cache
import quant
import selfcheck
import speculative


def quant_summary(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((16, 64)).astype(np.float32)
    codes = rng.integers(0, 64, size=(8, 64), dtype=np.uint8)
    packed = quant.pack6(codes)
    roundtrip = bool(np.array_equal(quant.unpack6(packed).astype(np.uint8), codes))
    e8 = quant.quant_error(x, quant.dequantize_int8(quant.int8_per_token(x)))
    e4 = quant.quant_error(x, quant.dequantize_int4_group(quant.quantize_int4_group(x, 16)))
    e6 = quant.quant_error(x, quant.dequantize_6bit(quant.quantize_6bit(x, 16)))
    ok = bool(roundtrip and e8["rel_l2"] < 0.01 and e4["rel_l2"] < 0.10 and e6["rel_l2"] < 0.03)
    return {
        "pass": ok,
        "roundtrip": roundtrip,
        "int8_rel_l2": e8["rel_l2"],
        "int4_rel_l2": e4["rel_l2"],
        "sixbit_rel_l2": e6["rel_l2"],
    }


def spec_summary(steps: int = 120) -> dict:
    markov = speculative.run_markov_greedy_check(noise=0.5)
    rej = speculative.run_rejection_check()
    tiny = speculative.measure_tiny_speculative(steps=steps, seed=0, max_new_tokens=24, k=4)
    ok = bool(
        markov["exact_match"]
        and tiny["exact_match"]
        and markov["acceptance_rate"] > 0.0
        and rej["analytic_max_err"] < 1e-12
        and rej["empirical_tv"] < 0.03
    )
    return {
        "pass": ok,
        "greedy_exact": bool(markov["exact_match"] and tiny["exact_match"]),
        "tiny_acceptance": tiny["acceptance_rate"],
        "tiny_tokens_per_target_call": tiny["tokens_per_target_call"],
        "tiny_target_calls": tiny["target_calls"],
        "tiny_baseline_calls": tiny["baseline_target_calls"],
        "rejection_tv": rej["empirical_tv"],
        "rejection_analytic_err": rej["analytic_max_err"],
    }


def prefix_summary() -> dict:
    res = prefix_cache.simulate_prefix_reuse(prefix_cache.demo_prompts())
    alloc = prefix_cache.simulate_paged_allocation(prefix_cache.DEMO_LENGTHS)
    ok = bool(
        res["reused_tokens"] == 121
        and res["total_prompt_tokens"] == 171
        and alloc["paged_frag_ratio"] < alloc["naive_frag_ratio"]
    )
    return {
        "pass": ok,
        "prefill_savings": res["prefill_savings"],
        "reused_tokens": res["reused_tokens"],
        "total_prompt_tokens": res["total_prompt_tokens"],
        "naive_frag_ratio": alloc["naive_frag_ratio"],
        "paged_frag_ratio": alloc["paged_frag_ratio"],
    }


def bench_summary(repeats: int = 2) -> dict:
    res = bench.run_bench(repeats=repeats, verbose=False)
    gqa_cut = next(r["vs_mha"] for r in res["cache_rows"] if r["name"] == "GQA")
    mqa_cut = next(r["vs_mha"] for r in res["cache_rows"] if r["name"] == "MQA")
    int8_cut = next(r["vs_fp16"] for r in res["quant_cache_rows"] if r["name"].startswith("int8"))
    six_cut = next(r["vs_fp16"] for r in res["quant_cache_rows"] if r["name"].startswith("6-bit"))
    d8 = res["quant_logit_diff"]["int8"]["max_abs"]
    d6 = res["quant_logit_diff"]["6bit"]["max_abs"]
    ok = bool(
        res["exact_match"]
        and np.isfinite(d8) and np.isfinite(d6)
        and gqa_cut > 1.5 and int8_cut > 1.5 and six_cut > 2.0
    )
    return {
        "pass": ok,
        "exact_match": res["exact_match"],
        "cache_speedup": res["cache_speedup"],
        "prefill_tok_s": res["prefill"]["tokens_per_s"],
        "with_cache_tok_s": res["with_cache"]["tokens_per_s"],
        "no_cache_tok_s": res["no_cache"]["tokens_per_s"],
        "gqa_cut": gqa_cut,
        "mqa_cut": mqa_cut,
        "int8_cut": int8_cut,
        "sixbit_cut": six_cut,
        "int8_max_diff": d8,
        "sixbit_max_diff": d6,
        "device": res["device"],
    }


def _next_challenge(levels: dict) -> str:
    if not levels["L1"]:
        return "run `python selfcheck.py`, fix the failing check, re-run until 12/12 PASS."
    if not levels["L2"]:
        return "quant error budget missing: check symmetric scales/clipping for int8, int4 and 6-bit."
    if not levels["L3"]:
        return "get greedy verification to match target greedy exactly on both Markov and tiny GPT."
    if not levels["L4"]:
        return "record bench numbers (`python bench.py`) and prefix reuse (`python prefix_cache.py --demo`)."
    return ("sweep one knob and write 5 lines in workspace/projects/p4_inference_lab/: "
            "group_size 16 vs 64, draft K 2 vs 8, or block_size 8 vs 16; report bytes, "
            "logit diff and acceptance rate.")


def format_report(levels: dict, stats: dict, next_challenge: str | None = None) -> str:
    """Build the scoreboard string (no emojis)."""
    def mark(ok: bool) -> str:
        return "[x]" if ok else "[ ]"

    lines = ["P4 inference lab scoreboard (Month 06 mini-project)"]
    l1 = stats.get("l1", {})
    lines.append(
        f"  {mark(levels['L1'])} L1 self-check ....... "
        f"{l1.get('passed', 0)}/{l1.get('total', 0)} checks PASS"
    )
    q = stats.get("l2", {})
    lines.append(
        f"  {mark(levels['L2'])} L2 quant ............ "
        f"int8 rel_l2={q.get('int8_rel_l2', float('nan')):.4f} | "
        f"int4 rel_l2={q.get('int4_rel_l2', float('nan')):.4f} | "
        f"6-bit rel_l2={q.get('sixbit_rel_l2', float('nan')):.4f} | "
        f"pack roundtrip {'PASS' if q.get('roundtrip') else 'FAIL'}"
    )
    s = stats.get("l3", {})
    lines.append(
        f"  {mark(levels['L3'])} L3 spec decode ...... "
        f"greedy exact {'PASS' if s.get('greedy_exact') else 'FAIL'} | "
        f"tiny accept={s.get('tiny_acceptance', float('nan')):.3f} | "
        f"{s.get('tiny_tokens_per_target_call', float('nan')):.2f} tokens/target call "
        f"({s.get('tiny_target_calls', '?')} vs {s.get('tiny_baseline_calls', '?')} calls) | "
        f"rejection TV={s.get('rejection_tv', float('nan')):.4f}"
    )
    b = stats.get("l4_bench", {})
    p = stats.get("l4_prefix", {})
    lines.append(
        f"  {mark(levels['L4'])} L4 bench + prefix ... "
        f"cache speedup={b.get('cache_speedup', float('nan')):.2f}x | "
        f"GQA {b.get('gqa_cut', float('nan')):.2f}x | "
        f"int8 {b.get('int8_cut', float('nan')):.2f}x vs fp16 | "
        f"6-bit {b.get('sixbit_cut', float('nan')):.2f}x vs fp16 | "
        f"prefix reuse={p.get('prefill_savings', float('nan')) * 100:.1f}%"
    )
    if b:
        lines.append(
            f"     bench detail: device={b.get('device')} prefill={b.get('prefill_tok_s', 0):.0f} tok/s | "
            f"decode+Kv={b.get('with_cache_tok_s', 0):.1f} tok/s | "
            f"decode no-cache={b.get('no_cache_tok_s', 0):.1f} tok/s | "
            f"int8 max|dlogit|={b.get('int8_max_diff', 0):.4f} | "
            f"6-bit max|dlogit|={b.get('sixbit_max_diff', 0):.4f}"
        )
    if p:
        lines.append(
            f"     prefix detail: reused {p.get('reused_tokens', 0)}/"
            f"{p.get('total_prompt_tokens', 0)} prompt tokens | "
            f"paged frag={p.get('paged_frag_ratio', 0) * 100:.1f}% vs naive "
            f"{p.get('naive_frag_ratio', 0) * 100:.1f}%"
        )
    achieved = sum(1 for v in levels.values() if v)
    lines.append(f"  levels achieved: {achieved}/{len(levels)}")
    challenge = next_challenge if next_challenge is not None else _next_challenge(levels)
    lines.append(f"  Next challenge: {challenge}")
    return "\n".join(lines)


def evaluate(verbose_checks: bool = False, repeats: int = 2) -> tuple[dict, dict]:
    passed, failures = selfcheck.run_checks(verbose=verbose_checks)
    total = len(selfcheck.CHECKS)
    l1 = {"passed": passed, "total": total, "pass": len(failures) == 0}
    l2 = quant_summary()
    l3 = spec_summary()
    l4_bench = bench_summary(repeats=repeats)
    l4_prefix = prefix_summary()
    levels = {
        "L1": bool(l1["pass"]),
        "L2": bool(l2["pass"]),
        "L3": bool(l3["pass"]),
        "L4": bool(l4_bench["pass"] and l4_prefix["pass"]),
    }
    stats = {"l1": l1, "l2": l2, "l3": l3, "l4_bench": l4_bench, "l4_prefix": l4_prefix}
    return levels, stats


def main() -> int:
    ap = argparse.ArgumentParser(description="P4 inference lab milestone scoreboard")
    ap.add_argument("--quick", action="store_true", help="fewer timing repeats")
    ap.add_argument("--verbose-checks", action="store_true", help="print every selfcheck line")
    args = ap.parse_args()
    levels, stats = evaluate(verbose_checks=args.verbose_checks, repeats=1 if args.quick else 2)
    print(format_report(levels, stats))
    return 0 if levels["L1"] else 1


if __name__ == "__main__":
    sys.exit(main())

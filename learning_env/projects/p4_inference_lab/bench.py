"""P4 inference lab benchmark: prefill vs decode, KV-cache speedup, cache bytes.

Measures, with a tiny GPT (TinyGPT, float32, device auto mps > cuda > cpu):
1. prefill tokens/s and decode tokens/s with and without KV cache
2. cache bytes for MHA / GQA / MQA and for fp16 / int8 / 6-bit / int4 storage
3. effect of int8 and 6-bit KV quantization on the next-token logits

Wall-clock numbers are device-dependent (CPU timing is noisy, MPS kernel launch
overhead dominates tiny models). Exact-match and bytes numbers are deterministic.
"""
from __future__ import annotations

import argparse
import time

import torch

import quant
from tiny_gpt import (
    TinyConfig,
    TinyGPT,
    device_auto,
    generate_greedy,
    kv_cache_bytes_formula,
    sync_device,
)

BENCH_CFG = TinyConfig(vocab_size=64, n_layer=4, n_head=4, n_kv_head=2,
                       n_embd=192, block_size=512)
PROMPT_LEN = 128
NEW_TOKENS = 32
QUANT_GROUP = 16
SEED = 0


def _median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


@torch.no_grad()
def time_prefill(model, prompt, repeats: int = 5, device=None):
    device = prompt.device if device is None else device
    model(prompt, use_cache=True)  # warmup
    times = []
    for _ in range(repeats):
        sync_device(device)
        t0 = time.perf_counter()
        model(prompt, use_cache=True)
        sync_device(device)
        times.append(time.perf_counter() - t0)
    sec = _median(times)
    n = prompt.shape[1]
    return {"seconds": sec, "tokens": n, "tokens_per_s": n / max(sec, 1e-9)}


@torch.no_grad()
def time_generate(model, prompt, new_tokens: int, use_cache: bool, repeats: int = 3, device=None):
    device = prompt.device if device is None else device
    generate_greedy(model, prompt, 2, use_cache=use_cache)  # warmup
    times = []
    out = None
    for _ in range(repeats):
        sync_device(device)
        t0 = time.perf_counter()
        out = generate_greedy(model, prompt, new_tokens, use_cache=use_cache)
        sync_device(device)
        times.append(time.perf_counter() - t0)
    sec = _median(times)
    return {
        "seconds": sec,
        "tokens": new_tokens,
        "tokens_per_s": new_tokens / max(sec, 1e-9),
        "output": out,
    }


def cache_bytes_table(cfg: TinyConfig, batch: int, seq_len: int, dtype_bytes: int = 2):
    """MHA / GQA / MQA cache bytes for the same config (only n_kv_head differs)."""
    mha = kv_cache_bytes_formula(cfg, batch, seq_len, dtype_bytes, n_kv_head=cfg.n_head)
    rows = []
    for name, n_kv in (("MHA", cfg.n_head), ("GQA", cfg.n_kv_head), ("MQA", 1)):
        b = kv_cache_bytes_formula(cfg, batch, seq_len, dtype_bytes, n_kv_head=n_kv)
        rows.append({
            "name": name,
            "n_kv_head": n_kv,
            "bytes": b,
            "vs_mha": mha / b,
        })
    return rows


def quantized_cache_bytes(cfg: TinyConfig, batch: int, seq_len: int, group_size: int = QUANT_GROUP):
    """Storage bytes for the same GQA cache under different numeric formats."""
    n_elem = 2 * batch * seq_len * cfg.n_layer * cfg.n_kv_head * cfg.head_dim
    n_rows = 2 * batch * seq_len * cfg.n_layer * cfg.n_kv_head  # int8 per-token scale rows
    fp32 = n_elem * 4
    fp16 = kv_cache_bytes_formula(cfg, batch, seq_len, 2)
    rows = [
        {"name": "fp32", "bytes": fp32, "note": "no quant (compute dtype)"},
        {"name": "fp16", "bytes": fp16, "note": "2 bytes/elem"},
        {"name": "int8 per-token (fp32 scale)",
         "bytes": quant.int8_storage_bytes(n_elem, n_rows, 4),
         "note": f"1 B/elem + {n_rows} scales"},
        {"name": f"6-bit group-{group_size} (fp16 scale)",
         "bytes": quant.sixbit_storage_bytes(n_elem, n_elem // group_size, 2),
         "note": f"0.75 B/elem + scales"},
    ]
    if n_elem % group_size == 0:
        rows.append({
            "name": f"int4 group-{group_size} (fp16 scale)",
            "bytes": quant.int4_storage_bytes(n_elem, group_size, 2),
            "note": f"0.5 B/elem + scales",
        })
    for r in rows:
        r["vs_fp32"] = fp32 / r["bytes"]
        r["vs_fp16"] = fp16 / r["bytes"]
    return n_elem, rows


@torch.no_grad()
def quantized_cache_logit_diff(model, prompt, group_size: int = QUANT_GROUP):
    """Quantize the prefilled KV cache, run one decode step, compare logits."""
    device = prompt.device
    logits0, cache = model(prompt, use_cache=True)
    next_token = logits0[:, -1].argmax(dim=-1, keepdim=True)
    base_logits, _ = model(next_token, past_kv=cache, use_cache=False)

    results = {}
    for kind in ("int8", "6bit", "int4"):
        qcache = []
        for k, v in cache:
            if kind == "int8":
                kq = quant.dequantize_int8(quant.int8_per_token(k))
                vq = quant.dequantize_int8(quant.int8_per_token(v))
            elif kind == "6bit":
                kq = quant.dequantize_6bit(
                    quant.quantize_6bit(k, group_size=group_size, scale_dtype="float16"))
                vq = quant.dequantize_6bit(
                    quant.quantize_6bit(v, group_size=group_size, scale_dtype="float16"))
            else:
                kq = quant.dequantize_int4_group(
                    quant.quantize_int4_group(k, group_size=group_size, scale_dtype="float16"))
                vq = quant.dequantize_int4_group(
                    quant.quantize_int4_group(v, group_size=group_size, scale_dtype="float16"))
            qcache.append((kq.to(device), vq.to(device)))
        qlogits, _ = model(next_token, past_kv=qcache, use_cache=False)
        diff = (qlogits - base_logits).abs()
        results[kind] = {
            "max_abs": float(diff.max().item()),
            "mean_abs": float(diff.mean().item()),
            "same_argmax": bool(torch.equal(qlogits.argmax(dim=-1), base_logits.argmax(dim=-1))),
        }
    return results


def run_bench(device=None, repeats: int = 3, verbose: bool = True) -> dict:
    device = device_auto() if device is None else device
    torch.manual_seed(SEED)
    cfg = BENCH_CFG
    model = TinyGPT(cfg).to(device).eval()
    gen = torch.Generator(device="cpu").manual_seed(1234)
    prompt = torch.randint(0, cfg.vocab_size, (1, PROMPT_LEN), generator=gen).to(device)

    prefill = time_prefill(model, prompt, repeats=max(5, repeats), device=device)
    with_cache = time_generate(model, prompt, NEW_TOKENS, use_cache=True, repeats=repeats, device=device)
    no_cache = time_generate(model, prompt, NEW_TOKENS, use_cache=False, repeats=repeats, device=device)
    exact = bool(torch.equal(with_cache["output"], no_cache["output"]))
    speedup = no_cache["seconds"] / max(with_cache["seconds"], 1e-9)

    total_len = PROMPT_LEN + NEW_TOKENS
    cache_rows = cache_bytes_table(cfg, batch=1, seq_len=total_len, dtype_bytes=2)
    n_elem, q_rows = quantized_cache_bytes(cfg, batch=1, seq_len=total_len, group_size=QUANT_GROUP)
    qdiff = quantized_cache_logit_diff(model, prompt, group_size=QUANT_GROUP)

    res = {
        "device": str(device),
        "torch": torch.__version__,
        "params": model.num_params(),
        "cfg": cfg,
        "prompt_len": PROMPT_LEN,
        "new_tokens": NEW_TOKENS,
        "total_len": total_len,
        "prefill": prefill,
        "with_cache": with_cache,
        "no_cache": no_cache,
        "exact_match": exact,
        "cache_speedup": speedup,
        "cache_rows": cache_rows,
        "quant_elements": n_elem,
        "quant_cache_rows": q_rows,
        "quant_logit_diff": qdiff,
    }

    if verbose:
        _print_report(res)
    return res


def _print_report(res: dict) -> None:
    cfg = res["cfg"]
    print(f"P4 inference lab benchmark (device={res['device']}, torch={res['torch']}, dtype=float32)")
    print(f"model: TinyGPT L={cfg.n_layer} n_head={cfg.n_head} n_kv_head={cfg.n_kv_head} "
          f"head_dim={cfg.head_dim} d_model={cfg.n_embd} vocab={cfg.vocab_size} "
          f"params={res['params']:,}")
    print(f"prompt={res['prompt_len']} tokens, generate={res['new_tokens']} tokens\n")

    pre, wc, nc = res["prefill"], res["with_cache"], res["no_cache"]
    print("[1] prefill vs decode (median wall clock; device-dependent)")
    print(f"  prefill          {pre['tokens']:>3} tok : {pre['seconds'] * 1e3:8.2f} ms "
          f"-> {pre['tokens_per_s']:9.1f} tok/s")
    print(f"  decode +KV cache {wc['tokens']:>3} tok : {wc['seconds'] * 1e3:8.2f} ms "
          f"-> {wc['tokens_per_s']:9.1f} tok/s")
    print(f"  decode no cache  {nc['tokens']:>3} tok : {nc['seconds'] * 1e3:8.2f} ms "
          f"-> {nc['tokens_per_s']:9.1f} tok/s")
    print(f"  greedy tokens with cache == without cache : {'PASS' if res['exact_match'] else 'FAIL'}")
    print(f"  cache speedup (total wall time) : {res['cache_speedup']:.2f}x")

    print(f"\n[2] KV cache bytes (T={res['total_len']} tokens, batch=1, fp16 storage)")
    for r in res["cache_rows"]:
        print(f"  {r['name']:<5} n_kv={r['n_kv_head']} : {r['bytes']:>9,} B "
              f"({r['bytes'] / 1024:7.1f} KiB)  vs MHA {r['vs_mha']:.2f}x")

    print(f"\n  quantized GQA cache (elements={res['quant_elements']:,}, group={QUANT_GROUP}):")
    for r in res["quant_cache_rows"]:
        print(f"  {r['name']:<31}: {r['bytes']:>9,} B  "
              f"{r['vs_fp32']:5.2f}x vs fp32 | {r['vs_fp16']:5.2f}x vs fp16")

    print("\n[3] quantized KV cache effect on next-token logits")
    for kind, label in (("int8", "int8 per-token"), ("6bit", f"6-bit group-{QUANT_GROUP}"),
                        ("int4", f"int4 group-{QUANT_GROUP}")):
        d = res["quant_logit_diff"][kind]
        print(f"  {label:<18}: max|dlogit|={d['max_abs']:.4f}  "
              f"mean|dlogit|={d['mean_abs']:.4f}  argmax same: {'PASS' if d['same_argmax'] else 'DIFF'}")

    gqa_cut = next(r["vs_mha"] for r in res["cache_rows"] if r["name"] == "GQA")
    int8_cut = next(r["vs_fp16"] for r in res["quant_cache_rows"] if r["name"].startswith("int8"))
    six_cut = next(r["vs_fp16"] for r in res["quant_cache_rows"] if r["name"].startswith("6-bit"))
    print(f"\nBADGES: exact-match {'PASS' if res['exact_match'] else 'FAIL'} | "
          f"cache speedup {res['cache_speedup']:.2f}x | GQA {gqa_cut:.2f}x smaller | "
          f"int8 {int8_cut:.2f}x vs fp16 | 6-bit {six_cut:.2f}x vs fp16")


def main() -> int:
    ap = argparse.ArgumentParser(description="P4 inference lab benchmark")
    ap.add_argument("--device", default=None, help="cpu | cuda | mps (default: auto)")
    ap.add_argument("--repeats", type=int, default=3, help="timing repeats (median reported)")
    args = ap.parse_args()
    device = torch.device(args.device) if args.device else None
    run_bench(device=device, repeats=args.repeats, verbose=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

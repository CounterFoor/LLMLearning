"""P1 benchmark: KV-cache accounting table + cached vs uncached decode throughput.

Part 1  Exact cache arithmetic for MHA / GQA / MQA / MLA (Llama-3-8B-like and
        DeepSeek-V2 teaching configs), mirroring Month 03 demo.py numbers.
Part 2  Tiny GPT decode throughput: cached vs no-cache, MHA vs GQA vs MQA.
        Timing is lenient (median of several runs, fixed seed and prompt) and
        reported with the device name; absolute numbers are device-dependent.

Run:
    python bench.py
    python bench.py --device cpu --repeats 5
"""
from __future__ import annotations

import argparse
import statistics
import time

import torch

from data import CharDataset
from milestones import format_report
from mla_lab import MODEL_CONFIGS, cache_accounting, kv_cache_bytes
from model import GPT, ModelConfig, cached_decode_logits, device_label, pick_device

GIB = 1024 ** 3
TINY = dict(n_layer=2, n_head=4, n_embd=64)
VARIANTS = (("MHA", 4), ("GQA", 2), ("MQA", 1))


# --------------------------------------------------------------------------- #
# Part 1: cache accounting
# --------------------------------------------------------------------------- #
def print_cache_table() -> dict:
    print("P1 bench | Part 1: KV cache accounting (batch=1, fp16, 2 bytes)")
    header = (
        f"{'config':30s} {'L':>3s} {'heads':>5s} {'kv':>3s} {'dk':>4s} "
        f"{'elem/layer':>10s} {'elem/token':>10s} {'B/token':>9s} {'KiB/token':>10s} "
        f"{'8K GiB':>8s} {'32K GiB':>8s}"
    )
    print(header)
    print("-" * len(header))
    for name, cfg in MODEL_CONFIGS.items():
        acc = cache_accounting(dtype_bytes=2, **cfg)
        kv_str = "-" if acc["kind"] == "mla" else str(cfg["n_kv_heads"])
        g8 = kv_cache_bytes(1, 8192, cfg, 2) / GIB
        g32 = kv_cache_bytes(1, 32768, cfg, 2) / GIB
        print(
            f"{name:30s} {cfg['n_layers']:3d} {cfg['n_heads']:5d} {kv_str:>3s} "
            f"{cfg['head_dim']:4d} {acc['per_layer_elements']:10d} "
            f"{acc['per_token_elements']:10d} {acc['per_token_bytes']:9d} "
            f"{acc['per_token_bytes'] / 1024:10.1f} {g8:8.3f} {g32:8.2f}"
        )

    mha = kv_cache_bytes(1, 8192, MODEL_CONFIGS["MHA  (8B-style)"], 2)
    gqa = kv_cache_bytes(1, 8192, MODEL_CONFIGS["GQA  (Llama-3-8B)"], 2)
    mqa = kv_cache_bytes(1, 8192, MODEL_CONFIGS["MQA  (8B-style)"], 2)
    mla_cfg = MODEL_CONFIGS["MLA  (DeepSeek-V2 teaching)"]
    mla_acc = cache_accounting(dtype_bytes=2, **mla_cfg)
    mla_mha_layer = 2 * mla_cfg["n_heads"] * mla_cfg["head_dim"]
    print("\nRatios (same 32 layers / 32 query heads / head_dim 128):")
    print(f"  MHA / GQA = {mha / gqa:.1f}x    MHA / MQA = {mha / mqa:.1f}x")
    print(
        f"  MLA teaching config: {mla_acc['per_layer_elements']} elements/token/layer "
        f"(d_c=512 + d_rope=64) = {mla_mha_layer} / {mla_acc['per_layer_elements']} "
        f"= {mla_mha_layer / mla_acc['per_layer_elements']:.1f}x smaller than a "
        f"128-head x 128-dim MHA layer"
    )
    print(
        "  DeepSeek-V2 (arXiv:2405.04434): 512-d latent + 64-d decoupled RoPE = 576 "
        "elements/token/layer; 93.3% KV cache reduction vs DeepSeek 67B "
        "(60 layers above is illustrative, not an official count)."
    )

    print("\nTiny model used in Part 2 (n_layer=2, n_head=4, head_dim=16, float32):")
    for label, kv in VARIANTS:
        acc = cache_accounting(n_layers=2, n_heads=4, n_kv_heads=kv, head_dim=16, dtype_bytes=4)
        print(
            f"  {label} (kv={kv}): {acc['per_layer_elements']:3d} elem/layer, "
            f"{acc['per_token_elements']:3d} elem/token, {acc['per_token_bytes']:4d} B/token"
        )
    return {"mha_8k": mha, "gqa_8k": gqa, "mqa_8k": mqa, "mla_acc": mla_acc}


# --------------------------------------------------------------------------- #
# Part 2: decode throughput
# --------------------------------------------------------------------------- #
def run_decode_bench(device: torch.device, prompt_len: int, new_tokens: int, repeats: int):
    dataset = CharDataset(n_sentences=3000, seed=0)
    prompt, _ = dataset.get_batch(1, prompt_len, split="train", device=device)
    entries = []
    for label, kv in VARIANTS:
        torch.manual_seed(0)
        cfg = ModelConfig(
            vocab_size=dataset.vocab_size,
            n_kv_head=kv,
            block_size=max(512, prompt_len + new_tokens),
            **TINY,
        )
        model = GPT(cfg).to(device).eval()
        acc = cache_accounting(
            n_layers=cfg.n_layer, n_heads=cfg.n_head, n_kv_heads=kv,
            head_dim=cfg.head_dim, dtype_bytes=4,
        )
        entries.append(
            {"label": label, "kv": kv, "model": model, "params": model.num_params(),
             "cache_bytes": acc["per_token_bytes"], "times": {True: [], False: []}}
        )

    # Correctness: greedy tokens with cache must equal no-cache tokens.
    for e in entries:
        with torch.no_grad():
            a = e["model"].generate(prompt, new_tokens, use_cache=True)
            b = e["model"].generate(prompt, new_tokens, use_cache=False)
        e["tokens_equal"] = bool(torch.equal(a, b))

    # Warmup, then interleaved repeats so CPU drift affects all variants alike.
    with torch.no_grad():
        for e in entries:
            for use_cache in (True, False):
                e["model"].generate(prompt, new_tokens, use_cache=use_cache)
        for _ in range(repeats):
            for e in entries:
                for use_cache in (True, False):
                    t0 = time.perf_counter()
                    e["model"].generate(prompt, new_tokens, use_cache=use_cache)
                    e["times"][use_cache].append(time.perf_counter() - t0)
    return entries


def main() -> int:
    ap = argparse.ArgumentParser(description="P1 cache accounting + decode benchmark")
    ap.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    ap.add_argument("--prompt_len", type=int, default=128)
    ap.add_argument("--new_tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    device = pick_device(args.device)
    dev = device_label(device)

    stats = print_cache_table()
    print()
    print(
        f"P1 bench | Part 2: tiny GPT decode throughput "
        f"(device={dev}, float32, batch=1, prompt={args.prompt_len}, "
        f"new_tokens={args.new_tokens}, median of {args.repeats} runs)"
    )
    entries = run_decode_bench(device, args.prompt_len, args.new_tokens, args.repeats)

    header = (
        f"{'variant':10s} {'params':>8s} {'cache B/tok':>11s} "
        f"{'no-cache ms/tok':>15s} {'cached ms/tok':>13s} {'speedup':>8s} {'greedy equal':>12s}"
    )
    print(header)
    print("-" * len(header))
    speedups = []
    for e in entries:
        no_cache = statistics.median(e["times"][False]) / args.new_tokens * 1000
        cached = statistics.median(e["times"][True]) / args.new_tokens * 1000
        speedup = no_cache / cached if cached > 0 else float("nan")
        speedups.append(speedup)
        print(
            f"{e['label'] + ' (kv=' + str(e['kv']) + ')':10s} {e['params']:8,d} "
            f"{e['cache_bytes']:11d} {no_cache:15.2f} {cached:13.2f} "
            f"{speedup:7.2f}x {'yes' if e['tokens_equal'] else 'NO':>12s}"
        )

    # L2 check: cached decode logits == full-sequence logits for every variant.
    max_diff = 0.0
    for e in entries:
        torch.manual_seed(1)
        idx = torch.randint(0, e["model"].cfg.vocab_size, (2, 24), device=device)
        with torch.no_grad():
            full, _ = e["model"](idx)
        cached_logits = cached_decode_logits(e["model"], idx, prefill_len=8, chunk=1)
        max_diff = max(max_diff, float((full - cached_logits).abs().max()))

    gqa_ratio = stats["mha_8k"] / stats["gqa_8k"]
    mqa_ratio = stats["mha_8k"] / stats["mqa_8k"]
    median_speedup = statistics.median(speedups)
    l1 = all(e["tokens_equal"] for e in entries)
    l2 = max_diff < 1e-5
    l3 = abs(gqa_ratio - 4.0) < 1e-9 and abs(mqa_ratio - 32.0) < 1e-9 and median_speedup >= 1.25

    print("\nKey numbers:")
    print(f"  cache reduction:  GQA {gqa_ratio:.1f}x  MQA {mqa_ratio:.1f}x  "
          f"(8B-style, 32 layers / 32 query heads / head_dim 128, fp16)")
    print(f"  MLA teaching:     {stats['mla_acc']['per_layer_elements']} elements/token/layer, "
          f"{stats['mla_acc']['per_token_bytes']} bytes/token (60 layers, fp16)")
    print(f"  cached decode:    median speedup {median_speedup:.2f}x on {dev} "
          f"(tiny model; MHA {speedups[0]:.2f}x, GQA {speedups[1]:.2f}x, MQA {speedups[2]:.2f}x)")
    print(f"  max |logit diff| cached vs full: {max_diff:.2e}")

    levels = {"L1": l1, "L2": l2, "L3": l3, "L4": False}
    details = {
        "L1": f"{dev}",
        "L2": f"max|diff|={max_diff:.1e}",
        "L3": f"GQA cache {gqa_ratio:.1f}x smaller, decode {median_speedup:.2f}x faster on {dev}",
    }
    print()
    print(format_report(levels, details))
    return 0 if (l1 and l2 and l3) else 1


if __name__ == "__main__":
    raise SystemExit(main())

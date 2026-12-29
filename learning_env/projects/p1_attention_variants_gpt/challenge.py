"""P1 leaderboard-style, budget-capped challenges (CS336-inspired extra practice).

Two modes, both calibrated on this repo's CPU with generous thresholds and
deterministic seeds / corpora (wall-clock step counts and timings still vary
with machine load, which is why thresholds are lenient):

  train   Budget-capped smoke training. Trains the P1 GQA smoke GPT until the
          wall-clock budget is spent (or the planned cosine schedule ends),
          tracking the best validation cross-entropy (CE) along the way and
          comparing it with the uniform-random baseline ln(V) = 3.135.
          Medals (val CE, lower is better): bronze <= 0.75, silver <= 0.45,
          gold <= 0.33.

  decode  Cached vs uncached decode throughput on the tiny GPT (MHA/GQA/MQA,
          same setup as bench.py Part 2). Reports cached/uncached ms/token,
          tokens/sec and speedup (paired per-repeat median). Medals on the
          median cached speedup (higher is better): bronze >= 1.20x,
          silver >= 1.45x, gold >= 1.70x. Cached-vs-uncached greedy tokens
          must match exactly or the run is rejected.

Commands:
    python challenge.py                          # train mode, 45 s budget
    python challenge.py --seconds 15             # shorter training budget
    python challenge.py --mode decode            # decode mode, 30 s budget
    python challenge.py --mode decode --seconds 15 --repeats 4

Results update ``workspace/projects/p1_attention_variants_gpt/challenge_leaderboard.json``
(personal best per mode + last run + run count). Default total runtime is
about 50 s for train (45 s budget) and about 35 s for decode (30 s budget).
Exit code 0 on a completed run, 1 on invalid input or cache-equivalence failure.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from data import CharDataset
from model import GPT, ModelConfig, device_label, pick_device
from train import cosine_lr, eval_loss

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
WORKSPACE_DIR = REPO_ROOT / "workspace" / "projects" / "p1_attention_variants_gpt"
DEFAULT_LEADERBOARD = WORKSPACE_DIR / "challenge_leaderboard.json"

# Smoke preset (mirrors train.py PRESETS["smoke"]).
SMOKE = dict(
    n_layer=2, n_head=4, n_kv_head=2, n_embd=64, block_size=64,
    batch_size=16, lr=3e-3, weight_decay=0.01,
)
DEFAULT_TRAIN_SECONDS = 45.0
DEFAULT_DECODE_SECONDS = 30.0
CALIB_STEPS = 5

# (medal, threshold) in descending quality order.
TRAIN_MEDALS = (("gold", 0.33), ("silver", 0.45), ("bronze", 0.75))
DECODE_MEDALS = (("gold", 1.70), ("silver", 1.45), ("bronze", 1.20))

# Decode setup (mirrors bench.py Part 2).
TINY = dict(n_layer=2, n_head=4, n_embd=64)
VARIANTS = (("MHA", 4), ("GQA", 2), ("MQA", 1))


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _medal_train(val_ce: float) -> str:
    for name, threshold in TRAIN_MEDALS:
        if val_ce <= threshold:
            return name
    return "none"


def _medal_decode(speedup: float) -> str:
    for name, threshold in DECODE_MEDALS:
        if speedup >= threshold:
            return name
    return "none"


def load_leaderboard(path: Path) -> dict:
    data: dict = {}
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, ValueError):
            data = {}
    data.setdefault("schema", 1)
    return data


def save_leaderboard(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


# --------------------------------------------------------------------------- #
# (a) Budget-capped training challenge
# --------------------------------------------------------------------------- #
def run_train_challenge(args, device: torch.device, leaderboard_path: Path) -> int:
    budget = float(args.seconds if args.seconds is not None else DEFAULT_TRAIN_SECONDS)
    if budget <= 0:
        print("[FAIL] --seconds must be > 0")
        return 1
    dev = device_label(device)
    torch.manual_seed(args.seed)

    dataset = CharDataset(n_sentences=3000, seed=0)
    cfg = ModelConfig(
        vocab_size=dataset.vocab_size,
        n_layer=SMOKE["n_layer"],
        n_head=SMOKE["n_head"],
        n_kv_head=SMOKE["n_kv_head"],
        n_embd=SMOKE["n_embd"],
        block_size=SMOKE["block_size"],
    )
    model = GPT(cfg).to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=SMOKE["lr"],
        betas=(0.9, 0.95),
        weight_decay=SMOKE["weight_decay"],
    )
    random_baseline = math.log(cfg.vocab_size)

    print("P1 challenge | mode=train (budget-capped smoke training)")
    print(f"  device={dev} seed={args.seed} budget={budget:.1f}s preset=smoke")
    print(
        f"  config: n_layer={cfg.n_layer} n_embd={cfg.n_embd} n_head={cfg.n_head} "
        f"n_kv_head={cfg.n_kv_head} ({cfg.attn_kind}) block_size={cfg.block_size} "
        f"batch={SMOKE['batch_size']} lr={SMOKE['lr']:.1e}"
    )
    print(
        f"  random baseline: ln(V) = ln({cfg.vocab_size}) = {random_baseline:.4f} "
        f"(uniform prediction)"
    )

    val_start = eval_loss(model, dataset, cfg.block_size, device)
    print(f"  val CE before training: {val_start:.4f}")

    peak_lr = SMOKE["lr"]
    min_lr = peak_lr * 0.1
    reserve = min(0.3, budget * 0.05)  # leave room for final eval
    model.train()

    t0 = time.perf_counter()
    # Calibration: a few warmup-schedule steps both train the model and
    # estimate ms/step so the cosine schedule can be sized to the budget.
    for s in range(CALIB_STEPS):
        lr = peak_lr * (s + 1) / 20.0
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = dataset.get_batch(SMOKE["batch_size"], cfg.block_size, split="train", device=device)
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    calib_elapsed = time.perf_counter() - t0
    est_step = max(calib_elapsed / CALIB_STEPS, 1e-6)
    target_steps = max(CALIB_STEPS, int((budget - reserve) / est_step))
    warmup = min(20, max(2, target_steps // 10))
    print(
        f"  calibration: {CALIB_STEPS} steps in {calib_elapsed:.2f}s "
        f"({est_step * 1000:.1f} ms/step) -> planned steps={target_steps}, warmup={warmup}"
    )

    checkpoints: list[tuple[int, float]] = []
    best_val = float("inf")
    eval_fracs = (0.25, 0.5, 0.75, 1.0)
    ei = 0
    step = CALIB_STEPS
    stopped_by = "schedule"

    def next_eval_step() -> int:
        if ei >= len(eval_fracs):
            return target_steps + 1
        return min(target_steps, max(CALIB_STEPS, int(round(target_steps * eval_fracs[ei]))))

    while step < target_steps:
        if time.perf_counter() - t0 >= budget - reserve:
            stopped_by = "wall-clock"
            break
        lr = cosine_lr(step, warmup, target_steps, peak_lr, min_lr)
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = dataset.get_batch(SMOKE["batch_size"], cfg.block_size, split="train", device=device)
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        while step >= next_eval_step():
            val = eval_loss(model, dataset, cfg.block_size, device)
            checkpoints.append((step, val))
            best_val = min(best_val, val)
            print(f"  step {step:4d}/{target_steps} | val CE {val:.4f} | {time.perf_counter() - t0:.1f}s")
            ei += 1
        if ei >= len(eval_fracs):
            break

    train_elapsed = time.perf_counter() - t0
    final_val = eval_loss(model, dataset, cfg.block_size, device)
    best_val = min(best_val, final_val)
    steps_per_s = step / max(train_elapsed, 1e-9)

    print(
        f"  trained {step} steps in {train_elapsed:.1f}s "
        f"({steps_per_s:.1f} steps/s, stop={stopped_by})"
    )
    print(f"  val CE: start {val_start:.4f} -> final {final_val:.4f}, best {best_val:.4f}")
    print(f"  best checkpoints: " + ", ".join(f"step {s}: {v:.4f}" for s, v in checkpoints))
    print("\nMedal thresholds (val CE, lower is better; random baseline = "
          f"{random_baseline:.4f}):")
    print(
        "  " + "   ".join(
            f"{name} <= {thr:.2f}" for name, thr in reversed(TRAIN_MEDALS)
        )
    )
    medal = _medal_train(best_val)
    if medal == "none":
        print(f"Result: NO MEDAL (best val CE {best_val:.4f})")
    else:
        thr = dict(TRAIN_MEDALS)[medal]
        print(f"Result: {medal.upper()} (best val CE {best_val:.4f} <= {thr:.2f})")

    # Greedy sample (cached) so the run is concrete; ~32 tokens is cheap.
    prompt_ids = torch.tensor(
        [dataset.tokenizer.encode("the red ")], dtype=torch.long, device=device
    )
    n_new = min(32, cfg.block_size - prompt_ids.shape[1])
    with torch.no_grad():
        cached = model.generate(prompt_ids, n_new, use_cache=True)
    sample = dataset.tokenizer.decode(cached[0].tolist()).replace("\n", " / ")

    ts = _utc_now()
    data = load_leaderboard(leaderboard_path)
    train_entry = data.get("train") if isinstance(data.get("train"), dict) else {}
    prev_best = train_entry.get("personal_best") if isinstance(train_entry.get("personal_best"), dict) else {}
    prev_ce = prev_best.get("val_ce_best") if prev_best else None
    is_pb = prev_ce is None or best_val < float(prev_ce) - 1e-9
    if is_pb:
        print(
            f"Personal best: {best_val:.4f} "
            f"({'first record' if prev_ce is None else f'improved from {float(prev_ce):.4f}'}) [NEW PB]"
        )
        train_entry["personal_best"] = {
            "val_ce_best": round(best_val, 4),
            "steps": step,
            "seconds_budget": budget,
            "device": dev,
            "timestamp_utc": ts,
        }
    else:
        print(f"Personal best: {float(prev_ce):.4f} (this run {best_val:.4f}, no new PB)")
    runs = int(train_entry.get("runs", 0)) + 1
    train_entry["runs"] = runs
    train_entry["last"] = {
        "val_ce_best": round(best_val, 4),
        "val_ce_final": round(final_val, 4),
        "val_ce_start": round(val_start, 4),
        "steps": step,
        "planned_steps": target_steps,
        "seconds_budget": budget,
        "elapsed_train_s": round(train_elapsed, 3),
        "steps_per_s": round(steps_per_s, 2),
        "medal": medal,
        "random_baseline": round(random_baseline, 4),
        "device": dev,
        "seed": args.seed,
        "sample": sample,
        "timestamp_utc": ts,
    }
    data["schema"] = 1
    data["updated_utc"] = ts
    data["device"] = dev
    data["train"] = train_entry
    save_leaderboard(leaderboard_path, data)
    print(f"Sample (greedy cached, {n_new} tokens): {sample!r}")
    print(f"Leaderboard: {leaderboard_path}")
    return 0


# --------------------------------------------------------------------------- #
# (b) Cached vs uncached decode speed challenge
# --------------------------------------------------------------------------- #
def run_decode_challenge(args, device: torch.device, leaderboard_path: Path) -> int:
    budget = float(args.seconds if args.seconds is not None else DEFAULT_DECODE_SECONDS)
    if budget <= 0:
        print("[FAIL] --seconds must be > 0")
        return 1
    if args.prompt_len < 1 or args.new_tokens < 1 or args.repeats < 1:
        print("[FAIL] --prompt_len, --new_tokens and --repeats must be >= 1")
        return 1
    dev = device_label(device)
    max_repeats = int(args.repeats)
    t_start = time.perf_counter()

    dataset = CharDataset(n_sentences=3000, seed=0)
    prompt, _ = dataset.get_batch(1, args.prompt_len, split="train", device=device)
    entries = []
    for label, kv in VARIANTS:
        torch.manual_seed(args.seed)
        cfg = ModelConfig(
            vocab_size=dataset.vocab_size,
            n_kv_head=kv,
            block_size=max(512, args.prompt_len + args.new_tokens),
            **TINY,
        )
        model = GPT(cfg).to(device).eval()
        entries.append({
            "label": label,
            "kv": kv,
            "model": model,
            "cached_times": [],
            "uncached_times": [],
            "ratios": [],
        })

    print("P1 challenge | mode=decode (cached vs uncached decode throughput)")
    print(
        f"  device={dev} budget={budget:.1f}s prompt_len={args.prompt_len} "
        f"new_tokens={args.new_tokens} max_repeats={max_repeats} float32 batch=1"
    )

    # Correctness gate: greedy tokens with cache == without cache.
    check_tokens = min(args.new_tokens, 24)
    with torch.no_grad():
        for e in entries:
            a = e["model"].generate(prompt, check_tokens, use_cache=True)
            b = e["model"].generate(prompt, check_tokens, use_cache=False)
            if not torch.equal(a, b):
                print(
                    f"[FAIL] cached vs uncached greedy tokens differ for {e['label']} "
                    f"({check_tokens} tokens); refusing to score."
                )
                return 1
    print(f"  correctness: cached == uncached greedy tokens for all variants ({check_tokens} tokens)")

    # Short warmup (fewer tokens) to prime kernels/buffers.
    warm_tokens = min(args.new_tokens, 16)
    with torch.no_grad():
        for e in entries:
            for use_cache in (True, False):
                e["model"].generate(prompt, warm_tokens, use_cache=use_cache)

    # Interleaved repeats so machine drift affects cached and uncached alike.
    repeats = 0
    with torch.no_grad():
        while repeats < max_repeats:
            if repeats >= 1 and (time.perf_counter() - t_start) >= budget:
                break
            for e in entries:
                times = {}
                for use_cache in (True, False):
                    t0 = time.perf_counter()
                    e["model"].generate(prompt, args.new_tokens, use_cache=use_cache)
                    times[use_cache] = max(time.perf_counter() - t0, 1e-9)
                e["cached_times"].append(times[True])
                e["uncached_times"].append(times[False])
                e["ratios"].append(times[False] / times[True])
            repeats += 1

    elapsed = time.perf_counter() - t_start
    header = (
        f"{'variant':12s} {'cached ms/tok':>13s} {'uncached ms/tok':>15s} "
        f"{'cached tok/s':>12s} {'uncached tok/s':>14s} {'speedup':>8s}"
    )
    print()
    print(header)
    print("-" * len(header))
    variant_rows = {}
    speedups = []
    cached_tps_list = []
    uncached_tps_list = []
    for e in entries:
        c_med = statistics.median(e["cached_times"])
        u_med = statistics.median(e["uncached_times"])
        speedup = statistics.median(e["ratios"])
        c_tps = args.new_tokens / c_med
        u_tps = args.new_tokens / u_med
        speedups.append(speedup)
        cached_tps_list.append(c_tps)
        uncached_tps_list.append(u_tps)
        variant_rows[e["label"]] = {
            "kv_heads": e["kv"],
            "cached_ms_per_tok": round(c_med / args.new_tokens * 1000, 3),
            "uncached_ms_per_tok": round(u_med / args.new_tokens * 1000, 3),
            "cached_tok_per_s": round(c_tps, 1),
            "uncached_tok_per_s": round(u_tps, 1),
            "speedup": round(speedup, 3),
        }
        print(
            f"{e['label'] + ' (kv=' + str(e['kv']) + ')':12s} "
            f"{c_med / args.new_tokens * 1000:13.2f} {u_med / args.new_tokens * 1000:15.2f} "
            f"{c_tps:12.1f} {u_tps:14.1f} {speedup:7.2f}x"
        )
    median_speedup = statistics.median(speedups)
    cached_tps = statistics.median(cached_tps_list)
    uncached_tps = statistics.median(uncached_tps_list)
    print(
        f"\nmedian across variants: speedup {median_speedup:.2f}x, cached {cached_tps:.1f} tok/s, "
        f"uncached {uncached_tps:.1f} tok/s ({repeats} repeat(s), {elapsed:.1f}s wall)"
    )
    print("\nMedal thresholds (median cached speedup vs uncached, higher is better):")
    print(
        "  " + "   ".join(
            f"{name} >= {thr:.2f}x" for name, thr in reversed(DECODE_MEDALS)
        )
    )
    medal = _medal_decode(median_speedup)
    if medal == "none":
        print(f"Result: NO MEDAL (median speedup {median_speedup:.2f}x)")
    else:
        thr = dict(DECODE_MEDALS)[medal]
        print(f"Result: {medal.upper()} (median speedup {median_speedup:.2f}x >= {thr:.2f}x)")
    print("Note: tok/s is absolute and device-dependent; speedup is the medal metric.")

    ts = _utc_now()
    data = load_leaderboard(leaderboard_path)
    dec_entry = data.get("decode") if isinstance(data.get("decode"), dict) else {}
    prev_best = dec_entry.get("personal_best") if isinstance(dec_entry.get("personal_best"), dict) else {}
    prev_speed = prev_best.get("median_speedup") if prev_best else None
    is_pb = prev_speed is None or median_speedup > float(prev_speed) + 1e-9
    if is_pb:
        print(
            f"Personal best: {median_speedup:.2f}x "
            f"({'first record' if prev_speed is None else f'improved from {float(prev_speed):.2f}x'}) [NEW PB]"
        )
        dec_entry["personal_best"] = {
            "median_speedup": round(median_speedup, 3),
            "cached_tok_per_s": round(cached_tps, 1),
            "uncached_tok_per_s": round(uncached_tps, 1),
            "prompt_len": args.prompt_len,
            "new_tokens": args.new_tokens,
            "device": dev,
            "timestamp_utc": ts,
        }
    else:
        print(f"Personal best: {float(prev_speed):.2f}x (this run {median_speedup:.2f}x, no new PB)")
    runs = int(dec_entry.get("runs", 0)) + 1
    dec_entry["runs"] = runs
    dec_entry["last"] = {
        "median_speedup": round(median_speedup, 3),
        "cached_tok_per_s": round(cached_tps, 1),
        "uncached_tok_per_s": round(uncached_tps, 1),
        "variants": variant_rows,
        "prompt_len": args.prompt_len,
        "new_tokens": args.new_tokens,
        "repeats": repeats,
        "seconds_budget": budget,
        "elapsed_s": round(elapsed, 3),
        "medal": medal,
        "device": dev,
        "seed": args.seed,
        "timestamp_utc": ts,
    }
    data["schema"] = 1
    data["updated_utc"] = ts
    data["device"] = dev
    data["decode"] = dec_entry
    save_leaderboard(leaderboard_path, data)
    print(f"Leaderboard: {leaderboard_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="P1 budget-capped training / decode-speed challenges")
    ap.add_argument("--mode", choices=["train", "decode"], default="train")
    ap.add_argument(
        "--seconds", type=float, default=None,
        help=f"wall-clock budget (default: {DEFAULT_TRAIN_SECONDS:.0f} train, {DEFAULT_DECODE_SECONDS:.0f} decode)",
    )
    ap.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt_len", type=int, default=128, help="decode mode prompt length")
    ap.add_argument("--new_tokens", type=int, default=128, help="decode mode tokens generated per call")
    ap.add_argument("--repeats", type=int, default=5, help="decode mode max timed repeats")
    ap.add_argument("--leaderboard", default=None, help="override leaderboard JSON path")
    args = ap.parse_args()

    device = pick_device(args.device)
    leaderboard_path = Path(args.leaderboard).expanduser().resolve() if args.leaderboard else DEFAULT_LEADERBOARD
    if args.mode == "train":
        return run_train_challenge(args, device, leaderboard_path)
    return run_decode_challenge(args, device, leaderboard_path)


if __name__ == "__main__":
    raise SystemExit(main())

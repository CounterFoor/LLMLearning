"""Train a character-level GPT from scratch (P0 nanoGPT bridge).

Examples (run from the repo root or from this folder):
    python train.py                          # smoke preset, CPU, well under 60 s
    python train.py --steps 200 --seed 1
    python train.py --device cpu             # auto | mps | cuda | cpu
    python train.py --data path/to/text.txt  # train on any local UTF-8 text
    python train.py --preset mac             # larger config for a 48GB Apple Silicon Mac
    python train.py --challenge overfit      # L4 challenge: overfit one fixed batch
    python train.py --ablation "lr 3e-3 -> 1e-3: val 0.83 -> 0.79"  # L4 alternative

Outputs (in --out, default ./artifacts):
    model.pt       checkpoint: weights, config, tokenizer chars, lexicon, metrics
    progress.json  metrics + milestone report (L1-L4)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import deque
from dataclasses import asdict

import numpy as np
import torch

import milestones
from data import Corpus, build_corpus, encode_corpus, get_batch
from model import GPT, GPTConfig, pick_device

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")

# smoke: must finish in well under ~60-90 s on a laptop CPU and reach L2/L3.
# mac:   larger config for a 48 GB unified-memory Apple Silicon Mac (MPS);
#        float32 params+grads+AdamW states are ~0.2 GB, peak memory well under 8 GB.
PRESETS = {
    "smoke": {
        "model": dict(
            n_layer=3, n_head=4, n_embd=96, block_size=64,
            dropout=0.0, bias=False, tie_weights=True,
        ),
        "train": dict(
            steps=450, batch_size=24, lr=3e-3, min_lr=3e-4, warmup=40,
            weight_decay=0.05, grad_clip=1.0,
            log_every=25, eval_every=25, eval_batches=12,
        ),
        "corpus_chars": 60000,
        "prompt": "the ",
        "sample_tokens": 200,
        "sample_temperature": 0.8,
        "sample_top_k": 20,
    },
    "mac": {
        "model": dict(
            n_layer=6, n_head=6, n_embd=384, block_size=256,
            dropout=0.1, bias=False, tie_weights=True,
        ),
        "train": dict(
            steps=3000, batch_size=32, lr=1e-3, min_lr=1e-4, warmup=100,
            weight_decay=0.05, grad_clip=1.0,
            log_every=50, eval_every=100, eval_batches=16,
        ),
        "corpus_chars": 400000,
        "prompt": "the ",
        "sample_tokens": 300,
        "sample_temperature": 0.8,
        "sample_top_k": 20,
    },
}


def lr_at(step: int, steps: int, warmup: int, peak: float, floor: float) -> float:
    """Linear warmup then cosine decay to floor."""
    if warmup > 0 and step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    progress = min(1.0, max(0.0, progress))
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))


def evaluate_loss(model: GPT, batches: list[tuple[torch.Tensor, torch.Tensor]]) -> float:
    """Mean cross-entropy over a fixed list of held-out batches."""
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x, y in batches:
            _, loss = model(x, y)
            total += float(loss)
    model.train()
    return total / max(1, len(batches))


def generate_text(
    model: GPT,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    device: torch.device,
    seed: int,
) -> str:
    """Seeded sample; restores the CPU RNG state so training stays deterministic."""
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [tokenizer.stoi.get("\n", 0)]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    cpu_state = torch.get_rng_state()
    try:
        torch.manual_seed(seed)
        out = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
    finally:
        torch.set_rng_state(cpu_state)
    return tokenizer.decode(out[0].tolist())


def _read_json(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _selfcheck_passed(out_dir: str) -> bool:
    for path in (os.path.join(out_dir, "selfcheck.json"), os.path.join(ART, "selfcheck.json")):
        payload = _read_json(path)
        if isinstance(payload, dict) and payload.get("passed") is True:
            return True
    return False


def _overfit_loss(out_dir: str):
    payload = _read_json(os.path.join(out_dir, "challenge_overfit.json"))
    if isinstance(payload, dict):
        try:
            value = float(payload.get("overfit_loss"))
            if math.isfinite(value):
                return value
        except (TypeError, ValueError):
            return None
    return None


def run_overfit_challenge(args, preset: dict, corpus: Corpus, train_data: np.ndarray, device, out_dir: str) -> int:
    """L4 path A: train a fresh preset model on ONE fixed batch and get loss < 0.10."""
    torch.manual_seed(args.seed)
    cfg = GPTConfig(vocab_size=corpus.tokenizer.vocab_size, **preset["model"])
    model = GPT(cfg).to(device)
    seq_len = min(cfg.block_size, 64)
    rng = np.random.default_rng(args.seed + 5)
    x, y = get_batch(train_data, args.overfit_batch_size, seq_len, rng, device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.overfit_lr, betas=(0.9, 0.95), weight_decay=0.0)

    print(f"\n=== L4 challenge: single-batch overfit ===")
    print(f"preset={args.preset} params={model.num_params():,} batch={args.overfit_batch_size} "
          f"seq={seq_len} steps={args.overfit_steps} lr={args.overfit_lr:.1e} device={device}")
    t0 = time.time()
    losses: list[float] = []
    model.train()
    for step in range(args.overfit_steps):
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if step % 25 == 0 or step == args.overfit_steps - 1:
            print(f"step {step + 1:4d}/{args.overfit_steps} loss={losses[-1]:.4f} elapsed={time.time() - t0:.1f}s")

    final = losses[-1]
    passed = math.isfinite(final) and final < milestones.L4_OVERFIT_LOSS
    elapsed = time.time() - t0
    payload = {
        "overfit_loss": final,
        "passed": passed,
        "threshold": milestones.L4_OVERFIT_LOSS,
        "steps": args.overfit_steps,
        "batch_size": args.overfit_batch_size,
        "seq_len": seq_len,
        "lr": args.overfit_lr,
        "preset": args.preset,
        "params": model.num_params(),
        "wall_time_s": elapsed,
    }
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "challenge_overfit.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    if passed:
        print(f"[MILESTONE] L4 achieved: single-batch overfit loss {final:.4f} < "
              f"{milestones.L4_OVERFIT_LOSS:.2f} in {elapsed:.1f}s")
        print("再运行 `python train.py` 查看完整计分板（L4 会保持已解锁）。")
    else:
        print(f"[INFO] overfit loss {final:.4f} >= {milestones.L4_OVERFIT_LOSS:.2f}，还没到 L4。"
              "试试增大 --overfit-steps 或 --overfit-lr。")
    print(f"saved: {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P0 nanoGPT bridge trainer")
    ap.add_argument("--preset", default="smoke", choices=sorted(PRESETS))
    ap.add_argument("--steps", type=int, default=None, help="override preset steps")
    ap.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=None, help="optional local UTF-8 text file")
    ap.add_argument("--out", default=ART, help="output directory (default: ./artifacts)")
    ap.add_argument("--lr", type=float, default=None, help="override peak learning rate")
    ap.add_argument("--ablation", default=None,
                    help="record a one-line controlled hyperparameter experiment (L4 path B)")
    ap.add_argument("--challenge", default=None, choices=["overfit"],
                    help="run an L4 challenge instead of normal training")
    ap.add_argument("--overfit-steps", type=int, default=200)
    ap.add_argument("--overfit-lr", type=float, default=3e-3)
    ap.add_argument("--overfit-batch-size", type=int, default=8)
    args = ap.parse_args(argv)

    try:
        device = pick_device(args.device)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None

    preset = PRESETS[args.preset]
    tr = dict(preset["train"])
    model_cfg_args = dict(preset["model"])

    torch.manual_seed(args.seed)
    try:
        corpus = build_corpus(args.data, preset["corpus_chars"], args.seed)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None

    tokenizer = corpus.tokenizer
    vocab_size = tokenizer.vocab_size
    baseline = milestones.random_baseline(vocab_size)
    cfg = GPTConfig(vocab_size=vocab_size, **model_cfg_args)
    train_data = encode_corpus(tokenizer, corpus.train_text)
    val_data = encode_corpus(tokenizer, corpus.val_text)

    if len(train_data) <= cfg.block_size + 1 or len(val_data) <= cfg.block_size + 1:
        raise SystemExit(
            f"error: text too short for block_size={cfg.block_size} "
            f"(train={len(train_data)}, val={len(val_data)} tokens); need val > {cfg.block_size + 1}. "
            "Use a larger --data file or a smaller --preset."
        )
    if args.challenge == "overfit":
        return run_overfit_challenge(args, preset, corpus, train_data, device, args.out)

    sample_prompt = preset["prompt"]
    if any(ch not in tokenizer.stoi for ch in sample_prompt):
        sample_prompt = corpus.train_text[: min(6, len(corpus.train_text))]

    steps = int(args.steps) if args.steps is not None else int(tr["steps"])
    if steps < 1:
        raise SystemExit("error: --steps must be >= 1")
    batch_size = int(tr["batch_size"])
    peak_lr = float(args.lr) if args.lr is not None else float(tr["lr"])
    min_lr = peak_lr * 0.1
    warmup = min(int(tr["warmup"]), max(1, steps // 10))
    if warmup >= steps:
        warmup = max(1, steps // 10)
    log_every = max(1, int(tr["log_every"]))
    eval_every = max(1, int(tr["eval_every"]))
    grad_clip = float(tr["grad_clip"])
    weight_decay = float(tr["weight_decay"])
    tokens_per_step = batch_size * cfg.block_size

    os.makedirs(args.out, exist_ok=True)
    model = GPT(cfg).to(device)
    n_params = model.num_params()
    n_params_non_emb = model.num_params(non_embedding=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=weight_decay
    )

    # Fixed held-out batches so validation loss is comparable across steps.
    val_rng = np.random.default_rng(args.seed + 2)
    val_batches = [
        get_batch(val_data, batch_size, cfg.block_size, val_rng, device)
        for _ in range(int(tr["eval_batches"]))
    ]
    train_rng = np.random.default_rng(args.seed + 1)

    selfcheck_passed = _selfcheck_passed(args.out)
    overfit_loss = _overfit_loss(args.out)
    ablation = (args.ablation or "").strip() or None

    print("P0 nanoGPT bridge | preset=%s | device=%s | seed=%d" % (args.preset, device, args.seed))
    print(
        f"vocab={vocab_size} baseline=ln({vocab_size})={baseline:.4f} | "
        f"params={n_params:,} (non-emb {n_params_non_emb:,})"
    )
    print(
        f"corpus={corpus.source} train_chars={len(corpus.train_text)} val_chars={len(corpus.val_text)} "
        f"lexicon={len(corpus.lexicon)} words"
    )
    print(
        f"block_size={cfg.block_size} batch={batch_size} steps={steps} tokens={steps * tokens_per_step:,} "
        f"lr={peak_lr:.1e}->{min_lr:.1e} warmup={warmup} device={device} torch={torch.__version__}"
    )

    if selfcheck_passed:
        print("[MILESTONE] L1 achieved: selfcheck passed (artifacts/selfcheck.json)")
    else:
        print("[MILESTONE] L1 locked: run `python selfcheck.py` first to unlock L1")
    if overfit_loss is not None and overfit_loss < milestones.L4_OVERFIT_LOSS:
        print(f"[MILESTONE] L4 already achieved: single-batch overfit loss {overfit_loss:.4f} "
              f"< {milestones.L4_OVERFIT_LOSS:.2f}")
    elif ablation:
        print(f"[MILESTONE] L4 ablation recorded: {ablation}")

    model.train()
    t0 = time.time()
    recent = deque(maxlen=min(20, steps))
    initial_val = evaluate_loss(model, val_batches)
    last_val = initial_val
    print(f"initial val_loss = {initial_val:.4f} (random baseline {baseline:.4f})")

    l2_threshold = milestones.L2_RATIO * baseline
    l3_threshold = milestones.L3_RATIO * baseline
    l2_printed = False
    l3_printed = False
    l3_probe_misses = 0

    for step in range(steps):
        lr = lr_at(step, steps, warmup, peak_lr, min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = get_batch(train_data, batch_size, cfg.block_size, train_rng, device)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        loss_val = float(loss.detach())
        recent.append(loss_val)

        done = step + 1
        does_eval = (done % eval_every == 0) or (done == steps)
        does_log = (done == 1) or (done % log_every == 0) or (done == steps)

        if does_eval:
            last_val = evaluate_loss(model, val_batches)
            if not l2_printed and last_val <= l2_threshold:
                l2_printed = True
                print(
                    f"[MILESTONE] L2 achieved at step {step + 1}: val_loss={last_val:.4f} <= "
                    f"{l2_threshold:.4f} ({milestones.L2_RATIO:.2f} x baseline)"
                )
            if not l3_printed and last_val <= l3_threshold:
                probe = generate_text(
                    model, tokenizer, sample_prompt, min(160, int(preset["sample_tokens"])),
                    preset["sample_temperature"], preset["sample_top_k"], device, args.seed + 777,
                )
                frac, hits, total = milestones.word_like_fraction(probe, corpus.lexicon)
                if frac >= milestones.L3_WORD_LIKE and total >= milestones.L3_MIN_WORDS:
                    l3_printed = True
                    print(
                        f"[MILESTONE] L3 achieved at step {step + 1}: val_loss={last_val:.4f} <= "
                        f"{l3_threshold:.4f} and word-like={hits}/{total}={frac:.2f} "
                        f">= {milestones.L3_WORD_LIKE:.2f}"
                    )
                elif l3_probe_misses == 0:
                    l3_probe_misses += 1
                    print(
                        f"[INFO] val_loss crossed L3 threshold at step {step + 1} "
                        f"({last_val:.4f} <= {l3_threshold:.4f}), but probe sample word-like="
                        f"{hits}/{total}={frac:.2f}; keep training"
                    )

        if does_log or does_eval:
            elapsed = time.time() - t0
            val_txt = f" val_loss={last_val:.4f}" if does_eval else ""
            print(
                f"step {step + 1:5d}/{steps} train_loss={loss_val:.4f} lr={lr:.2e}{val_txt} "
                f"elapsed={elapsed:.1f}s"
            )

    wall_time = time.time() - t0
    train_loss = sum(recent) / max(1, len(recent))
    val_loss = evaluate_loss(model, val_batches)
    sample = generate_text(
        model, tokenizer, sample_prompt, int(preset["sample_tokens"]),
        preset["sample_temperature"], preset["sample_top_k"], device, args.seed + 777,
    )

    metrics = {
        "vocab_size": vocab_size,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "sample": sample,
        "lexicon": sorted(corpus.lexicon),
        "selfcheck_passed": selfcheck_passed,
        "overfit_loss": overfit_loss,
        "ablation": ablation,
    }
    report = milestones.evaluate(metrics)

    print(
        f"\n--- final sample (prompt={sample_prompt!r}, max_new_tokens={preset['sample_tokens']}, "
        f"temperature={preset['sample_temperature']}, top_k={preset['sample_top_k']}) ---"
    )
    print(sample)
    print("--- end sample ---")

    print(
        f"\nparams={n_params:,} (non-emb {n_params_non_emb:,}) | steps={steps} | "
        f"tokens_seen={steps * tokens_per_step:,} | wall_time={wall_time:.2f}s | device={device}"
    )
    print(f"final train_loss (mean last {min(20, steps)} steps) = {train_loss:.4f}")
    print(f"final val_loss = {val_loss:.4f} | random baseline = {baseline:.4f} | ratio = {val_loss / baseline:.3f}")
    print()
    print(milestones.format_report(report))

    progress = {
        "project": "p0_nanogpt_bridge",
        "preset": args.preset,
        "device": str(device),
        "seed": args.seed,
        "steps": steps,
        "steps_planned": int(tr["steps"]),
        "params": n_params,
        "params_non_embedding": n_params_non_emb,
        "vocab_size": vocab_size,
        "block_size": cfg.block_size,
        "batch_size": batch_size,
        "lr": peak_lr,
        "min_lr": min_lr,
        "warmup": warmup,
        "tokens_seen": steps * tokens_per_step,
        "wall_time_s": round(wall_time, 3),
        "corpus": corpus.source,
        "prompt": sample_prompt,
        "baseline": baseline,
        "initial_val_loss": initial_val,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "ratio": report["ratio"],
        "word_like_fraction": report["word_like_fraction"],
        "selfcheck_passed": selfcheck_passed,
        "overfit_loss": overfit_loss,
        "ablation": ablation,
        "achieved": report["achieved"],
        "next_level": report["next_level"],
        "next_challenge": report["next_challenge"],
        "metrics": metrics,
        "report": report,
        "config": asdict(cfg),
    }
    progress_path = os.path.join(args.out, "progress.json")
    with open(progress_path, "w", encoding="utf-8") as f:
        json.dump(progress, f, ensure_ascii=False, indent=2)

    ckpt = {
        "model": model.state_dict(),
        "config": asdict(cfg),
        "chars": tokenizer.chars,
        "lexicon": sorted(corpus.lexicon),
        "steps": steps,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "seed": args.seed,
        "preset": args.preset,
        "corpus": corpus.source,
    }
    ckpt_path = os.path.join(args.out, "model.pt")
    torch.save(ckpt, ckpt_path)
    print(f"\nsaved: {ckpt_path}")
    print(f"saved: {progress_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

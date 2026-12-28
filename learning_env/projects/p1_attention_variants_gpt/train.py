"""Tiny training loop for the P1 GPT with attention-variant flags.

Examples:
    python train.py --preset smoke --steps 200
    python train.py --preset smoke --n_kv_heads 4 --steps 200    # MHA
    python train.py --preset smoke --n_kv_heads 1 --steps 200    # MQA
    python train.py --preset smoke --use_rope 0 --steps 200      # RoPE ablation
    python train.py --preset smoke --qk_norm 1 --steps 200       # QK-Norm ablation
    python train.py --preset smoke --window_size 4 --steps 200   # sliding window
    python train.py --preset mac --steps 400                     # larger, MPS-friendly

smoke: < 60 s on CPU. mac: larger preset for a 48 GB Apple Silicon Mac (auto
device order MPS > CUDA > CPU), still well under 1 GB of memory.
"""
from __future__ import annotations

import argparse
import math
import time

import torch

from data import CharDataset
from milestones import format_report
from model import GPT, ModelConfig, device_label, pick_device

# Preset hyperparameters. vocab_size is filled from the dataset at runtime.
PRESETS = {
    "smoke": dict(
        n_layer=2, n_head=4, n_kv_head=2, n_embd=64, block_size=64,
        batch_size=16, steps=200, lr=3e-3, weight_decay=0.01, log_every=20,
    ),
    "mac": dict(
        n_layer=4, n_head=6, n_kv_head=2, n_embd=192, block_size=128,
        batch_size=32, steps=400, lr=1e-3, weight_decay=0.01, log_every=50,
    ),
}

PROMPT = "the red "


def cosine_lr(step: int, warmup: int, total: int, peak: float, floor: float) -> float:
    if warmup > 0 and step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(1.0, max(0.0, progress))
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def eval_loss(model: GPT, dataset: CharDataset, seq_len: int, device, batches: int = 4) -> float:
    """Mean cross-entropy on a fixed, replayable set of val batches."""
    was_training = model.training
    model.eval()
    dataset.reset("val")
    total = 0.0
    for _ in range(batches):
        x, y = dataset.get_batch(16, seq_len, split="val", device=device)
        _, loss = model(x, y)
        total += float(loss.item())
    dataset.reset("val")
    if was_training:
        model.train()
    return total / batches


def main() -> int:
    ap = argparse.ArgumentParser(description="P1 tiny GPT training with attention-variant flags")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="smoke")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--n_kv_heads", type=int, default=None,
                    help="KV heads: == n_head -> MHA, 1 -> MQA, in between -> GQA")
    ap.add_argument("--use_rope", type=int, choices=[0, 1], default=1,
                    help="1 = RoPE on Q/K, 0 = no positional encoding")
    ap.add_argument("--qk_norm", type=int, choices=[0, 1], default=0,
                    help="1 = per-head RMSNorm on Q/K before RoPE")
    ap.add_argument("--window_size", type=int, default=0,
                    help="0 = full causal; w > 0 = sliding window of w tokens")
    ap.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=None)
    ap.add_argument("--sample_tokens", type=int, default=40)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    p = dict(PRESETS[args.preset])
    stride = args.steps if args.steps is not None else p["steps"]
    batch_size = args.batch_size if args.batch_size is not None else p["batch_size"]
    lr = args.lr if args.lr is not None else p["lr"]
    log_every = args.log_every if args.log_every is not None else p["log_every"]
    n_kv_heads = args.n_kv_heads if args.n_kv_heads is not None else p["n_kv_head"]

    # Corpus and batch order are fixed (seed=0) so ablations see identical data.
    dataset = CharDataset(n_sentences=3000, seed=0)
    cfg = ModelConfig(
        vocab_size=dataset.vocab_size,
        n_layer=p["n_layer"],
        n_head=p["n_head"],
        n_kv_head=n_kv_heads,
        n_embd=p["n_embd"],
        block_size=p["block_size"],
        use_rope=bool(args.use_rope),
        qk_norm=bool(args.qk_norm),
        window_size=args.window_size,
    )
    model = GPT(cfg).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=p["weight_decay"]
    )
    steps = max(1, stride)
    warmup = min(20, max(2, steps // 10))
    min_lr = lr * 0.1
    seq_len = cfg.block_size
    random_baseline = math.log(cfg.vocab_size)

    print("P1 train | attention variants GPT")
    print(f"  preset={args.preset} device={device_label(device)} seed={args.seed}")
    print(
        f"  config: n_layer={cfg.n_layer} n_embd={cfg.n_embd} n_head={cfg.n_head} "
        f"n_kv_head={cfg.n_kv_head} ({cfg.attn_kind}) head_dim={cfg.head_dim} "
        f"n_rep={cfg.n_head // cfg.n_kv_head}"
    )
    print(
        f"  knobs:  use_rope={int(cfg.use_rope)} qk_norm={int(cfg.qk_norm)} "
        f"window_size={cfg.window_size} block_size={cfg.block_size}"
    )
    print(
        f"  data:   vocab={cfg.vocab_size} (uniform baseline ln V = {random_baseline:.3f}) "
        f"batch={batch_size} seq_len={seq_len} steps={steps} lr={lr:.1e}"
    )
    print(
        f"  params: {model.num_params():,} total / {model.num_params(non_embedding=True):,} non-embedding"
    )

    val_start = eval_loss(model, dataset, seq_len, device)
    print(f"  val loss before training: {val_start:.4f}")

    model.train()
    t0 = time.perf_counter()
    last_loss = float("nan")
    first_loss = None
    for step in range(steps):
        cur_lr = cosine_lr(step, warmup, steps, lr, min_lr)
        for group in opt.param_groups:
            group["lr"] = cur_lr
        x, y = dataset.get_batch(batch_size, seq_len, split="train", device=device)
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.item())
        if first_loss is None:
            first_loss = last_loss
        if step % log_every == 0 or step == steps - 1:
            elapsed = time.perf_counter() - t0
            print(
                f"  step {step:4d}/{steps} | loss {last_loss:.4f} | lr {cur_lr:.2e} | {elapsed:.1f}s"
            )
    train_time = time.perf_counter() - t0
    val_end = eval_loss(model, dataset, seq_len, device)

    print(f"  train time: {train_time:.1f}s ({train_time / steps * 1000:.1f} ms/step)")
    print(f"  train loss: {first_loss:.4f} -> {last_loss:.4f}")
    print(f"  val loss:   {val_start:.4f} -> {val_end:.4f}")

    # Greedy sample with cache, and a cached-vs-uncached token equality check.
    prompt_ids = torch.tensor(
        [dataset.tokenizer.encode(PROMPT)], dtype=torch.long, device=device
    )
    n_new = min(args.sample_tokens, cfg.block_size - prompt_ids.shape[1])
    cached = model.generate(prompt_ids, n_new, use_cache=True)
    uncached = model.generate(prompt_ids, n_new, use_cache=False)
    same = bool(torch.equal(cached, uncached))
    text = dataset.tokenizer.decode(cached[0].tolist()).replace("\n", " / ")
    print(f"  sample (greedy, cached): {text!r}")
    print(f"  cached == uncached greedy tokens: {same}")

    learned = val_end < val_start * 0.8 and math.isfinite(val_end)
    frontier = bool(cfg.qk_norm) or cfg.window_size > 0
    levels = {"L1": learned, "L2": False, "L3": False, "L4": frontier}
    details = {"L1": f"val {val_start:.3f} -> {val_end:.3f}"}
    if frontier:
        details["L4"] = f"qk_norm={int(cfg.qk_norm)}, window={cfg.window_size}"
    print()
    print(format_report(levels, details))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

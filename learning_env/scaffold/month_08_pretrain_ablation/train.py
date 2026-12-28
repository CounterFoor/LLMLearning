"""Minimal pretraining loop for the Month 08 lab.

Examples:
    python train.py --preset tiny --steps 200
    python train.py --preset small_100m --tokens 20000000000 --batch_size 8 --grad_accum 8
    python train.py --preset tiny --data path/to/train.bin --seq_len 64

The tiny preset is a CPU/MPS smoke test. The 100M preset is a realistic
single-GPU starting point but is not run by selfcheck.py.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import time

import torch

from config import get_preset
from data import make_dataset
from model import GPT

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")


def default_device() -> str:
    """Auto-select CUDA, then Apple Silicon MPS, then CPU."""
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def cosine_lr(step: int, warmup: int, total: int, peak: float, floor: float) -> float:
    if warmup > 0 and step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(1.0, max(0.0, progress))
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="tiny", help="tiny | debug_1m | small_100m | medium_300m")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--tokens", type=float, default=None,
                    help="if set, derive steps from this token budget")
    ap.add_argument("--seq_len", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--min_lr", type=float, default=None)
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--data", default=None, help="uint16 .bin file; omit for synthetic data")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--save_every", type=int, default=0,
                    help="save a checkpoint every N steps (0 = only final)")
    ap.add_argument("--out", default=ART)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = args.device or default_device()
    cfg = get_preset(args.preset)
    if args.seq_len is not None:
        if args.seq_len > cfg.block_size:
            raise SystemExit(f"--seq_len {args.seq_len} exceeds block_size {cfg.block_size}")
        cfg.block_size = args.seq_len
    seq_len = args.seq_len or cfg.block_size

    lr = args.lr if args.lr is not None else (3e-3 if args.preset == "tiny" else 6e-4)
    min_lr = args.min_lr if args.min_lr is not None else lr * 0.1

    tokens_per_step = args.batch_size * seq_len * args.grad_accum
    if args.tokens is not None:
        steps = max(1, int(math.ceil(args.tokens / tokens_per_step)))
    else:
        steps = args.steps if args.steps is not None else 200
    if args.warmup is not None:
        warmup = args.warmup
    else:
        # Scale warmup with the run length; cap it so long runs don't spend
        # an unreasonable fraction of time ramping up.
        warmup = min(2000, max(10, steps // 100))
    if warmup > steps:
        warmup = max(1, steps // 10)

    model = GPT(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )
    data = make_dataset(args.data, cfg.vocab_size, seq_len, args.seed)

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "train_log.csv")
    rows = []
    model.train()
    t0 = time.time()
    last_loss = float("nan")

    for step in range(steps):
        current_lr = cosine_lr(step, warmup, steps, lr, min_lr)
        for group in optimizer.param_groups:
            group["lr"] = current_lr
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(args.grad_accum):
            x, y = data.get_batch(args.batch_size, device)
            if device == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
            else:
                # CPU and MPS stay in float32 (autocast is CUDA-only).
                _, loss = model(x, y)
            (loss / args.grad_accum).backward()
            loss_sum += loss.item() / args.grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        last_loss = loss_sum

        if args.save_every > 0 and (step + 1) % args.save_every == 0:
            ckpt_dir = os.path.join(args.out, "checkpoints")
            os.makedirs(ckpt_dir, exist_ok=True)
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": cfg.__dict__,
                    "steps": step + 1,
                    "tokens_seen": (step + 1) * tokens_per_step,
                },
                os.path.join(ckpt_dir, f"step_{step + 1:06d}.pt"),
            )

        if step % args.log_every == 0 or step == steps - 1:
            elapsed = time.time() - t0
            tok_seen = (step + 1) * tokens_per_step
            print(
                f"step {step:6d}/{steps} loss={loss_sum:.4f} lr={current_lr:.2e} "
                f"tok={tok_seen/1e6:.2f}M elapsed={elapsed:.1f}s"
            )
            rows.append([step, loss_sum, current_lr, tok_seen, elapsed])

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "loss", "lr", "tokens_seen", "elapsed_s"])
        w.writerows(rows)

    ckpt = {
        "model": model.state_dict(),
        "config": cfg.__dict__,
        "steps": steps,
        "tokens_seen": steps * tokens_per_step,
    }
    ckpt_path = os.path.join(args.out, "model.pt")
    torch.save(ckpt, ckpt_path)
    print(f"\nparams={model.num_params()/1e6:.2f}M device={device}")
    print(f"initial loss ~= log(vocab)={math.log(cfg.vocab_size):.3f}; final loss={last_loss:.4f}")
    print(f"checkpoint: {ckpt_path}")
    print(f"log: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

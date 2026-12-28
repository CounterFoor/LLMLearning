"""Evaluate a checkpoint on a token file (or synthetic data) with mean CE.

Example:
    python eval.py --ckpt artifacts/model.pt --data path/to/val.bin --batches 20
"""
from __future__ import annotations

import argparse
import math
import os

import torch

from data import make_dataset
from model import GPT, ModelConfig

HERE = os.path.dirname(os.path.abspath(__file__))


def default_device() -> str:
    """Auto-select CUDA, then Apple Silicon MPS, then CPU."""
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(HERE, "artifacts", "model.pt"))
    ap.add_argument("--data", default=None)
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or default_device()
    # Load on CPU first, then copy into the model on ``device``; safe for
    # CPU/CUDA/MPS checkpoints and avoids MPS map_location quirks.
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["config"])
    seq_len = args.seq_len or cfg.block_size
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    data = make_dataset(args.data, cfg.vocab_size, seq_len, seed=123)

    total = 0.0
    with torch.no_grad():
        for _ in range(args.batches):
            x, y = data.get_batch(args.batch_size, device)
            _, loss = model(x, y)
            total += float(loss)
    mean_loss = total / args.batches
    print(f"checkpoint: {args.ckpt}")
    print(f"batches={args.batches} mean_ce={mean_loss:.4f} ppl={math.exp(mean_loss):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

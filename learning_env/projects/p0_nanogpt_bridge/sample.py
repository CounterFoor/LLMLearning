"""Sample text from a trained P0 nanoGPT checkpoint.

Examples:
    python sample.py --prompt "the " --max_new_tokens 100
    python sample.py --temperature 0.5 --top_k 5
    python sample.py --temperature 0.0          # greedy decoding
    python sample.py --temperature 1.2 --top_k 0  # top_k <= 0 disables top-k
"""
from __future__ import annotations

import argparse
import os

import torch

from data import CharTokenizer
from model import GPT, GPTConfig, pick_device

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CKPT = os.path.join(HERE, "artifacts", "model.pt")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sample text from a P0 checkpoint")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT, help="path to model.pt")
    ap.add_argument("--prompt", default="the ", help="prompt text (chars must be in the vocab)")
    ap.add_argument("--max_new_tokens", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.8,
                    help="sampling temperature; <= 0 means greedy")
    ap.add_argument("--top_k", type=int, default=20, help="keep top-k logits; <= 0 disables")
    ap.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    if not os.path.exists(args.ckpt):
        raise SystemExit(
            f"checkpoint not found: {args.ckpt}\n先运行 `python train.py` 生成 artifacts/model.pt。"
        )
    try:
        device = pick_device(args.device)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ckpt["config"])
    tokenizer = CharTokenizer(ckpt["chars"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    prompt = args.prompt
    if prompt == "":
        prompt = "\n" if "\n" in tokenizer.stoi else tokenizer.chars[0]
    try:
        ids = tokenizer.encode(prompt)
    except ValueError as exc:
        sample_chars = tokenizer.chars.replace("\n", "\\n")
        raise SystemExit(f"error: {exc}\nallowed characters: {sample_chars!r}") from None

    top_k = args.top_k if args.top_k and args.top_k > 0 else None
    x = torch.tensor([ids], dtype=torch.long, device=device)
    torch.manual_seed(args.seed)
    out = model.generate(
        x, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=top_k
    )
    text = tokenizer.decode(out[0].tolist())

    print(
        f"checkpoint: {args.ckpt} (preset={ckpt.get('preset')}, steps={ckpt.get('steps')}, "
        f"val_loss={ckpt.get('val_loss', float('nan')):.4f}, params={model.num_params():,})"
    )
    print(
        f"prompt={args.prompt!r} | max_new_tokens={args.max_new_tokens} | "
        f"temperature={args.temperature} | top_k={top_k} | device={device} | seed={args.seed}"
    )
    print("-" * 60)
    print(text)
    print("-" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

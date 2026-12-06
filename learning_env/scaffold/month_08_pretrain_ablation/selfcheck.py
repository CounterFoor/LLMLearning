"""Self-check for the Month 08 pretraining scaffold.

Run:
    python selfcheck.py

Exit codes: 0 = all checks pass (or torch is unavailable and the check is
skipped with guidance), 1 = a check failed.
"""
from __future__ import annotations

import math
import sys

try:
    import torch
except ImportError:  # pragma: no cover
    print("torch is not installed; install it from https://pytorch.org to run this scaffold.")
    print("The Month 08 lab is optional until phase 2; the rest of the repo is NumPy-only.")
    sys.exit(0)

from config import PRESETS, get_preset
from data import SyntheticData
from model import GPT, ModelConfig, apply_rope, precompute_rope

FAILS = []


def check(name: str, fn) -> None:
    try:
        fn()
        print(f"  [PASS] {name}")
    except Exception as exc:  # noqa: BLE001
        FAILS.append((name, exc))
        print(f"  [FAIL] {name}: {exc}")


def test_forward_shapes() -> None:
    cfg = get_preset("tiny")
    model = GPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    y = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    logits, loss = model(x, y)
    assert logits.shape == (2, cfg.block_size, cfg.vocab_size), logits.shape
    assert loss.ndim == 0 and torch.isfinite(loss), loss
    assert model.num_params() > 0
    assert model.num_params(non_embedding=True) < model.num_params()


def test_rope_relative_property() -> None:
    torch.manual_seed(0)
    d, T, delta = 16, 10, 3
    q = torch.randn(d)
    k = torch.randn(d)
    cos, sin = precompute_rope(T + delta, d)
    dots = []
    for t in range(T - delta):
        q_rot = apply_rope(q.reshape(1, 1, 1, d), cos[t:t+1], sin[t:t+1])
        k_rot = apply_rope(
            k.reshape(1, 1, 1, d), cos[t+delta:t+delta+1], sin[t+delta:t+delta+1]
        )
        dots.append(float((q_rot * k_rot).sum()))
    assert max(dots) - min(dots) < 1e-5, dots


def test_backward_finite() -> None:
    cfg = get_preset("tiny")
    model = GPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    y = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    _, loss = model(x, y)
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {name}"


def test_overfit_one_batch() -> None:
    torch.manual_seed(0)
    cfg = get_preset("tiny")
    model = GPT(cfg)
    data = SyntheticData(vocab_size=cfg.vocab_size, seq_len=cfg.block_size, seed=0)
    x, y = data.get_batch(8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, betas=(0.9, 0.95))
    first = None
    last = None
    for step in range(200):
        _, loss = model(x, y)
        if first is None:
            first = float(loss.detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last = float(loss.detach())
    assert first is not None and last is not None
    assert last < first * 0.5, f"loss did not drop enough: {first:.3f} -> {last:.3f}"
    assert math.isfinite(last)


def test_presets() -> None:
    assert "tiny" in PRESETS and "small_100m" in PRESETS
    n = GPT(get_preset("small_100m")).num_params()
    assert 50e6 < n < 200e6, n


def main() -> int:
    print("Month 08 pretraining self-check (CPU, tiny preset)")
    check("forward shapes and finite loss", test_forward_shapes)
    check("RoPE relative-position invariance", test_rope_relative_property)
    check("backward gradients are finite", test_backward_finite)
    check("overfit one synthetic batch", test_overfit_one_batch)
    check("preset parameter counts", test_presets)
    if FAILS:
        print(f"\n{len(FAILS)} check(s) FAILED")
        return 1
    print("\nAll checks PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

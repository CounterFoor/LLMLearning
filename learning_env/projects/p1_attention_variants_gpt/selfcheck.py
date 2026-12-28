"""Self-check for P1 (attention variants GPT).

Run:
    python selfcheck.py

CPU, float32, < 60 s. Exit code 0 = all checks pass, 1 = at least one failed.
Timing is never asserted here (throughput lives in bench.py).
"""
from __future__ import annotations

import sys
from dataclasses import replace

import torch

from data import CharDataset
from mla_lab import MLAttention, MLAConfig, cache_accounting, kv_cache_bytes, mla_cached_decode_logits
from milestones import format_report
from model import (
    GPT,
    ModelConfig,
    apply_rope,
    cached_decode_logits,
    precompute_rope,
    repeat_kv,
)

FAILS: list[tuple[str, Exception]] = []
STATE = {"n_pass": 0, "l2_ok": False, "l2_diff": float("nan")}
TOL = 1e-5


def check(name: str, fn) -> None:
    try:
        detail = fn()
        STATE["n_pass"] += 1
        print(f"  [PASS] {name}" + (f" ({detail})" if detail else ""))
    except Exception as exc:  # noqa: BLE001 - report the actual assertion
        FAILS.append((name, exc))
        print(f"  [FAIL] {name}: {exc}")


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
def test_rope() -> str:
    cos, sin = precompute_rope(20, 16)
    assert cos.shape == (20, 8) and sin.shape == (20, 8), (cos.shape, sin.shape)
    assert torch.allclose(cos[0], torch.ones(8)) and torch.allclose(sin[0], torch.zeros(8))
    torch.manual_seed(1)
    q = torch.randn(16)
    k = torch.randn(16)
    max_drift = 0.0
    for delta in range(5):
        dots = []
        for m in range(10):
            qr = apply_rope(q.reshape(1, 1, 1, 16), cos[m : m + 1], sin[m : m + 1])
            kr = apply_rope(k.reshape(1, 1, 1, 16), cos[m + delta : m + delta + 1], sin[m + delta : m + delta + 1])
            dots.append(float((qr * kr).sum()))
        drift = max(dots) - min(dots)
        max_drift = max(max_drift, drift)
        assert drift < 1e-4, f"RoPE dot product not relative for delta={delta}: drift={drift}"
    return f"q_m . k_n depends only on m-n; max drift {max_drift:.1e}"


def test_repeat_kv() -> str:
    x = torch.arange(2 * 2 * 3 * 4, dtype=torch.float32).reshape(2, 2, 3, 4)
    y = repeat_kv(x, 2)
    assert y.shape == (2, 4, 3, 4), y.shape
    assert torch.equal(y, torch.repeat_interleave(x, 2, dim=1))
    for h in range(4):
        assert torch.equal(y[:, h], x[:, h // 2]), f"query head {h} reads wrong KV head"
    assert repeat_kv(x, 1) is x
    return "query head h reads KV head h // n_rep"


def test_forward_shapes() -> str:
    torch.manual_seed(2)
    for kv, kind in ((4, "MHA"), (2, "GQA"), (1, "MQA")):
        cfg = ModelConfig(vocab_size=23, n_layer=2, n_head=4, n_kv_head=kv, n_embd=64, block_size=32)
        assert cfg.attn_kind == kind, cfg.attn_kind
        model = GPT(cfg).eval()
        idx = torch.randint(0, 23, (2, 16))
        tgt = torch.randint(0, 23, (2, 16))
        logits, loss = model(idx, tgt)
        assert logits.shape == (2, 16, 23), logits.shape
        assert loss.ndim == 0 and torch.isfinite(loss), loss
        with torch.no_grad():
            out, attn = model.blocks[0].attn(torch.randn(2, 16, cfg.n_embd))
        assert out.shape == (2, 16, 64), out.shape
        assert attn.shape == (2, 4, 16, 16), attn.shape
        assert torch.allclose(attn.sum(-1), torch.ones(2, 4, 16), atol=1e-6)
        upper = torch.triu(torch.ones(16, 16, dtype=torch.bool), diagonal=1)
        assert attn[:, :, upper].abs().max() == 0.0, "causal mask leaked future tokens"
        assert model.blocks[0].attn.k_proj.out_features == kv * cfg.head_dim
        assert model.blocks[0].attn.q_proj.out_features == cfg.n_head * cfg.head_dim
    cfg0 = ModelConfig(vocab_size=23, n_layer=1, n_head=4, n_kv_head=2, n_embd=64, block_size=16, use_rope=False)
    logits0, _ = GPT(cfg0)(torch.randint(0, 23, (1, 8)))
    assert logits0.shape == (1, 8, 23) and torch.isfinite(logits0).all()
    return "4Q/4KV, 4Q/2KV, 4Q/1KV forward; attn (B,H,T,T); causal zeros above diagonal"


def test_gqa_equals_mha() -> str:
    torch.manual_seed(3)
    base = ModelConfig(vocab_size=16, n_layer=2, n_head=4, n_kv_head=2, n_embd=32, block_size=16)
    gqa = GPT(base).eval()
    mha = GPT(replace(base, n_kv_head=4)).eval()
    r = base.n_head // base.n_kv_head
    G, dk, D = base.n_kv_head, base.head_dim, base.n_embd
    with torch.no_grad():
        for (ng, pg), (nm, pm) in zip(gqa.named_parameters(), mha.named_parameters()):
            assert ng == nm, (ng, nm)
            if ng.endswith(("k_proj.weight", "v_proj.weight")):
                expanded = pg.view(G, dk, D).repeat_interleave(r, dim=0).reshape(base.n_head * dk, D)
                pm.copy_(expanded)
            else:
                pm.copy_(pg)
        idx = torch.randint(0, 16, (2, 12))
        lg, _ = gqa(idx)
        lm, _ = mha(idx)
    diff = float((lg - lm).abs().max())
    assert diff < TOL, f"GQA with expanded KV != MHA: {diff}"
    return f"expanded GQA == MHA, max|diff|={diff:.1e}"


def test_cached_decode() -> str:
    torch.manual_seed(4)
    cases = (
        ("MHA+RoPE", dict(n_kv_head=4, use_rope=True)),
        ("GQA+RoPE", dict(n_kv_head=2, use_rope=True)),
        ("MQA+RoPE", dict(n_kv_head=1, use_rope=True)),
        ("GQA+QK-Norm", dict(n_kv_head=2, use_rope=True, qk_norm=True)),
        ("GQA+window5", dict(n_kv_head=2, use_rope=True, window_size=5)),
        ("GQA+no-RoPE", dict(n_kv_head=2, use_rope=False)),
    )
    max_diff = 0.0
    idx = torch.randint(0, 23, (2, 24))
    for name, kw in cases:
        cfg = ModelConfig(vocab_size=23, n_layer=2, n_head=4, n_embd=32, block_size=32, **kw)
        model = GPT(cfg).eval()
        with torch.no_grad():
            full, _ = model(idx)
        for chunk in (1, 3):
            cached = cached_decode_logits(model, idx, prefill_len=8, chunk=chunk)
            diff = float((full - cached).abs().max())
            max_diff = max(max_diff, diff)
            assert diff < TOL, f"{name} chunk={chunk}: max|diff|={diff}"
        # Cache layout: pre-repeat K/V (B, n_kv_head, T, head_dim), float32, K rotated.
        with torch.no_grad():
            _, _, kv = model(idx[:, :8], return_kv=True)
        assert len(kv) == cfg.n_layer
        for k_past, v_past in kv:
            assert k_past.shape == (2, cfg.n_kv_head, 8, cfg.head_dim), k_past.shape
            assert v_past.shape == k_past.shape
            assert k_past.dtype == torch.float32
            assert k_past.numel() + v_past.numel() == 2 * 2 * cfg.n_kv_head * 8 * cfg.head_dim
    # generate(): greedy tokens with cache == without cache
    model = GPT(ModelConfig(vocab_size=23, n_layer=2, n_head=4, n_kv_head=2, n_embd=32, block_size=48)).eval()
    a = model.generate(idx[:1, :8], 24, use_cache=True)
    b = model.generate(idx[:1, :8], 24, use_cache=False)
    assert torch.equal(a, b), "cached and uncached greedy generation diverged"
    STATE["l2_ok"] = True
    STATE["l2_diff"] = max_diff
    return f"6 configs x chunk 1/3, max|diff|={max_diff:.1e}; greedy generate identical"


def test_sliding_window() -> str:
    torch.manual_seed(5)
    cfg = ModelConfig(
        vocab_size=16, n_layer=1, n_head=4, n_kv_head=2, n_embd=32, block_size=32,
        use_rope=True, window_size=3,
    )
    model = GPT(cfg).eval()
    x = torch.randn(2, 10, cfg.n_embd)
    with torch.no_grad():
        out, attn = model.blocks[0].attn(x)
    T = 10
    for t in range(T):
        lo = max(0, t - 3 + 1)
        assert attn[:, :, t, lo : t + 1].min() > 0, f"query {t} lost an in-window key"
        if lo > 0:
            assert attn[:, :, t, :lo].abs().max() == 0.0, f"query {t} saw key outside window"
        if t + 1 < T:
            assert attn[:, :, t, t + 1 :].abs().max() == 0.0, f"query {t} saw a future key"
    assert torch.allclose(attn.sum(-1), torch.ones(2, 4, T), atol=1e-6)
    x2 = x.clone()
    x2[:, 0] += 2.0  # perturb position 0 only
    with torch.no_grad():
        out2, _ = model.blocks[0].attn(x2)
    assert torch.allclose(out[:, 3:], out2[:, 3:], atol=1e-5), "token 0 leaked past window 3"
    assert not torch.allclose(out[:, 2], out2[:, 2], atol=1e-5), "in-window dependency missing"
    return "window=3: q_t reads keys [t-2, t]; position 0 leaks only to positions <= 2"


def test_qk_norm() -> str:
    torch.manual_seed(6)
    cfg = ModelConfig(
        vocab_size=16, n_layer=2, n_head=4, n_kv_head=2, n_embd=32, block_size=16, qk_norm=True
    )
    model = GPT(cfg)
    for block in model.blocks:
        assert block.attn.q_norm is not None and block.attn.k_norm is not None
        assert block.attn.q_norm.weight.shape == (cfg.head_dim,)
        assert block.attn.k_norm.weight.shape == (cfg.head_dim,)
    idx = torch.randint(0, 16, (2, 16))
    tgt = torch.randint(0, 16, (2, 16))
    logits, loss = model(idx, tgt)
    assert logits.shape == (2, 16, 16) and torch.isfinite(logits).all()
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {name}"
    q_grads = [p.grad for n, p in model.named_parameters() if n.endswith("q_norm.weight")]
    assert len(q_grads) == cfg.n_layer and all(g is not None and g.abs().sum() > 0 for g in q_grads)
    extra = GPT(cfg).num_params() - GPT(replace(cfg, qk_norm=False)).num_params()
    assert extra == cfg.n_layer * 2 * cfg.head_dim, extra
    return f"+{extra} params ({cfg.n_layer} layers x 2 norms x head_dim {cfg.head_dim}); grads finite"


def test_mla_lab() -> str:
    torch.manual_seed(7)
    cfg = MLAConfig(d_model=32, n_heads=4, dk=8, d_c=8, d_cq=16, d_rope=4, n_layers=2)
    attn = MLAttention(cfg)
    x = torch.randn(2, 6, cfg.d_model)
    out, w, cache, info = attn(x, causal=True)
    assert out.shape == (2, 6, cfg.d_model), out.shape
    assert w.shape == (2, 4, 6, 6), w.shape
    assert torch.allclose(w.sum(-1), torch.ones(2, 4, 6), atol=1e-6)
    assert w[:, :, 0, 1:].abs().max() == 0.0, "MLA causal mask leaked"
    assert info["kv_latent"].shape == (2, 6, cfg.d_c)
    assert info["rope_key"].shape == (2, 6, cfg.d_rope)
    assert info["cache_per_token_elements"] == cfg.d_c + cfg.d_rope
    assert cache[0].shape == (2, 6, cfg.d_c) and cache[1].shape == (2, 6, cfg.d_rope)
    full, cached = mla_cached_decode_logits(attn, torch.randn(2, 8, cfg.d_model), prefill_len=3)
    diff = float((full - cached).abs().max())
    assert diff < TOL, f"MLA cached decode diverged: {diff}"
    return f"latent {cfg.d_c} + rope {cfg.d_rope} elems/token/layer; cached decode max|diff|={diff:.1e}"


def test_cache_accounting() -> str:
    mha = cache_accounting(n_layers=32, n_heads=32, n_kv_heads=32, head_dim=128, dtype_bytes=2)
    gqa = cache_accounting(n_layers=32, n_heads=32, n_kv_heads=8, head_dim=128, dtype_bytes=2)
    mqa = cache_accounting(n_layers=32, n_heads=32, n_kv_heads=1, head_dim=128, dtype_bytes=2)
    mla = cache_accounting(
        n_layers=60, n_heads=128, n_kv_heads=128, head_dim=128, dtype_bytes=2,
        mla_latent_dim=512, mla_rope_dim=64,
    )
    assert (mha["kind"], gqa["kind"], mqa["kind"], mla["kind"]) == ("mha", "gqa", "mqa", "mla")
    assert mha["per_token_bytes"] == 524288, mha
    assert gqa["per_layer_elements"] == 2048 and gqa["per_token_bytes"] == 131072, gqa
    assert mqa["per_token_bytes"] == 16384, mqa
    assert mla["per_layer_elements"] == 576 and mla["per_token_bytes"] == 69120, mla
    cfg_llama = dict(n_layers=32, n_heads=32, n_kv_heads=8, head_dim=128)
    assert kv_cache_bytes(1, 8192, cfg_llama, 2) == 1024 ** 3, "Llama-3-8B 8K ctx should be 1.0 GiB"
    tiny = [
        cache_accounting(n_layers=2, n_heads=4, n_kv_heads=k, head_dim=16, dtype_bytes=4)["per_token_bytes"]
        for k in (4, 2, 1)
    ]
    assert tiny == [1024, 512, 256], tiny
    return "Llama-3-8B GQA 128 KiB/token (8K=1 GiB); MLA 576 elem/layer, 69120 B/token; tiny fp32 1024/512/256 B"


def test_training_step() -> str:
    torch.manual_seed(8)
    ds = CharDataset(n_sentences=600, seed=0)
    cfg = ModelConfig(
        vocab_size=ds.vocab_size, n_layer=2, n_head=4, n_kv_head=2, n_embd=64, block_size=32
    )
    model = GPT(cfg)
    x, y = ds.get_batch(8, 32)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.95))
    first = None
    last = None
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        if first is None:
            first = float(loss.item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last = float(loss.item())
    assert first is not None and last is not None
    assert torch.isfinite(torch.tensor(last))
    assert last < first * 0.8, f"loss did not drop enough in 40 steps: {first:.3f} -> {last:.3f}"
    return f"40 steps on one batch: {first:.3f} -> {last:.3f}"


def main() -> int:
    print("P1 attention variants GPT self-check (CPU, float32)")
    check("RoPE shapes and relative-position invariance", test_rope)
    check("repeat_kv grouping", test_repeat_kv)
    check("GQA/MQA/MHA forward shapes and causal mask", test_forward_shapes)
    check("GQA == MHA when KV projections are expanded", test_gqa_equals_mha)
    check("cached decode == full-sequence forward (MHA/GQA/MQA, QK-Norm, window, no-RoPE)", test_cached_decode)
    check("sliding-window causal mask and locality", test_sliding_window)
    check("QK-Norm shapes, param count and finite gradients", test_qk_norm)
    check("MLA lab: shapes, causal, latent cache, cached decode", test_mla_lab)
    check("KV cache accounting numbers", test_cache_accounting)
    check("tiny training step sanity (40 steps, one batch)", test_training_step)
    if FAILS:
        print(f"\n{len(FAILS)} check(s) FAILED")
        return 1
    print("\nAll checks PASS")
    print()
    details = {"L1": f"{STATE['n_pass']} checks PASS"}
    if STATE["l2_ok"]:
        details["L2"] = f"max|diff|={STATE['l2_diff']:.1e}"
    print(
        format_report(
            {"L1": True, "L2": STATE["l2_ok"], "L3": False, "L4": False},
            details,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

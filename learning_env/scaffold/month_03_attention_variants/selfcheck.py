"""Self-check for the Month 03 attention-variants scaffold.

Run:
    python selfcheck.py

Exit codes: 0 = all checks pass, 1 = at least one check failed.
These checks validate the *scaffold*, not a learner implementation.
"""
from __future__ import annotations

import sys

import numpy as np

from variants import (
    apply_rope,
    attention_forward,
    cache_bytes_per_token,
    kv_cache_bytes,
    repeat_kv,
    rope_tables,
    softmax,
)

FAILS = []


def check(name: str, fn) -> None:
    try:
        fn()
        print(f"  [PASS] {name}")
    except Exception as exc:  # noqa: BLE001 - report the actual assertion
        FAILS.append((name, exc))
        print(f"  [FAIL] {name}: {exc}")


def test_rope_relative_property() -> None:
    rng = np.random.default_rng(0)
    d, T, delta = 16, 10, 3
    q = rng.normal(size=d)
    k = rng.normal(size=d)
    cos, sin = rope_tables(T + delta, d)
    dots = []
    for t in range(T - delta):
        q_rot = apply_rope(q.reshape(1, 1, 1, d), cos[t : t + 1], sin[t : t + 1])
        k_rot = apply_rope(
            k.reshape(1, 1, 1, d), cos[t + delta : t + delta + 1], sin[t + delta : t + delta + 1]
        )
        dots.append(float((q_rot * k_rot).sum()))
    assert max(dots) - min(dots) < 1e-10, f"relative dot product drifted: {dots}"


def test_repeat_kv_grouping() -> None:
    x = np.arange(2 * 2 * 3 * 2, dtype=float).reshape(2, 2, 3, 2)
    y = repeat_kv(x, 2)
    assert y.shape == (2, 4, 3, 2)
    assert np.array_equal(y[:, 0], x[:, 0])
    assert np.array_equal(y[:, 1], x[:, 0])
    assert np.array_equal(y[:, 2], x[:, 1])
    assert np.array_equal(y[:, 3], x[:, 1])


def test_softmax() -> None:
    x = np.array([[1.0, 2.0, 3.0]])
    p = softmax(x)
    assert np.allclose(p.sum(axis=-1), 1.0)
    assert np.all(p > 0)


def _params(rng, d_model, n_heads, n_kv_heads, dk):
    Wq = rng.normal(0, 0.1, (d_model, n_heads * dk))
    Wk = rng.normal(0, 0.1, (d_model, n_kv_heads * dk))
    Wv = rng.normal(0, 0.1, (d_model, n_kv_heads * dk))
    Wo = rng.normal(0, 0.1, (n_heads * dk, d_model))
    return Wq, Wk, Wv, Wo


def test_gqa_equals_mha_when_kv_heads_match() -> None:
    rng = np.random.default_rng(1)
    B, T, d_model, n_heads, n_kv, dk = 2, 6, 32, 4, 2, 8
    X = rng.normal(size=(B, T, d_model))
    Wq, Wk_gqa, Wv_gqa, Wo = _params(rng, d_model, n_heads, n_kv, dk)

    # Expand the GQA KV projections so that repeated K/V equal a full MHA K/V.
    Wk_mha = repeat_kv(Wk_gqa.reshape(d_model, n_kv, dk), n_heads // n_kv).reshape(
        d_model, n_heads * dk
    )
    Wv_mha = repeat_kv(Wv_gqa.reshape(d_model, n_kv, dk), n_heads // n_kv).reshape(
        d_model, n_heads * dk
    )

    out_gqa, attn_gqa = attention_forward(
        X, Wq, Wk_gqa, Wv_gqa, Wo, n_heads, n_kv, causal=True, use_rope=False
    )
    out_mha, attn_mha = attention_forward(
        X, Wq, Wk_mha, Wv_mha, Wo, n_heads, n_heads, causal=True, use_rope=False
    )
    assert np.allclose(out_gqa, out_mha, atol=1e-12)
    assert np.allclose(attn_gqa, attn_mha, atol=1e-12)


def test_causal_mask_blocks_future() -> None:
    rng = np.random.default_rng(2)
    B, T, d_model, n_heads, dk = 2, 7, 32, 4, 8
    X = rng.normal(size=(B, T, d_model))
    Wq, Wk, Wv, Wo = _params(rng, d_model, n_heads, n_heads, dk)
    out1, attn1 = attention_forward(
        X, Wq, Wk, Wv, Wo, n_heads, n_heads, causal=True, use_rope=True
    )
    X2 = X.copy()
    X2[:, -1] += 5.0  # perturb only the last (future) token
    out2, attn2 = attention_forward(
        X2, Wq, Wk, Wv, Wo, n_heads, n_heads, causal=True, use_rope=True
    )
    assert np.allclose(out1[:, :-1], out2[:, :-1], atol=1e-12)
    # The future token itself may change.
    assert not np.allclose(out1[:, -1], out2[:, -1])


def test_cache_llama3_8b() -> None:
    # 2 (K,V) * 8 KV heads * 128 dim = 2048 elements per layer per token
    # * 32 layers * 2 bytes = 131072 bytes = 128 KiB per token
    per_token = cache_bytes_per_token(
        n_layers=32, n_heads=32, n_kv_heads=8, head_dim=128, dtype_bytes=2
    )["per_token_bytes"]
    assert per_token == 131072, per_token
    total = kv_cache_bytes(
        batch=1,
        seq_len=4096,
        n_layers=32,
        n_heads=32,
        n_kv_heads=8,
        head_dim=128,
        dtype_bytes=2,
    )
    assert total == 512 * 1024 * 1024, total  # 0.5 GiB


def test_cache_mla_illustrative() -> None:
    per_token = cache_bytes_per_token(
        n_layers=60,
        n_heads=128,
        n_kv_heads=1,
        head_dim=128,
        dtype_bytes=2,
        mla_latent_dim=512,
        mla_rope_dim=64,
    )["per_token_bytes"]
    assert per_token == 60 * 576 * 2, per_token
    total = kv_cache_bytes(
        batch=1,
        seq_len=4096,
        n_layers=60,
        n_heads=128,
        n_kv_heads=1,
        head_dim=128,
        dtype_bytes=2,
        mla_latent_dim=512,
        mla_rope_dim=64,
    )
    assert total == 4096 * 60 * 576 * 2, total


def test_mla_lab():
    from mla_lab import run_check

    assert run_check(seed=0), "mla_lab.run_check failed"


def main() -> int:
    print("Month 03 attention variants self-check")
    check("RoPE relative-position invariance", test_rope_relative_property)
    check("repeat_kv grouping", test_repeat_kv_grouping)
    check("softmax", test_softmax)
    check("GQA == MHA when KV heads match", test_gqa_equals_mha_when_kv_heads_match)
    check("causal mask blocks future tokens", test_causal_mask_blocks_future)
    check("Llama-3-8B GQA cache arithmetic", test_cache_llama3_8b)
    check("MLA illustrative cache arithmetic", test_cache_mla_illustrative)
    check("MLA forward lab (shapes/causal/cache)", test_mla_lab)
    if FAILS:
        print(f"\n{len(FAILS)} check(s) FAILED")
        return 1
    print("\nAll checks PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

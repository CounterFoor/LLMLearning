"""Self-check for the P4 inference lab.

Run:
    python selfcheck.py

Exit codes: 0 = all checks pass, 1 = at least one check failed.
Wall-clock timing is never asserted here (CPU/MPS timing is noisy); timing
numbers come from bench.py and are informational.
"""
from __future__ import annotations

import sys

import numpy as np
import torch

import quant
import prefix_cache
import speculative
from tiny_gpt import TinyConfig, TinyGPT, device_auto, generate_greedy, kv_cache_bytes_formula


# --------------------------------------------------------------------------- #
# 1-4: quantization and 6-bit packing
# --------------------------------------------------------------------------- #
def test_pack6_roundtrip() -> None:
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 64, size=(4, 72), dtype=np.uint8)
    packed = quant.pack6(codes)
    assert packed.shape == (4, 54) and packed.dtype == np.uint8, packed.shape
    assert np.array_equal(quant.unpack6(packed).astype(np.uint8), codes)

    # QA Q11 example: [a, b, c, d] -> w = a | b<<6 | c<<12 | d<<18, 3 bytes LE
    w = 1 | (2 << 6) | (3 << 12) | (4 << 18)
    p = quant.pack6(np.array([[1, 2, 3, 4]], dtype=np.uint8))
    assert p.tolist() == [[w & 0xFF, (w >> 8) & 0xFF, (w >> 16) & 0xFF]], p.tolist()
    assert quant.unpack6(p).tolist() == [[1, 2, 3, 4]]

    # signed codes [-32, 31] roundtrip
    signed = rng.integers(-32, 32, size=(2, 8))
    assert np.array_equal(quant.unpack6(quant.pack6(signed, signed=True)).astype(np.int64) - 32, signed)

    # torch tensor backend
    codes_t = torch.from_numpy(codes[:, :64].copy())
    pk = quant.pack6(codes_t)
    assert isinstance(pk, torch.Tensor) and pk.dtype == torch.uint8 and pk.shape == (4, 48)
    assert torch.equal(quant.unpack6(pk).to(torch.int64), codes_t.to(torch.int64))

    # 576 elements (DeepSeek-V2 per-token-per-layer count) -> 432 bytes
    assert quant.pack6(np.zeros((576,), dtype=np.uint8)).shape == (432,)


def test_int8_error_bound() -> None:
    rng = np.random.default_rng(1)
    x = (rng.standard_normal((32, 64)) * 2.0).astype(np.float32)
    gmax = float(np.abs(x).max())

    pkg_tok = quant.int8_per_token(x)
    hat_tok = quant.dequantize_int8(pkg_tok)
    assert hat_tok.shape == x.shape and hat_tok.dtype == np.float32
    assert pkg_tok["scale"].shape == (32, 1)
    assert pkg_tok["q"].dtype == np.int8 and np.abs(pkg_tok["q"]).max() <= 127
    err_tok = quant.quant_error(x, hat_tok)
    assert err_tok["max_abs"] <= gmax / 127.0 / 2 + 1e-5, err_tok
    assert err_tok["rel_l2"] < 0.01, err_tok

    pkg_ch = quant.int8_per_channel(x)
    hat_ch = quant.dequantize_int8(pkg_ch)
    assert pkg_ch["scale"].shape == (1, 64)
    err_ch = quant.quant_error(x, hat_ch)
    assert err_ch["max_abs"] <= gmax / 127.0 / 2 + 1e-5, err_ch
    assert err_ch["rel_l2"] < 0.01, err_ch

    # rows reaching +-127 get scale = 1, so integers within [-127, 127] are exact
    z = np.array([[127, -127, 5, -60, 0], [-127, 127, 33, -1, 60]], dtype=np.float32)
    assert np.allclose(quant.dequantize_int8(quant.int8_per_token(z)), z, atol=1e-5)

    # torch backend matches numpy
    xt = torch.from_numpy(x)
    ht = quant.dequantize_int8(quant.int8_per_token(xt))
    assert isinstance(ht, torch.Tensor) and ht.dtype == torch.float32
    assert torch.allclose(ht.cpu(), torch.from_numpy(hat_tok), atol=1e-6)


def test_int4_error_bound() -> None:
    rng = np.random.default_rng(2)
    x = rng.standard_normal((16, 64)).astype(np.float32)
    pkg = quant.quantize_int4_group(x, group_size=16, scale_dtype="float32")
    hat = quant.dequantize_int4_group(pkg)
    assert hat.shape == x.shape and pkg["scale"].shape == (16, 4)
    assert np.abs(pkg["q"]).max() <= 7
    # per-group error bound: |err| <= group_scale / 2
    g = x.reshape(16, 4, 16)
    gscale = np.abs(g).max(axis=-1) / 7.0
    assert np.all(np.abs(hat - x).reshape(16, 4, 16) <= gscale[..., None] / 2 + 1e-5)
    err = quant.quant_error(x, hat)
    assert err["rel_l2"] < 0.10, err  # 4-bit symmetric group-16 on Gaussian data
    assert float(np.abs(hat).max()) <= float(np.abs(x).max()) + 1e-5

    pkg16 = quant.quantize_int4_group(x, group_size=16, scale_dtype="float16")
    assert quant.quant_error(x, quant.dequantize_int4_group(pkg16))["rel_l2"] < 0.10

    # storage math: 4096 elems, group 32, fp16 scales -> 2048 + 128*2 = 2304 B
    assert quant.int4_storage_bytes(4096, 32, 2) == 2304
    assert abs(quant.int4_storage_bytes(4096, 32, 2) / 4096 - 0.5625) < 1e-12


def test_sixbit_quant() -> None:
    rng = np.random.default_rng(3)
    x = rng.standard_normal((8, 64)).astype(np.float32)
    pkg = quant.quantize_6bit(x, group_size=16, scale_dtype="float16")
    assert pkg["packed"].shape == (8, 48) and pkg["scale"].shape == (8, 4)
    assert pkg["packed"].dtype == np.uint8 and int(pkg["packed"].max()) <= 255
    hat = quant.dequantize_6bit(pkg)
    err = quant.quant_error(x, hat)
    assert err["rel_l2"] < 0.03, err
    # per-group 6-bit error bound: 6 bits signed symmetric -> step = group_scale / 31
    g = x.reshape(8, 4, 16)
    gscale = np.abs(g).max(axis=-1) / 31.0
    assert np.all(np.abs(hat - x).reshape(8, 4, 16) <= gscale[..., None] / 2 + 1e-4)

    # storage: 6 bits per value + fp16 scale per group
    n, gs = 4096, 16
    assert quant.sixbit_storage_bytes(n, n // gs, 2) == 3072 + 512
    # 576 elements -> 432 data bytes + 36 fp16 scales (72 B) = 504 B
    assert quant.sixbit_storage_bytes(576, 576 // 16, 2) == 432 + 72

    # torch backend matches numpy
    pkg_t = quant.quantize_6bit(torch.from_numpy(x), group_size=16, scale_dtype="float16")
    hat_t = quant.dequantize_6bit(pkg_t)
    assert isinstance(hat_t, torch.Tensor) and hat_t.shape == x.shape
    assert torch.allclose(hat_t.cpu(), torch.from_numpy(hat), atol=1e-6)


# --------------------------------------------------------------------------- #
# 5-7: speculative decoding
# --------------------------------------------------------------------------- #
def test_spec_greedy_exact() -> None:
    for noise in (0.5, 0.0):
        res = speculative.run_markov_greedy_check(noise=noise)
        assert res["exact_match"], f"greedy mismatch at noise={noise}"
        assert res["tokens"] == res["baseline_tokens"]
    # identical draft: every round accepts K+1 tokens; 64 tokens -> 13 calls
    res0 = speculative.run_markov_greedy_check(noise=0.0)
    assert res0["acceptance_rate"] == 1.0
    assert res0["target_calls"] == 13 and res0["tokens_per_target_call"] <= 5.0
    # perturbed draft: still exact, but fewer tokens per target call
    res1 = speculative.run_markov_greedy_check(noise=0.5)
    assert 0.0 < res1["acceptance_rate"] < 1.0
    assert 1.0 < res1["tokens_per_target_call"] < 5.0

    # untrained tiny GPT: verification must still reproduce target greedy
    tiny = speculative.measure_tiny_speculative(train=False, max_new_tokens=16, k=4)
    assert tiny["exact_match"], "tiny GPT greedy mismatch"


def test_spec_rejection_distribution() -> None:
    r = speculative.run_rejection_check(seed=0, n_samples=8000)
    assert r["analytic_max_err"] < 1e-12, r["analytic_max_err"]
    assert r["valid_samples"], "invalid empirical samples"
    assert r["empirical_tv"] < 0.03, r["empirical_tv"]
    # with a large target/draft gap the residual branch is actually exercised
    assert r["target_draft_tv"] > 0.2, r["target_draft_tv"]

    # rejection-mode decoding still emits valid tokens when p != q
    target, draft = speculative.make_markov_pair(vocab=8, seed=0, noise=0.5)
    res = speculative.speculative_decode_markov(target, draft, [0], 48, k=4,
                                                mode="rejection", seed=1)
    assert len(res["tokens"]) == 48
    assert all(0 <= t < 8 for t in res["tokens"])
    assert 0.0 < res["acceptance_rate"] <= 1.0
    assert res["target_calls"] < res["baseline_target_calls"]


def test_spec_tiny_acceptance() -> None:
    res = speculative.measure_tiny_speculative(steps=120, seed=0, max_new_tokens=24, k=4)
    assert res["exact_match"], "speculative tiny output != target greedy"
    assert res["train"]["last_loss"] < 0.2, res["train"]
    assert res["acceptance_rate"] >= 0.6, res["acceptance_rate"]
    assert res["tokens_per_target_call"] > 2.0, res["tokens_per_target_call"]
    assert res["target_calls"] < res["baseline_target_calls"]


# --------------------------------------------------------------------------- #
# 8-9: prefix cache and paged allocator
# --------------------------------------------------------------------------- #
def test_prefix_cache_savings() -> None:
    res = prefix_cache.simulate_prefix_reuse(prefix_cache.demo_prompts())
    assert res["total_prompt_tokens"] == 171, res["total_prompt_tokens"]
    assert res["reused_tokens"] == 121, res["reused_tokens"]
    assert res["computed_tokens"] == 50, res["computed_tokens"]
    assert res["unique_cache_tokens"] == 50, res["unique_cache_tokens"]
    assert abs(res["prefill_savings"] - 121 / 171) < 1e-12
    assert [r["reused"] for r in res["rows"]] == [0, 24, 30, 16, 21, 30]

    c = prefix_cache.PrefixCache()
    assert c.match([1, 2, 3]) == 0 and c.insert([1, 2, 3]) == 3
    assert c.match([1, 2, 3, 4]) == 3
    assert c.insert([1, 2, 4]) == 1 and c.cached_tokens == 4
    assert c.match([1, 2, 4]) == 3 and c.match([9]) == 0


def test_paged_allocator() -> None:
    a = prefix_cache.simulate_paged_allocation(prefix_cache.DEMO_LENGTHS,
                                               max_len=128, block_size=16)
    assert a["used_tokens"] == 390 and a["naive_reserved"] == 1280
    assert a["naive_wasted"] == 890 and a["paged_blocks"] == 30
    assert a["paged_reserved"] == 480 and a["paged_wasted"] == 90
    assert abs(a["naive_frag_ratio"] - 890 / 1280) < 1e-12
    assert abs(a["paged_frag_ratio"] - 90 / 480) < 1e-12
    assert a["paged_frag_ratio"] < a["naive_frag_ratio"] / 2
    # every request wastes at most block_size - 1 tokens in paged mode
    for length in prefix_cache.DEMO_LENGTHS:
        waste = ((length + 15) // 16) * 16 - length
        assert 0 <= waste <= 15


# --------------------------------------------------------------------------- #
# 10-12: cache bytes and tiny GPT KV-cache checks
# --------------------------------------------------------------------------- #
def test_cache_bytes_math() -> None:
    cfg = TinyConfig(vocab_size=64, n_layer=3, n_head=4, n_kv_head=2, n_embd=128, block_size=256)
    assert cfg.head_dim == 32
    # formula matches Month 06: 2 * B * T * L * n_kv * D * bytes
    assert kv_cache_bytes_formula(cfg, 1, 100, 2, n_kv_head=4) == 2 * 1 * 100 * 3 * 4 * 32 * 2
    mha = kv_cache_bytes_formula(cfg, 1, 100, 2, n_kv_head=4)
    gqa = kv_cache_bytes_formula(cfg, 1, 100, 2, n_kv_head=2)
    mqa = kv_cache_bytes_formula(cfg, 1, 100, 2, n_kv_head=1)
    assert mha == 2 * gqa == 4 * mqa

    # Llama-3-8B anchor (32 layers, 8 KV heads, head_dim 128, fp16): 128 KiB/token
    llama = TinyConfig(vocab_size=128, n_layer=32, n_head=32, n_kv_head=8, n_embd=4096,
                       block_size=8192)
    assert kv_cache_bytes_formula(llama, 1, 1, 2) == 128 * 1024
    assert kv_cache_bytes_formula(llama, 1, 8192, 2) == 1024 ** 3  # 1 GiB at 8K context

    # quantization ratios on an 8K-token GQA cache
    n = 2 * 1 * 8192 * 32 * 8 * 128  # 536,870,912 elements
    fp16 = n * 2
    int8 = quant.int8_storage_bytes(n, n // 128, 4)  # one fp32 scale per token vector
    assert abs(fp16 / int8 - 2.0 / (1.0 + 4.0 / 128)) < 1e-9
    six = quant.sixbit_storage_bytes(n, n // 16, 2)
    assert abs(six / n - 0.875) < 1e-12          # 0.75 B data + 0.125 B scales
    assert abs(fp16 / six - 16 / 7) < 1e-9       # 2.286x vs fp16


def test_tiny_cache_equivalence() -> None:
    device = device_auto()
    torch.manual_seed(0)
    cfg = TinyConfig(vocab_size=32, n_layer=2, n_head=4, n_kv_head=2, n_embd=64, block_size=64)
    model = TinyGPT(cfg).to(device).eval()
    x = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3]], device=device)
    full, _ = model(x)
    logits, past = model(x[:, :6], use_cache=True)
    assert (logits - full[:, :6]).abs().max().item() < 1e-5
    outs = []
    for i in range(6, 16):
        lg, past = model(x[:, i:i + 1], past_kv=past, use_cache=True)
        outs.append(lg)
    dec = torch.cat(outs, dim=1)
    assert (dec - full[:, 6:16]).abs().max().item() < 1e-5
    # cache stores KV heads before repeat_kv
    assert past[0][0].shape == (1, cfg.n_kv_head, 16, cfg.head_dim), past[0][0].shape
    # greedy generation with and without cache gives identical tokens
    g1 = generate_greedy(model, x[:, :5], 8, use_cache=True)
    g2 = generate_greedy(model, x[:, :5], 8, use_cache=False)
    assert torch.equal(g1, g2)


def test_quantized_kv_cache() -> None:
    device = device_auto()
    torch.manual_seed(0)
    cfg = TinyConfig(vocab_size=32, n_layer=2, n_head=4, n_kv_head=2, n_embd=64, block_size=64)
    model = TinyGPT(cfg).to(device).eval()
    prompt = torch.randint(0, 32, (1, 16), generator=torch.Generator().manual_seed(1)).to(device)
    logits0, cache = model(prompt, use_cache=True)
    nxt = logits0[:, -1].argmax(dim=-1, keepdim=True)
    base, _ = model(nxt, past_kv=cache, use_cache=False)

    # int8 per-token
    qc = []
    for k, v in cache:
        kq = quant.dequantize_int8(quant.int8_per_token(k))
        vq = quant.dequantize_int8(quant.int8_per_token(v))
        qc.append((kq.to(device), vq.to(device)))
    qlogits, _ = model(nxt, past_kv=qc, use_cache=False)
    d8 = (qlogits - base).abs().max().item()
    assert np.isfinite(d8) and d8 < 0.05, d8

    # 6-bit group-16 with fp16 scales (head_dim=16 -> one group per vector)
    qc = []
    for k, v in cache:
        kq = quant.dequantize_6bit(quant.quantize_6bit(k, group_size=16, scale_dtype="float16"))
        vq = quant.dequantize_6bit(quant.quantize_6bit(v, group_size=16, scale_dtype="float16"))
        qc.append((kq.to(device), vq.to(device)))
    qlogits6, _ = model(nxt, past_kv=qc, use_cache=False)
    d6 = (qlogits6 - base).abs().max().item()
    assert np.isfinite(d6) and d6 < 0.10, d6
    # quantized cache is still a valid float tensor on the same device
    assert qlogits6.shape == base.shape and qlogits6.dtype == torch.float32


CHECKS = [
    ("6-bit pack/unpack exact roundtrip", test_pack6_roundtrip),
    ("int8 per-token/per-channel error bound", test_int8_error_bound),
    ("int4 group quant error bound + storage bytes", test_int4_error_bound),
    ("6-bit quant roundtrip + packing bytes", test_sixbit_quant),
    ("speculative greedy matches target greedy exactly", test_spec_greedy_exact),
    ("speculative rejection sampling preserves target distribution", test_spec_rejection_distribution),
    ("speculative tiny GPT acceptance rate", test_spec_tiny_acceptance),
    ("prefix cache reuse and prefill savings", test_prefix_cache_savings),
    ("paged allocator fragmentation", test_paged_allocator),
    ("KV cache bytes MHA/GQA/MQA + quant ratios", test_cache_bytes_math),
    ("tiny GPT KV-cache decode matches full forward", test_tiny_cache_equivalence),
    ("quantized KV cache keeps next-token logits close", test_quantized_kv_cache),
]


def run_checks(verbose: bool = True):
    """Run all checks; returns (passed_count, failures)."""
    failures = []
    for name, fn in CHECKS:
        try:
            fn()
            if verbose:
                print(f"  [PASS] {name}")
        except Exception as exc:  # noqa: BLE001
            failures.append((name, exc))
            if verbose:
                print(f"  [FAIL] {name}: {exc}")
    return len(CHECKS) - len(failures), failures


def main() -> int:
    print("P4 inference lab self-check")
    passed, failures = run_checks(verbose=True)
    if failures:
        print(f"\n{len(failures)} check(s) FAILED")
        return 1
    print("\nAll checks PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

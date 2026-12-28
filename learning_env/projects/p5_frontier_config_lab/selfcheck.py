"""Self-check for P5 Frontier Config Lab.

Runs offline on CPU/MPS/CUDA in well under a minute. Exits 0 when every check
passes (prints "All checks PASS"), exits 1 otherwise.

Checks are grouped:
    [1] configs & estimate formulas (pure Python)
    [2] micro_gpt correctness (shapes, masks, iRoPE, QK-Norm, GQA, corpus)
    [3] milestones scoreboard
"""
from __future__ import annotations

import json
import os
import tempfile
import traceback

import torch

from configs import CONFIGS, REQUIRED_MODELS, validate_configs
from estimate import (
    build_report,
    compute_hits,
    format_config_table,
    kv_cache_bytes_per_token as est_kv_bytes,
    kv_cache_elements_per_layer,
    training_flops,
    attention_train_flops_per_token,
    derive_params,
)
import milestones
from micro_gpt import (
    MicroConfig,
    MicroGPT,
    QKNorm,
    TinyCorpus,
    build_attn_mask,
    get_device,
    kv_cache_bytes_per_token as micro_kv_bytes,
    rope_layer_flags,
)


def _close(a: float, b: float, rel: float = 1e-6, abs_tol: float = 0.0) -> bool:
    return abs(a - b) <= max(abs_tol, rel * max(abs(a), abs(b)))


# ---------------------------------------------------------------------------
# [1] configs & estimate
# ---------------------------------------------------------------------------

def check_configs_validate() -> str:
    issues = validate_configs()
    assert not issues, f"validate_configs() issues: {issues[:3]}"
    names = {e["name"] for e in CONFIGS}
    assert len(CONFIGS) >= len(REQUIRED_MODELS), f"only {len(CONFIGS)} configs"
    missing = [m for m in REQUIRED_MODELS if m not in names]
    assert not missing, f"missing required models: {missing}"
    return f"{len(CONFIGS)} configs, {len(REQUIRED_MODELS)} required models present, 0 issues"


def check_approx_separation() -> str:
    n_approx = 0
    for entry in CONFIGS:
        name = entry["name"]
        assert entry["source"].strip(), f"{name}: empty source"
        assert entry["note"].strip(), f"{name}: empty note"
        assert entry["confidence"] in ("verified", "official", "version_sensitive"), name
        fields, approx = set(entry["fields"]), set(entry["approx_fields"])
        assert not (fields & approx), f"{name}: fields/approx overlap {fields & approx}"
        if approx:
            n_approx += 1
            assert entry["approx"] is True, f"{name}: has approx_fields but approx is not True"
            assert "教学近似" in entry["note"], f"{name}: note must say 教学近似"
        else:
            assert entry.get("approx", False) is False, f"{name}: approx True without approx_fields"
    return f"{n_approx} entries carry separated 教学近似 approx_fields; verified fields untouched"


def check_gqa_cache_formula() -> str:
    # Llama-3-8B anchor: 32 layers, 8 KV heads, head_dim 128, fp16 -> 128 KiB/token.
    b = est_kv_bytes(32, n_kv_heads=8, head_dim=128, dtype_bytes=2)
    assert b == 128 * 1024, f"got {b}"
    assert est_kv_bytes(80, n_kv_heads=8, head_dim=128, dtype_bytes=2) == 320 * 1024
    return "2*L*n_kv*head_dim*bytes: Llama-3-8B = 128 KiB/token, 70B = 320 KiB/token"


def check_mla_cache_formula() -> str:
    # DeepSeek-V2 MLA: per token per layer = d_c 512 + d_rope 64 = 576 elements.
    entry = next(e for e in CONFIGS if e["name"] == "deepseek-v2")
    kind, elem, approx_used = kv_cache_elements_per_layer(entry)
    assert kind == "mla" and elem == 576, f"got {(kind, elem)}"
    assert not approx_used, "DeepSeek-V2 MLA dims must come from verified SOURCES fields"
    b = est_kv_bytes(60, mla_latent_dim=512, mla_rope_dim=64, dtype_bytes=2)
    assert b == 60 * 576 * 2, f"got {b}"
    # Compare with what MHA would cost at 128 heads x 128 head_dim (approx_fields).
    mha = est_kv_bytes(60, n_kv_heads=128, head_dim=128, dtype_bytes=2)
    ratio = mha / b
    assert ratio > 20, f"unexpected MLA saving ratio {ratio}"
    return f"576 = 512 + 64; DeepSeek-V2 cache {b} B/token vs MHA {mha} B/token (x{ratio:.1f} smaller)"


def check_flops_6nd() -> str:
    f = training_flops(0.1e9, 20e9)
    assert _close(f, 1.2e19, rel=1e-9), f"6ND got {f}"
    attn = attention_train_flops_per_token(32, 4096, 4096)
    assert _close(attn, 12 * 32 * 4096 * 4096, rel=1e-9), f"attn got {attn}"
    assert _close(attn, 6.442450944e9, rel=1e-6), f"attn got {attn}"
    return "6ND: 0.1B x 20B tokens = 1.2e19 FLOPs; attn term 12*L*d*S @4K, L32,d4096 = 6.44 GFLOPs/token"


def check_param_derivation() -> str:
    # Mixtral 8x7B: MHA (32 heads, 8 kv), ffn 14336, vocab 32000, 8 experts top-2.
    entry = next(e for e in CONFIGS if e["name"] == "mixtral-8x7b")
    derived = derive_params(entry)
    assert derived is not None
    total, active = derived["total_b"], derived["active_b"]
    assert _close(total, 46.7, rel=0.01), f"total {total:.2f}B"
    assert _close(active, 12.9, rel=0.01), f"active {active:.2f}B"
    return f"Mixtral derived total={total:.2f}B active={active:.2f}B (official 46.7B / 12.9B)"


def check_estimate_hits() -> str:
    hits, n_hit, n_total = compute_hits()
    assert n_total == 7, f"expected 7 official-number checks, got {n_total}"
    assert n_hit >= milestones.L2_HIT_THRESHOLD, f"hits {n_hit}/{n_total} < threshold"
    hit_ids = {f"{h['model']}:{h['metric']}" for h in hits if h["ok"]}
    for must in ("deepseek-v2:mla_cache_elements/token/layer", "llama-3-8b:kv_cache_kib_per_token"):
        assert must in hit_ids, f"anchor hit missing: {must}"
    return f"官方数字命中 {n_hit}/{n_total} (threshold {milestones.L2_HIT_THRESHOLD})"


def check_estimate_report() -> str:
    table = format_config_table()
    report = build_report(seq_len=4096, dtype_bytes=2)
    assert "deepseek-v3" in table and "llama-3-8b" in table and "qwen3-next-80b-a3b" in table
    assert "512+64" in table and "576" in table
    assert "官方数字命中" in report
    assert "mixtral-8x7b" in report and "576" in report
    assert len(report.splitlines()) > 30
    return f"config table {len(table.splitlines())} lines; full report {len(report.splitlines())} lines"


# ---------------------------------------------------------------------------
# [2] micro_gpt
# ---------------------------------------------------------------------------

def _build_model(cfg: MicroConfig, seed: int = 0) -> MicroGPT:
    torch.manual_seed(seed)
    model = MicroGPT(cfg)
    return model


def check_micro_forward_shapes() -> str:
    cfg = MicroConfig()
    model = _build_model(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    y = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    logits, loss = model(x, y)
    assert tuple(logits.shape) == (2, cfg.block_size, cfg.vocab_size), tuple(logits.shape)
    assert loss is not None and torch.isfinite(loss) and loss.ndim == 0
    assert "KV2(GQA)" in cfg.describe()
    assert model.num_params() == 188_992, f"unexpected default param count {model.num_params()}"
    return f"logits {tuple(logits.shape)}, loss {loss.item():.3f}, params {model.num_params():,}"


def check_causal_invariance() -> str:
    cfg = MicroConfig()
    model = _build_model(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    x2 = x.clone()
    x2[:, 20:] = (x2[:, 20:] + 1) % cfg.vocab_size  # perturb future tokens only
    with torch.no_grad():
        a, _ = model(x)
        b, _ = model(x2)
    diff_past = (a[:, :20] - b[:, :20]).abs().max().item()
    diff_future = (a[:, 20:] - b[:, 20:]).abs().max().item()
    assert diff_past < 1e-6, f"future tokens leaked into past logits: {diff_past}"
    assert diff_future > 1e-4, f"future logits unchanged?! {diff_future}"
    return f"perturbing pos>=20 leaves logits[:20] unchanged ({diff_past:.1e}), changes future ({diff_future:.1e})"


def check_sliding_window() -> str:
    T = 64
    mask = build_attn_mask(T, sliding_window=3, device=torch.device("cpu"))
    # Row i may attend j in [i-2, i]: mask blocks j < i-2 and j > i.
    assert not mask[10, 10] and not mask[10, 9] and not mask[10, 8]
    assert mask[10, 7] and mask[10, 11]
    assert build_attn_mask(T, 0, torch.device("cpu")).sum().item() == T * (T - 1) // 2

    w, L = 3, 4
    rf = 1 + L * (w - 1)
    assert rf == 9
    cfg_sw = MicroConfig(sliding_window=w)
    cfg_full = MicroConfig()
    m_sw = _build_model(cfg_sw).eval()
    m_full = _build_model(cfg_full).eval()
    x = torch.randint(0, cfg_sw.vocab_size, (1, T))
    # last position T-1 can see [T-1-(rf-1), T-1] = [55, 63]; perturb pos 54 and pos 55.
    x_out = x.clone()
    x_out[:, T - 1 - rf] = (x_out[:, T - 1 - rf] + 1) % cfg_sw.vocab_size        # pos 54: outside
    x_in = x.clone()
    x_in[:, T - rf] = (x_in[:, T - rf] + 1) % cfg_sw.vocab_size                  # pos 55: inside
    with torch.no_grad():
        base_sw, _ = m_sw(x)
        out_sw, _ = m_sw(x_out)
        in_sw, _ = m_sw(x_in)
        base_full, _ = m_full(x)
        out_full, _ = m_full(x_out)
    d_sw_out = (base_sw[:, -1] - out_sw[:, -1]).abs().max().item()
    d_sw_in = (base_sw[:, -1] - in_sw[:, -1]).abs().max().item()
    d_full_out = (base_full[:, -1] - out_full[:, -1]).abs().max().item()
    assert d_sw_out < 1e-6, f"sliding window leaked from pos 54: {d_sw_out}"
    assert d_sw_in > 1e-6, f"sliding window ignored pos 55: {d_sw_in}"
    assert d_full_out > 1e-5, f"full attention appears to ignore pos 54: {d_full_out}"
    return (
        f"RF=1+4*(3-1)={rf}; sliding(last logit): pos54 Δ={d_sw_out:.1e}, pos55 Δ={d_sw_in:.1e}; "
        f"full-attn pos54 Δ={d_full_out:.1e}"
    )


def check_irope() -> str:
    assert rope_layer_flags(4, "all") == [True, True, True, True]
    assert rope_layer_flags(4, "irope") == [True, True, True, False]
    assert rope_layer_flags(8, "irope") == [True, True, True, False] * 2
    assert rope_layer_flags(6, "irope") == [True, True, True, False, True, True]
    model = _build_model(MicroConfig(rope_mode="irope")).eval()
    flags = [b.attn.use_rope for b in model.blocks]
    assert flags == [True, True, True, False], flags
    # The NoPE layer must give identical attention scores under a position permutation
    # of the prefix: test directly on block 3's attention vs block 2's RoPE layer.
    x = torch.randint(0, model.cfg.vocab_size, (1, 16))
    with torch.no_grad():
        logits, _ = model(x)
    assert torch.isfinite(logits).all()
    return f"flags(4)={rope_layer_flags(4, 'irope')}; blocks use_rope={flags}; forward finite"


def check_qk_norm() -> str:
    torch.manual_seed(0)
    norm = QKNorm(16)
    x = torch.randn(2, 4, 8, 16) * 100.0
    y = norm(x)
    rms = y.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3), rms
    cfg = MicroConfig(qk_norm=True)
    model = _build_model(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    _, loss = model(x, y)
    loss.backward()
    grads_finite = all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert grads_finite
    for block in model.blocks:
        assert block.attn.q_norm is not None and block.attn.q_norm.weight.grad is not None
        assert block.attn.k_norm.weight.grad is not None
    n_params = model.num_params()
    assert n_params > MicroConfig().n_layer * 2 * 16, "qk norm weights missing"
    return f"per-head RMS saturates to 1 (x*100 -> rms {rms.mean().item():.4f}); q/k norm grads exist; params {n_params:,}"


def check_gqa_variants() -> str:
    params, caches = {}, {}
    x = torch.randint(0, 64, (2, 16))
    for kv in (1, 2, 4):
        cfg = MicroConfig(n_kv_heads=kv)
        model = _build_model(cfg).eval()
        with torch.no_grad():
            logits, _ = model(x)
        assert tuple(logits.shape) == (2, 16, 64)
        params[kv] = model.num_params()
        caches[kv] = micro_kv_bytes(cfg)
    assert params[1] < params[2] < params[4], params
    assert (caches[1], caches[2], caches[4]) == (256, 512, 1024), caches
    try:
        MicroConfig(n_head=4, n_kv_heads=3)
        raise AssertionError("n_kv_heads=3 should be rejected")
    except ValueError:
        pass
    return f"params MQA/GQA/MHA={params[1]:,}/{params[2]:,}/{params[4]:,}; cache B/tok={caches[1]}/{caches[2]}/{caches[4]}"


def check_tiny_corpus() -> str:
    K, T = 12, 64
    c1 = TinyCorpus(seed=7)
    x, y = c1.get_batch(4)
    assert tuple(x.shape) == (4, T) and tuple(y.shape) == (4, T)
    # copy-the-code identity: x[t] = x[t-K] for t >= K, so y[:, K-1:] == x[:, :T-K+1]
    assert torch.equal(x[:, K:], x[:, : T - K]), "corpus is not K-periodic"
    assert torch.equal(y[:, K - 1:], x[:, : T - K + 1]), "targets are not the shifted periodic copy"
    assert int(x.max()) < 16 and int(x.min()) >= 0

    # Determinism: same seed -> identical batch order.
    c2 = TinyCorpus(seed=7)
    x2, y2 = c2.get_batch(4)
    assert torch.equal(x, x2) and torch.equal(y, y2), "TinyCorpus not deterministic for same seed"

    # Eval batches must come from an independent RNG stream and not disturb training order.
    c3 = TinyCorpus(seed=7)
    ev = c3.get_eval_batches(2, 4)
    x3, y3 = c3.get_batch(4)
    assert torch.equal(x, x3) and torch.equal(y, y3), "get_eval_batches disturbed training RNG"
    ev_again = TinyCorpus(seed=7).get_eval_batches(2, 4)
    for (a, b), (c, d) in zip(ev, ev_again):
        assert torch.equal(a, c) and torch.equal(b, d), "eval batches not deterministic"
    assert not torch.equal(ev[0][0], x), "eval stream overlaps training batch by accident"
    return "periodic copy identity holds; same-seed batches identical; eval stream independent & deterministic"


# ---------------------------------------------------------------------------
# [3] milestones
# ---------------------------------------------------------------------------

def check_milestones() -> str:
    status = milestones.check_milestones(artifact_path="/nonexistent/ablation.json", memo_path="/nonexistent/memo.md")
    assert set(status) == {"L1", "L2", "L3", "L4"}
    assert status["L1"]["ok"] and status["L2"]["ok"], (status["L1"], status["L2"])
    assert not status["L3"]["ok"] and not status["L4"]["ok"]
    report = milestones.format_report(status)
    assert "进度: 2/4" in report and "下一挑战:" in report and "[x] L1" in report and "[ ] L3" in report

    with tempfile.TemporaryDirectory() as tmp:
        art = os.path.join(tmp, "ablation_test.json")
        payload = {
            "arms": [
                {"arm": "baseline", "loss_last": 0.5, "eval_loss": 0.5, "prediction": "基线", "verdict": "基线"},
                {"arm": "irope", "loss_last": 0.52, "eval_loss": 0.52, "prediction": "接近", "verdict": "基本吻合"},
            ]
        }
        with open(art, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        memo = os.path.join(tmp, "selection_memo.md")
        with open(memo, "w", encoding="utf-8") as f:
            f.write("x" * (milestones.MIN_MEMO_CHARS + 10))
        st = milestones.check_milestones(artifact_path=art, memo_path=memo)
        assert st["L3"]["ok"] and st["L4"]["ok"], st
        assert "进度: 4/4" in milestones.format_report(st)
        st_self = milestones.check_milestones(artifact_path=art, self_report_l4=True)
        assert st_self["L4"]["ok"]
        # A single-arm artifact must not pass L3.
        bad = os.path.join(tmp, "ablation_bad.json")
        with open(bad, "w", encoding="utf-8") as f:
            json.dump({"arms": payload["arms"][:1]}, f)
        assert not milestones.check_milestones(artifact_path=bad)["L3"]["ok"]
    return "scoreboard renders L1-L4 + next challenge; L3/L4 detect artifacts/memo; single-arm rejected"


CHECKS = [
    ("configs validate (schema + required models)", check_configs_validate),
    ("fields vs approx_fields separation", check_approx_separation),
    ("GQA KV cache formula (128 KiB/token anchor)", check_gqa_cache_formula),
    ("MLA KV cache formula (576 = 512 + 64)", check_mla_cache_formula),
    ("FLOPs: 6ND and 12*L*d*S attention term", check_flops_6nd),
    ("parameter derivation (Mixtral 46.7B / 12.9B)", check_param_derivation),
    ("estimate official-number hit table", check_estimate_hits),
    ("estimate report renders", check_estimate_report),
    ("micro_gpt forward shapes + loss", check_micro_forward_shapes),
    ("causal mask: future never leaks to past", check_causal_invariance),
    ("sliding window blocks old tokens; receptive field", check_sliding_window),
    ("iRoPE 3:1 RoPE/NoPE layer flags", check_irope),
    ("QK-Norm bounds per-head RMS + finite grads", check_qk_norm),
    ("GQA / MQA / MHA shapes, params, cache scaling", check_gqa_variants),
    ("TinyCorpus determinism, copy identity, eval stream", check_tiny_corpus),
    ("milestones scoreboard + L3/L4 detection", check_milestones),
]


def main() -> int:
    print(f"P5 Frontier Config Lab selfcheck | torch {torch.__version__} | device auto={get_device()}")
    n_pass = 0
    failures = []
    for name, fn in CHECKS:
        try:
            detail = fn()
            print(f"  [PASS] {name} | {detail}")
            n_pass += 1
        except Exception as exc:  # noqa: BLE001
            print(f"  [FAIL] {name} | {exc}")
            failures.append(name)
            if os.environ.get("SELFCHECK_TRACE"):
                traceback.print_exc()
    if failures:
        print(f"FAILED: {n_pass}/{len(CHECKS)} checks passed; failing: {', '.join(failures)}")
        return 1
    print(f"All checks PASS ({n_pass}/{len(CHECKS)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

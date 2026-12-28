"""Self-check for the P3 tiny MoE project.

Run:
    python selfcheck.py

Covers: top-k gate normalisation and selection, selection-only aux-loss-free
bias, bias update direction and toy balancing, shared-expert parameters,
active/total parameter accounting, MoE/dense forward shapes, aux loss formula,
single-batch overfit, deterministic data/model init, analysis arithmetic and
milestone scoreboard logic.

Exit codes: 0 = all checks pass, 1 = at least one check failed (or torch missing).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import replace

import numpy as np
import torch

import analysis
import milestones
from data import CharDataset, make_datasets
from model import (
    MoEFFN,
    MoEGPTConfig,
    TinyMoEGPT,
    aux_loss_free_bias_update,
    build_config,
    parameter_report,
    route_topk,
    usage_metrics,
)

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")
FAILS: list[tuple[str, Exception]] = []
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, ""))
        print(f"  [PASS] {name}")
    except Exception as exc:  # noqa: BLE001
        FAILS.append((name, exc))
        RESULTS.append((name, False, str(exc)))
        print(f"  [FAIL] {name}: {exc}")


# --------------------------------------------------------------------------- #
# 1. routing
# --------------------------------------------------------------------------- #
def test_top_k_gate_and_selection() -> None:
    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]], dtype=torch.float32)
    bias = torch.tensor([0.0, 0.0, 0.0, 0.6])
    gates, idx = route_topk(probs, bias, top_k=2)
    # selection uses probs + bias: expert 3 (0.05+0.6) and expert 0 (0.5)
    assert idx[0].tolist() == [3, 0], idx
    # gate weights come from the unbiased probs, renormalised over top-k
    sel_probs = probs[0, idx[0]]
    expected = sel_probs / sel_probs.sum()
    assert torch.allclose(gates[0], expected, atol=1e-6), gates
    assert abs(float(gates.sum()) - 1.0) < 1e-6

    # without bias, top-2 are experts 0 and 1; renormalised gates 0.5/0.8, 0.3/0.8
    gates0, idx0 = route_topk(probs, None, top_k=2)
    assert idx0[0].tolist() == [0, 1], idx0
    assert torch.allclose(gates0[0], torch.tensor([0.5, 0.3]) / 0.8, atol=1e-6)

    # multi-row random check
    torch.manual_seed(0)
    probs = torch.softmax(torch.randn(64, 6), dim=-1)
    bias = torch.tensor([0.1, -0.2, 0.0, 0.3, -0.1, 0.2])
    gates, idx = route_topk(probs, bias, top_k=3)
    assert gates.shape == (64, 3) and idx.shape == (64, 3)
    assert torch.allclose(gates.sum(dim=-1), torch.ones(64), atol=1e-5)
    for row in range(64):
        assert len(set(idx[row].tolist())) == 3
        expected_idx = torch.topk(probs[row] + bias, 3).indices
        assert set(idx[row].tolist()) == set(expected_idx.tolist())
        gathered = probs[row, idx[row]]
        assert torch.allclose(gates[row], gathered / gathered.sum(), atol=1e-6)
    # top_k=1 always gives gate weight 1.0
    g1, _ = route_topk(probs, bias, top_k=1)
    assert torch.allclose(g1, torch.ones(64, 1))


# --------------------------------------------------------------------------- #
# 2. aux-loss-free bias direction + buffer semantics
# --------------------------------------------------------------------------- #
def test_bias_update_direction() -> None:
    bias = torch.zeros(4)
    updated = aux_loss_free_bias_update(bias, torch.tensor([10.0, 2.0, 2.0, 2.0]), gamma=0.1)
    # overloaded expert 0 -> bias decreases; underloaded -> bias increases
    assert torch.allclose(updated, torch.tensor([-0.1, 0.1, 0.1, 0.1]), atol=1e-6), updated
    assert torch.allclose(bias, torch.zeros(4))  # input not mutated
    equal = aux_loss_free_bias_update(torch.zeros(4), torch.tensor([5.0, 5.0, 5.0, 5.0]), 0.1)
    assert torch.allclose(equal, torch.zeros(4))

    ffn = MoEFFN(8, 16, n_experts=4, top_k=2)
    assert "routing_bias" in dict(ffn.named_buffers())
    assert "routing_bias" not in dict(ffn.named_parameters())
    assert not ffn.routing_bias.requires_grad
    ffn.update_routing_bias(torch.tensor([10, 2, 2, 2]), gamma=0.1)
    assert torch.allclose(ffn.routing_bias, torch.tensor([-0.1, 0.1, 0.1, 0.1]), atol=1e-6)

    cfg = MoEGPTConfig(
        vocab_size=27, n_layer=2, n_head=2, n_embd=32, block_size=8, d_ff=48,
        n_experts=4, top_k=2, shared_experts=1,
    )
    model = TinyMoEGPT(cfg)
    model.update_routing_bias(
        [torch.tensor([8, 2, 2, 2]), torch.tensor([2, 2, 2, 8])], gamma=0.1
    )
    assert torch.allclose(model.blocks[0].ffn.routing_bias, torch.tensor([-0.1, 0.1, 0.1, 0.1]), atol=1e-6)
    assert torch.allclose(model.blocks[1].ffn.routing_bias, torch.tensor([0.1, 0.1, 0.1, -0.1]), atol=1e-6)


# --------------------------------------------------------------------------- #
# 3. bias balances a skewed router toy
# --------------------------------------------------------------------------- #
def test_bias_balances_skewed_router() -> None:
    torch.manual_seed(0)
    T, d, E, k = 256, 16, 4, 2
    ffn = MoEFFN(d, 32, n_experts=E, top_k=k, shared_experts=0)
    with torch.no_grad():
        ffn.gate.weight.zero_()
        # nn.Linear weight is (n_experts, d_model): one row per expert.
        # A mild positive/negative row pattern over inputs with positive mean
        # makes experts 0 and 1 win top-2 for every token at init.
        ffn.gate.weight[0, :] = 0.050
        ffn.gate.weight[1, :] = 0.040
        ffn.gate.weight[2, :] = -0.050
        ffn.gate.weight[3, :] = -0.040
    x = 0.5 + 0.5 * torch.randn(2, T // 2, d)

    def snapshot():
        with torch.no_grad():
            _, st = ffn(x)
        return st["counts"], usage_metrics(st["counts"])

    counts0, u0 = snapshot()
    assert u0["imbalance"] > 1.9, u0
    for _ in range(600):
        counts, _ = snapshot()
        with torch.no_grad():
            ffn.update_routing_bias(counts, gamma=0.002)
    counts1, u1 = snapshot()
    assert u1["imbalance"] < 1.15, (u0["imbalance"], u1["imbalance"], counts1.tolist())
    assert u1["imbalance"] < u0["imbalance"] * 0.65
    assert u1["norm_entropy"] > u0["norm_entropy"], (u0["norm_entropy"], u1["norm_entropy"])
    assert abs(sum(u1["utilization"]) - 1.0) < 1e-6


# --------------------------------------------------------------------------- #
# 4/5. parameters
# --------------------------------------------------------------------------- #
def test_shared_expert_adds_params() -> None:
    base = MoEGPTConfig(
        vocab_size=27, n_layer=2, n_head=4, n_embd=32, block_size=8, d_ff=48,
        n_experts=4, top_k=2, shared_experts=0,
    )
    with_shared = replace(base, shared_experts=1)
    r0 = parameter_report(TinyMoEGPT(base))
    r1 = parameter_report(TinyMoEGPT(with_shared))
    expert_numel = 2 * base.n_embd * base.d_ff
    added = base.n_layer * expert_numel
    assert r1["total"] - r0["total"] == added, (r0["total"], r1["total"])
    assert r1["active"] - r0["active"] == added
    assert r0["breakdown"]["shared_experts"] == 0
    assert r1["breakdown"]["shared_experts"] == added
    assert r1["breakdown"]["routed_experts_total"] == r0["breakdown"]["routed_experts_total"]


def test_active_total_param_counts() -> None:
    cfg = build_config("smoke", vocab_size=27)
    model = TinyMoEGPT(cfg)
    rep = parameter_report(model)
    per_expert = 2 * cfg.n_embd * cfg.d_ff
    assert rep["breakdown"]["routed_experts_total"] == cfg.n_layer * cfg.n_experts * per_expert
    assert rep["breakdown"]["routed_experts_active"] == cfg.n_layer * cfg.top_k * per_expert
    assert rep["breakdown"]["shared_experts"] == cfg.n_layer * cfg.shared_experts * per_expert
    assert rep["inactive"] == cfg.n_layer * (cfg.n_experts - cfg.top_k) * per_expert
    assert rep["active"] == rep["total"] - rep["inactive"]
    assert rep["active"] < rep["total"]
    assert 0.0 < rep["active_fraction"] < 1.0
    b = rep["breakdown"]
    manual_active = (
        b["embedding"] + b["attention"] + b["ffn_dense"] + b["router"]
        + b["shared_experts"] + b["routed_experts_active"] + b["norm_and_other"]
    )
    assert manual_active == rep["active"], (manual_active, rep["active"])
    assert "routed_experts_active" in b and "routed_experts_total" in b

    dense_cfg = build_config("smoke", vocab_size=27, n_experts=0)
    rep_dense = parameter_report(TinyMoEGPT(dense_cfg))
    assert rep_dense["active"] == rep_dense["total"]
    assert rep_dense["inactive"] == 0
    assert rep_dense["active_fraction"] == 1.0
    assert rep_dense["breakdown"]["routed_experts_total"] == 0


# --------------------------------------------------------------------------- #
# 6. forward shapes / backward / aux loss
# --------------------------------------------------------------------------- #
def test_moe_forward_shapes_and_backward() -> None:
    cfg = MoEGPTConfig(
        vocab_size=27, n_layer=2, n_head=2, n_embd=32, block_size=12, d_ff=48,
        n_experts=4, top_k=2, shared_experts=1, aux_loss_coef=0.1,
    )
    torch.manual_seed(0)
    model = TinyMoEGPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (3, cfg.block_size))
    y = torch.randint(0, cfg.vocab_size, (3, cfg.block_size))
    logits, loss, stats = model(x, y)
    assert logits.shape == (3, cfg.block_size, cfg.vocab_size), logits.shape
    assert loss.ndim == 0 and torch.isfinite(loss), loss
    assert stats["is_moe"] and len(stats["counts"]) == cfg.n_layer
    tokens = 3 * cfg.block_size
    for c in stats["counts"]:
        assert c.shape == (cfg.n_experts,) and int(c.sum()) == tokens * cfg.top_k
    assert int(stats["counts_total"].sum()) == tokens * cfg.top_k * cfg.n_layer
    usage = stats["usage"]
    assert abs(sum(usage["utilization"]) - 1.0) < 1e-6
    assert 0.0 <= usage["entropy"] <= math.log(cfg.n_experts) + 1e-5
    assert usage["imbalance"] >= 1.0 - 1e-6
    assert torch.isfinite(stats["aux_loss"]) and float(stats["aux_loss"].detach()) > 0

    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {name}"

    # dense path still works and reports no MoE stats
    dense_cfg = replace(cfg, n_experts=0, shared_experts=0, top_k=1, aux_loss_coef=0.0)
    dense = TinyMoEGPT(dense_cfg)
    dlogits, dloss, dstats = dense(x, y)
    assert dlogits.shape == (3, cfg.block_size, cfg.vocab_size)
    assert dloss.ndim == 0 and torch.isfinite(dloss)
    assert not dstats["is_moe"] and dstats["counts"] == []


def test_aux_loss_formula() -> None:
    ffn = MoEFFN(8, 16, n_experts=4, top_k=2)
    with torch.no_grad():
        ffn.gate.weight.zero_()
        x = torch.ones(2, 4, 8) * 0.5
        _, st = ffn(x)
    # uniform router probs -> aux = E * sum(f_i * P_i) = E * (1/E) = 1.0
    assert abs(float(st["aux_loss"].detach()) - 1.0) < 1e-5, float(st["aux_loss"].detach())

    torch.manual_seed(0)
    with torch.no_grad():
        ffn.gate.weight.normal_(0.0, 0.5)
    x = torch.randn(2, 4, 8)
    _, st = ffn(x)
    with torch.no_grad():
        probs = torch.softmax(ffn.gate(x.reshape(-1, 8)), dim=-1)
        top1 = st["indices"][:, 0]
        f = torch.bincount(top1.cpu(), minlength=4).float() / float(x.shape[0] * x.shape[1])
        expected = 4.0 * (f * probs.mean(dim=0)).sum()
    assert abs(float(st["aux_loss"].detach()) - float(expected)) < 1e-5, (
        float(st["aux_loss"].detach()), float(expected))

    with torch.no_grad():
        ffn.gate.weight.zero_()
        ffn.gate.weight[0, :] = 1.0  # expert 0 row; logits = 8 * 0.5 = 4.0
        _, st_skew = ffn(torch.ones(2, 4, 8) * 0.5)
    assert float(st_skew["aux_loss"].detach()) > 1.5, float(st_skew["aux_loss"].detach())


# --------------------------------------------------------------------------- #
# 7. overfit one batch
# --------------------------------------------------------------------------- #
def test_overfit_single_batch() -> None:
    bundle = make_datasets(seq_len=16, seed=0, n_sentences=120)
    cfg = MoEGPTConfig(
        vocab_size=bundle.info["vocab_size"], n_layer=1, n_head=2, n_embd=32,
        block_size=16, d_ff=64, n_experts=4, top_k=2, shared_experts=1,
        aux_loss_coef=0.0,
    )
    torch.manual_seed(0)
    model = TinyMoEGPT(cfg)
    x, y = bundle.train.get_batch(4)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, betas=(0.9, 0.95), weight_decay=0.0)
    first = None
    last = None
    for _ in range(80):
        _, loss, _ = model(x, y)
        if first is None:
            first = float(loss.detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last = float(loss.detach())
    assert first is not None and last is not None
    assert math.isfinite(last), last
    assert last < first * 0.6, f"loss did not drop enough: {first:.3f} -> {last:.3f}"


# --------------------------------------------------------------------------- #
# 8. deterministic data + init
# --------------------------------------------------------------------------- #
def test_deterministic_data_and_init() -> None:
    b1 = make_datasets(seq_len=24, seed=3, n_sentences=200)
    b2 = make_datasets(seq_len=24, seed=3, n_sentences=200)
    b3 = make_datasets(seq_len=24, seed=4, n_sentences=200)
    assert b1.info == b2.info
    assert np.array_equal(b1.train.data, b2.train.data)
    assert np.array_equal(b1.val.data, b2.val.data)
    x1, y1 = b1.train.get_batch(4)
    x2, y2 = b2.train.get_batch(4)
    assert torch.equal(x1, x2) and torch.equal(y1, y2)
    assert not np.array_equal(b1.train.data, b3.train.data)

    sample = "the quick cat sees the small dog ."
    ids = b1.tokenizer.encode(sample)
    assert b1.tokenizer.decode(ids) == sample
    assert b1.tokenizer.vocab_size == b1.info["vocab_size"] < 40

    # next-token alignment on a controlled array: y == x + 1
    ds = CharDataset(np.arange(50), seq_len=5, seed=0)
    xa, ya = ds.get_batch(3)
    assert torch.equal(ya, xa + 1)

    # same torch seed -> identical initialization
    cfg = MoEGPTConfig(
        vocab_size=b1.info["vocab_size"], n_layer=1, n_head=2, n_embd=16,
        block_size=8, d_ff=32, n_experts=4, top_k=2, shared_experts=1,
    )
    torch.manual_seed(7)
    m1 = TinyMoEGPT(cfg)
    torch.manual_seed(7)
    m2 = TinyMoEGPT(cfg)
    assert all(torch.equal(p, q) for p, q in zip(m1.parameters(), m2.parameters()))
    assert torch.equal(m1.blocks[0].ffn.routing_bias, torch.zeros(4))


# --------------------------------------------------------------------------- #
# 9. analysis arithmetic / frontier table
# --------------------------------------------------------------------------- #
def test_analysis_arithmetic() -> None:
    assert analysis.all_to_all_bytes(8192, 4096, 2, 2, combine=True) == 268_435_456
    assert analysis.all_to_all_bytes(8192, 4096, 2, 2, combine=False) == 134_217_728
    ms = analysis.transfer_time_ms(268_435_456, 100.0)
    assert abs(ms - 21.47483648) < 1e-6, ms
    assert abs(analysis.active_fraction(671.0, 37.0) - 37.0 / 671.0) < 1e-12
    checks = analysis.validate_checks()
    assert checks and all(ok for _, ok, _ in checks), [n for n, ok, _ in checks if not ok]
    names = {c["name"] for c in analysis.FRONTIER_CONFIGS}
    for required in ("DeepSeek-V3", "Qwen3-MoE", "Kimi K2", "GLM-4.5", "Mixtral 8x7B",
                     "Switch Transformer", "Llama 4 Scout", "Llama 4 Maverick",
                     "gpt-oss-120b", "gpt-oss-20b"):
        assert required in names, required
    assert len(analysis.a2a_rows()) >= 3


# --------------------------------------------------------------------------- #
# 10. milestone scoreboard logic
# --------------------------------------------------------------------------- #
def test_milestone_scoreboard_logic() -> None:
    sig = {
        "preset": "smoke", "seed": 0, "steps": 300, "batch_size": 16,
        "learning_rate": 3e-3, "n_layer": 2, "n_embd": 64, "n_head": 4,
        "d_ff": 128, "block_size": 48, "n_experts": 4, "top_k": 2,
        "shared_experts": 1, "tie_weights": True, "vocab_size": 27,
    }

    def mk_run(run_id: str, balance: str, imbalance: float, val_ce: float) -> dict:
        return {
            "run_id": run_id,
            "balance": balance,
            "signature": dict(sig),
            "config": {"n_experts": 4},
            "metrics": {
                "utilization": [0.25, 0.25, 0.25, 0.25],
                "entropy": math.log(4), "norm_entropy": 1.0, "imbalance": imbalance,
                "initial_val_ce": 3.3, "final_val_ce": val_ce,
            },
        }

    runs = [mk_run("n", "none", 1.30, 0.80), mk_run("b", "bias", 1.02, 0.83)]
    achieved, details = milestones.evaluate({"runs": runs}, True, True)
    assert all(achieved.values()), achieved
    report = milestones.format_report(achieved, details)
    assert "Next challenge" in report and "[PASS]" in report and "L3" in report

    bad_runs = [mk_run("n", "none", 1.30, 0.80), mk_run("b", "bias", 1.02, 1.20)]
    ach_bad, _ = milestones.evaluate({"runs": bad_runs}, True, False)
    assert not ach_bad["balance"], "loss blow-up must fail L3"
    assert not ach_bad["frontier"]

    ach0, _ = milestones.evaluate({"runs": []}, False, False)
    assert not any(ach0.values())
    rep0 = milestones.format_report(ach0)
    assert "selfcheck.py" in rep0 and "[TODO]" in rep0


def main() -> int:
    t0 = time.time()
    print("P3 tiny MoE self-check")
    check("top-k gate normalized & selection uses unbiased gate weights", test_top_k_gate_and_selection)
    check("aux-loss-free bias update direction (overloaded decreases)", test_bias_update_direction)
    check("bias balances a skewed router toy", test_bias_balances_skewed_router)
    check("shared expert adds parameters (total and active)", test_shared_expert_adds_params)
    check("active vs total parameter accounting", test_active_total_param_counts)
    check("MoE forward shapes, stats and finite backward", test_moe_forward_shapes_and_backward)
    check("aux load-balance loss formula (uniform=1, skewed higher)", test_aux_loss_formula)
    check("overfit a single batch decreases loss", test_overfit_single_batch)
    check("deterministic data, tokenizer and model init", test_deterministic_data_and_init)
    check("frontier config table and all-to-all arithmetic", test_analysis_arithmetic)
    check("milestone scoreboard logic", test_milestone_scoreboard_logic)
    elapsed = time.time() - t0
    ok_all = not FAILS

    os.makedirs(ART, exist_ok=True)
    artifact = {
        "ok": ok_all,
        "passed": len(RESULTS) - len(FAILS),
        "total": len(RESULTS),
        "elapsed_s": round(elapsed, 3),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "checks": [{"name": n, "ok": ok, "error": err} for n, ok, err in RESULTS],
    }
    with open(os.path.join(ART, "selfcheck.json"), "w", encoding="utf-8") as f:
        json.dump(artifact, f, ensure_ascii=False, indent=2)

    print()
    if FAILS:
        print(f"{len(FAILS)} check(s) FAILED  (elapsed {elapsed:.2f}s)")
        return 1
    print(f"All checks PASS  ({len(RESULTS)}/{len(RESULTS)}, {elapsed:.2f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

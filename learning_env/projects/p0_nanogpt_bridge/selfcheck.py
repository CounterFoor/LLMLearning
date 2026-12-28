"""Self-check for the P0 nanoGPT bridge.

Run:
    python selfcheck.py

Prints one `  [PASS] ...` line per check and `All checks PASS` on success.
Exit codes: 0 = all checks pass, 1 = a check failed.
On success it also writes artifacts/selfcheck.json, which unlocks L1 in
train.py's milestone scoreboard.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import milestones
from data import CharTokenizer, build_corpus, encode_corpus, get_batch
from model import GPT, GPTConfig, pick_device

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")

FAILS: list[tuple[str, Exception]] = []
RESULTS: list[dict] = []


def check(name: str, fn) -> None:
    try:
        detail = fn()
        suffix = f" ({detail})" if detail else ""
        print(f"  [PASS] {name}{suffix}")
        RESULTS.append({"name": name, "passed": True, "detail": detail or ""})
    except Exception as exc:  # noqa: BLE001
        FAILS.append((name, exc))
        print(f"  [FAIL] {name}: {exc}")
        RESULTS.append({"name": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"})


def tiny_cfg(**over) -> GPTConfig:
    base = dict(
        vocab_size=29, block_size=32, n_layer=2, n_head=2, n_embd=32,
        dropout=0.0, bias=False, tie_weights=True,
    )
    base.update(over)
    return GPTConfig(**base)


def test_tokenizer_roundtrip() -> str:
    corpus = build_corpus(seed=0, corpus_chars=2000)
    tok = corpus.tokenizer
    assert tok.vocab_size == len(tok.chars) == len(set(tok.chars)) == 29, tok.vocab_size
    text = "the cat sees the red fish.\n"
    ids = tok.encode(text)
    assert tok.decode(ids) == text, (ids, tok.decode(ids))
    data = encode_corpus(tok, corpus.train_text[:500])
    assert len(data) == 500 and data.dtype == np.int64
    assert int(data.min()) >= 0 and int(data.max()) < tok.vocab_size
    assert tok.decode(data.tolist()) == corpus.train_text[:500]
    try:
        tok.encode("The")  # uppercase is not in the mini-English vocab
    except ValueError:
        pass
    else:
        raise AssertionError("unknown character should raise ValueError")
    # custom text builds its own vocabulary
    custom = CharTokenizer.from_text("ab\nab")
    assert custom.vocab_size == 3 and custom.decode(custom.encode("ab\n")) == "ab\n"
    return f"vocab={tok.vocab_size}, custom_vocab={custom.vocab_size}"


def test_forward_shapes() -> str:
    torch.manual_seed(0)
    cfg = tiny_cfg()
    model = GPT(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    logits, loss = model(x)
    assert logits.shape == (2, cfg.block_size, cfg.vocab_size), logits.shape
    assert loss is None
    y = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    logits2, loss2 = model(x, y)
    assert torch.allclose(logits, logits2)
    assert loss2.ndim == 0 and torch.isfinite(loss2), loss2
    manual = F.cross_entropy(logits2.reshape(-1, cfg.vocab_size), y.reshape(-1))
    assert torch.allclose(loss2, manual), (float(loss2), float(manual))
    # shorter sequences work; longer than block_size is rejected
    short_logits, _ = model(x[:, :7])
    assert short_logits.shape == (2, 7, cfg.vocab_size)
    try:
        model(torch.randint(0, cfg.vocab_size, (1, cfg.block_size + 1)))
    except ValueError:
        pass
    else:
        raise AssertionError("T > block_size should raise ValueError")
    # weight tying + parameter counting
    assert model.lm_head.weight is model.wte.weight
    assert model.num_params() > 0 and 0 < model.num_params(non_embedding=True) < model.num_params()
    # generate() contract: greedy (temperature 0) and top-k sampling
    prompt = x[:1, :4]
    out_greedy = model.generate(prompt, max_new_tokens=5, temperature=0.0)
    assert out_greedy.shape == (1, 9), out_greedy.shape
    out_topk = model.generate(prompt, max_new_tokens=5, temperature=1.0, top_k=5)
    assert out_topk.shape == (1, 9), out_topk.shape
    return f"logits={tuple(logits.shape)}, params={model.num_params():,}"


def test_causal_mask() -> str:
    torch.manual_seed(0)
    cfg = tiny_cfg(block_size=16)
    model = GPT(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (1, cfg.block_size))
    cut = cfg.block_size // 2
    x2 = x.clone()
    x2[0, cut] = (int(x2[0, cut]) + 1) % cfg.vocab_size
    with torch.no_grad():
        l1, _ = model(x)
        l2, _ = model(x2)
    diff_past = float((l1[:, :cut] - l2[:, :cut]).abs().max())
    diff_future = float((l1[:, cut:] - l2[:, cut:]).abs().max())
    assert diff_past < 1e-6, f"future token leaked into earlier logits: max diff {diff_past:.3e}"
    assert diff_future > 1e-6, "perturbation had no effect; sanity check broken"
    return f"max|diff| before cut={diff_past:.1e}, after cut={diff_future:.1e}"


def test_loss_and_backward() -> str:
    torch.manual_seed(0)
    cfg = tiny_cfg()
    model = GPT(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    y = torch.randint(0, cfg.vocab_size, (2, cfg.block_size))
    _, loss = model(x, y)
    assert torch.isfinite(loss), loss
    loss_value = float(loss.detach())
    init_gap = abs(loss_value - math.log(cfg.vocab_size))
    assert init_gap < 0.5, f"random-init loss {loss_value:.3f} too far from ln(V)"
    model.zero_grad(set_to_none=True)
    loss.backward()
    n_grads = 0
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {name}"
            n_grads += 1
    assert n_grads > 0
    return f"loss={loss_value:.3f} vs ln(V)={math.log(cfg.vocab_size):.3f}, {n_grads} grads finite"


def test_single_batch_overfit() -> str:
    torch.manual_seed(0)
    cfg = tiny_cfg(block_size=32)
    model = GPT(cfg)
    corpus = build_corpus(seed=1, corpus_chars=2000)
    data = encode_corpus(corpus.tokenizer, corpus.train_text)
    rng = np.random.default_rng(0)
    x, y = get_batch(data, 8, 32, rng, "cpu")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, betas=(0.9, 0.95))
    first = None
    last = None
    for _ in range(60):
        _, loss = model(x, y)
        if first is None:
            first = float(loss.detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last = float(loss.detach())
    assert first is not None and last is not None and math.isfinite(last)
    assert last < first * 0.5, f"loss did not drop enough: {first:.3f} -> {last:.3f}"
    return f"{first:.3f} -> {last:.3f}"


def test_milestones() -> str:
    vocab = 29
    base = milestones.random_baseline(vocab)
    assert abs(base - math.log(vocab)) < 1e-12
    lex = {"the", "cat", "sees", "red", "fish", "and", "dog"}
    frac, hit, total = milestones.word_like_fraction("the cat sees the red fish.", lex)
    assert (frac, hit, total) == (1.0, 6, 6), (frac, hit, total)
    frac_bad, _, total_bad = milestones.word_like_fraction("xq tz bv", lex)
    assert frac_bad == 0.0 and total_bad == 3
    assert milestones.word_like_fraction("", lex) == (0.0, 0, 0)

    def metrics(**over):
        m = {
            "vocab_size": vocab,
            "train_loss": 3.0,
            "val_loss": 3.0,
            "sample": "xq tz bv",
            "lexicon": sorted(lex),
            "selfcheck_passed": False,
            "overfit_loss": None,
            "ablation": None,
        }
        m.update(over)
        return m

    r0 = milestones.evaluate(metrics())
    assert r0["achieved"] == [] and r0["next_level"] == "L1", (r0["achieved"], r0["next_level"])
    r1 = milestones.evaluate(metrics(selfcheck_passed=True, val_loss=base * 1.02, train_loss=base))
    assert r1["achieved"] == ["L1"] and r1["next_level"] == "L2", (r1["achieved"], r1["next_level"])
    r2 = milestones.evaluate(metrics(
        selfcheck_passed=True, val_loss=0.95 * milestones.L2_RATIO * base,
        sample="the cat sees the red fish and the dog.", overfit_loss=None,
    ))
    assert r2["achieved"] == ["L1", "L2"] and r2["next_level"] == "L3", (r2["achieved"], r2["next_level"])
    good_sample = "the cat sees the red fish and the dog."
    r3 = milestones.evaluate(metrics(
        selfcheck_passed=True, val_loss=0.95 * milestones.L3_RATIO * base, sample=good_sample,
    ))
    assert r3["achieved"] == ["L1", "L2", "L3"] and r3["next_level"] == "L4", r3["achieved"]
    # good loss but gibberish sample: L3 must stay locked
    r3b = milestones.evaluate(metrics(
        selfcheck_passed=True, val_loss=0.95 * milestones.L3_RATIO * base, sample="xq tz bv qq zz",
    ))
    assert r3b["achieved"] == ["L1", "L2"], r3b["achieved"]
    # L4 via single-batch overfit OR via recorded ablation
    r4a = milestones.evaluate(metrics(
        selfcheck_passed=True, val_loss=0.95 * milestones.L3_RATIO * base, sample=good_sample,
        overfit_loss=0.05,
    ))
    assert r4a["achieved"] == ["L1", "L2", "L3", "L4"] and r4a["next_level"] is None, r4a["achieved"]
    r4b = milestones.evaluate(metrics(
        selfcheck_passed=True, val_loss=0.95 * milestones.L3_RATIO * base, sample=good_sample,
        ablation="lr 3e-3 -> 1e-3: val 0.83 -> 0.79",
    ))
    assert r4b["achieved"] == ["L1", "L2", "L3", "L4"], r4b["achieved"]
    r4c = milestones.evaluate(metrics(
        selfcheck_passed=True, val_loss=0.95 * milestones.L3_RATIO * base, sample=good_sample,
        overfit_loss=0.25,
    ))
    assert r4c["achieved"] == ["L1", "L2", "L3"], r4c["achieved"]
    # missing optional keys must not crash
    r_sparse = milestones.evaluate({"vocab_size": vocab, "selfcheck_passed": True})
    assert r_sparse["achieved"] == ["L1"], r_sparse["achieved"]
    text = milestones.format_report(r3)
    assert "L4" in text and "下一关" in text and "基线" in text and "词形合法率" in text
    return f"base={base:.4f}, L2<={r2['l2_threshold']:.4f}, L3<={r3['l3_threshold']:.4f}"


def test_device_helper() -> str:
    assert pick_device("cpu").type == "cpu"
    auto = pick_device("auto").type
    assert auto in ("mps", "cuda", "cpu"), auto
    if auto != "cpu":
        assert auto == ("mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
                        else "cuda")
    if not torch.cuda.is_available():
        try:
            pick_device("cuda")
        except RuntimeError:
            pass
        else:
            raise AssertionError("cuda requested but unavailable should raise")
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        try:
            pick_device("mps")
        except RuntimeError:
            pass
        else:
            raise AssertionError("mps requested but unavailable should raise")
    try:
        pick_device("bogus")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown device should raise ValueError")
    return f"auto->{auto}"


def main() -> int:
    t0 = time.time()
    print("P0 nanoGPT bridge self-check (tiny configs, device=%s)" % pick_device("auto"))
    check("tokenizer roundtrip", test_tokenizer_roundtrip)
    check("forward shapes + loss == manual cross-entropy", test_forward_shapes)
    check("causal mask: perturbing a future token leaves earlier logits unchanged", test_causal_mask)
    check("loss finite and backward gradients finite", test_loss_and_backward)
    check("single-batch overfit decreases loss", test_single_batch_overfit)
    check("milestone ladder and scoreboard helper", test_milestones)
    check("pick_device priority and validation", test_device_helper)

    elapsed = time.time() - t0
    passed = not FAILS
    try:
        os.makedirs(ART, exist_ok=True)
        with open(os.path.join(ART, "selfcheck.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "passed": passed,
                    "checks_passed": len(RESULTS) - len(FAILS),
                    "checks_total": len(RESULTS),
                    "wall_time_s": round(elapsed, 3),
                    "results": RESULTS,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
    except OSError as exc:
        print(f"  [WARN] could not write artifacts/selfcheck.json: {exc}")

    if FAILS:
        print(f"\n{len(FAILS)} check(s) FAILED ({elapsed:.1f}s)")
        return 1
    print(f"\nAll checks PASS ({elapsed:.1f}s)")
    print("[MILESTONE] L1 achieved: 运行 `python train.py` 查看完整计分板（L2/L3 在训练中解锁）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

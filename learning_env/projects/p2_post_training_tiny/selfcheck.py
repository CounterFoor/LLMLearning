"""Self-check for the P2 tiny post-training project.

Run:
    python selfcheck.py

Exit codes: 0 = all checks pass, 1 = at least one check failed.
Checks: DPO zero-margin = log 2, implicit reward/margin, DPO gradient,
GRPO advantages (mean 0 / std 1 / degenerate groups / Dr. variant), PPO clip,
GRPO clip-higher + KL, finite losses + backward, dataset determinism + rule
reward, tiny model overfit, one update improves DPO/GRPO objective, device
helper + float32, milestone helper.

Writes artifacts/selfcheck.json so train.py can show L1 on the scoreboard.
"""
from __future__ import annotations

import math
import os
import sys
import time

import torch

from data import (ANSWER_LEN, BOS, PROMPT_LEN, SEP, VOCAB_SIZE, make_splits,
                  verifiable_reward)
from losses import (dpo_loss, grpo_advantages, grpo_policy_loss,
                    implicit_reward, kl_penalty_k3, ppo_clip_loss)
from milestones import (format_report, grade, next_challenge, save_json,
                        summarize_ablation)
from tiny_lm import (TinyLM, TinyLMConfig, greedy_generate,
                     sample_completions, sft_loss)
from train import pick_device

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")
FAILS: list[tuple[str, Exception]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        print(f"  [PASS] {name}")
    except Exception as exc:  # noqa: BLE001
        FAILS.append((name, exc))
        print(f"  [FAIL] {name}: {exc}")


# --------------------------------------------------------------------------- #
# Loss checks
# --------------------------------------------------------------------------- #
def test_dpo_zero_margin_is_log2() -> None:
    z = torch.zeros(4)
    loss, margin = dpo_loss(z, z, z, z, beta=0.1)
    assert abs(float(loss) - math.log(2.0)) < 1e-6, loss
    assert torch.allclose(margin, torch.zeros(4)), margin


def test_dpo_monotone_and_implicit_reward() -> None:
    margins = torch.linspace(-2.0, 4.0, 13)
    losses = [float(dpo_loss(m, torch.tensor(0.0), torch.tensor(0.0), torch.tensor(0.0),
                             beta=0.1)[0]) for m in margins]
    assert all(b < a for a, b in zip(losses, losses[1:])), losses
    logp_w, logp_l = torch.tensor([1.0]), torch.tensor([-0.5])
    ref = torch.zeros(1)
    beta = 0.2
    r_w = implicit_reward(logp_w, ref, beta)
    r_l = implicit_reward(logp_l, ref, beta)
    _, margin = dpo_loss(logp_w, logp_l, ref, ref, beta=beta)
    assert torch.allclose((r_w - r_l) / beta, margin), (r_w, r_l, margin)
    assert abs(float(margin) - 1.5) < 1e-6, margin


def test_dpo_gradient() -> None:
    beta = 0.1
    m = torch.linspace(-1.0, 2.0, 7).requires_grad_(True)
    loss = -torch.nn.functional.logsigmoid(beta * m).mean()
    loss.backward()
    expected = -beta * torch.sigmoid(-beta * m.detach()) / m.numel()
    assert torch.allclose(m.grad, expected, atol=1e-6), (m.grad, expected)


def test_grpo_advantages_mean0_std1() -> None:
    rewards = torch.tensor([[1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 0.0, 1.0]])
    adv = grpo_advantages(rewards)
    assert abs(float(adv.mean())) < 1e-6, adv.mean()
    assert torch.allclose(adv.std(dim=1, unbiased=False), torch.ones(2), atol=1e-5)
    flat = grpo_advantages(torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.float32),
                           group_size=4)
    assert flat.shape == (2, 4)
    assert torch.allclose(flat.mean(dim=1), torch.zeros(2), atol=1e-6)
    assert abs(float(flat.std(dim=1, unbiased=False).mean()) - 1.0) < 1e-5


def test_grpo_degenerate_and_dr_variant() -> None:
    deg = grpo_advantages(torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]))
    assert torch.isfinite(deg).all()
    assert torch.allclose(deg, torch.zeros_like(deg)), deg
    single = grpo_advantages(torch.tensor([[5.0], [7.0]]))
    assert single.shape == (2, 1) and torch.allclose(single, torch.zeros(2, 1))
    # Dr. GRPO variant: r - mean without dividing by std.
    dr = grpo_advantages(torch.tensor([[0.0, 2.0, 4.0]]), normalize_std=False)
    assert torch.allclose(dr, torch.tensor([[-2.0, 0.0, 2.0]])), dr


def test_ppo_clip_behavior() -> None:
    # ratio=2, A=+1: min(2, 1.2)=1.2 -> loss -1.2
    assert abs(float(ppo_clip_loss(2.0, 1.0, clip=0.2)) + 1.2) < 1e-6
    # ratio=2, A=-1: min(-2, -1.2)=-2 -> loss 2.0
    assert abs(float(ppo_clip_loss(2.0, -1.0, clip=0.2)) - 2.0) < 1e-6
    # ratio=0.5, A=-1: min(-0.5, -0.8)=-0.8 -> loss 0.8
    assert abs(float(ppo_clip_loss(0.5, -1.0, clip=0.2)) - 0.8) < 1e-6
    # In-range ratio is not clipped: -0.9 * 1.0
    assert abs(float(ppo_clip_loss(0.9, 1.0, clip=0.2)) + 0.9) < 1e-6


def test_grpo_clip_higher_and_kl() -> None:
    # DAPO-style clip-higher: clip_high=0.28 -> min(2, 1.28)=1.28
    loss = grpo_policy_loss(torch.tensor(2.0), torch.tensor(1.0),
                            clip_low=0.2, clip_high=0.28)
    assert abs(float(loss) + 1.28) < 1e-6, loss
    # KL term is added with the beta coefficient.
    loss_kl = grpo_policy_loss(torch.tensor(1.0), torch.tensor(0.0),
                               kl=torch.tensor(2.0), beta=0.05)
    assert abs(float(loss_kl) - 0.1) < 1e-6, loss_kl
    # ratio may carry a trailing token dim; advantages broadcast.
    ratio = torch.ones(2, 3, requires_grad=True)
    adv = torch.tensor([1.0, -1.0])
    tok_loss = grpo_policy_loss(ratio, adv)
    assert tok_loss.ndim == 0 and abs(float(tok_loss.detach())) < 1e-6


def test_losses_finite_and_backward() -> None:
    logp_w = torch.tensor([-1.0, -0.5], requires_grad=True)
    logp_l = torch.tensor([-2.0, -1.5], requires_grad=True)
    loss, margin = dpo_loss(logp_w, logp_l, logp_w.detach(), logp_l.detach(), beta=0.1)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(margin).all()
    assert torch.isfinite(logp_w.grad).all() and torch.isfinite(logp_l.grad).all()
    logp = torch.tensor([[-0.5, -1.0], [-1.2, -0.3]], requires_grad=True)
    old = torch.tensor([[-0.6, -0.9], [-1.0, -0.5]])
    ratio = torch.exp(logp.sum(dim=-1) - old.sum(dim=-1))
    adv = torch.tensor([1.0, -0.5])
    loss_g = grpo_policy_loss(ratio, adv, kl=kl_penalty_k3(logp, old).mean(), beta=0.01)
    loss_g.backward()
    assert torch.isfinite(loss_g) and torch.isfinite(logp.grad).all()
    assert torch.allclose(kl_penalty_k3(logp.detach(), logp.detach()),
                          torch.zeros_like(logp)), "KL must be zero at identity"


# --------------------------------------------------------------------------- #
# Data / model / milestone checks
# --------------------------------------------------------------------------- #
def test_dataset_determinism_and_reward() -> None:
    a = make_splits(0)
    b = make_splits(0)
    c = make_splits(1)
    assert a == b, "same seed must produce identical splits"
    assert a.sft_train != c.sft_train, "different seed should reorder splits"
    assert len(a.sft_train) == 400 and len(a.sft_val) == 100
    assert len(a.pref_train) == 300 and len(a.pref_val) == 200
    all_prompts = ([e.prompt for e in a.sft_train] + [e.prompt for e in a.sft_val]
                   + [p.prompt for p in a.pref_train] + [p.prompt for p in a.pref_val])
    assert len(set(all_prompts)) == 1000, "splits must be disjoint and cover all prompts"
    for ex in list(a.sft_train[:5]) + list(a.sft_val[:5]):
        assert len(ex.prompt) == PROMPT_LEN and ex.prompt[0] == BOS and ex.prompt[-1] == SEP
        assert len(ex.answer) == ANSWER_LEN
        a0, b0, c0 = (int(ch) for ch in ex.expr.replace("+", ""))
        res = 10 * a0 + b0 + c0
        assert ex.answer == (res // 100, (res // 10) % 10, res % 10), (ex.expr, ex.answer)
    for pair in a.pref_train[:20] + a.pref_val[:20]:
        assert pair.chosen != pair.rejected, pair
        chosen_val = 100 * pair.chosen[0] + 10 * pair.chosen[1] + pair.chosen[2]
        rej_val = 100 * pair.rejected[0] + 10 * pair.rejected[1] + pair.rejected[2]
        assert abs(chosen_val - rej_val) == 1, (pair.chosen, pair.rejected)
    good = torch.tensor([[0, 5, 2]])
    ans = torch.tensor([[0, 5, 2]])
    assert abs(float(verifiable_reward(good, ans)) - 1.1) < 1e-6
    wrong = torch.tensor([[0, 5, 1]])
    assert abs(float(verifiable_reward(wrong, ans)) - 0.1) < 1e-6
    special = torch.tensor([[BOS, 5, 2]])
    assert abs(float(verifiable_reward(special, ans))) < 1e-6
    # sample_completions is deterministic for a fixed generator seed.
    torch.manual_seed(0)
    model = TinyLM(TinyLMConfig(vocab_size=VOCAB_SIZE, d_model=32,
                                n_layer=1, n_head=2, d_ff=64))
    prompts = torch.tensor([e.prompt for e in a.sft_train[:4]], dtype=torch.long)
    s1 = sample_completions(model, prompts, ANSWER_LEN, torch.Generator().manual_seed(7))
    s2 = sample_completions(model, prompts, ANSWER_LEN, torch.Generator().manual_seed(7))
    assert torch.equal(s1, s2), (s1, s2)


def test_tiny_model_overfits_one_batch() -> None:
    torch.manual_seed(0)
    cfg = TinyLMConfig(vocab_size=VOCAB_SIZE, block_size=16, d_model=48,
                       n_layer=2, n_head=4, d_ff=192)
    model = TinyLM(cfg)
    seq_len = PROMPT_LEN + ANSWER_LEN
    assert model(torch.zeros(2, seq_len, dtype=torch.long)).shape == (2, seq_len, VOCAB_SIZE)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    splits = make_splits(0)
    exs = splits.sft_train[:16]
    prompt = torch.tensor([e.prompt for e in exs])
    answer = torch.tensor([e.answer for e in exs])
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, betas=(0.9, 0.95))
    first = float(sft_loss(model, prompt, answer).detach())
    for _ in range(80):
        loss = sft_loss(model, prompt, answer)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    last = float(sft_loss(model, prompt, answer).detach())
    assert math.isfinite(last) and last < first * 0.25, (first, last)
    acc = (greedy_generate(model, prompt, ANSWER_LEN) == answer).all(dim=1).float().mean().item()
    assert acc >= 0.9, f"overfit batch accuracy {acc:.2f}"


def test_one_update_improves_objectives() -> None:
    # DPO: one Adam step on a zero-margin batch must lower the loss and lift the margin.
    pw = torch.zeros(2, requires_grad=True)
    pl = torch.zeros(2, requires_grad=True)
    ref = torch.zeros(2)
    opt = torch.optim.Adam([pw, pl], lr=0.5)
    loss0, _ = dpo_loss(pw, pl, ref, ref, beta=0.5)
    opt.zero_grad(set_to_none=True)
    loss0.backward()
    opt.step()
    loss1, margin1 = dpo_loss(pw, pl, ref, ref, beta=0.5)
    assert float(loss1.detach()) < float(loss0.detach()) and float(margin1.detach().mean()) > 0.0, (loss0, loss1, margin1)
    # GRPO: one Adam step on ratio=1 with mixed advantages must lower the surrogate.
    new_logp = torch.zeros(3, requires_grad=True)
    old_logp = torch.zeros(3)
    adv = torch.tensor([1.0, -1.0, 0.5])
    opt2 = torch.optim.Adam([new_logp], lr=0.1)
    loss0 = grpo_policy_loss(torch.exp(new_logp - old_logp), adv)
    opt2.zero_grad(set_to_none=True)
    loss0.backward()
    opt2.step()
    loss1 = grpo_policy_loss(torch.exp(new_logp - old_logp), adv)
    assert float(loss1.detach()) < float(loss0.detach()), (loss0, loss1)
    assert float(new_logp[0].detach()) > 0.0 and float(new_logp[1].detach()) < 0.0


def test_device_helper_and_dtype() -> None:
    dev = pick_device("auto")
    assert dev.type in {"mps", "cuda", "cpu"}, dev
    assert pick_device("cpu").type == "cpu"
    z = torch.zeros(3)
    loss, _ = dpo_loss(z, z, z, z, beta=0.1)
    assert loss.dtype == torch.float32
    adv = grpo_advantages(torch.tensor([0.0, 1.0]))
    assert adv.dtype == torch.float32


def test_milestone_helper() -> None:
    empty = {}
    graded = grade(empty)
    assert [g["id"] for g in graded] == ["L1", "L2", "L3", "L4"]
    assert not any(g["passed"] for g in graded)
    assert "selfcheck" in next_challenge(empty)
    r = {"selfcheck": True, "selfcheck_detail": "14/14 checks"}
    assert [g["passed"] for g in grade(r)] == [True, False, False, False]
    r["sft"] = {"val_em": 0.85}
    assert [g["passed"] for g in grade(r)] == [True, True, False, False]
    r["dpo"] = {"val_pref_acc": 0.95, "val_margin": 5.0}
    assert [g["passed"] for g in grade(r)] == [True, True, True, False]
    run_a = {"stage": "grpo", "group_size": 8, "beta": 0.01, "adv_norm": "std",
             "clip_variant": "standard", "val_acc": 0.86, "reward_gain": 0.12,
             "reward_end": 0.95}
    r["grpo"] = run_a
    assert [g["passed"] for g in grade(r)] == [True, True, True, False], "ablation still missing"
    assert "group_size" in next_challenge(r) or "消融" in next_challenge(r)
    run_b = dict(run_a, group_size=2, val_acc=0.82, reward_gain=0.07, reward_end=0.90)
    r["grpo_runs"] = [run_a, run_b]
    r["ablation"] = summarize_ablation([run_a, run_b])
    assert r["ablation"] is not None and r["ablation"]["n_configs"] == 2
    assert [g["passed"] for g in grade(r)] == [True, True, True, True]
    assert summarize_ablation([run_a, dict(run_a)]) is None, "same config is not an ablation"
    report = format_report(r)
    assert "Milestone scoreboard" in report and "[PASS]" in report
    assert "Next challenge" in report and "全部通过" in next_challenge(r)
    assert all(ord(ch) < 0x1F000 for ch in report), "report must not contain emoji"


def main() -> int:
    t0 = time.time()
    print("P2 post-training tiny self-check")
    check("DPO at zero margin = log(2)", test_dpo_zero_margin_is_log2)
    check("DPO monotone + implicit reward relation", test_dpo_monotone_and_implicit_reward)
    check("DPO gradient matches analytic derivative", test_dpo_gradient)
    check("GRPO advantages: mean 0, std 1, group reshape", test_grpo_advantages_mean0_std1)
    check("GRPO degenerate groups + Dr. GRPO variant", test_grpo_degenerate_and_dr_variant)
    check("PPO clip behavior", test_ppo_clip_behavior)
    check("GRPO clip-higher + KL term", test_grpo_clip_higher_and_kl)
    check("losses finite with finite gradients", test_losses_finite_and_backward)
    check("dataset determinism, disjoint splits, rule reward", test_dataset_determinism_and_reward)
    check("tiny model shapes + overfit one batch", test_tiny_model_overfits_one_batch)
    check("one optimizer update improves DPO and GRPO objectives", test_one_update_improves_objectives)
    check("device helper + float32 tensors", test_device_helper_and_dtype)
    check("milestone helper + scoreboard", test_milestone_helper)
    elapsed = time.time() - t0
    total = 13
    passed = total - len(FAILS)
    try:
        save_json(os.path.join(ART, "selfcheck.json"), {
            "passed": not FAILS, "passed_count": passed, "total": total,
            "time_s": round(elapsed, 2),
        })
    except OSError:
        pass
    print(f"\n{passed}/{total} checks passed in {elapsed:.1f}s")
    if FAILS:
        print(f"{len(FAILS)} check(s) FAILED")
        return 1
    print("All checks PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

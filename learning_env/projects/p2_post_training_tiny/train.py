"""Tiny SFT -> DPO -> GRPO training loops on the 2-digit + 1-digit task.

Stages (run in order; each stage saves a checkpoint + result JSON):
    sft   next-token CE on (prompt, correct answer) pairs
    dpo   DPO on (prompt, chosen=correct, rejected=off-by-one) pairs,
          initialized from the SFT checkpoint; the SFT copy is the frozen reference
    grpo  group sampling + verifiable rule reward, initialized from the SFT
          checkpoint; the SFT copy is the frozen KL reference

Examples:
    python train.py --stage sft
    python train.py --stage dpo
    python train.py --stage grpo
    python train.py --stage grpo --group_size 2
    python train.py --stage grpo --beta 0.1 --adv_norm mean
    python train.py --stage grpo --clip_variant clip_higher --clip 0.2
    python train.py --stage sft --preset mac --device auto

Artifacts (under --out, default ./artifacts):
    sft_model.pt | sft_result.json
    dpo_model.pt | dpo_result.json
    grpo_model.pt | grpo_result.json | grpo_history.jsonl
"""
from __future__ import annotations

import argparse
import os
import random
import time

import numpy as np
import torch

import milestones
from data import (ANSWER_LEN, TASK_NAME, VOCAB_SIZE, make_splits,
                  verifiable_reward)
from losses import (dpo_loss, grpo_advantages, grpo_policy_loss,
                    kl_penalty_k3)
from tiny_lm import (TinyLM, TinyLMConfig, completion_logprobs,
                     completion_token_logprobs, greedy_generate,
                     sample_completions)

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "artifacts")

# smoke: calibrated to run in seconds on CPU and still show clear improvement.
# mac: a slightly larger/faster-on-MPS configuration (48GB unified memory is
# far more than this tiny model needs; float32 keeps MPS numerics simple).
PRESETS = {
    "smoke": {
        "d_model": 48, "n_layer": 2, "n_head": 4, "d_ff": 192,
        "sft_steps": 400, "dpo_steps": 200, "grpo_steps": 200,
        "batch_size": 32, "grpo_prompts": 32, "group_size": 8,
        "grpo_lr": 1.5e-3, "grpo_beta": 0.01,
    },
    "mac": {
        "d_model": 64, "n_layer": 3, "n_head": 4, "d_ff": 256,
        "sft_steps": 300, "dpo_steps": 250, "grpo_steps": 300,
        "batch_size": 64, "grpo_prompts": 32, "group_size": 8,
        # Larger model starts GRPO closer to the reward ceiling, so use a
        # smaller LR and a stronger KL pull to avoid drifting off the optimum.
        "grpo_lr": 5e-4, "grpo_beta": 0.03,
    },
}


# --------------------------------------------------------------------------- #
# Device / seeding / checkpoint helpers
# --------------------------------------------------------------------------- #
def pick_device(requested: str = "auto") -> torch.device:
    """auto: Apple MPS > CUDA > CPU. Explicit strings are passed through."""
    if requested and requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def model_config(preset: dict) -> TinyLMConfig:
    return TinyLMConfig(vocab_size=VOCAB_SIZE, block_size=16,
                        d_model=preset["d_model"], n_layer=preset["n_layer"],
                        n_head=preset["n_head"], d_ff=preset["d_ff"])


def save_checkpoint(path: str, model: TinyLM, stage: str, steps: int, seed: int) -> None:
    ckpt = {
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "config": dict(model.cfg.__dict__),
        "stage": stage, "steps": steps, "seed": seed, "task": TASK_NAME,
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(ckpt, path)


def load_checkpoint(path: str, device: torch.device) -> TinyLM:
    """Load a checkpoint saved by save_checkpoint (portable CPU/MPS/CUDA)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = TinyLM(TinyLMConfig(**ckpt["config"])).to(device).float()
    model.load_state_dict(ckpt["model"])
    return model


def example_tensors(examples, device: torch.device):
    prompt = torch.tensor([e.prompt for e in examples], dtype=torch.long, device=device)
    answer = torch.tensor([e.answer for e in examples], dtype=torch.long, device=device)
    return prompt, answer


def pair_tensors(pairs, device: torch.device):
    prompt = torch.tensor([p.prompt for p in pairs], dtype=torch.long, device=device)
    chosen = torch.tensor([p.chosen for p in pairs], dtype=torch.long, device=device)
    rejected = torch.tensor([p.rejected for p in pairs], dtype=torch.long, device=device)
    return prompt, chosen, rejected


def print_scoreboard(out_dir: str) -> None:
    results = milestones.load_results(out_dir)
    print()
    print(milestones.format_report(results))


# --------------------------------------------------------------------------- #
# Stage 1: SFT
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate_sft(model: TinyLM, prompt_va, ans_va):
    was_training = model.training
    model.eval()
    ce = -completion_token_logprobs(model, prompt_va, ans_va).mean().item()
    gen = greedy_generate(model, prompt_va, ANSWER_LEN)
    em = (gen == ans_va).all(dim=1).float().mean().item()
    if was_training:
        model.train()
    return {"val_ce": ce, "val_em": em}


def run_sft(args, device: torch.device, out_dir: str) -> dict:
    p = PRESETS[args.preset]
    seed_everything(args.seed)
    splits = make_splits(args.seed)
    model = TinyLM(model_config(p)).to(device).float()
    prompt_tr, ans_tr = example_tensors(splits.sft_train, device)
    prompt_va, ans_va = example_tensors(splits.sft_val, device)

    steps = args.steps if args.steps is not None else p["sft_steps"]
    batch = args.batch_size if args.batch_size is not None else p["batch_size"]
    lr = args.lr if args.lr is not None else 3e-3
    log_every = args.log_every if args.log_every > 0 else max(1, steps // 10)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95),
                            weight_decay=0.01)
    gen = torch.Generator().manual_seed(args.seed + 101)
    n = prompt_tr.shape[0]
    t0 = time.time()
    first = evaluate_sft(model, prompt_va, ans_va)
    print(f"[sft] task={TASK_NAME} preset={args.preset} device={device} "
          f"params={model.num_params()} steps={steps} lr={lr} batch={batch}")
    print(f"  step {0:4d}/{steps} | loss    n/a | val_em {first['val_em']:.3f} | "
          f"val_ce {first['val_ce']:.3f} | elapsed {time.time() - t0:.1f}s")
    model.train()
    last = first
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (batch,), generator=gen).to(device)
        tok = completion_token_logprobs(model, prompt_tr[idx], ans_tr[idx])
        loss = -tok.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % log_every == 0 or step == steps:
            last = evaluate_sft(model, prompt_va, ans_va)
            print(f"  step {step:4d}/{steps} | loss {loss.item():.4f} | "
                  f"val_em {last['val_em']:.3f} | val_ce {last['val_ce']:.3f} | "
                  f"elapsed {time.time() - t0:.1f}s")
    elapsed = time.time() - t0
    ckpt_path = os.path.join(out_dir, "sft_model.pt")
    save_checkpoint(ckpt_path, model, "sft", steps, args.seed)
    result = {
        "stage": "sft", "task": TASK_NAME, "preset": args.preset, "seed": args.seed,
        "device": str(device), "steps": steps, "lr": lr, "batch_size": batch,
        "params": model.num_params(), "time_s": round(elapsed, 2),
        "val_em_start": first["val_em"], "val_em": last["val_em"],
        "val_ce_start": first["val_ce"], "val_ce": last["val_ce"],
    }
    milestones.save_json(os.path.join(out_dir, "sft_result.json"), result)
    print(f"SFT done: val exact-match {first['val_em']:.3f} -> {last['val_em']:.3f}, "
          f"val CE {first['val_ce']:.3f} -> {last['val_ce']:.3f}, time {elapsed:.1f}s")
    print(f"checkpoint: {ckpt_path}")
    return result


# --------------------------------------------------------------------------- #
# Stage 2: DPO
# --------------------------------------------------------------------------- #
@torch.no_grad()
def reference_pair_logps(ref: TinyLM, prompt, chosen, rejected):
    ref.eval()
    return (completion_logprobs(ref, prompt, chosen),
            completion_logprobs(ref, prompt, rejected))


@torch.no_grad()
def evaluate_dpo(policy: TinyLM, prompt_va, chosen_va, rejected_va,
                 ref_c_va, ref_r_va, beta: float):
    was_training = policy.training
    policy.eval()
    pc = completion_logprobs(policy, prompt_va, chosen_va)
    pr = completion_logprobs(policy, prompt_va, rejected_va)
    loss, margin = dpo_loss(pc, pr, ref_c_va, ref_r_va, beta=beta)
    # Ties (margin == 0, e.g. at initialization) count as 0.5.
    pref_acc = ((margin > 0).float() + 0.5 * (margin == 0).float()).mean().item()
    policy_acc = (pc > pr).float().mean().item()
    if was_training:
        policy.train()
    return {
        "val_loss": loss.item(),
        "val_margin": margin.mean().item(),
        "val_pref_acc": pref_acc,
        "policy_pref_acc": policy_acc,
    }


def run_dpo(args, device: torch.device, out_dir: str) -> dict:
    p = PRESETS[args.preset]
    seed_everything(args.seed)
    splits = make_splits(args.seed)
    init_path = args.init or os.path.join(out_dir, "sft_model.pt")
    if not os.path.exists(init_path):
        raise SystemExit(
            f"missing SFT checkpoint: {init_path}\n"
            "Run `python train.py --stage sft` first, or pass --init PATH."
        )
    policy = load_checkpoint(init_path, device)
    ref = load_checkpoint(init_path, device)
    for prm in ref.parameters():
        prm.requires_grad_(False)
    ref.eval()

    prompt_tr, chosen_tr, rejected_tr = pair_tensors(splits.pref_train, device)
    prompt_va, chosen_va, rejected_va = pair_tensors(splits.pref_val, device)
    # Reference log-probs are fixed (frozen reference, fixed pairs): precompute once.
    ref_c_tr, ref_r_tr = reference_pair_logps(ref, prompt_tr, chosen_tr, rejected_tr)
    ref_c_va, ref_r_va = reference_pair_logps(ref, prompt_va, chosen_va, rejected_va)

    steps = args.steps if args.steps is not None else p["dpo_steps"]
    batch = args.batch_size if args.batch_size is not None else p["batch_size"]
    lr = args.lr if args.lr is not None else 2e-4
    beta = args.beta if args.beta is not None else 0.1
    log_every = args.log_every if args.log_every > 0 else max(1, steps // 10)

    opt = torch.optim.AdamW(policy.parameters(), lr=lr, betas=(0.9, 0.95),
                            weight_decay=0.0)
    gen = torch.Generator().manual_seed(args.seed + 202)
    n = prompt_tr.shape[0]
    t0 = time.time()
    first = evaluate_dpo(policy, prompt_va, chosen_va, rejected_va,
                         ref_c_va, ref_r_va, beta)
    print(f"[dpo] task={TASK_NAME} preset={args.preset} device={device} "
          f"init={os.path.basename(init_path)} steps={steps} lr={lr} beta={beta} batch={batch}")
    print(f"  step {0:4d}/{steps} | train_loss    n/a | val_loss {first['val_loss']:.4f} | "
          f"val_pref_acc {first['val_pref_acc']:.3f} | val_margin {first['val_margin']:.2f} | "
          f"policy_pref_acc {first['policy_pref_acc']:.3f} | elapsed {time.time() - t0:.1f}s")
    policy.train()
    last = first
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (batch,), generator=gen).to(device)
        pc = completion_logprobs(policy, prompt_tr[idx], chosen_tr[idx])
        pr = completion_logprobs(policy, prompt_tr[idx], rejected_tr[idx])
        loss, _ = dpo_loss(pc, pr, ref_c_tr[idx], ref_r_tr[idx], beta=beta)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if step % log_every == 0 or step == steps:
            last = evaluate_dpo(policy, prompt_va, chosen_va, rejected_va,
                                ref_c_va, ref_r_va, beta)
            print(f"  step {step:4d}/{steps} | train_loss {loss.item():.4f} | "
                  f"val_loss {last['val_loss']:.4f} | "
                  f"val_pref_acc {last['val_pref_acc']:.3f} | val_margin {last['val_margin']:.2f} | "
                  f"policy_pref_acc {last['policy_pref_acc']:.3f} | elapsed {time.time() - t0:.1f}s")
    elapsed = time.time() - t0
    ckpt_path = os.path.join(out_dir, "dpo_model.pt")
    save_checkpoint(ckpt_path, policy, "dpo", steps, args.seed)
    result = {
        "stage": "dpo", "task": TASK_NAME, "preset": args.preset, "seed": args.seed,
        "device": str(device), "steps": steps, "lr": lr, "beta": beta,
        "batch_size": batch, "init": os.path.basename(init_path),
        "time_s": round(elapsed, 2),
        "val_loss_start": first["val_loss"], "val_loss": last["val_loss"],
        "val_margin_start": first["val_margin"], "val_margin": last["val_margin"],
        "val_pref_acc_start": first["val_pref_acc"], "val_pref_acc": last["val_pref_acc"],
        "policy_pref_acc_start": first["policy_pref_acc"],
        "policy_pref_acc": last["policy_pref_acc"],
    }
    milestones.save_json(os.path.join(out_dir, "dpo_result.json"), result)
    print(f"DPO done: val pref acc {first['val_pref_acc']:.3f} -> {last['val_pref_acc']:.3f}, "
          f"val margin {first['val_margin']:.2f} -> {last['val_margin']:.2f}, "
          f"policy pref acc {first['policy_pref_acc']:.3f} -> {last['policy_pref_acc']:.3f}, "
          f"time {elapsed:.1f}s")
    print(f"checkpoint: {ckpt_path}")
    return result


# --------------------------------------------------------------------------- #
# Stage 3: GRPO with verifiable rule rewards
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate_grpo(policy: TinyLM, prompt_va, ans_va, eval_group_size: int = 8,
                  temperature: float = 1.0, seed: int = 999):
    """Greedy exact-match accuracy + sampled rule reward on the validation split."""
    was_training = policy.training
    policy.eval()
    gen = greedy_generate(policy, prompt_va, ANSWER_LEN)
    greedy_acc = (gen == ans_va).all(dim=1).float().mean().item()
    sample_gen = torch.Generator().manual_seed(seed)
    pr = prompt_va.repeat_interleave(eval_group_size, dim=0)
    ar = ans_va.repeat_interleave(eval_group_size, dim=0)
    comp = sample_completions(policy, pr, ANSWER_LEN, sample_gen,
                              temperature=temperature)
    reward = verifiable_reward(comp, ar).mean().item()
    sampled_acc = (comp == ar).all(dim=1).float().mean().item()
    if was_training:
        policy.train()
    return {"val_acc": greedy_acc, "val_reward": reward,
            "val_sampled_acc": sampled_acc}


def run_grpo(args, device: torch.device, out_dir: str) -> dict:
    p = PRESETS[args.preset]
    seed_everything(args.seed)
    splits = make_splits(args.seed)
    init_path = args.init or os.path.join(out_dir, "sft_model.pt")
    if not os.path.exists(init_path):
        raise SystemExit(
            f"missing SFT checkpoint: {init_path}\n"
            "Run `python train.py --stage sft` first, or pass --init PATH."
        )
    policy = load_checkpoint(init_path, device)
    ref = load_checkpoint(init_path, device)
    for prm in ref.parameters():
        prm.requires_grad_(False)
    ref.eval()

    prompt_tr, ans_tr, _ = pair_tensors(splits.pref_train, device)
    prompt_va, ans_va, _ = pair_tensors(splits.pref_val, device)

    steps = args.steps if args.steps is not None else p["grpo_steps"]
    batch_prompts = args.batch_size if args.batch_size is not None else p["grpo_prompts"]
    group_size = args.group_size if args.group_size is not None else p["group_size"]
    lr = args.lr if args.lr is not None else p.get("grpo_lr", 1.5e-3)
    beta = args.beta if args.beta is not None else p.get("grpo_beta", 0.01)
    clip = args.clip if args.clip is not None else 0.2
    if args.clip_variant == "clip_higher":
        clip_low, clip_high = clip, max(clip, 0.28)
    else:
        clip_low, clip_high = clip, clip
    normalize_std = args.adv_norm == "std"
    inner = max(1, args.inner_epochs)
    temperature = args.temperature
    log_every = args.log_every if args.log_every > 0 else max(1, steps // 10)

    opt = torch.optim.AdamW(policy.parameters(), lr=lr, betas=(0.9, 0.95),
                            weight_decay=0.0)
    gen = torch.Generator().manual_seed(args.seed + 303)
    n_prompts = prompt_tr.shape[0]
    t0 = time.time()
    first = evaluate_grpo(policy, prompt_va, ans_va, seed=args.seed + 999,
                          temperature=temperature)
    print(f"[grpo] task={TASK_NAME} preset={args.preset} device={device} "
          f"init={os.path.basename(init_path)} steps={steps} lr={lr} batch_prompts={batch_prompts} "
          f"group_size={group_size} beta(kl)={beta} clip=[{1 - clip_low:.2f},{1 + clip_high:.2f}] "
          f"adv_norm={args.adv_norm} inner={inner} temp={temperature}")
    print(f"  step {0:4d}/{steps} | reward {first['val_reward']:.3f} | "
          f"val_em {first['val_acc']:.3f} | sampled_acc {first['val_sampled_acc']:.3f} | "
          f"elapsed {time.time() - t0:.1f}s")
    policy.train()
    last = first
    reward_hist = []
    last_kl = 0.0
    for step in range(1, steps + 1):
        idx = torch.randint(0, n_prompts, (batch_prompts,), generator=gen).to(device)
        prompt_b = prompt_tr[idx].repeat_interleave(group_size, dim=0)
        ans_b = ans_tr[idx].repeat_interleave(group_size, dim=0)

        # 1) Sample a group of G completions per prompt, score with the rule.
        comp = sample_completions(policy, prompt_b, ANSWER_LEN, gen,
                                  temperature=temperature)
        rewards = verifiable_reward(comp, ans_b)  # (B*G,)
        adv = grpo_advantages(rewards, group_size=group_size,
                              normalize_std=normalize_std)  # (B, G)
        adv_flat = adv.reshape(-1)

        # 2) Old-policy and reference log-probs (no grad) for ratio and KL.
        with torch.no_grad():
            old_seq = completion_logprobs(policy, prompt_b, comp)
            ref_tok = completion_token_logprobs(ref, prompt_b, comp)

        # 3) One or more clipped policy-gradient updates on the same batch.
        for _ in range(inner):
            tok_logp = completion_token_logprobs(policy, prompt_b, comp)
            seq_logp = tok_logp.sum(dim=-1)
            ratio = torch.exp(seq_logp - old_seq)
            kl = kl_penalty_k3(tok_logp, ref_tok).mean()
            loss = grpo_policy_loss(ratio, adv_flat, clip_low=clip_low,
                                    clip_high=clip_high, kl=kl, beta=beta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
        last_kl = float(kl.item())
        reward_hist.append(float(rewards.mean().item()))
        if step % log_every == 0 or step == steps:
            last = evaluate_grpo(policy, prompt_va, ans_va, seed=args.seed + 999,
                                 temperature=temperature)
            print(f"  step {step:4d}/{steps} | reward {reward_hist[-1]:.3f} | "
                  f"val_em {last['val_acc']:.3f} | sampled_acc {last['val_sampled_acc']:.3f} | "
                  f"kl {last_kl:.4f} | elapsed {time.time() - t0:.1f}s")
    elapsed = time.time() - t0
    window = max(5, steps // 10)
    train_reward_start = float(np.mean(reward_hist[:window]))
    train_reward_end = float(np.mean(reward_hist[-window:]))

    ckpt_path = os.path.join(out_dir, "grpo_model.pt")
    save_checkpoint(ckpt_path, policy, "grpo", steps, args.seed)
    result = {
        "stage": "grpo", "task": TASK_NAME, "preset": args.preset, "seed": args.seed,
        "device": str(device), "steps": steps, "lr": lr, "beta": beta,
        "batch_prompts": batch_prompts, "group_size": group_size,
        "clip": clip, "clip_variant": args.clip_variant, "adv_norm": args.adv_norm,
        "inner_epochs": inner, "temperature": temperature,
        "init": os.path.basename(init_path), "time_s": round(elapsed, 2),
        "val_acc_start": first["val_acc"], "val_acc": last["val_acc"],
        "val_reward_start": first["val_reward"], "val_reward": last["val_reward"],
        "val_sampled_acc_start": first["val_sampled_acc"],
        "val_sampled_acc": last["val_sampled_acc"],
        "reward_start": first["val_reward"], "reward_end": last["val_reward"],
        "reward_gain": last["val_reward"] - first["val_reward"],
        "train_reward_start": train_reward_start, "train_reward_end": train_reward_end,
        "kl_end": last_kl,
    }
    milestones.save_json(os.path.join(out_dir, "grpo_result.json"), result)
    milestones.append_jsonl(os.path.join(out_dir, "grpo_history.jsonl"), result)
    print(f"GRPO done: sampled reward {first['val_reward']:.3f} -> {last['val_reward']:.3f} "
          f"(gain {result['reward_gain']:+.3f}), val exact-match {first['val_acc']:.3f} -> "
          f"{last['val_acc']:.3f}, time {elapsed:.1f}s")
    print(f"checkpoint: {ckpt_path}")
    return result


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Tiny SFT -> DPO -> GRPO on 2-digit + 1-digit addition (CPU/MPS/CUDA, float32).")
    ap.add_argument("--stage", required=True, choices=["sft", "dpo", "grpo"])
    ap.add_argument("--preset", default="smoke", choices=sorted(PRESETS))
    ap.add_argument("--steps", type=int, default=None,
                    help="override stage step count (default depends on --preset)")
    ap.add_argument("--batch_size", type=int, default=None,
                    help="SFT/DPO: sequences per step; GRPO: prompts per step (x group_size)")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--device", default="auto",
                    help="auto (mps > cuda > cpu) | cpu | cuda | mps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--beta", type=float, default=None,
                    help="DPO: temperature beta (default 0.1); GRPO: KL coefficient (default 0.01)")
    ap.add_argument("--group_size", type=int, default=None,
                    help="GRPO: completions sampled per prompt (default 8)")
    ap.add_argument("--clip", type=float, default=None,
                    help="GRPO: clip epsilon (default 0.2)")
    ap.add_argument("--clip_variant", default="standard", choices=["standard", "clip_higher"],
                    help="GRPO: clip_higher = DAPO-style asymmetric clip (low 0.2, high 0.28)")
    ap.add_argument("--adv_norm", default="std", choices=["std", "mean"],
                    help="GRPO: std = divide by group std; mean = Dr. GRPO style (no std division)")
    ap.add_argument("--inner_epochs", type=int, default=2,
                    help="GRPO: gradient updates per sampled batch (default 2)")
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="GRPO: sampling temperature (default 1.0)")
    ap.add_argument("--init", default=None,
                    help="dpo/grpo init checkpoint (default artifacts/<stage>_model.pt from sft)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--log_every", type=int, default=0)
    return ap


def main() -> int:
    args = build_parser().parse_args()
    device = pick_device(args.device)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    if args.stage == "sft":
        run_sft(args, device, out_dir)
    elif args.stage == "dpo":
        run_dpo(args, device, out_dir)
    else:
        run_grpo(args, device, out_dir)
    print_scoreboard(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""P4 inference lab: toy speculative decoding (greedy + rejection sampling).

Two settings
------------
1. Explicit first-order Markov distributions over a small vocabulary:
   target p(. | last token), draft q(. | last token) built from perturbed
   logits. Used for exact greedy verification checks and for the exact
   distribution-preservation proof of rejection sampling.
2. A tiny GPT target trained on a periodic token stream, drafted by an n-gram
   (prompt-lookup) draft. One KV-cached target forward verifies K draft tokens.

Algorithms
----------
Greedy verification: accept draft token d_i while argmax target(prefix_i) == d_i;
at the first mismatch emit the target argmax and end the round. If all K draft
tokens are accepted, emit one bonus token from target(prefix_K). The output is
identical to plain greedy decoding with the target.

Rejection sampling: accept d_i with prob min(1, p(d_i) / q(d_i)); on rejection
sample the emitted token from normalized max(0, p - q) and end the round; if
all K are accepted, sample the bonus token from p(prefix_K). The emitted token
distribution equals p exactly.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from tiny_gpt import TinyConfig, TinyGPT, device_auto, generate_greedy


# --------------------------------------------------------------------------- #
# Basic helpers
# --------------------------------------------------------------------------- #
def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _spec_stats(generated, target_calls, draft_proposed, draft_accepted, rounds, max_new):
    gen = list(generated[:max_new])
    return {
        "tokens": gen,
        "target_calls": target_calls,
        "draft_proposed": draft_proposed,
        "draft_accepted": draft_accepted,
        "rounds": rounds,
        "acceptance_rate": (draft_accepted / draft_proposed) if draft_proposed else 0.0,
        "tokens_per_target_call": len(gen) / max(target_calls, 1),
        "baseline_target_calls": len(gen),
    }


# --------------------------------------------------------------------------- #
# 1. Explicit first-order Markov models
# --------------------------------------------------------------------------- #
class MarkovModel:
    """First-order categorical model: next-token logits depend on the last token."""

    def __init__(self, logits_table):
        self.table = np.asarray(logits_table, dtype=np.float64)
        if self.table.ndim != 2 or self.table.shape[0] != self.table.shape[1]:
            raise ValueError("logits_table must be (vocab, vocab)")
        self.vocab_size = int(self.table.shape[0])

    def logits_batch(self, prefixes) -> np.ndarray:
        idx = [int(p[-1]) for p in prefixes]
        return self.table[idx]

    def probs_batch(self, prefixes) -> np.ndarray:
        return softmax_np(self.logits_batch(prefixes))


def make_markov_pair(vocab: int = 8, seed: int = 0, noise: float = 0.35):
    """Target logits + a perturbed draft; noise=0 gives an identical draft."""
    rng = np.random.default_rng(seed)
    target_logits = rng.standard_normal((vocab, vocab))
    draft_logits = target_logits + noise * rng.standard_normal((vocab, vocab))
    return MarkovModel(target_logits), MarkovModel(draft_logits)


def verify_greedy_round(target_logits: np.ndarray, draft_tokens):
    """Greedy verification.

    target_logits: (m + 1, V) rows for prefix, prefix + [d0], ..., prefix + [d0..d_{m-1}].
    Returns (accepted_tokens, final_token).
    """
    m = len(draft_tokens)
    accepted = []
    for i, d in enumerate(draft_tokens):
        t = int(np.argmax(target_logits[i]))
        if t == int(d):
            accepted.append(int(d))
        else:
            return accepted, t
    return accepted, int(np.argmax(target_logits[m]))


def verify_rejection_round(target_logits, draft_logits, draft_tokens, rng):
    """Rejection-sampling verification.

    target_logits: (m + 1, V); draft_logits: (m, V); draft_tokens: sampled ~ q.
    Returns (accepted_tokens, final_token).
    """
    m = len(draft_tokens)
    accepted = []
    for i, d in enumerate(draft_tokens):
        p = softmax_np(np.asarray(target_logits[i], dtype=np.float64))
        q = softmax_np(np.asarray(draft_logits[i], dtype=np.float64))
        if rng.random() < min(1.0, float(p[d]) / max(float(q[d]), 1e-300)):
            accepted.append(int(d))
        else:
            resid = np.maximum(p - q, 0.0)
            total = float(resid.sum())
            resid = p if total <= 0.0 else resid / total
            return accepted, int(rng.choice(len(p), p=resid))
    p_bonus = softmax_np(np.asarray(target_logits[m], dtype=np.float64))
    return accepted, int(rng.choice(len(p_bonus), p=p_bonus))


def greedy_decode_markov(model: MarkovModel, prompt, max_new_tokens: int):
    """Plain greedy decoding with the target only (one call per token)."""
    ctx = [int(t) for t in prompt]
    out = []
    for _ in range(max_new_tokens):
        tok = int(np.argmax(model.logits_batch([ctx])[0]))
        out.append(tok)
        ctx.append(tok)
    return out


def speculative_decode_markov(
    target: MarkovModel, draft: MarkovModel, prompt, max_new_tokens: int,
    k: int = 4, mode: str = "greedy", seed: int = 0,
):
    """Speculative decoding over the explicit Markov pair.

    mode="greedy": draft greedily, verify greedily (exact target greedy output).
    mode="rejection": draft from q, verify with rejection sampling (target p).
    Counting convention: one verification call asks the target for K+1 prefixes
    (the last confirmed prefix plus each prefix with one more draft token).
    """
    if mode not in ("greedy", "rejection"):
        raise ValueError("mode must be 'greedy' or 'rejection'")
    rng = np.random.default_rng(seed)
    ctx = [int(t) for t in prompt]
    generated = []
    target_calls = draft_proposed = draft_accepted = rounds = 0
    while len(generated) < max_new_tokens:
        d_tokens, d_logits, c = [], [], list(ctx)
        for _ in range(k):
            lg = draft.logits_batch([c])[0]
            if mode == "greedy":
                tok = int(np.argmax(lg))
            else:
                tok = int(rng.choice(len(lg), p=softmax_np(lg)))
            d_tokens.append(tok)
            d_logits.append(lg)
            c.append(tok)
        prefixes = [ctx + d_tokens[:i] for i in range(len(d_tokens) + 1)]
        t_logits = target.logits_batch(prefixes)  # one batched target call
        target_calls += 1
        draft_proposed += len(d_tokens)
        if mode == "greedy":
            accepted, final = verify_greedy_round(t_logits, d_tokens)
        else:
            accepted, final = verify_rejection_round(
                t_logits, np.stack(d_logits), d_tokens, rng
            )
        draft_accepted += len(accepted)
        emitted = accepted + [final]
        generated.extend(emitted)
        ctx.extend(emitted)
        rounds += 1
    return _spec_stats(generated, target_calls, draft_proposed, draft_accepted,
                       rounds, max_new_tokens)


def rejection_one_step_distribution(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Analytic token distribution after one rejection-sampling step.

    Emitted x = d ~ q with prob min(1, p(x)/q(x)), else ~ max(0, p - q) / Z.
    Returns min(p, q) + max(p - q, 0), which should equal p exactly.
    """
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    return np.minimum(p, q) + np.maximum(p - q, 0.0)


def empirical_one_step(p: np.ndarray, q: np.ndarray, n_samples: int = 8000, seed: int = 0):
    """Monte Carlo estimate of the emitted-token distribution of one step."""
    rng = np.random.default_rng(seed)
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    V = len(p)
    g = rng.choice(V, size=n_samples, p=q)
    u = rng.random(n_samples)
    accept = u < np.minimum(1.0, p[g] / np.maximum(q[g], 1e-300))
    emitted = np.where(accept, g, -1)
    n_rej = int((~accept).sum())
    if n_rej:
        resid = np.maximum(p - q, 0.0)
        total = float(resid.sum())
        probs = (resid / total) if total > 0 else p
        emitted[~accept] = rng.choice(V, size=n_rej, p=probs)
    counts = np.bincount(emitted, minlength=V).astype(np.float64)
    return counts / n_samples


def run_markov_greedy_check(vocab: int = 8, seed: int = 0, noise: float = 0.5,
                            k: int = 4, max_new: int = 64):
    target, draft = make_markov_pair(vocab=vocab, seed=seed, noise=noise)
    prompt = [0]
    baseline = greedy_decode_markov(target, prompt, max_new)
    res = speculative_decode_markov(target, draft, prompt, max_new, k=k,
                                    mode="greedy", seed=seed)
    res["baseline_tokens"] = baseline
    res["exact_match"] = res["tokens"] == baseline
    return res


def run_rejection_check(seed: int = 0, n_samples: int = 8000, noise: float = 1.2):
    """Pick the context row where target and draft disagree most; verify both
    the analytic identity and a fixed-seed empirical sample."""
    target, draft = make_markov_pair(vocab=6, seed=seed, noise=noise)
    P = target.probs_batch([[i] for i in range(target.vocab_size)])
    Q = draft.probs_batch([[i] for i in range(draft.vocab_size)])
    tv = 0.5 * np.abs(P - Q).sum(axis=1)
    row = int(np.argmax(tv))
    p, q = P[row], Q[row]
    analytic = rejection_one_step_distribution(p, q)
    empirical = empirical_one_step(p, q, n_samples=n_samples, seed=seed + 1)
    return {
        "context_token": row,
        "p": p,
        "q": q,
        "target_draft_tv": float(tv[row]),
        "analytic_max_err": float(np.max(np.abs(analytic - p))),
        "empirical_tv": float(0.5 * np.abs(empirical - p).sum()),
        "n_samples": n_samples,
        "valid_samples": bool(np.all(empirical >= 0) and abs(empirical.sum() - 1.0) < 1e-9),
    }


# --------------------------------------------------------------------------- #
# 2. Tiny GPT target + n-gram draft
# --------------------------------------------------------------------------- #
def ngram_draft(ctx, k: int = 4, max_order: int = 4):
    """Prompt-lookup draft: find the longest suffix of ctx that occurred earlier
    and copy the tokens that followed it, for up to k tokens."""
    cur = [int(t) for t in ctx]
    draft = []
    for _ in range(k):
        n = len(cur)
        nxt = None
        for order in range(min(max_order, n - 1), 0, -1):
            suffix = cur[n - order:]
            for j in range(n - order - 1, -1, -1):
                if cur[j:j + order] == suffix:
                    nxt = cur[j + order]
                    break
            if nxt is not None:
                break
        if nxt is None:
            break
        draft.append(nxt)
        cur.append(nxt)
    return draft


PERIODIC_PATTERN = (5, 9, 2, 7)


def train_periodic_tiny(steps: int = 120, seed: int = 0, device=None,
                        pattern=PERIODIC_PATTERN, seq_len: int = 16, batch: int = 16,
                        lr: float = 3e-3):
    """Train a small TinyGPT to predict a short periodic token stream.

    Random windows keep the task deterministic and learnable in a second on CPU.
    """
    torch.manual_seed(seed)
    device = device_auto() if device is None else device
    cfg = TinyConfig(vocab_size=32, n_layer=2, n_head=4, n_kv_head=2, n_embd=64,
                     block_size=64)
    model = TinyGPT(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    rng = np.random.default_rng(seed)
    period = len(pattern)
    stream = list(pattern) * (seq_len + 4)
    first_loss = last_loss = None
    model.train()
    for _ in range(steps):
        offs = rng.integers(0, period, size=batch)
        xs = np.stack([stream[o:o + seq_len] for o in offs])
        ys = np.stack([stream[o + 1:o + seq_len + 1] for o in offs])
        x = torch.tensor(xs, dtype=torch.long, device=device)
        y = torch.tensor(ys, dtype=torch.long, device=device)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        val = float(loss.detach())
        if first_loss is None:
            first_loss = val
        last_loss = val
    model.eval()
    info = {"steps": steps, "first_loss": first_loss, "last_loss": last_loss,
            "device": str(device), "cfg": cfg}
    return model, info


@torch.no_grad()
def speculative_greedy_tiny(model: TinyGPT, prompt, max_new_tokens: int, k: int = 4,
                            draft_fn=ngram_draft, device=None):
    """Greedy speculative decoding on TinyGPT with a token-only draft function.

    One target call = one forward over [last confirmed token] + draft tokens
    with the KV cache of ctx[:-1]: K + 1 logits rows verify K draft tokens and
    produce the bonus token if all are accepted.
    """
    if device is None:
        device = next(model.parameters()).device
    ctx = [int(t) for t in prompt]
    generated = []
    target_calls = draft_proposed = draft_accepted = rounds = 0
    while len(generated) < max_new_tokens:
        d_tokens = draft_fn(ctx, k)
        if len(ctx) > 1:
            past_in = torch.tensor([ctx[:-1]], dtype=torch.long, device=device)
            _, past = model(past_in, use_cache=True)
        else:
            past = None
        inp = torch.tensor([[ctx[-1]] + list(d_tokens)], dtype=torch.long, device=device)
        logits, _ = model(inp, past_kv=past, use_cache=False)
        t_logits = logits[0].detach().cpu().numpy()
        target_calls += 1
        draft_proposed += len(d_tokens)
        accepted, final = verify_greedy_round(t_logits, d_tokens)
        draft_accepted += len(accepted)
        emitted = accepted + [final]
        generated.extend(emitted)
        ctx.extend(emitted)
        rounds += 1
    return _spec_stats(generated, target_calls, draft_proposed, draft_accepted,
                       rounds, max_new_tokens)


@torch.no_grad()
def _tiny_decode_baseline(model, prompt, max_new_tokens, device):
    idx = torch.tensor([prompt], dtype=torch.long, device=device)
    full = generate_greedy(model, idx, max_new_tokens, use_cache=True)
    return full[0, len(prompt):].detach().cpu().tolist()


def measure_tiny_speculative(steps: int = 120, seed: int = 0, max_new_tokens: int = 24,
                             k: int = 4, train: bool = True, device=None):
    """Baseline greedy vs speculative greedy on the tiny periodic GPT."""
    device = device_auto() if device is None else device
    if train:
        model, info = train_periodic_tiny(steps=steps, seed=seed, device=device)
    else:
        torch.manual_seed(seed)
        info = {"steps": 0, "first_loss": None, "last_loss": None, "device": str(device),
                "cfg": TinyConfig(vocab_size=32, n_layer=2, n_head=4, n_kv_head=2,
                                  n_embd=64, block_size=64)}
        model = TinyGPT(info["cfg"]).to(device).eval()
    prompt = list(PERIODIC_PATTERN) * 2  # two full periods: the draft can look up suffixes
    baseline = _tiny_decode_baseline(model, prompt, max_new_tokens, device)
    spec = speculative_greedy_tiny(model, prompt, max_new_tokens, k=k, device=device)
    spec["baseline_tokens"] = baseline
    spec["exact_match"] = spec["tokens"] == baseline
    spec["prompt"] = prompt
    spec["train"] = info
    return spec


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _demo() -> None:
    print("P4 speculative decoding demo")

    g = run_markov_greedy_check(noise=0.5)
    print("\n[1] Markov greedy verification (vocab=8, draft noise=0.5, k=4, 64 new tokens)")
    print(f"  exact match with target greedy: {'PASS' if g['exact_match'] else 'FAIL'}")
    print(f"  acceptance rate: {g['acceptance_rate']:.3f} "
          f"({g['draft_accepted']}/{g['draft_proposed']} draft tokens)")
    print(f"  target calls: {g['target_calls']} vs baseline {g['baseline_target_calls']} "
          f"-> {g['tokens_per_target_call']:.2f} tokens/target call")
    g0 = run_markov_greedy_check(noise=0.0)
    print(f"  identical draft (noise=0): acceptance {g0['acceptance_rate']:.3f}, "
          f"{g0['target_calls']} calls -> {g0['tokens_per_target_call']:.2f} tokens/target call "
          f"(upper bound 1+K=5)")

    r = run_rejection_check()
    print("\n[2] Rejection sampling distribution check")
    print(f"  context token {r['context_token']}  TV(target, draft) = {r['target_draft_tv']:.3f}")
    print(f"  analytic max |emitted - target| = {r['analytic_max_err']:.2e}")
    print(f"  empirical TV ({r['n_samples']} fixed-seed samples) = {r['empirical_tv']:.4f}")

    target, draft = make_markov_pair(vocab=8, seed=0, noise=0.5)
    rej = speculative_decode_markov(target, draft, [0], 64, k=4, mode="rejection", seed=1)
    print(f"  rejection-mode decode (same pair): accept rate {rej['acceptance_rate']:.3f}, "
          f"{rej['tokens_per_target_call']:.2f} tokens/target call")

    s = measure_tiny_speculative()
    tr = s["train"]
    print("\n[3] TinyGPT periodic task + n-gram draft (k=4, 24 new tokens)")
    print(f"  train loss {tr['first_loss']:.3f} -> {tr['last_loss']:.4f} ({tr['steps']} steps, {tr['device']})")
    print(f"  exact match with target greedy: {'PASS' if s['exact_match'] else 'FAIL'}")
    print(f"  acceptance rate: {s['acceptance_rate']:.3f} "
          f"({s['draft_accepted']}/{s['draft_proposed']} draft tokens)")
    print(f"  target calls: {s['target_calls']} vs baseline {s['baseline_target_calls']} "
          f"-> {s['tokens_per_target_call']:.2f} tokens/target call")
    print(f"  generated: {s['tokens'][:12]} ...")


if __name__ == "__main__":
    _demo()

"""Month-2 ablation experiments: position encoding / causal mask / heads.

The three "component necessity" ablations of the month-2 task card, run on
a SYNTHETIC model whose mechanism is fully documented (see
`synthetic_mechanism()` below), so your pre-ablation mechanism hypotheses
can be checked against a known ground truth.

IMPORTANT WORKFLOW (mechanism hypothesis BEFORE the run):
    1. Read synthetic_mechanism() carefully and understand the planted
       mechanism: head 0 is a "fetch the last token" head.
    2. Write your mechanism hypothesis for each ablation in
       artifacts/ablation_hypotheses.json (or use ../../templates/
       mechanism_hypothesis.md). State: what will happen to the output
       cosine score, and WHY.
    3. Run:  python ablation_switches.py
    4. Compare scores to your hypotheses and record the verdicts.

Usage:
    python ablation_switches.py            # all three ablations + baseline
    python ablation_switches.py --impl reference   # force reference impl

If attention_scratch.py is implemented, it is used; otherwise the bundled
reference implementation runs and a notice is printed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from reference_attention import ReferenceAttention

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")


def synthetic_mechanism(d_model=16, n_heads=4, T=8, B=2, seed=0):
    """Build the planted-mechanism model plus its input.

    Planted mechanism (ground truth):
      * Input X has channel 0 CONSTANT = 1.0 on every token (a synthetic
        "CLS channel").
      * Wq sends channel 0 to head 0's query slice, so every query vector
        of head 0 is exactly e0 ("where is the key marker?").
      * Wk = 0, so keys come only from the position table. Row T-1 of the
        position table carries the marker 8*e0 in head 0's slice; all
        other rows are tiny noise.
        => head 0 attends to the LAST token from every query position.
      * V = X (Wv = I); Wo routes head 0's output (dims 0:4) at full
        weight and the other three heads (which attend near-uniformly) to
        dims 4:16 at weight 0.05.
        => out[t, 0:4] ≈ X[T-1, 0:4] for every t.

    Metric = mean over (batch, t) of MSE(out[t, 0:4], X[T-1, 0:4]).
    The mechanism lives entirely in dims 0:4, so the metric is restricted
    there (dims 4:16 are inert by construction and would only add noise).

    Ground-truth expectations (lower = better fetch; measured on this machine):
      * baseline (causal=False, position=True, heads=None)  : LOW    (~0.013)
      * remove position encoding                             : LARGE RISE (~0.13, uniform attention -> mean(X))
      * add causal mask                                      : RISE   (~0.18, only the last query may see the marker)
      * keep heads [1,2,3] (ablate head 0)                   : RISE   (~0.37, head 0 silenced -> dims 0:4 output zero)

    Returns (attn, X) where attn is an instance with the same interface as
    attention_scratch.MultiHeadAttention.
    """
    rng = np.random.default_rng(seed)
    e0 = np.zeros(4)
    e0[0] = 1.0

    attn = ReferenceAttention(d_model=d_model, n_heads=n_heads, seed=seed)
    attn.Wq = np.zeros((d_model, d_model))
    attn.Wq[0:4, 0] = 1.0                      # channel 0 -> head-0 query = e0
    attn.Wk = np.zeros((d_model, d_model))     # keys come from pos table only
    attn.Wv = np.eye(d_model)                  # V = X
    attn.Wo = np.zeros((d_model, d_model))
    dk = attn.dk
    for h in range(n_heads):
        w = np.eye(dk) if h == 0 else 0.05 * np.eye(dk)
        attn.Wo[h * dk:(h + 1) * dk, h * dk:(h + 1) * dk] = w
    attn.pos_emb = rng.normal(0.0, 0.1, (64, d_model))
    attn.pos_emb[T - 1, 0:4] = 8.0 * e0       # key marker on the last token

    X = rng.normal(0.0, 0.5, (B, T, d_model))
    X[:, :, 0] = 1.0                           # constant channel

    return attn, X


def score(attn, X, causal, position, heads):
    out, _ = attn.forward(X, causal=causal, position=position, heads=heads)
    target = X[:, -1, 0:4]
    mse = np.mean((out[:, :, 0:4] - target[:, None, :]) ** 2)
    return float(mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", choices=["auto", "learner", "reference"], default="auto")
    args = ap.parse_args()

    attn_cls = None
    if args.impl != "reference":
        try:
            from attention_scratch import MultiHeadAttention
            attn_cls = MultiHeadAttention
        except ImportError:
            attn_cls = None
    if attn_cls is None:
        attn_cls = ReferenceAttention
        print("[notice] attention_scratch.py is not implemented (or --impl "
              "reference): running ablations on the bundled reference "
              "implementation.")

    base, X = synthetic_mechanism()
    # Rebuild the same weights on the learner's class (identical init API).
    attn = attn_cls(d_model=16, n_heads=4, seed=0)
    attn.Wq, attn.Wk, attn.Wv, attn.Wo = base.Wq, base.Wk, base.Wv, base.Wo
    attn.pos_emb = base.pos_emb

    try:
        attn.forward(X)
        impl = "learner" if attn_cls is not ReferenceAttention else "reference"
    except NotImplementedError as e:
        print(f"[notice] learner forward not implemented ({e}); using reference.")
        attn, impl = base, "reference"

    experiments = [
        ("baseline", dict(causal=False, position=True, heads=None)),
        ("ablation: remove position encoding", dict(causal=False, position=False, heads=None)),
        ("ablation: add causal mask", dict(causal=True, position=True, heads=None)),
        ("ablation: keep heads [1,2,3] (drop head 0)", dict(causal=False, position=True, heads=[1, 2, 3])),
    ]

    print("=" * 64)
    print(f"Ablation experiments (implementation: {impl})")
    print("metric = mean MSE(out[t, 0:4], X[T-1, 0:4])  (lower = better fetch)")
    print("=" * 64)
    results = {}
    for name, kw in experiments:
        s = score(attn, X, **kw)
        results[name] = s
        print(f"  {name:45s} score = {s:+.3f}")

    os.makedirs(ART, exist_ok=True)
    out_path = os.path.join(ART, "ablation_results.json")
    payload = {"implementation": impl, "metric": "mean MSE(out[t, 0:4], X[T-1, 0:4]); lower = better",
               "results": results,
               "ground_truth_expectation": {
                   "baseline": "low (~0.013, near-perfect fetch)",
                   "ablation: remove position encoding": "large rise (~0.13, uniform attention -> mean(X))",
                   "ablation: add causal mask": "rise (~0.18, only the last query may see the marker)",
                   "ablation: keep heads [1,2,3] (drop head 0)": "rise (~0.37, dims 0:4 output zero)",
               }}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[i] results -> {out_path}")
    print("[i] Now compare each score against the mechanism hypothesis you")
    print("    wrote BEFORE running, and record the verdict in the template.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

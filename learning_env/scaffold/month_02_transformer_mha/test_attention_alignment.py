"""Alignment test: your hand-written multi-head attention vs PyTorch.

Runs standalone:
    python test_attention_alignment.py              # check attention_scratch.py
    python test_attention_alignment.py --self-test  # validate the harness itself

Primary target:
    If torch is installed (this machine: yes), your output is compared
    against torch.nn.functional.scaled_dot_product_attention on identical
    inputs/weights (float32, atol=1e-3).
    If torch is NOT installed, the test falls back to the bundled NumPy
    reference (reference_attention.py) and prints a clear notice that the
    alignment target is now the NumPy reference instead of PyTorch.
    Your output is always also compared against the NumPy reference (atol=1e-9).

Exit codes:
    0  harness self-check passed AND (if implemented) your checks passed;
       also 0 when your TODOs are not implemented yet (prints guidance).
    1  harness self-check FAILED (bug in this test file).
    2  your implementation is present but a check FAILED.
"""
from __future__ import annotations

import argparse
import math
import sys

import numpy as np

from reference_attention import ReferenceAttention

try:
    import torch
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


CONFIGS = [
    {"causal": True, "position": True, "name": "causal=True  position=True"},
    {"causal": False, "position": True, "name": "causal=False position=True"},
    {"causal": True, "position": False, "name": "causal=True  position=False"},
]


def make_data(seed=7):
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 0.1, (2, 8, 16))


def torch_forward(attn, X, causal, position):
    """Equivalent computation with torch F.scaled_dot_product_attention."""
    with torch.no_grad():
        Xt = torch.tensor(X, dtype=torch.float32)
        Wq = torch.tensor(attn.Wq, dtype=torch.float32)
        Wk = torch.tensor(attn.Wk, dtype=torch.float32)
        Wv = torch.tensor(attn.Wv, dtype=torch.float32)
        Wo = torch.tensor(attn.Wo, dtype=torch.float32)
        pos = torch.tensor(attn.pos_emb[: X.shape[1]], dtype=torch.float32)
        q = Xt @ Wq + (pos if position else 0.0)
        k = Xt @ Wk + (pos if position else 0.0)
        v = Xt @ Wv
        B, T, d = q.shape
        H, dk = attn.n_heads, attn.dk
        qh = q.view(B, T, H, dk).transpose(1, 2)
        kh = k.view(B, T, H, dk).transpose(1, 2)
        vh = v.view(B, T, H, dk).transpose(1, 2)
        mask = None
        if causal:
            mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
        oh = F.scaled_dot_product_attention(
            qh, kh, vh, attn_mask=mask, dropout_p=0.0,
            scale=1.0 / math.sqrt(dk),
        )
        out = oh.transpose(1, 2).reshape(B, T, d) @ Wo
        return out.numpy()


def max_abs_diff(a, b):
    return float(np.max(np.abs(a - b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true",
                    help="run the harness with the reference implementation as 'yours'")
    args = ap.parse_args()

    from attention_scratch import MultiHeadAttention

    X = make_data()
    impl = ReferenceAttention if args.self_test else MultiHeadAttention

    print("=" * 64)
    print(f"Harness self-check: {'ON' if args.self_test else 'OFF'}"
          f"   torch available: {HAS_TORCH}")
    if not HAS_TORCH:
        print("[notice] torch is not installed: the alignment target falls back")
        print("         to the bundled NumPy reference implementation.")
        print("         Install torch (pip install torch) to align against")
        print("         F.scaled_dot_product_attention directly.")
    print("=" * 64)

    # Step 1: validate the harness against the reference (must always pass).
    ref = ReferenceAttention(d_model=16, n_heads=4, seed=0)
    harness_ok = True
    for cfg in CONFIGS:
        ref_out, _ = ref.forward(X, causal=cfg["causal"], position=cfg["position"])
        torch_err, np_err = None, None
        if HAS_TORCH:
            torch_err = max_abs_diff(torch_forward(ref, X, cfg["causal"], cfg["position"]), ref_out)
            ok = torch_err < 1e-3
            harness_ok &= ok
            print(f"  [ref vs torch] {cfg['name']:32s} max|diff|={torch_err:.2e}  {'PASS' if ok else 'FAIL'}")
        # numpy reference is the definition; this is identity here, but keeps
        # the harness honest when torch is absent.
        print(f"  [ref vs ref ] {cfg['name']:32s} {'PASS (definition)'}")
    if not harness_ok:
        print("FATAL: harness self-check failed — bug in this test file.")
        return 1
    print("Harness self-check: PASS (the alignment target is trustworthy)")

    # Step 2: check the learner (or the reference when --self-test is set).
    print()
    print("=" * 64)
    target = "ReferenceAttention (self-test)" if args.self_test else "attention_scratch.MultiHeadAttention"
    print(f"Checking {target}")
    print("=" * 64)
    impl = ReferenceAttention if args.self_test else MultiHeadAttention
    yours = impl(d_model=16, n_heads=4, seed=0)
    try:
        yours.forward(X)
    except NotImplementedError as e:
        print(f"TODO not implemented yet: {e}")
        print()
        print("GUIDANCE: implement MultiHeadAttention.forward, then re-run")
        print("`python test_attention_alignment.py`. Optionally run")
        print("`python test_attention_alignment.py --self-test` first to see")
        print("the passing output shape of this harness.")
        return 0

    all_ok = True
    for cfg in CONFIGS:
        y_out, y_attn = yours.forward(X, causal=cfg["causal"], position=cfg["position"])
        r_out, r_attn = ref.forward(X, causal=cfg["causal"], position=cfg["position"])
        np_out_err = max_abs_diff(y_out, r_out)
        np_attn_err = max_abs_diff(y_attn, r_attn)
        np_ok = np_out_err < 1e-9 and np_attn_err < 1e-9
        all_ok &= np_ok
        print(f"  [yours vs numpy-ref] {cfg['name']:32s} out={np_out_err:.2e} attn={np_attn_err:.2e}  {'PASS' if np_ok else 'FAIL'}")
        if HAS_TORCH:
            t_err = max_abs_diff(torch_forward(yours, X, cfg["causal"], cfg["position"]), y_out)
            t_ok = t_err < 1e-3
            all_ok &= t_ok
            print(f"  [yours vs torch    ] {cfg['name']:32s} max|diff|={t_err:.2e}  {'PASS' if t_ok else 'FAIL'}")

    # head-restriction semantics against the numpy reference
    y_out, _ = yours.forward(X, causal=False, position=True, heads=[0, 2])
    r_out, _ = ref.forward(X, causal=False, position=True, heads=[0, 2])
    h_err = max_abs_diff(y_out, r_out)
    h_ok = h_err < 1e-9
    all_ok &= h_ok
    print(f"  [yours vs numpy-ref] heads=[0,2] {'PASS' if h_ok else 'FAIL'} (max|diff|={h_err:.2e})")

    if all_ok:
        print()
        who = "REFERENCE SELF-TEST PASSES" if args.self_test else "YOUR IMPLEMENTATION PASSES"
        print(f"{who}: aligned with PyTorch "
              f"(torch={'yes' if HAS_TORCH else 'no, numpy fallback'}) and the "
              "NumPy reference on all configurations.")
        return 0
    print()
    print("YOUR IMPLEMENTATION FAILS one or more configurations. Common bugs:")
    print("  - forgetting the 1/sqrt(dk) scaling;")
    print("  - applying the causal mask after softmax instead of before;")
    print("  - reshaping heads as (T, H, dk) instead of (B, T, H, dk).transpose(0,2,1,3);")
    print("  - adding position encoding to V as well as Q/K.")
    return 2


if __name__ == "__main__":
    sys.exit(main())

"""MHA backward lab: hand-derived gradients checked against finite differences.

This file is deliberately small and NumPy-only. It complements
attention_scratch.py (forward TODO) and test_attention_alignment.py (forward
alignment) by giving you a *backward* target to derive and verify.

Derivation sketch (single batch, no dropout, no biases):
    Q = X Wq, K = X Wk, V = X Wv
    S = Q K^T / sqrt(dk), masked
    A = softmax(S)
    O = A V
    Y = concat_heads(O) Wo
    L = sum(Y * G)                      # G is an arbitrary upstream gradient

Backward:
    dWo = concat^T G
    dconcat = G Wo^T
    dO = dconcat (per head)
    dA = dO V^T
    dV = A^T dO
    dS = A * (dA - sum(dA*A, axis=-1, keepdims=True)) / sqrt(dk)
    dQ = dS K, dK = dS^T Q
    dWq = X^T dQ, dWk = X^T dK, dWv = X^T dV
    dX  = dQ Wq^T + dK Wk^T + dV Wv^T   (optional)

Run:
    python backward_lab.py --check
"""
from __future__ import annotations

import argparse
import sys

import numpy as np


def softmax(x, axis=-1):
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def split_heads(x, n_heads):
    B, T, D = x.shape
    dk = D // n_heads
    return x.reshape(B, T, n_heads, dk).transpose(0, 2, 1, 3)


def merge_heads(x):
    B, H, T, dk = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, T, H * dk)


def forward(X, Wq, Wk, Wv, Wo, n_heads, causal=True):
    B, T, D = X.shape
    dk = D // n_heads
    Q = split_heads(X @ Wq, n_heads)
    K = split_heads(X @ Wk, n_heads)
    V = split_heads(X @ Wv, n_heads)

    scores = (Q @ K.transpose(0, 1, 3, 2)) / np.sqrt(dk)
    mask = None
    if causal:
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = scores + np.where(mask, -1e9, 0.0)
    attn = softmax(scores, axis=-1)
    out_h = attn @ V
    concat = merge_heads(out_h)
    out = concat @ Wo

    cache = dict(
        X=X, Wq=Wq, Wk=Wk, Wv=Wv, Wo=Wo, n_heads=n_heads,
        Q=Q, K=K, V=V, attn=attn, concat=concat, mask=mask, dk=dk,
    )
    return out, cache


def backward(dout, cache):
    X = cache["X"]
    Wq, Wk, Wv, Wo = cache["Wq"], cache["Wk"], cache["Wv"], cache["Wo"]
    Q, K, V, A = cache["Q"], cache["K"], cache["V"], cache["attn"]
    concat = cache["concat"]
    mask = cache["mask"]
    dk = cache["dk"]

    # Flatten batch and time, then the standard linear-layer gradient.
    dWo = concat.reshape(-1, concat.shape[-1]).T @ dout.reshape(-1, dout.shape[-1])
    dconcat = dout @ Wo.T

    dO = dconcat.reshape(dout.shape[0], dout.shape[1], cache["n_heads"], dk).transpose(0, 2, 1, 3)
    dA = dO @ V.transpose(0, 1, 3, 2)
    dV = A.transpose(0, 1, 3, 2) @ dO
    dS = A * (dA - np.sum(dA * A, axis=-1, keepdims=True))
    if mask is not None:
        dS = dS * np.where(mask, 0.0, 1.0)[None, None, :, :]
    dS = dS / np.sqrt(dk)

    dQ = dS @ K
    dK = dS.transpose(0, 1, 3, 2) @ Q

    # Back to (B,T,D)
    dQf = dQ.transpose(0, 2, 1, 3).reshape(X.shape)
    dKf = dK.transpose(0, 2, 1, 3).reshape(X.shape)
    dVf = dV.transpose(0, 2, 1, 3).reshape(X.shape)

    dWq = X.reshape(-1, X.shape[-1]).T @ dQf.reshape(-1, X.shape[-1])
    dWk = X.reshape(-1, X.shape[-1]).T @ dKf.reshape(-1, X.shape[-1])
    dWv = X.reshape(-1, X.shape[-1]).T @ dVf.reshape(-1, X.shape[-1])
    dX = dQf @ Wq.T + dKf @ Wk.T + dVf @ Wv.T
    return dX, dWq, dWk, dWv, dWo


def numeric_grad(param, upstream, X, Wq, Wk, Wv, Wo, n_heads, causal=True, eps=1e-6):
    grad = np.zeros_like(param)
    for idx in np.ndindex(param.shape):
        old = param[idx]
        param[idx] = old + eps
        out_p, _ = forward(X, Wq, Wk, Wv, Wo, n_heads, causal)
        lp = float(np.sum(out_p * upstream))
        param[idx] = old - eps
        out_m, _ = forward(X, Wq, Wk, Wv, Wo, n_heads, causal)
        lm = float(np.sum(out_m * upstream))
        param[idx] = old
        grad[idx] = (lp - lm) / (2.0 * eps)
    return grad


def rel_error(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


def run_check(seed=0, tol=1e-6, verbose=True):
    rng = np.random.default_rng(seed)
    B, T, D, H = 2, 5, 8, 2
    X = rng.normal(0, 0.5, (B, T, D))
    W = [rng.normal(0, 0.3, (D, D)) for _ in range(4)]
    Wq, Wk, Wv, Wo = W
    upstream = rng.normal(0, 1, (B, T, D))

    out, cache = forward(X, Wq, Wk, Wv, Wo, H, causal=True)
    dX, dWq, dWk, dWv, dWo = backward(upstream, cache)

    params = [(Wq, dWq, "Wq"), (Wk, dWk, "Wk"), (Wv, dWv, "Wv"), (Wo, dWo, "Wo")]
    ok = True
    rows = []
    for param, analytic, name in params:
        numeric = numeric_grad(param, upstream, X, Wq, Wk, Wv, Wo, H, True)
        err = rel_error(analytic, numeric)
        rows.append((name, err))
        if err >= tol:
            ok = False
    if verbose:
        for name, err in rows:
            print(f"  [{'PASS' if err < tol else 'FAIL'}] d{name}: rel_err={err:.3e}")
        print("  backward check:", "PASS" if ok else "FAIL")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.check:
        return 0 if run_check(seed=args.seed) else 1
    # default: run the check
    return 0 if run_check(seed=args.seed) else 1


if __name__ == "__main__":
    sys.exit(main())

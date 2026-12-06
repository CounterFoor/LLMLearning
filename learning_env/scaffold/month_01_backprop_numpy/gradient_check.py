"""Numeric gradient self-check for the Month-1 two-layer network.

Runs standalone:
    python gradient_check.py

What it does, in order:
1. SELF-CHECK the bundled reference implementation (ReferenceNet):
   analytic gradients vs central-difference numeric gradients.
   If this fails, the tool itself is broken — report it.
2. If two_layer_net.py's TODOs are implemented, check YOUR network the
   same way, plus compare your forward pass to the reference forward
   pass (same seed => same init => outputs must agree).

Exit codes:
    0  reference self-check passed, and (if implemented) your checks passed;
       also 0 when your TODOs are not implemented yet (prints guidance).
    1  reference self-check FAILED (bug in this tool).
    2  your implementation is present but a check FAILED.
"""
from __future__ import annotations

import sys

import numpy as np

from two_layer_net import TwoLayerNet, relu, sigmoid


# --------------------------------------------------------------------- #
# Bundled CORRECT reference implementation (used for self-checking).
# --------------------------------------------------------------------- #
class ReferenceNet:
    """Exact same interface and initialization as TwoLayerNet.

    Forward:  z1 = X @ W1 + b1 ; a1 = relu(z1) ; z2 = a1 @ W2 + b2
    Backward (derived by hand, chain rule):
        dL/dz2 = (sigmoid(z2) - y) / N
        dW2 = a1.T @ dz2 ;  db2 = sum(dz2, axis=0, keepdims=True)
        da1 = dz2 @ W2.T ;  dz1 = da1 * (z1 > 0)
        dW1 = X.T @ dz1 ;   db1 = sum(dz1, axis=0, keepdims=True)
    """

    def __init__(self, input_dim, hidden_dim, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, 1.0 / np.sqrt(input_dim), (input_dim, hidden_dim))
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = rng.normal(0.0, 1.0 / np.sqrt(hidden_dim), (hidden_dim, 1))
        self.b2 = np.zeros((1, 1))
        self.cache = {}

    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        a1 = relu(z1)
        z2 = a1 @ self.W2 + self.b2
        self.cache = {"X": X, "z1": z1, "a1": a1, "z2": z2}
        return z2

    def loss(self, y):
        p = sigmoid(self.cache["z2"])
        eps = 1e-12
        return float(-np.mean(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps)))

    def backward(self, X, y):
        z1, a1, z2 = self.cache["z1"], self.cache["a1"], self.cache["z2"]
        N = X.shape[0]
        dz2 = (sigmoid(z2) - y) / N
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (z1 > 0.0)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)
        return dW1, db1, dW2, db2

    def predict(self, X):
        return (sigmoid(self.forward(X)) > 0.5).astype(float)


PARAM_NAMES = ["W1", "b1", "W2", "b2"]


def numeric_gradient(net, X, y, eps=1e-5):
    """Central-difference gradients for every parameter, in PARAM_NAMES order."""
    grads = []
    for name in PARAM_NAMES:
        param = getattr(net, name)
        g = np.zeros_like(param)
        flat_p = param.reshape(-1)
        flat_g = g.reshape(-1)
        for i in range(flat_p.size):
            old = flat_p[i]
            flat_p[i] = old + eps
            net.forward(X)
            lp = net.loss(y)
            flat_p[i] = old - eps
            net.forward(X)
            lm = net.loss(y)
            flat_p[i] = old
            flat_g[i] = (lp - lm) / (2.0 * eps)
        grads.append(g)
    net.forward(X)  # restore a consistent cache
    return grads


def rel_error(analytic, numeric):
    return float(
        np.linalg.norm(analytic - numeric)
        / (np.linalg.norm(numeric) + 1e-10)
    )


def check_gradients(net, X, y, tag, tol=1e-4, verbose=True):
    """Run forward/backward and compare analytic vs numeric gradients."""
    net.forward(X)
    analytic = net.backward(X, y)
    numeric = numeric_gradient(net, X, y)
    ok = True
    for name, ga, gn in zip(PARAM_NAMES, analytic, numeric):
        err = rel_error(ga, gn)
        status = "PASS" if err < tol else "FAIL"
        if err >= tol:
            ok = False
        if verbose:
            print(f"  [{tag}] grad {name:3s}: rel_err={err:.3e}  {status}")
    return ok


def check_forward(reference, yours, X, tol=1e-6):
    r = reference.forward(X)
    y_ = yours.forward(X)
    err = float(np.max(np.abs(r - y_)))
    print(f"  [yours] forward max|ref - yours| = {err:.3e}  {'PASS' if err < tol else 'FAIL'}")
    return err < tol


def main():
    # Tiny network so numeric gradients run in seconds.
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, (8, 2))
    y = (rng.random((8, 1)) > 0.5).astype(float)

    print("=" * 64)
    print("Step 1: self-check the bundled reference implementation")
    print("=" * 64)
    ref = ReferenceNet(input_dim=2, hidden_dim=4, seed=0)
    if not check_gradients(ref, X, y, tag="ref"):
        print("FATAL: the reference implementation fails its own numeric check.")
        print("This is a bug in gradient_check.py — please report it.")
        return 1
    print("Reference self-check: PASS (the tool itself is trustworthy)")

    print()
    print("=" * 64)
    print("Step 2: check YOUR implementation in two_layer_net.py")
    print("=" * 64)
    yours = TwoLayerNet(input_dim=2, hidden_dim=4, seed=0)
    try:
        yours.forward(X)
        yours.backward(X, y)
    except NotImplementedError as e:
        print(f"TODO not implemented yet: {e}")
        print()
        print("GUIDANCE:")
        print("  - implement two_layer_net.TwoLayerNet.forward and .backward;")
        print("  - re-run `python gradient_check.py`;")
        print("  - then run `python train.py` (see the month-01 task card).")
        print("Exit code 0: tool verified, your work still pending.")
        return 0

    fwd_ok = check_forward(ref, yours, X)
    grad_ok = check_gradients(yours, X, y, tag="yours")
    if fwd_ok and grad_ok:
        print()
        print("YOUR IMPLEMENTATION PASSES: forward matches the reference and")
        print("analytic gradients match numeric gradients within tolerance.")
        return 0
    print()
    print("YOUR IMPLEMENTATION FAILS one or more checks. Compare your")
    print("backward derivation against the chain rule printed in the")
    print("ReferenceNet docstring, and your forward shapes against the TODO notes.")
    return 2


if __name__ == "__main__":
    sys.exit(main())

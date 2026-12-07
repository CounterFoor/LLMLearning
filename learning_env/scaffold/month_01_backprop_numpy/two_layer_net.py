"""Two-layer network skeleton — YOUR TASK for Month 1.

Rules:
- NumPy only. No autograd. No torch. No tensorflow.
- Every backward step must be derived from the chain rule by hand.
  Write the derivation on paper first, then translate it to code.

How to know you are right:
- `gradient_check.py` compares your analytic gradients to central-difference
  numeric gradients, and compares your forward pass to a bundled reference
  implementation. It is self-checking: its own reference implementation is
  validated against numeric gradients before yours is.
- `train.py --reference` shows you the loss curve and gradient-norm curves
  the correct implementation produces, before you implement anything.

Files in this scaffold:
    data.py            data generation (already written)
    two_layer_net.py   THIS FILE — implement the two TODO methods
    gradient_check.py  numeric-gradient self-check (runs standalone)
    train.py           training loop + gradient-norm recording
    plot_grad_norms.py plot expected-vs-actual gradient curves
"""
from __future__ import annotations

import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def relu(z):
    return np.maximum(0.0, z)


class TwoLayerNet:
    """input -> [Linear, ReLU] -> Linear -> sigmoid -> binary cross-entropy.

    Parameter shapes:
        W1 (input_dim, hidden_dim), b1 (1, hidden_dim)
        W2 (hidden_dim, 1),        b2 (1, 1)
    """

    def __init__(self, input_dim: int, hidden_dim: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, 1.0 / np.sqrt(input_dim), (input_dim, hidden_dim))
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = rng.normal(0.0, 1.0 / np.sqrt(hidden_dim), (hidden_dim, 1))
        self.b2 = np.zeros((1, 1))
        self.cache = {}

    # ------------------------------------------------------------------ #
    def forward(self, X):
        """X: (N, input_dim). Return logits z2: (N, 1).

        TODO: compute, and store in self.cache everything your backward
        pass will need (z1, a1, z2, X).
        """
        # TODO: z1 = X @ W1 + b1; a1 = relu(z1); z2 = a1 @ W2 + b2
        # Store X, z1, a1, z2 in self.cache for backward; return z2.
        raise NotImplementedError(
            "two_layer_net.TwoLayerNet.forward is not implemented yet. "
            "Run gradient_check.py first to see the reference behavior."
        )

    def loss(self, y):
        """Binary cross-entropy using the logits stored by forward()."""
        z2 = self.cache["z2"]
        p = sigmoid(z2)
        eps = 1e-12
        return float(-np.mean(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps)))

    def backward(self, X, y):
        """y: (N, 1) in {0, 1}. Return (dW1, db1, dW2, db2).

        Each gradient has the same shape as the parameter it updates.

        TODO: chain rule, by hand. Useful quantities (check your derivation):
            dL/dz2 = (sigmoid(z2) - y) / N
        """
        # TODO: chain rule by hand. Useful starting point:
        #   dL/dz2 = (sigmoid(z2) - y) / N
        raise NotImplementedError(
            "two_layer_net.TwoLayerNet.backward is not implemented yet."
        )

    # ------------------------------------------------------------------ #
    def predict_proba(self, X):
        return sigmoid(self.forward(X))

    def predict(self, X):
        return (self.predict_proba(X) > 0.5).astype(float)

    def accuracy(self, X, y):
        return float(np.mean(self.predict(X) == y))

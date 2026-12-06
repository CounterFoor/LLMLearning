"""Month 1 scaffold: data generation (fully written — do not modify).

Generates a simple two-class 2D dataset for the two-layer network.
"""
from __future__ import annotations

import numpy as np


def make_data(n: int = 400, seed: int = 0):
    """Two slightly overlapping Gaussian clusters.

    Returns X: (n, 2) float64, y: (n, 1) in {0.0, 1.0}.
    """
    rng = np.random.default_rng(seed)
    n2 = n // 2
    X = np.vstack(
        [
            rng.normal(loc=[-1.0, -1.0], scale=0.7, size=(n2, 2)),
            rng.normal(loc=[1.0, 1.0], scale=0.7, size=(n - n2, 2)),
        ]
    )
    y = np.concatenate([np.zeros((n2, 1)), np.ones((n - n2, 1))])
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


def train_test_split(X, y, frac: float = 0.8, seed: int = 1):
    """Deterministic random split into (Xtr, ytr, Xte, yte)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    cut = int(len(X) * frac)
    return X[perm[:cut]], y[perm[:cut]], X[perm[cut:]], y[perm[cut:]]

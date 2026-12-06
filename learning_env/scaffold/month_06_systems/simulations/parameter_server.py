"""Parameter-server staleness simulation: shows staleness as a confound.

Simulates the classic async-parameter-server update with DELAYED gradients:
the gradient applied at step t was computed at step t-d (worker read stale
weights). On a convex quadratic this is a linear recurrence with delay, and
the signature effect is: small staleness slows convergence, large staleness
makes the iterate oscillate (and beyond a threshold, diverge).

For Month-7 (方案第 52 行): if your diagnosis experiment runs on an async
system, staleness is a candidate confound for ANY "the training dynamic
looks unstable / converges slowly" observation.

    python parameter_server.py
"""
import numpy as np


def run(staleness, n_iters=200, lr=0.1, seed=0):
    rng = np.random.default_rng(seed)
    w_star = 1.0  # optimum of the convex quadratic (w - w*)^2
    w = 0.0
    history = [w]
    flips = 0
    prev_delta = 0.0
    for t in range(n_iters):
        idx = max(0, t - staleness)
        w_used = history[idx]
        g = 2.0 * (w_used - w_star) + rng.normal(0, 0.02)  # grad at stale point
        delta = -lr * g
        w += delta
        history.append(w)
        if t > 0 and delta * prev_delta < 0:
            flips += 1
        prev_delta = delta
    return abs(w - w_star), flips


def main():
    print("quadratic (w-w*)^2, w*=1, lr=0.1, 200 iters, stale-gradient updates")
    for s in (0, 1, 5, 20):
        err, flips = run(s)
        print(f"staleness={s:2d}  final |w - w*| = {err:.4f}   sign flips = {flips}")
    print("lesson: delayed feedback cannot change WHERE a convex problem")
    print("converges, but it changes HOW: slower convergence, then oscillation,")
    print("then divergence. 'Unstable training dynamics' observed on an async")
    print("system is a system hypothesis before it is a mechanism hypothesis.")
    print("(All numbers are deterministic given the seed; rerun to confirm.)")


if __name__ == "__main__":
    main()

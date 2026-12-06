"""Ring All-Reduce simulation (NumPy, no GPU) — Month 7 system block.

Implements the standard ring all-reduce (scatter-reduce + all-gather) over N
simulated workers, each holding a gradient vector. Verifies the result equals
the elementwise sum on every worker, and reports the communication volume vs a
naive "everyone sends everything to everyone".

Why this matters for a diagnosis experiment (方案第 52 行): if you measure
gradient statistics on one worker mid-training, those numbers pass through an
all-reduce — knowing its bandwidth/byte profile tells you when an observed
slowdown is a system artifact, not a mechanism effect.

    python ring_allreduce.py
"""
import numpy as np


def ring_all_reduce(worker_grads):
    """worker_grads: list of N arrays (same shape). Returns final arrays.

    Each worker's vector is split into N chunks; chunk j on worker i
    accumulates the j-th chunk of every worker. Rounds are simulated
    simultaneously (snapshot per round), which is what the hardware does:
    every link carries data in parallel.
    """
    N = len(worker_grads)
    chunks = [np.array_split(np.array(g, dtype=float), N) for g in worker_grads]

    # phase 1: scatter-reduce (N-1 rounds)
    for step in range(N - 1):
        prev = [c.copy() for c in chunks]
        for i in range(N):
            chunk_idx = (i - 1 - step) % N
            chunks[i][chunk_idx] += prev[(i - 1) % N][chunk_idx]

    # phase 2: all-gather (N-1 rounds): complete chunks travel around the ring
    for step in range(N - 1):
        prev = [c.copy() for c in chunks]
        for i in range(N):
            chunk_idx = (i - step) % N
            chunks[i][chunk_idx] = prev[(i - 1) % N][chunk_idx].copy()

    return [np.concatenate(c) for c in chunks]


def main():
    rng = np.random.default_rng(0)
    N, L = 4, 8
    grads = [rng.normal(0, 1.0, L) for _ in range(N)]
    truth = np.sum(grads, axis=0)

    result = ring_all_reduce(grads)
    err = max(float(np.max(np.abs(r - truth))) for r in result)
    print(f"workers={N}  vec_len={L}")
    print(f"max |result - true_sum| = {err:.2e}  -> {'PASS' if err < 1e-12 else 'FAIL'}")

    ring_bytes = 2 * (N - 1) * L * 8  # floats on the wire (float64)
    naive_bytes = N * (N - 1) * L * 8  # every worker sends its full vec to all others
    print(f"ring bytes on wire: {ring_bytes}   naive all-to-all: {naive_bytes}   ratio: {naive_bytes / ring_bytes:.1f}x")
    print("lesson: total bytes are ~N/2 smaller and each link carries a steady")
    print("1/N slice, so per-worker bandwidth, not memory, is the usual bound.")


if __name__ == "__main__":
    main()

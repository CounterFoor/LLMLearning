"""Checkpoint-trajectory analysis for the Month 11 lab.

Input CSV columns: step, capability, loss (add more capability columns as you
like). The demo generates a synthetic curve with a known inflection and shows
how to detect it, smooth noise, and compare seeds.

    python analyze.py --demo
    python analyze.py --csv artifacts/checkpoints.csv --metric capability
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"


def ema(values, alpha: float = 0.3):
    out = []
    m = None
    for v in values:
        m = v if m is None else alpha * v + (1 - alpha) * m
        out.append(m)
    return np.asarray(out)


def find_inflection(steps, values, alpha: float = 0.3) -> dict:
    """Largest absolute first difference of the smoothed curve."""
    steps = np.asarray(steps)
    sm = ema(np.asarray(values), alpha)
    d = np.diff(sm)
    if len(d) == 0:
        return {"index": 0, "step": int(steps[0]), "delta": 0.0}
    idx = int(np.argmax(np.abs(d)))
    return {
        "index": idx,
        "step": int(steps[idx + 1]),
        "delta": float(d[idx]),
        "direction": "up" if d[idx] > 0 else "down",
    }


def summarize(steps, values) -> dict:
    values = np.asarray(values)
    sm = ema(values)
    inf = find_inflection(steps, values)
    return {
        "start": float(values[0]),
        "end": float(values[-1]),
        "min": float(values.min()),
        "max": float(values.max()),
        "smoothed_end": float(sm[-1]),
        "inflection": inf,
    }


def compare_seeds(curves: list[np.ndarray]) -> dict:
    """Noise estimate across seeds at each checkpoint."""
    arr = np.stack(curves, axis=0)  # (S, T)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    return {
        "mean_end": float(mean[-1]),
        "seed_std_end": float(std[-1]),
        "max_seed_std": float(std.max()),
        "effect_to_noise_end": float(abs(mean[-1] - mean[0]) / (std[-1] + 1e-9)),
    }


def read_csv(path: Path, metric: str):
    steps, vals, loss = [], [], []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"]))
            vals.append(float(row[metric]))
            if "loss" in row:
                loss.append(float(row["loss"]))
    return steps, vals, loss


def make_demo(outdir: Path = ART, seed: int = 0):
    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    steps = list(range(0, 101, 5))
    rows = []
    for s in steps:
        cap = 1.0 / (1.0 + np.exp(-(s - 50) / 6.0)) + rng.normal(0, 0.02)
        loss = 4.0 * np.exp(-s / 40.0) + 0.3 + rng.normal(0, 0.01)
        rows.append({"step": s, "capability": round(float(cap), 6), "loss": round(float(loss), 6)})
    path = outdir / "checkpoints_demo.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["step", "capability", "loss"])
        w.writeheader()
        w.writerows(rows)
    return path, rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--metric", default="capability")
    args = ap.parse_args()

    if args.csv:
        steps, vals, loss = read_csv(Path(args.csv), args.metric)
        print(json.dumps(summarize(steps, vals), ensure_ascii=False, indent=2))
        return 0

    path, rows = make_demo()
    steps = [r["step"] for r in rows]
    vals = [r["capability"] for r in rows]
    print(f"demo CSV: {path}")
    print("capability summary:", json.dumps(summarize(steps, vals), ensure_ascii=False, indent=2))

    # Two alternative seeds: the analysis should not mistake seed noise for a phase change.
    curves = []
    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed)
        curves.append(np.array([1 / (1 + np.exp(-(s - 50) / 6.0)) + rng.normal(0, 0.02) for s in steps]))
    print("seed comparison:", json.dumps(compare_seeds(curves), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

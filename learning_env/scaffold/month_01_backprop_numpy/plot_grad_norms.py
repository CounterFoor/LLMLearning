"""Plot recorded loss / accuracy / gradient-norm curves, with your
pre-training expectations printed alongside for the expected-vs-actual
comparison (the Month-1 predict-then-observe exercise).

Usage:
    python plot_grad_norms.py

Inputs:
    artifacts/grad_norms.csv     written by train.py
    artifacts/predictions.json   your expectations (optional but expected)

Output:
    artifacts/grad_norms.png
"""
from __future__ import annotations

import csv
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")
CSV_PATH = os.path.join(ART, "grad_norms.csv")
PRED_PATH = os.path.join(ART, "predictions.json")
OUT_PATH = os.path.join(ART, "grad_norms.png")


def read_csv():
    if not os.path.exists(CSV_PATH):
        print(f"[!] {CSV_PATH} not found. Run `python train.py` first.")
        sys.exit(2)
    steps, loss, acc, gW1, gb1, gW2, gb2 = [], [], [], [], [], [], []
    with open(CSV_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            steps.append(int(row["step"]))
            loss.append(float(row["loss"]))
            acc.append(float(row["train_acc"]))
            gW1.append(float(row["gW1"]))
            gb1.append(float(row["gb1"]))
            gW2.append(float(row["gW2"]))
            gb2.append(float(row["gb2"]))
    return steps, loss, acc, gW1, gb1, gW2, gb2


def read_predictions():
    if not os.path.exists(PRED_PATH):
        return ""
    with open(PRED_PATH, "r", encoding="utf-8") as f:
        preds = json.load(f)
    lines = ["Your pre-training expectations:"]
    for e in preds.get("entries", []):
        lines.append(f"  - [{e.get('id')}] expected: {e.get('expected')}")
        lines.append(f"      reason: {e.get('reason')}")
        if e.get("observed"):
            lines.append(f"      observed: {e.get('observed')}  "
                         f"deviation: {e.get('deviation', '?')}")
    return "\n".join(lines)


def main():
    steps, loss, acc, gW1, gb1, gW2, gb2 = read_csv()
    note = read_predictions()

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9, 7), sharex=True, gridspec_kw={"hspace": 0.35}
    )
    fig.suptitle("Month 1: two-layer net training curves (expected vs actual)",
                 fontsize=12)

    ax1.plot(steps, loss, label="train loss", color="tab:red")
    ax1.set_ylabel("loss")
    ax1b = ax1.twinx()
    ax1b.plot(steps, acc, label="train acc", color="tab:blue", alpha=0.7)
    ax1b.set_ylabel("train acc")
    ax1b.set_ylim(0, 1.05)
    ax1.legend(loc="upper left")
    ax1b.legend(loc="upper right")

    ax2.semilogy(steps, gW1, label="|dW1| (layer 1 weights)")
    ax2.semilogy(steps, gW2, label="|dW2| (layer 2 weights)")
    ax2.semilogy(steps, gb1, label="|db1|", alpha=0.6)
    ax2.semilogy(steps, gb2, label="|db2|", alpha=0.6)
    ax2.set_xlabel("step")
    ax2.set_ylabel("gradient norm (log scale)")
    ax2.legend(loc="upper right")

    if note:
        fig.text(0.02, 0.005, note, fontsize=8, family="monospace",
                 va="bottom", ha="left", wrap=True)

    fig.savefig(OUT_PATH, dpi=110, bbox_inches="tight")
    print(f"[i] saved figure -> {OUT_PATH}")
    if note:
        print(note)
        print("[i] Compare the curves above with your expectations and fill in")
        print("    the 'observed' / 'deviation' fields in predictions.json.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

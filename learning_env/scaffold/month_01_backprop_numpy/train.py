"""Month-1 training loop with gradient-norm recording.

Runs YOUR TwoLayerNet implementation. To see the expected curves of the
correct implementation first (or to verify this pipeline end to end),
pass --reference: it trains the bundled reference network instead.

Usage:
    python train.py                     # train your implementation
    python train.py --reference         # train the bundled reference net
    python train.py --steps 2000 --lr 0.5 --hidden 32 --k 10

Writes:
    artifacts/grad_norms.csv    step, loss, train_acc, |dW1|, |db1|, |dW2|, |db2|
    artifacts/train_log.txt     final metrics and convergence verdict

Before you train: fill in artifacts/predictions.json (your expectations,
written BEFORE training). train.py reminds you if it is untouched.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

from data import make_data, train_test_split
from two_layer_net import TwoLayerNet

try:
    from gradient_check import ReferenceNet
except ImportError:  # pragma: no cover
    ReferenceNet = None


HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")
PREDICTIONS_PATH = os.path.join(ART, "predictions.json")


def load_or_create_predictions():
    if not os.path.exists(PREDICTIONS_PATH):
        os.makedirs(ART, exist_ok=True)
        template = {
            "_instructions": (
                "每个 entry 是同一个训练实验的一个观测对象（不是不同数据集，也不是"
                "重复实验）。训练前填 expected/reason/direction；训练后填 observed"
                "（该观测量的实际事实）和 deviation（基本吻合 | 偏乐观 | 偏悲观 | "
                "方向错误 | 模糊不可判）。详见仓库 README 的“记录约定”。"
            ),
            "entries": [
                {
                    "id": "m1-loss-curve",
                    "expected": "loss drops fast in the first ~20% of steps, then plateaus",
                    "reason": "the two clusters are nearly separable, so early gradients are large",
                    "direction": "monotone-ish decrease",
                    "observed": "",
                    "deviation": "",
                },
                {
                    "id": "m1-grad-w1-vs-w2",
                    "expected": "|dW2| starts larger than |dW1| because the output layer gets the full loss signal directly",
                    "reason": "the output-layer error only passes through ReLU once",
                    "direction": "|dW2| > |dW1| early, gap shrinks as both shrink",
                    "observed": "",
                    "deviation": "",
                },
            ],
        }
        with open(PREDICTIONS_PATH, "w", encoding="utf-8") as f:
            json.dump(template, f, ensure_ascii=False, indent=2)
        return template, True

    with open(PREDICTIONS_PATH, "r", encoding="utf-8") as f:
        return json.load(f), False


def predictions_touched(preds):
    return any(e.get("observed") for e in preds.get("entries", []))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=0.8)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--k", type=int, default=10, help="record every k steps")
    ap.add_argument("--reference", action="store_true",
                    help="train the bundled reference implementation instead")
    args = ap.parse_args()

    preds, created = load_or_create_predictions()
    if created:
        print(f"[i] Created predictions template at {PREDICTIONS_PATH}")
    if not predictions_touched(preds):
        print("[i] REMINDER: fill artifacts/predictions.json expectations "
              "BEFORE training (predict-then-observe).")

    X, y = make_data(n=400, seed=0)
    Xtr, ytr, Xte, yte = train_test_split(X, y)

    net = ReferenceNet(2, args.hidden, seed=0) if args.reference \
        else TwoLayerNet(2, args.hidden, seed=0)
    tag = "reference" if args.reference else "yours"

    try:
        net.forward(Xtr)
        net.backward(Xtr, ytr)
    except NotImplementedError as e:
        print(f"[!] {e}")
        print("[!] Implement two_layer_net.py first, verify with "
              "`python gradient_check.py`, then re-run train.py.")
        return 2

    os.makedirs(ART, exist_ok=True)
    csv_path = os.path.join(ART, "grad_norms.csv")
    rows = []
    for step in range(args.steps + 1):
        z2 = net.forward(Xtr)
        loss = net.loss(ytr)
        acc = float(np.mean(((z2 > 0.0).astype(float)) == ytr))
        dW1, db1, dW2, db2 = net.backward(Xtr, ytr)
        for p, g in [(net.W1, dW1), (net.b1, db1), (net.W2, dW2), (net.b2, db2)]:
            p -= args.lr * g
        if step % args.k == 0 or step == args.steps:
            rows.append(
                [
                    step, loss, acc,
                    float(np.linalg.norm(dW1)), float(np.linalg.norm(db1)),
                    float(np.linalg.norm(dW2)), float(np.linalg.norm(db2)),
                ]
            )
        if step % 500 == 0:
            print(f"[{tag}] step {step:5d}  loss={loss:.4f}  train_acc={acc:.3f}")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "loss", "train_acc", "gW1", "gb1", "gW2", "gb2"])
        w.writerows(rows)

    te_acc = float(np.mean((net.forward(Xte) > 0.0) == yte))
    final_loss = rows[-1][1]
    converged = te_acc >= 0.95
    verdict = "CONVERGED" if converged else "NOT CONVERGED (try more steps / lr)"
    log_path = os.path.join(ART, "train_log.txt")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"implementation : {tag}\n")
        f.write(f"steps={args.steps} lr={args.lr} hidden={args.hidden}\n")
        f.write(f"final_train_loss={final_loss:.4f}\n")
        f.write(f"final_test_acc={te_acc:.4f}\n")
        f.write(f"verdict: {verdict}\n")
    print(f"[{tag}] final loss={final_loss:.4f}  test_acc={te_acc:.4f}  {verdict}")
    print(f"[i] grad_norms.csv -> {csv_path}")
    print(f"[i] next: python plot_grad_norms.py")
    return 0 if converged else 3


if __name__ == "__main__":
    sys.exit(main())

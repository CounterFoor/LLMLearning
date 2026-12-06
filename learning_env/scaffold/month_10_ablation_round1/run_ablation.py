"""Run a small, controlled ablation and collect eval scores.

This is an orchestration scaffold: it calls the Month 08 trainer/evaluator for
each arm, so the same token budget/seed/eval path is used everywhere. The demo
uses the tiny synthetic task and varies only the learning rate; replace the
config with your real data-mixture or optimizer arms.

    python run_ablation.py --demo
    python run_ablation.py --config my_arms.json
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCAFFOLD = HERE.parent
TRAINER = SCAFFOLD / "month_08_pretrain_ablation" / "train.py"
EVAL = SCAFFOLD / "month_08_pretrain_ablation" / "eval.py"
ART = HERE / "artifacts"


def run_arm(arm: dict, common: dict) -> dict:
    outdir = ART / arm["name"]
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(TRAINER),
        "--preset", common.get("preset", "tiny"),
        "--steps", str(common.get("steps", 100)),
        "--seq_len", str(common.get("seq_len", 64)),
        "--batch_size", str(common.get("batch_size", 8)),
        "--grad_accum", str(common.get("grad_accum", 1)),
        "--lr", str(arm.get("lr", common.get("lr", 3e-3))),
        "--seed", str(arm.get("seed", 0)),
        "--out", str(outdir),
    ]
    if common.get("data"):
        cmd += ["--data", common["data"]]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return {"name": arm["name"], "error": proc.stderr[-1000:], "returncode": proc.returncode}
    tail = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""

    eval_cmd = [
        sys.executable, str(EVAL),
        "--ckpt", str(outdir / "model.pt"),
        "--batches", str(common.get("eval_batches", 5)),
        "--seq_len", str(common.get("seq_len", 64)),
    ]
    if common.get("eval_data"):
        eval_cmd += ["--data", common["eval_data"]]
    ep = subprocess.run(eval_cmd, capture_output=True, text=True)
    m = re.search(r"mean_ce=([0-9.]+)", ep.stdout)
    return {
        "name": arm["name"],
        "lr": arm.get("lr", common.get("lr", 3e-3)),
        "seed": arm.get("seed", 0),
        "mean_ce": float(m.group(1)) if m else None,
        "train_tail": tail,
        "returncode": ep.returncode,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "configs.json"))
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    common = cfg.get("common", {})
    arms = cfg["arms"]
    ART.mkdir(parents=True, exist_ok=True)
    results = []
    for arm in arms:
        print(f"running arm {arm['name']} ...")
        results.append(run_arm(arm, common))
    out = ART / "ablation_results.json"
    out.write_text(json.dumps({"common": common, "results": results}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n{'arm':16s} {'lr':>8s} {'seed':>5s} {'mean_ce':>10s}")
    for r in results:
        ce = f"{r['mean_ce']:.4f}" if r.get("mean_ce") is not None else "ERROR"
        print(f"{r['name']:16s} {r.get('lr', 0):8.2e} {r.get('seed', 0):5d} {ce:>10s}")
    print(f"\nwrote {out}")
    return 0 if all(r.get("mean_ce") is not None for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())

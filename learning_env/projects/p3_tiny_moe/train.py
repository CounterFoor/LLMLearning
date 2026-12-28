"""Train the tiny MoE-GPT on the offline procedural corpus and log diagnostics.

Examples:
    python train.py --preset smoke --balance none
    python train.py --preset smoke --balance bias
    python train.py --preset smoke --balance aux
    python train.py --preset smoke --balance bias --compare-dense
    python train.py --preset mac --steps 1000 --balance bias --device auto

Every run appends/replaces a record in artifacts/progress.json (keyed by
run_id). Loss, expert counts, utilization, entropy, imbalance and wall time
are printed; the milestone scoreboard is printed at the end.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, replace

import torch

import milestones
from data import make_datasets
from model import (
    PRESETS,
    TinyMoEGPT,
    build_config,
    parameter_report,
    pick_device,
    usage_metrics,
)

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")
BALANCE_MODES = ("none", "aux", "bias")


def cosine_lr(step: int, warmup: int, total: int, peak: float, floor: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(1.0, max(0.0, progress))
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def eval_ce(model: TinyMoEGPT, eval_batches, device) -> float:
    """Mean CE (aux term excluded) on a fixed list of validation batches."""
    model.eval()
    total = 0.0
    for x, y in eval_batches:
        _, _, stats = model(x, y)
        total += float(stats["ce_loss"].detach().cpu())
    model.train()
    return total / max(1, len(eval_batches))


def run_training(cfg, tcfg: dict, balance: str, seed: int, device, preset_name: str, verbose: bool = True):
    """Train one model and return a JSON-serialisable run record."""
    t_start = time.time()
    torch.manual_seed(seed)

    bundle = make_datasets(seq_len=cfg.block_size, seed=seed)
    data_info = bundle.info
    if data_info["vocab_size"] != cfg.vocab_size:
        raise ValueError("config vocab_size does not match data tokenizer")

    model = TinyMoEGPT(cfg).to(device)
    params = parameter_report(model)
    steps = int(tcfg["steps"])
    batch_size = int(tcfg["batch_size"])
    lr = float(tcfg["lr"])
    weight_decay = float(tcfg["weight_decay"])
    grad_clip = float(tcfg["grad_clip"])
    eval_batches_n = int(tcfg["eval_batches"])
    log_every = int(tcfg["log_every"])
    gamma = float(tcfg["gamma"])
    use_bias = (balance == "bias") and cfg.is_moe
    if balance == "aux" and cfg.is_moe and cfg.aux_loss_coef <= 0:
        raise ValueError("balance=aux requires aux_loss_coef > 0")
    if not cfg.is_moe:
        balance = "none"

    mode = balance if cfg.is_moe else "dense"
    run_id = (
        f"{preset_name}-{mode}-e{cfg.n_experts}k{cfg.top_k if cfg.is_moe else 0}"
        f"s{cfg.shared_experts}-st{steps}-seed{seed}"
    )
    if verbose:
        print("=" * 72)
        print(
            f"[run] {run_id} | device={device} | "
            f"{'MoE' if cfg.is_moe else 'dense'} n_layer={cfg.n_layer} n_embd={cfg.n_embd} "
            f"d_ff={cfg.d_ff} block={cfg.block_size}"
        )
        print(
            f"params: total={params['total']:,} active={params['active']:,} "
            f"({params['active_fraction'] * 100:.1f}% active)"
        )
        print(
            f"data: vocab={data_info['vocab_size']} train_chars={data_info['train_chars']:,} "
            f"val_chars={data_info['val_chars']:,} | steps={steps} batch={batch_size} lr={lr:g}"
        )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay
    )
    eval_batches = [bundle.val.get_batch(batch_size, device) for _ in range(eval_batches_n)]
    initial_val_ce = eval_ce(model, eval_batches, device)

    warmup = max(1, min(10, steps // 10))
    window = max(1, min(20, steps))
    cum_counts = None
    first_loss = None
    window_ce: list[float] = []
    window_total: list[float] = []
    aux_values: list[float] = []
    loss_history: list[dict] = []
    last_stats = None

    model.train()
    t0 = time.time()
    for step in range(steps):
        cur_lr = cosine_lr(step, warmup, steps, lr, lr * 0.1)
        for group in optimizer.param_groups:
            group["lr"] = cur_lr
        x, y = bundle.train.get_batch(batch_size, device)
        optimizer.zero_grad(set_to_none=True)
        _, loss, stats = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if use_bias:
            model.update_routing_bias(stats["counts"], gamma)

        ce_val = float(stats["ce_loss"].detach().cpu())
        total_val = float(loss.detach().cpu())
        if first_loss is None:
            first_loss = total_val
        last_stats = stats
        window_ce.append(ce_val)
        window_total.append(total_val)
        if len(window_ce) > window:
            window_ce.pop(0)
            window_total.pop(0)
        if stats["is_moe"]:
            counts_total = stats["counts_total"]
            cum_counts = counts_total.clone() if cum_counts is None else cum_counts + counts_total
            aux_values.append(float(stats["aux_loss"].detach().cpu()))

        if step == 0 or step % log_every == 0 or step == steps - 1:
            elapsed = time.time() - t0
            aux_part = ""
            if stats["is_moe"]:
                aux_part = f" aux={float(stats['aux_loss'].detach().cpu()):.3f}"
            print(
                f"  step {step:4d}/{steps} ce={ce_val:.4f} total={total_val:.4f}{aux_part} "
                f"lr={cur_lr:.2e} elapsed={elapsed:.1f}s"
            )
            entry = {"step": step, "ce": round(ce_val, 6), "total": round(total_val, 6)}
            if stats["is_moe"]:
                entry["aux"] = round(float(stats["aux_loss"].detach().cpu()), 6)
            loss_history.append(entry)

    final_val_ce = eval_ce(model, eval_batches, device)
    wall_s = time.time() - t_start

    usage = usage_metrics(cum_counts) if cum_counts is not None else None
    final_step_usage = last_stats.get("usage") if (last_stats is not None and last_stats.get("is_moe")) else None
    biases = model.routing_biases() if cfg.is_moe else []
    bias_abs_mean = (
        sum(abs(v) for layer in biases for v in layer) / max(1, sum(len(layer) for layer in biases))
        if biases else 0.0
    )

    metrics = {
        "steps": steps,
        "batch_size": batch_size,
        "tokens_seen": steps * batch_size * cfg.block_size,
        "first_loss": round(float(first_loss), 6),
        "final_train_ce": round(sum(window_ce) / len(window_ce), 6),
        "final_train_total": round(sum(window_total) / len(window_total), 6),
        "initial_val_ce": round(float(initial_val_ce), 6),
        "final_val_ce": round(float(final_val_ce), 6),
        "aux_loss_mean": round(sum(aux_values) / len(aux_values), 6) if aux_values else None,
        "counts": usage["counts"] if usage else None,
        "utilization": [round(u, 6) for u in usage["utilization"]] if usage else None,
        "entropy": round(usage["entropy"], 6) if usage else None,
        "norm_entropy": round(usage["norm_entropy"], 6) if usage else None,
        "imbalance": round(usage["imbalance"], 6) if usage else None,
        "final_step_imbalance": round(final_step_usage["imbalance"], 6) if final_step_usage else None,
        "routing_bias": [[round(v, 6) for v in layer] for layer in biases],
        "bias_abs_mean": round(bias_abs_mean, 6),
        "loss_history": loss_history,
    }
    record = {
        "run_id": run_id,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "preset": preset_name,
        "balance": balance,
        "config": asdict(cfg),
        "train_cfg": {
            "lr": lr, "weight_decay": weight_decay, "grad_clip": grad_clip,
            "eval_batches": eval_batches_n, "gamma": gamma if use_bias else 0.0,
            "aux_coef": cfg.aux_loss_coef if (balance == "aux" and cfg.is_moe) else 0.0,
            "bias_updates": bool(use_bias),
        },
        "signature": {
            "preset": preset_name, "seed": seed, "steps": steps, "batch_size": batch_size,
            "learning_rate": lr, "n_layer": cfg.n_layer, "n_embd": cfg.n_embd,
            "n_head": cfg.n_head, "d_ff": cfg.d_ff, "block_size": cfg.block_size,
            "n_experts": cfg.n_experts, "top_k": cfg.top_k,
            "shared_experts": cfg.shared_experts, "tie_weights": cfg.tie_weights,
            "vocab_size": cfg.vocab_size,
        },
        "params": params,
        "data": {
            "vocab_size": data_info["vocab_size"],
            "train_chars": data_info["train_chars"],
            "val_chars": data_info["val_chars"],
        },
        "metrics": metrics,
        "wall_s": round(float(wall_s), 3),
    }

    if verbose:
        print(
            f"done: wall={wall_s:.2f}s | train CE(last {window}) "
            f"{first_loss:.3f}->{metrics['final_train_ce']:.4f} | "
            f"val CE {initial_val_ce:.3f}->{final_val_ce:.4f}"
        )
        if usage:
            print(
                f"routing: counts={usage['counts']} utilization="
                f"{[round(u, 3) for u in usage['utilization']]}"
            )
            print(
                f"routing: entropy={usage['entropy']:.3f} nats "
                f"(norm={usage['norm_entropy']:.3f}) imbalance={usage['imbalance']:.3f}x"
            )
            if use_bias:
                print(f"routing: final bias layers={[[round(v, 4) for v in layer] for layer in biases]}")
            elif balance == "aux":
                print(f"routing: mean aux loss={metrics['aux_loss_mean']:.4f} (uniform ~= 1.0)")
    return record


def update_progress(art_dir: str, records: list[dict], extra: dict | None = None) -> str:
    os.makedirs(art_dir, exist_ok=True)
    path = os.path.join(art_dir, "progress.json")
    progress = {"runs": []}
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                progress = json.load(f)
        except (json.JSONDecodeError, OSError):
            progress = {"runs": []}
    runs = list(progress.get("runs", []))
    new_ids = {r["run_id"] for r in records}
    runs = [r for r in runs if r.get("run_id") not in new_ids]
    runs.extend(records)
    progress["runs"] = runs
    progress["latest"] = records[-1]["run_id"]
    progress["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if extra:
        progress.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(progress, f, ensure_ascii=False, indent=2)
    return path


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Train the P3 tiny MoE-GPT.")
    ap.add_argument("--preset", default="smoke", choices=sorted(PRESETS), help="smoke | mac")
    ap.add_argument("--balance", default="none", choices=BALANCE_MODES,
                    help="none | aux (auxiliary loss) | bias (aux-loss-free selection bias)")
    ap.add_argument("--n_experts", type=int, default=None, help="routed experts per MoE layer (<=1 = dense)")
    ap.add_argument("--top_k", type=int, default=None, help="routed experts per token")
    ap.add_argument("--shared", type=int, default=None, dest="shared_experts",
                    help="shared experts per MoE layer (0 or 1)")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--device", default="auto", help="auto (mps > cuda > cpu) | cpu | mps | cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--gamma", type=float, default=None, help="bias step size (default from preset)")
    ap.add_argument("--aux_coef", type=float, default=None, help="aux loss weight (default from preset)")
    ap.add_argument("--log_every", type=int, default=None)
    ap.add_argument("--compare-dense", dest="compare_dense", action="store_true",
                    help="also train a dense baseline with matched active FFN width")
    ap.add_argument("--out", default=ART, help="artifacts directory (default: ./artifacts)")
    return ap.parse_args(argv)


def _fmt_pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def main(argv=None) -> int:
    args = parse_args(argv)
    device = pick_device(args.device)
    preset_tcfg = dict(PRESETS[args.preset]["train"])
    preset_model = PRESETS[args.preset]["model"]

    if args.steps is not None and args.steps < 1:
        raise SystemExit("error: --steps must be >= 1")
    if args.seed < 0:
        raise SystemExit("error: --seed must be >= 0")

    # Probe data once to learn vocab_size (deterministic, same as in run_training).
    probe = make_datasets(seq_len=preset_model["block_size"], seed=args.seed)
    vocab_size = probe.info["vocab_size"]

    tcfg = dict(preset_tcfg)
    for key, val in (
        ("steps", args.steps), ("batch_size", args.batch_size), ("lr", args.lr),
        ("log_every", args.log_every), ("gamma", args.gamma),
    ):
        if val is not None:
            tcfg[key] = val
    if args.aux_coef is not None:
        tcfg["aux_coef"] = args.aux_coef

    aux_coef = float(tcfg["aux_coef"]) if args.balance == "aux" else 0.0
    try:
        cfg = build_config(
            args.preset, vocab_size,
            n_experts=args.n_experts, top_k=args.top_k,
            shared_experts=args.shared_experts, aux_loss_coef=aux_coef,
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}")

    if not cfg.is_moe and args.balance != "none":
        print(f"note: dense model (n_experts={cfg.n_experts}) has no router; balance={args.balance} is a no-op")
    if cfg.is_moe and args.balance == "aux" and cfg.aux_loss_coef <= 0:
        raise SystemExit("error: --balance aux requires --aux_coef > 0")
    if cfg.is_moe and args.balance == "none" and cfg.aux_loss_coef != 0.0:
        raise SystemExit("internal error: aux_loss_coef must be 0 for balance=none")

    print(f"device={device} | preset={args.preset} | balance={args.balance} | seed={args.seed}")

    records = []
    extra = None
    if args.compare_dense:
        if cfg.is_moe:
            dense_d_ff = cfg.d_ff * (cfg.top_k + cfg.shared_experts)
        else:
            dense_d_ff = cfg.d_ff
        dense_cfg = replace(
            cfg, n_experts=0, shared_experts=0, top_k=1, d_ff=dense_d_ff, aux_loss_coef=0.0
        )
        dense_record = run_training(dense_cfg, tcfg, "none", args.seed, device, args.preset)
        moe_record = run_training(cfg, tcfg, args.balance, args.seed, device, args.preset)
        records = [dense_record, moe_record]
        dm, mm = dense_record["metrics"], moe_record["metrics"]
        print()
        print("Dense vs MoE (same seed/steps/data; dense d_ff matched to MoE active FFN width)")
        print(
            f"  dense: d_ff={dense_cfg.d_ff} total={dense_record['params']['total']:,} "
            f"active={dense_record['params']['active']:,} "
            f"({_fmt_pct(dense_record['params']['active_fraction'])}) "
            f"val CE={dm['final_val_ce']:.4f} wall={dense_record['wall_s']:.2f}s"
        )
        print(
            f"  moe  : d_ff={cfg.d_ff} x{cfg.n_experts} top-{cfg.top_k} shared={cfg.shared_experts} "
            f"total={moe_record['params']['total']:,} active={moe_record['params']['active']:,} "
            f"({_fmt_pct(moe_record['params']['active_fraction'])}) "
            f"val CE={mm['final_val_ce']:.4f} wall={moe_record['wall_s']:.2f}s "
            f"imbalance={mm['imbalance']:.3f}x"
        )
        extra = {
            "last_compare_dense": {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "dense_run": dense_record["run_id"],
                "moe_run": moe_record["run_id"],
                "dense_active": dense_record["params"]["active"],
                "moe_active": moe_record["params"]["active"],
                "dense_total": dense_record["params"]["total"],
                "moe_total": moe_record["params"]["total"],
                "dense_val_ce": dm["final_val_ce"],
                "moe_val_ce": mm["final_val_ce"],
            }
        }
    else:
        record = run_training(cfg, tcfg, args.balance, args.seed, device, args.preset)
        records = [record]

    path = update_progress(args.out, records, extra=extra)
    print(f"\nprogress saved: {path}")
    print()
    print(milestones.report_from_artifacts(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""P5 micro-ablation runner: tiny controlled architecture comparisons.

Trains a handful of tiny GPT variants on the same deterministic procedural
corpus ("copy the code"), with the same seed, step budget and data order, then
prints: train loss, eval loss, delta vs baseline, params, KV cache bytes/token,
steps/s, pre-registered prediction verdicts and the milestone scoreboard.

Presets:
    smoke : 5 arms x 120 steps (default; well under 2 min on CPU)
    full  : 7 arms x 300 steps (Apple Silicon 48GB / MPS or a coffee break)

Example:
    python micro_ablation.py --preset smoke
    python micro_ablation.py --preset full --device mps
    python micro_ablation.py --arms baseline,sliding --steps 80 --no-save
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, replace

import torch

from micro_gpt import MicroConfig, MicroGPT, TinyCorpus, get_device, kv_cache_bytes_per_token

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(HERE, "artifacts")

BASE_CFG = MicroConfig()  # vocab 64, 4 layers, 4 heads, 2 kv heads, d 64, block 64

# Every arm: config overrides + a falsifiable pre-registered prediction.
# expect: "baseline" | "similar" (|delta| <= margin) | "higher" (delta >= margin)
ARMS = {
    "baseline": {
        "overrides": {},
        "expect": "baseline",
        "prediction": "基线：all-RoPE + GQA(4q/2kv) + 无 QK-Norm + 全因果注意力",
    },
    "qk_norm": {
        "overrides": {"qk_norm": True},
        "expect": "similar",
        "prediction": "与 baseline 接近：QK-Norm 只约束 Q/K 尺度，不改变可学习的信息",
    },
    "irope": {
        "overrides": {"rope_mode": "irope"},
        "expect": "similar",
        "prediction": "与 baseline 接近：4 层中 3 层仍带 RoPE，最后 1 层 NoPE 可借残差流用位置信息",
    },
    "mha": {
        "overrides": {"n_kv_heads": 4},
        "expect": "similar",
        "expect_cache_factor": 2.0,
        "prediction": "loss 与 baseline 接近；KV cache 字节/token 是 GQA(2 kv) 的 2 倍",
    },
    "mqa": {
        "overrides": {"n_kv_heads": 1},
        "expect": "similar",
        "expect_cache_factor": 0.5,
        "prediction": "loss 与 baseline 接近或略差；KV cache 字节/token 是 GQA 的 1/2",
    },
    "irope_qk_norm": {
        "overrides": {"rope_mode": "irope", "qk_norm": True},
        "expect": "similar",
        "prediction": "与 baseline 接近：iRoPE 与 QK-Norm 叠加不改变信息量",
    },
    "sliding": {
        "overrides": {"sliding_window": 3},
        "expect": "higher",
        "prediction": "loss 明显高于 baseline：窗口 3 的 4 层模型有效感受野 1+4*(3-1)=9 < code_len 12",
    },
}

PRESETS = {
    "smoke": {
        "arms": ["baseline", "qk_norm", "irope", "mha", "sliding"],
        "steps": 180,
        "batch_size": 16,
        "seq_len": 64,
        "lr": 5e-3,
    },
    "full": {
        "arms": ["baseline", "qk_norm", "irope", "mha", "mqa", "irope_qk_norm", "sliding"],
        "steps": 240,
        "batch_size": 16,
        "seq_len": 64,
        "lr": 5e-3,
    },
}


def cosine_lr(step: int, warmup: int, total: int, peak: float, floor: float) -> float:
    if warmup > 0 and step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(1.0, max(0.0, progress))
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def judge(expect: str, base_loss: float, arm_loss: float, margin: float) -> tuple[str, str]:
    """Compare a pre-registered prediction with the observed delta.

    Verdict vocabulary follows the repo record convention:
    基本吻合 / 偏乐观 / 偏悲观 / 方向错误.
    """
    if expect == "baseline":
        return "基线", "-"
    delta = arm_loss - base_loss
    if expect == "similar":
        if abs(delta) <= margin:
            return "基本吻合", f"|Δ|={abs(delta):.3f} <= {margin:.2f}"
        if delta > 0:
            return "偏乐观", f"预期接近，实际更差 Δ={delta:+.3f}"
        return "偏悲观", f"预期接近，实际更好 Δ={delta:+.3f}"
    if expect == "higher":
        if delta >= margin:
            return "基本吻合", f"Δ={delta:+.3f} >= {margin:.2f}"
        if delta > 0:
            return "偏乐观", f"方向对但幅度小 Δ={delta:+.3f} < {margin:.2f}"
        return "方向错误", f"预期更差，实际 Δ={delta:+.3f}"
    raise ValueError(f"unknown expect {expect!r}")


def train_arm(name: str, spec: dict, args, device: torch.device) -> dict:
    torch.manual_seed(args.seed)
    cfg = replace(BASE_CFG, block_size=args.seq_len, **spec["overrides"])
    model = MicroGPT(cfg).to(device)
    n_params = model.num_params()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    corpus = TinyCorpus(cfg.vocab_size, args.seq_len, code_len=args.code_len,
                        alphabet=args.alphabet, seed=args.seed)
    eval_batches = corpus.get_eval_batches(args.eval_batches, args.batch_size, device)
    warmup = min(10, max(1, args.steps // 10))

    history: list[float] = []
    model.train()
    _sync(device)
    t0 = time.perf_counter()
    for step in range(args.steps):
        lr = cosine_lr(step, warmup, args.steps, args.lr, args.lr * 0.1)
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = corpus.get_batch(args.batch_size, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        history.append(float(loss.detach()))
    _sync(device)
    elapsed = time.perf_counter() - t0

    tail = max(1, min(10, args.steps))
    train_loss = sum(history[-tail:]) / tail
    model.eval()
    eval_total = 0.0
    with torch.no_grad():
        for x, y in eval_batches:
            _, loss = model(x, y)
            eval_total += float(loss)
    eval_loss = eval_total / len(eval_batches)
    stride = max(1, args.steps // 12)
    return {
        "arm": name,
        "overrides": dict(spec["overrides"]),
        "config": asdict(cfg),
        "rope_flags": model.rope_flags,
        "prediction": spec["prediction"],
        "expect": spec["expect"],
        "expect_cache_factor": spec.get("expect_cache_factor"),
        "loss_first": history[0],
        "loss_last": train_loss,
        "eval_loss": eval_loss,
        "params": n_params,
        "cache_bytes_per_token": kv_cache_bytes_per_token(cfg),
        "steps": args.steps,
        "tokens_seen": args.steps * args.batch_size * args.seq_len,
        "elapsed_s": elapsed,
        "steps_per_s": args.steps / elapsed if elapsed > 0 else float("inf"),
        "loss_curve": history[::stride],
        "verdict": "基线",
        "verdict_detail": "-",
    }


def run_ablation(args, device: torch.device) -> dict:
    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = [a for a in arm_names if a not in ARMS]
    if unknown:
        raise SystemExit(f"unknown arms {unknown}; choose from {sorted(ARMS)}")
    if "baseline" not in arm_names:
        arm_names.insert(0, "baseline")
    results = []
    for name in arm_names:
        results.append(train_arm(name, ARMS[name], args, device))
    base = next(r for r in results if r["arm"] == "baseline")
    base_loss = base["loss_last"]
    for r in results:
        delta = r["loss_last"] - base_loss
        r["delta_train"] = delta
        r["cache_ratio_vs_baseline"] = r["cache_bytes_per_token"] / base["cache_bytes_per_token"]
        verdict, detail = judge(r["expect"], base_loss, r["loss_last"], args.margin)
        if r.get("expect_cache_factor") is not None and r is not base:
            exp = r["expect_cache_factor"]
            got = r["cache_ratio_vs_baseline"]
            cache_ok = abs(got - exp) / exp <= 0.01
            detail = f"{detail}; cache x{got:.2f} vs 预期 x{exp:.2f} ({'命中' if cache_ok else '未命中'})"
            r["cache_prediction_hit"] = cache_ok
        r["verdict"] = verdict
        r["verdict_detail"] = detail
    return {
        "preset": args.preset,
        "device": str(device),
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "code_len": args.code_len,
        "alphabet": args.alphabet,
        "lr": args.lr,
        "margin": args.margin,
        "eval_batches": args.eval_batches,
        "tokens_per_arm": args.steps * args.batch_size * args.seq_len,
        "base_config": asdict(BASE_CFG),
        "arms": results,
    }


def format_results(payload: dict) -> str:
    arms = payload["arms"]
    base = next(a for a in arms if a["arm"] == "baseline")
    seq_tag = payload["seq_len"]
    lines = [
        f"P5 micro-ablation | preset={payload['preset']} | device={payload['device']} | seed={payload['seed']} "
        f"| steps={payload['steps']} | batch={payload['batch_size']} | seq={seq_tag} | code_len={payload['code_len']} | lr={payload['lr']}",
        "公平对照: 每个 arm 相同 seed、相同 TinyCorpus 数据顺序、相同步数/批大小（固定 token 预算）",
        f"tokens/arm: train {payload['tokens_per_arm']:,} | eval {payload['eval_batches']} 个固定 batch "
        f"(素材和训练分开 RNG 流，不扰动训练顺序)",
        "",
        f"{'arm':<14s} {'train_loss':>10s} {'eval_loss':>10s} {'d_train':>8s} {'params':>8s} "
        f"{'cache_B/tok':>11s} {'steps/s':>8s}  verdict",
        "-" * 88,
    ]
    for a in arms:
        delta = a["delta_train"]
        delta_str = f"{delta:+.3f}" if a["arm"] != "baseline" else "0.000"
        lines.append(
            f"{a['arm']:<14s} {a['loss_last']:>10.3f} {a['eval_loss']:>10.3f} {delta_str:>8s} "
            f"{a['params']:>8,d} {a['cache_bytes_per_token']:>11,d} {a['steps_per_s']:>8.1f}  {a['verdict']}"
        )
    lines.append("")
    lines.append(f"预测 vs 观察（margin={payload['margin']:.2f}；单 seed 小模型，差异小于 margin 不要当结论）:")
    for a in arms:
        if a["arm"] == "baseline":
            continue
        lines.append(f"  {a['arm']:<14s} [{a['verdict']}] {a['verdict_detail']}")
        lines.append(f"      预期: {a['prediction']}")
    lines.append("")
    lines.append(
        f"随机基线 loss = ln(alphabet) = {math.log(payload['alphabet']):.3f}；"
        "cache_B/tok 为每 token 的 KV cache 字节数（fp16）"
    )
    return "\n".join(lines)


def default_out_path(preset: str) -> str:
    return os.path.join(ART, f"ablation_{preset}.json")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="P5 tiny controlled micro-ablations")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="smoke")
    ap.add_argument("--arms", default=None, help="comma-separated arm names (overrides preset arms)")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--code-len", type=int, default=12)
    ap.add_argument("--alphabet", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--margin", type=float, default=0.15, help="loss delta margin for verdicts")
    ap.add_argument("--eval-batches", type=int, default=4)
    ap.add_argument("--device", default=None, help="cpu | cuda | mps (default: auto mps>cuda>cpu)")
    ap.add_argument("--out", default=None, help="JSON artifact path (default artifacts/ablation_<preset>.json)")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--no-scoreboard", action="store_true")
    args = ap.parse_args(argv)

    preset = PRESETS[args.preset]
    args.arms = args.arms if args.arms is not None else ",".join(preset["arms"])
    args.steps = args.steps if args.steps is not None else preset["steps"]
    args.batch_size = args.batch_size if args.batch_size is not None else preset["batch_size"]
    args.seq_len = args.seq_len if args.seq_len is not None else preset["seq_len"]
    args.lr = args.lr if args.lr is not None else preset["lr"]
    if args.steps < 1:
        raise SystemExit("--steps must be >= 1")

    device = get_device(args.device)
    payload = run_ablation(args, device)
    print(format_results(payload))

    out_path = args.out or default_out_path(args.preset)
    if not args.no_save:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"\nartifact: {out_path}")

    if not args.no_scoreboard:
        import milestones

        status = milestones.check_milestones(artifact_path=out_path if not args.no_save else None)
        print()
        print(milestones.format_report(status))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

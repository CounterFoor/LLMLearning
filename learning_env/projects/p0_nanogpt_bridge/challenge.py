"""P0 leaderboard-style budget-capped training challenge (CS336 A1 style).

在固定模型/语料/验证集上，用墙钟预算或固定步数训练 P0 smoke 模型，报告
步数、tokens、val CE（Cross-Entropy，交叉熵）、随机基线与奖牌，并把成绩追加到
workspace/projects/p0_nanogpt_bridge/challenge_leaderboard.json。

用法（仓库根目录执行；也可先 cd 到本目录）：
    python challenge.py                         # 默认 50s 训练预算（本机总耗时约 53-55 s）
    python challenge.py --seconds 60 --device auto
    python challenge.py --max-steps 450          # 确定性替代：固定步数，同 seed 结果逐位一致
    python challenge.py --seconds 20 --device cpu
    python challenge.py --lr 2e-3 --weight-decay 0.1 --n-layer 4   # 调参尝试

规则：
- 固定 smoke 结构（3 层、4 头、96 维、block 64、权重绑定）与固定验证批次
  （mini-English corpus seed=0，12 个 batch x (24,64)，val seed=2，与 train.py
  smoke 默认一致），所以不同尝试的 val CE 可直接比较；
- --seconds 用 time.monotonic() 墙钟计时，到点立即停止训练后再评估；
- --max-steps 优先于 --seconds，用于可复现对照；
- 奖牌阈值见 MEDALS（按本机 Windows CPU 默认 50s 预算校准并留余量）；
- 想改结构/配方可改 build_model() 或超参旋钮；验证批次保持不变以保证公平。

文件落盘：
    workspace/projects/p0_nanogpt_bridge/challenge_leaderboard.json
    含 thresholds、baseline、best（最低 val_ce）与 runs 历史（追加）。
    可用 --leaderboard PATH 覆盖（测试用）。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import deque

import numpy as np
import torch

import milestones
from data import build_corpus, encode_corpus, get_batch
from model import GPT, GPTConfig, pick_device

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DEFAULT_LEADERBOARD = os.path.join(REPO_ROOT, "workspace", "projects", "p0_nanogpt_bridge", "challenge_leaderboard.json")

# Fixed challenge recipe (calibrated on Windows CPU; same as train.py smoke model).
CORPUS_CHARS = 60000
CORPUS_SEED = 0
BLOCK_SIZE = 64
VAL_BATCH_SIZE = 24
VAL_BATCHES = 12
VAL_SEED = 2  # matches train.py smoke default (seed=0 -> val rng seed 2)
DEFAULT_SECONDS = 50.0
DEFAULT_BATCH_SIZE = 24
DEFAULT_LR = 3e-3
DEFAULT_WEIGHT_DECAY = 0.05
GRAD_CLIP = 1.0
WARMUP_STEPS = 40
DEFAULT_N_LAYER = 3
DEFAULT_N_HEAD = 4
DEFAULT_N_EMBD = 96

# Medal thresholds on val CE (lower is better) on the fixed val batches.
# Calibrated on this Windows CPU (default 50s budget -> ~680-1150 steps, val CE ~0.38;
# 20s budget -> ~275-455 steps, val CE ~0.39-0.44; 450 deterministic steps -> 0.3885;
# 1000 deterministic steps -> 0.3763) with generous margins (random baseline ln(29)=3.3673).
MEDALS: tuple[tuple[str, float], ...] = (
    ("gold", 0.40),
    ("silver", 0.47),
    ("bronze", 0.60),
)


def cosine_lr_step(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    """Linear warmup then cosine decay to min_lr with exact endpoints (same as closed_book spec)."""
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= total_steps - 1:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - 1 - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def build_model(vocab_size: int, args) -> GPT:
    """Build the challenge GPT. Edit here if you want to try a structural change."""
    cfg = GPTConfig(
        vocab_size=vocab_size,
        block_size=BLOCK_SIZE,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=0.0,
        bias=False,
        tie_weights=not args.no_tie_weights,
    )
    return GPT(cfg)


def evaluate_loss(model: GPT, batches: list[tuple[torch.Tensor, torch.Tensor]]) -> float:
    """Mean cross-entropy over the fixed held-out batches."""
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x, y in batches:
            _, loss = model(x, y)
            total += float(loss)
    model.train()
    return total / max(1, len(batches))


def medal_for(val_loss: float) -> str:
    if not math.isfinite(val_loss):
        return "none"
    for name, threshold in MEDALS:
        if val_loss <= threshold:
            return name
    return "none"


def _load_leaderboard(path: str) -> dict:
    data = None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        data = None
    if not isinstance(data, dict):
        data = {}
    runs = data.get("runs") if isinstance(data.get("runs"), list) else []
    return {
        "challenge": "p0_nanogpt_bridge",
        "metric": "val_ce (lower is better)",
        "thresholds": {name: threshold for name, threshold in MEDALS},
        "baseline": data.get("baseline"),
        "best": data.get("best"),
        "runs": runs,
    }


def _save_leaderboard(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def run_challenge(args) -> int:
    t_program = time.monotonic()
    try:
        device = pick_device(args.device)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from None

    if args.seconds is not None and args.max_steps is not None:
        raise SystemExit("error: 请只给 --seconds 或 --max-steps 之一（--max-steps 为确定性替代）")
    if args.max_steps is not None:
        if args.max_steps < 1:
            raise SystemExit("error: --max-steps must be >= 1")
        mode = "max_steps"
        seconds = None
    else:
        seconds = float(args.seconds) if args.seconds is not None else DEFAULT_SECONDS
        if seconds <= 0:
            raise SystemExit("error: --seconds must be > 0")
        mode = "seconds"
    if args.batch_size < 1:
        raise SystemExit("error: --batch-size must be >= 1")
    if args.n_layer < 1 or args.n_head < 1 or args.n_embd < 1:
        raise SystemExit("error: --n-layer / --n-head / --n-embd must be >= 1")

    torch.manual_seed(args.seed)
    corpus = build_corpus(None, CORPUS_CHARS, CORPUS_SEED)
    tokenizer = corpus.tokenizer
    vocab_size = tokenizer.vocab_size
    baseline = milestones.random_baseline(vocab_size)
    train_data = encode_corpus(tokenizer, corpus.train_text)
    val_data = encode_corpus(tokenizer, corpus.val_text)

    try:
        model = build_model(vocab_size, args)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None
    model = model.to(device)
    n_params = model.num_params()
    peak_lr = float(args.lr)
    min_lr = peak_lr * 0.1
    weight_decay = float(args.weight_decay)

    # Fixed validation batches: independent of training --seed/--batch-size for fair comparisons.
    val_rng = np.random.default_rng(VAL_SEED)
    val_batches = [
        get_batch(val_data, VAL_BATCH_SIZE, BLOCK_SIZE, val_rng, device)
        for _ in range(VAL_BATCHES)
    ]
    train_rng = np.random.default_rng(args.seed + 1)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=weight_decay
    )

    if mode == "max_steps":
        max_steps = int(args.max_steps)
        warmup = min(WARMUP_STEPS, max(1, max_steps // 10))
        if warmup >= max_steps:
            warmup = 0
        budget_txt = f"steps={max_steps} (deterministic), warmup={warmup}"
    else:
        max_steps = None
        warmup = WARMUP_STEPS
        budget_txt = f"seconds={seconds:.1f} (wall clock), warmup={warmup} steps"

    print("P0 challenge leaderboard | mode=%s | device=%s | seed=%d | torch=%s" % (
        mode, device, args.seed, torch.__version__))
    print(
        f"model: n_layer={args.n_layer} n_head={args.n_head} n_embd={args.n_embd} "
        f"block={BLOCK_SIZE} tie_weights={not args.no_tie_weights} params={n_params:,}"
    )
    print(
        f"corpus=mini-english seed={CORPUS_SEED} train_chars={len(corpus.train_text)} "
        f"val_chars={len(corpus.val_text)}; fixed val={VAL_BATCHES} batches x ({VAL_BATCH_SIZE},{BLOCK_SIZE})"
    )
    print(
        f"vocab={vocab_size} random_baseline=ln({vocab_size})={baseline:.4f} | "
        f"budget: {budget_txt} | batch={args.batch_size} lr={peak_lr:.1e}->{min_lr:.1e} "
        f"wd={weight_decay} clip={GRAD_CLIP}"
    )

    model.train()
    t_train = time.monotonic()
    steps_done = 0
    recent: deque[float] = deque(maxlen=20)
    last_log = t_train
    warmup_end_elapsed = None

    while True:
        now = time.monotonic()
        elapsed = now - t_train
        if mode == "max_steps":
            if steps_done >= max_steps:
                break
            lr = cosine_lr_step(steps_done, max_steps, warmup, peak_lr, min_lr)
        else:
            if elapsed >= seconds:
                break
            if steps_done < warmup:
                lr = peak_lr * (steps_done + 1) / warmup
            else:
                if warmup_end_elapsed is None:
                    warmup_end_elapsed = elapsed
                span = max(1e-9, seconds - warmup_end_elapsed)
                p = (elapsed - warmup_end_elapsed) / span
                p = min(1.0, max(0.0, p))
                lr = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * p))

        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = get_batch(train_data, args.batch_size, BLOCK_SIZE, train_rng, device)
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        if GRAD_CLIP > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        steps_done += 1
        recent.append(float(loss.detach()))

        if steps_done == 1 or time.monotonic() - last_log >= 5.0:
            elapsed = time.monotonic() - t_train
            mean_loss = sum(recent) / len(recent)
            print(f"  [{elapsed:6.1f}s] step {steps_done:5d} lr={lr:.2e} train_loss(last{len(recent)})={mean_loss:.4f}")
            last_log = time.monotonic()

    train_elapsed = time.monotonic() - t_train
    val_ce = evaluate_loss(model, val_batches)
    total_elapsed = time.monotonic() - t_program
    tokens = steps_done * args.batch_size * BLOCK_SIZE
    train_loss = sum(recent) / max(1, len(recent))
    ratio = val_ce / baseline if math.isfinite(val_ce) and baseline > 0 else float("nan")
    medal = medal_for(val_ce)
    steps_per_s = steps_done / max(1e-9, train_elapsed)

    print("\n--- result ---")
    if mode == "seconds":
        print(f"mode=seconds budget={seconds:.1f}s | steps_completed={steps_done} | tokens_seen={tokens:,}")
    else:
        print(f"mode=max_steps steps_completed={steps_done}/{max_steps} | tokens_seen={tokens:,} (deterministic)")
    print(f"train_elapsed={train_elapsed:.2f}s | steps/s={steps_per_s:.1f} | total_elapsed={total_elapsed:.2f}s")
    print(f"final train_loss (mean last {len(recent)} steps) = {train_loss:.4f}")
    print(f"val_ce = {val_ce:.4f} | random_baseline = {baseline:.4f} | ratio = {ratio:.3f}")
    medal_parts = []
    for name, threshold in MEDALS:
        medal_parts.append(f"{name} <= {threshold:.2f} ({threshold / baseline:.2f}x baseline)")
    print("medal thresholds: " + " | ".join(medal_parts))
    if medal == "none":
        print(f"[MEDAL] none: val_ce {val_ce:.4f} > bronze {MEDALS[-1][1]:.2f}，继续调参或加预算")
    else:
        threshold = dict(MEDALS)[medal]
        print(f"[MEDAL] {medal}: val_ce {val_ce:.4f} <= {threshold:.2f} ({threshold / baseline:.2f}x baseline)")

    # Leaderboard JSON: append run, update best.
    record = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": mode,
        "seconds_budget": seconds,
        "max_steps": max_steps,
        "seed": args.seed,
        "device": str(device),
        "params": n_params,
        "vocab_size": vocab_size,
        "baseline": baseline,
        "steps": steps_done,
        "tokens": tokens,
        "batch_size": args.batch_size,
        "block_size": BLOCK_SIZE,
        "lr": peak_lr,
        "min_lr": min_lr,
        "weight_decay": weight_decay,
        "grad_clip": GRAD_CLIP,
        "n_layer": args.n_layer,
        "n_head": args.n_head,
        "n_embd": args.n_embd,
        "tie_weights": not args.no_tie_weights,
        "train_loss": train_loss,
        "val_ce": val_ce,
        "ratio": ratio,
        "train_elapsed_s": round(train_elapsed, 3),
        "total_elapsed_s": round(total_elapsed, 3),
        "steps_per_s": round(steps_per_s, 2),
        "medal": medal,
    }
    board = _load_leaderboard(args.leaderboard)
    board["thresholds"] = {name: threshold for name, threshold in MEDALS}
    board["baseline"] = baseline
    board["runs"].append(record)
    board["runs"] = board["runs"][-200:]
    best = board.get("best")
    if not isinstance(best, dict) or val_ce < float(best.get("val_ce", float("inf"))):
        board["best"] = record
    try:
        _save_leaderboard(args.leaderboard, board)
        print(f"leaderboard saved: {args.leaderboard}")
        best_rec = board["best"]
        print(
            f"best so far: val_ce={float(best_rec['val_ce']):.4f} "
            f"medal={best_rec.get('medal')} mode={best_rec.get('mode')} "
            f"steps={best_rec.get('steps')} ({len(board['runs'])} runs total)"
        )
    except OSError as exc:
        print(f"[WARN] could not write leaderboard {args.leaderboard}: {exc}")

    if mode == "max_steps":
        print("deterministic mode: 同 seed/同参数重跑应得到相同 val_ce。")
    else:
        print("提示：调 --lr / --weight-decay / 结构，或加 --seconds，比较 val_ce 与奖牌；--max-steps 可做确定性对照。")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P0 budget-capped leaderboard challenge")
    ap.add_argument("--seconds", type=float, default=None,
                    help=f"wall-clock training budget in seconds (default {DEFAULT_SECONDS:.0f}s when --max-steps is not given)")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="deterministic alternative: stop after this many optimizer steps")
    ap.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR, help="peak learning rate")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    ap.add_argument("--n-layer", type=int, default=DEFAULT_N_LAYER)
    ap.add_argument("--n-head", type=int, default=DEFAULT_N_HEAD)
    ap.add_argument("--n-embd", type=int, default=DEFAULT_N_EMBD)
    ap.add_argument("--no-tie-weights", action="store_true", help="disable weight tying")
    ap.add_argument("--leaderboard", default=DEFAULT_LEADERBOARD,
                    help="leaderboard JSON path (default: workspace/projects/p0_nanogpt_bridge/challenge_leaderboard.json)")
    args = ap.parse_args(argv)
    return run_challenge(args)


if __name__ == "__main__":
    raise SystemExit(main())

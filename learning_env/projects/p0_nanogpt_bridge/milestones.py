"""Milestone ladder for P0 (nanoGPT bridge).

Thresholds are expressed relative to the random baseline ln(vocab_size), the
cross-entropy of a uniform next-character predictor:

    L1  selfcheck passes (exit 0; selfcheck.py writes artifacts/selfcheck.json)
    L2  val_loss <= L2_RATIO * ln(vocab_size)            (beats the random baseline)
    L3  val_loss <= L3_RATIO * ln(vocab_size) AND
        word_like_fraction >= L3_WORD_LIKE               (sample is readable)
    L4  single-batch overfit loss < L4_OVERFIT_LOSS, or a recorded controlled
        hyperparameter ablation (metrics["ablation"] non-empty)

CLI:
    python milestones.py                  # show the ladder + latest progress.json
    python milestones.py --progress PATH  # re-evaluate a specific progress.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PROGRESS = os.path.join(HERE, "artifacts", "progress.json")

L2_RATIO = 0.50
L3_RATIO = 0.25
L3_WORD_LIKE = 0.80
L3_MIN_WORDS = 8
L4_OVERFIT_LOSS = 0.10

LEVELS = (
    ("L1", "自检通过", "python selfcheck.py 退出码 0（tokenizer/形状/因果/反向/过拟合/里程碑）"),
    ("L2", "loss 明显低于随机基线", f"val_loss <= {L2_RATIO:.2f} * ln(vocab_size)"),
    (
        "L3",
        "采样文本可读",
        f"val_loss <= {L3_RATIO:.2f} * ln(vocab_size) 且词形合法率 >= {L3_WORD_LIKE:.2f}"
        f"（至少 {L3_MIN_WORDS} 个词）",
    ),
    (
        "L4",
        "挑战：过拟合或对照实验",
        f"单 batch 过拟合 loss < {L4_OVERFIT_LOSS:.2f}，或完成一次单变量超参对照实验",
    ),
)

_WORD_RE = re.compile(r"[A-Za-z]+")


def random_baseline(vocab_size: int) -> float:
    """Cross-entropy (nats) of a uniform predictor over vocab_size tokens."""
    if vocab_size < 2:
        raise ValueError("vocab_size must be >= 2")
    return math.log(vocab_size)


def word_like_fraction(text: str, lexicon) -> tuple[float, int, int]:
    """Fraction of alphabetic words in text that occur in lexicon.

    Returns (fraction, matched, total). Punctuation and whitespace are ignored,
    so "the cat sees the red fish." gives 6/6 against a matching lexicon.
    If lexicon is empty, every alphabetic token counts as word-like.
    """
    words = [w.lower() for w in _WORD_RE.findall(text or "")]
    if not words:
        return 0.0, 0, 0
    lex = {str(w).lower() for w in lexicon} if lexicon else set()
    if not lex:
        return 1.0, len(words), len(words)
    hit = sum(1 for w in words if w in lex)
    return hit / len(words), hit, len(words)


def _safe_float(value, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out


def evaluate(metrics: dict) -> dict:
    """Evaluate the L1-L4 ladder from a metrics dict.

    Expected keys (missing optional keys count as not achieved):
        vocab_size: int
        train_loss: float
        val_loss: float          # headline loss used for L2/L3
        sample: str              # generated text used for the readability check
        lexicon: list[str] | None
        selfcheck_passed: bool
        overfit_loss: float | None
        ablation: str | None
    """
    vocab_size = int(metrics.get("vocab_size", 0))
    baseline = random_baseline(vocab_size) if vocab_size >= 2 else float("nan")
    train_loss = _safe_float(metrics.get("train_loss"))
    val_loss = _safe_float(metrics.get("val_loss"))
    ratio = val_loss / baseline if math.isfinite(val_loss) and math.isfinite(baseline) else float("nan")

    frac, hits, total = word_like_fraction(metrics.get("sample", ""), metrics.get("lexicon") or [])
    overfit = metrics.get("overfit_loss")
    overfit_ok = False
    if overfit is not None:
        overfit_f = _safe_float(overfit)
        overfit_ok = math.isfinite(overfit_f) and overfit_f < L4_OVERFIT_LOSS
        overfit_val = overfit_f
    else:
        overfit_val = None
    ablation = str(metrics.get("ablation") or "").strip()
    selfcheck_passed = bool(metrics.get("selfcheck_passed", False))

    l2_threshold = L2_RATIO * baseline
    l3_threshold = L3_RATIO * baseline

    l1 = selfcheck_passed
    l2 = math.isfinite(val_loss) and val_loss <= l2_threshold
    l3_loss_ok = math.isfinite(val_loss) and val_loss <= l3_threshold
    l3_words_ok = frac >= L3_WORD_LIKE and total >= L3_MIN_WORDS
    l3 = l3_loss_ok and l3_words_ok
    l4 = overfit_ok or bool(ablation)

    # Human-readable detail for each level.
    d1 = "artifacts/selfcheck.json passed=true" if l1 else "未通过或未运行 python selfcheck.py"
    if math.isfinite(val_loss):
        d2 = f"val_loss {val_loss:.4f} {'<=' if l2 else '>'} {l2_threshold:.4f} ({L2_RATIO:.2f} x {baseline:.4f})"
        if l3_loss_ok and not l3_words_ok:
            d3 = (
                f"loss 达标 ({val_loss:.4f} <= {l3_threshold:.4f})，但词形合法率 "
                f"{frac:.2f} ({hits}/{total}) < {L3_WORD_LIKE:.2f}"
            )
        else:
            d3 = (
                f"val_loss {val_loss:.4f} {'<=' if l3_loss_ok else '>'} {l3_threshold:.4f} "
                f"且 词形合法率 {frac:.2f} ({hits}/{total}) {'>=' if l3_words_ok else '<'} {L3_WORD_LIKE:.2f}"
            )
    else:
        d2 = "val_loss 不可用（未训练或非有限值）"
        d3 = "val_loss 不可用"
    if overfit_ok:
        d4 = f"单 batch 过拟合 loss {overfit_val:.4f} < {L4_OVERFIT_LOSS:.2f}"
    elif ablation:
        d4 = f"已记录超参对照实验：{ablation}"
    elif overfit_val is not None:
        d4 = f"单 batch 过拟合 loss {overfit_val:.4f} >= {L4_OVERFIT_LOSS:.2f}"
    else:
        d4 = "未完成（运行 python train.py --challenge overfit，或 --ablation \"...\" 记录对照实验）"

    achieved_flags = {
        "L1": l1,
        "L2": l2,
        "L3": l3,
        "L4": l4,
    }
    details = {"L1": d1, "L2": d2, "L3": d3, "L4": d4}
    levels = [
        {"id": lid, "name": name, "rule": rule, "achieved": bool(achieved_flags[lid]), "detail": details[lid]}
        for lid, name, rule in LEVELS
    ]
    achieved = [lid for lid, _, _ in LEVELS if achieved_flags[lid]]
    next_level = next((lid for lid, _, _ in LEVELS if not achieved_flags[lid]), None)

    if not l1:
        next_challenge = "运行 `python selfcheck.py`，拿到 L1（退出码 0，All checks PASS）。"
    elif not l2:
        next_challenge = (
            f"把 val_loss 降到 {l2_threshold:.4f}（{L2_RATIO:.0%} 基线）以下："
            "运行 `python train.py`，不够就加大 --steps 或微调 lr。"
        )
    elif not l3:
        if l3_loss_ok:
            next_challenge = (
                f"loss 已过 L3 线，但词形合法率 {frac:.2f} < {L3_WORD_LIKE:.2f}："
                "多训练一些步数，采样时用 temperature=0.8、top_k=20 再试。"
            )
        else:
            next_challenge = (
                f"冲 L3：把 val_loss 降到 {l3_threshold:.4f}（{L3_RATIO:.0%} 基线）以下，"
                f"并让采样词形合法率 >= {L3_WORD_LIKE:.2f}（当前 {frac:.2f}）。"
            )
    elif not l4:
        next_challenge = (
            "运行 `python train.py --challenge overfit`，把单 batch loss 压到 "
            f"< {L4_OVERFIT_LOSS:.2f}；或改一个超参（lr / n_layer / dropout）做单变量对照实验，"
            "用 `--ablation \"一句话结论\"` 记录。"
        )
    else:
        next_challenge = (
            "全部通关。下一步：把 CausalSelfAttention 改成 GQA/MQA + RoPE + KV cache（Month 03），"
            "或用 `--data` 换真实文本再跑一遍。"
        )

    return {
        "vocab_size": vocab_size,
        "baseline": baseline,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "ratio": ratio,
        "l2_threshold": l2_threshold,
        "l3_threshold": l3_threshold,
        "word_like_fraction": frac,
        "word_like_hits": hits,
        "word_like_total": total,
        "overfit_loss": overfit_val,
        "ablation": ablation or None,
        "levels": levels,
        "achieved": achieved,
        "next_level": next_level,
        "next_challenge": next_challenge,
        "score": f"{len(achieved)}/{len(LEVELS)}",
    }


def format_report(report: dict) -> str:
    """Render a clear, emoji-free scoreboard for the terminal."""
    lines = ["=== P0 里程碑计分板 ==="]
    base = report.get("baseline", float("nan"))
    lines.append(f"随机基线 ln({report.get('vocab_size')}) = {base:.4f}（均匀预测的交叉熵）")
    ratio = report.get("ratio", float("nan"))
    ratio_txt = f"基线 {100.0 * ratio:.1f}%" if math.isfinite(ratio) else "基线 n/a"
    lines.append(
        f"val_loss = {report.get('val_loss', float('nan')):.4f}（{ratio_txt}）   "
        f"train_loss = {report.get('train_loss', float('nan')):.4f}"
    )
    lines.append(
        f"词形合法率 = {report.get('word_like_fraction', 0.0):.2f} "
        f"({report.get('word_like_hits', 0)}/{report.get('word_like_total', 0)} words in lexicon)"
    )
    for lv in report.get("levels", []):
        tag = "[ACHIEVED]" if lv["achieved"] else "[LOCKED]  "
        lines.append(f"  {tag} {lv['id']} {lv['name']} -- {lv['detail']}")
    achieved = report.get("achieved", [])
    lines.append(f"进度：{len(achieved)}/{len(report.get('levels', []))}  已解锁：{', '.join(achieved) if achieved else '无'}")
    next_level = report.get("next_level")
    if next_level:
        lines.append(f"下一关 {next_level}：{report.get('next_challenge', '')}")
    else:
        lines.append(f"下一关：无（全部通关）。{report.get('next_challenge', '')}")
    return "\n".join(lines)


def format_ladder() -> str:
    """Return the level table without any progress data."""
    lines = ["=== P0 里程碑阶梯（阈值相对随机基线 ln(vocab_size)） ==="]
    for lid, name, rule in LEVELS:
        lines.append(f"  {lid}  {name}: {rule}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P0 milestone ladder and progress scoreboard")
    ap.add_argument("--progress", default=DEFAULT_PROGRESS, help="path to progress.json")
    args = ap.parse_args(argv)
    print(format_ladder())
    if args.progress and os.path.exists(args.progress):
        with open(args.progress, encoding="utf-8") as f:
            payload = json.load(f)
        metrics = payload.get("metrics") if isinstance(payload, dict) else None
        if not isinstance(metrics, dict):
            metrics = payload
        print()
        print(format_report(evaluate(metrics)))
    else:
        print(f"\n还没有 {args.progress}：先运行 `python selfcheck.py`，再运行 `python train.py`。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

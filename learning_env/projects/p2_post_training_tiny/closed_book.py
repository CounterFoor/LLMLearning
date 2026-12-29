"""Closed-book, from-scratch check for the P2 post-training losses.

Two modes (mutually exclusive):

    python closed_book.py --init   [--impl PATH]
        Write a template with fixed function signatures + docstrings and
        ``raise NotImplementedError`` bodies (default path:
        ``workspace/projects/p2_post_training_tiny/closed_book_impl.py``).
        Never overwrites an existing file.

    python closed_book.py --check  [--impl PATH]
        Read the implementation, AST-ban ``torch.nn``, ``torch.nn.functional``,
        ``torch.optim`` (imports and attribute usage) plus imports of this
        project's reference modules, then run hidden boundary tests whose
        expected values come from independent naive math (Python ``math`` /
        direct loops, not ``losses.py`` or ``rl_variants.py``).  Prints one
        ``[PASS]`` line per check and, if all pass, writes
        ``workspace/projects/p2_post_training_tiny/closed_book_pass.json``.

Why closed-book: first write the implementation yourself from the docstrings
with AI autocomplete switched off, then compare with ``losses.py`` /
``rl_variants.py``.  See QUESTIONS.md and WRITEUP_RUBRIC.md.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import sys
import time
import types
from datetime import datetime, timezone

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DEFAULT_IMPL = os.path.join(
    REPO_ROOT, "workspace", "projects", "p2_post_training_tiny", "closed_book_impl.py")
PASS_JSON = os.path.join(
    REPO_ROOT, "workspace", "projects", "p2_post_training_tiny", "closed_book_pass.json")

# Reference modules of this project that the closed-book impl may not import.
REF_MODULES = ("losses", "rl_variants", "train", "milestones", "tiny_lm", "data",
               "selfcheck", "closed_book")


TEMPLATE = '''"""闭卷实现：P2 post-training 损失函数（from scratch，固定接口）。

规则（先闭卷写，再看参考）：
1. 先关闭 AI 自动补全（Copilot / IDE autocomplete / agent 补全都关掉），
   只依据本文件的签名与 docstring 自己推导实现；交卷后再打开 losses.py /
   rl_variants.py 对照。不要 import 本项目的其它模块。
2. 只允许纯 PyTorch 张量运算（torch.* 的算术、exp / log / log1p / clamp /
   minimum / maximum / where / mean / sum / std / abs 等）以及标准库 math。
3. 禁止 import 或使用 torch.nn、torch.nn.functional、torch.optim（包括
   from torch import nn / optim），禁止 import 本项目的参考模块，禁止
   __import__ / eval / exec / importlib。检查脚本用 AST 扫描，发现即失败。
4. 输入按 float32 处理，返回 float32 张量（标量损失返回 0 维张量）；
   不要原地修改输入张量；实现要保持可反传（autograd 能算梯度）。
5. 写完后运行：
       python closed_book.py --check --impl <本文件路径>
   （python closed_book.py --init 会在默认路径生成本模板：
    workspace/projects/p2_post_training_tiny/closed_book_impl.py；
    --check 不带 --impl 时检查该默认路径。）
   全部通过后会写 workspace/projects/p2_post_training_tiny/closed_book_pass.json。
"""
import torch  # 只允许 import torch（以及可选的 math）；不要 import torch.nn / torch.optim


def dpo_margin(logp_w, logp_l, ref_w, ref_l):
    """DPO 相对参考策略的隐式奖励差（margin）。

    margin = (logp_w - logp_l) - (ref_w - ref_l)
           = (r_hat_w - r_hat_l) / beta,  其中 r_hat = beta * log(pi / pi_ref)。
    logp_w, logp_l, ref_w, ref_l: 形状 (B,) 的张量（支持广播）。
    返回同形状张量；当 policy == reference 时 margin 全为 0。
    """
    raise NotImplementedError


def implicit_reward(logp, ref_logp, beta: float = 0.1):
    """DPO 隐式奖励 r_hat = beta * (logp - ref_logp)。

    beta == 0 时返回全 0；形状与 logp 相同。
    """
    raise NotImplementedError


def dpo_loss(logp_w, logp_l, ref_w, ref_l, beta: float = 0.1):
    """DPO 损失 loss = -mean(log sigmoid(beta * margin))，返回 (loss, margin)。

    - margin 与 dpo_margin 相同（逐样本张量，形状 (B,) 或广播形状）。
    - loss 是 0 维标量张量，是逐样本 -log sigmoid(beta * margin) 的均值。
    - 数值稳定：beta * margin 很大（例如 ±1e4、±1e6）时 loss 与梯度必须有限。
      不要直接写 log(sigmoid(x))（sigmoid 会下溢成 0），用稳定等价形式
      （例如 softplus(-x) = torch.logaddexp(zeros, -x)，等价于
      max(-x, 0) + log1p(exp(-|x|)) 且在各点导数正确）。
    - margin == 0（policy == reference）时 loss == ln 2；beta == 0 时恒为 ln 2，
      且返回的 margin 仍然是未乘 beta 的 dpo_margin。
    """
    raise NotImplementedError


def grpo_group_advantages(rewards, group_size: int | None = None,
                          baseline: str = "mean",
                          advantage_normalizer: str = "std",
                          eps: float = 1e-8):
    """组内相对优势（GRPO / Dr. GRPO / MaxRL 共用）。

    rewards: (M, G) 张量；或展平 (M*G,) 且给出 group_size -> reshape 为 (M, G)；
             或 1-D 且不给 group_size -> 视为单个组，返回形状 (1, G)。
    返回形状 (M, G) 的 float32 张量。
    baseline:
      - "mean": centered = r - 组均值（逐行）
      - "none": centered = r（不减去基线）
    advantage_normalizer:
      - "std" : 除以总体标准差（unbiased=False，ddof=0）再加 eps：
                A = centered / (std + eps)。
                退化组：std <= 1e-12（组内奖励全相同，或 G == 1）返回全 0。
      - "none": 不除，直接返回 centered（组内全相同时自然全 0）。
      - "mean": 除以组均值再加 eps：A = centered / (mean + eps)。
                退化组：|组均值| <= 1e-12（例如全 0 奖励）返回全 0；组内奖励
                全相同但均值非 0 时 centered 为 0，结果也全 0。
    其它 baseline / advantage_normalizer 字符串抛 ValueError。
    """
    raise NotImplementedError


def grpo_policy_loss(ratio, advantages, clip_low: float = 0.2,
                     clip_high: float = 0.2, kl=None, beta: float = 0.0):
    """裁剪的 GRPO/PPO 替代损失（最小化方向）。

    loss = -mean(min(ratio * A, clamp(ratio, 1 - clip_low, 1 + clip_high) * A))
           + beta * kl        （仅当 kl is not None 时加）
    - ratio: (N,) 或 (N, T)；advantages: (N,) 或与 ratio 同形状。
      当 ratio 比 advantages 多一维（(N, T) 配 (N,)）时，advantages 广播到
      最后一维（变成 (N, 1) 再参与运算）。
    - clip_low == clip_high 即对称裁剪（PPO/GRPO）；clip_high > clip_low 即
      clip-higher（DAPO）。clamp 区间为 [1 - clip_low, 1 + clip_high]。
    - kl 为标量张量（例如 mean k3 惩罚）时加上 beta * kl；kl=None 时不加。
    - 返回 0 维标量张量，保持可反传。
    """
    raise NotImplementedError


def token_level_aggregation(per_token_loss, mask=None,
                            loss_normalization: str = "sequence",
                            normalization_constant: int | None = None):
    """把逐 token 损失聚合为标量损失（最小化方向）。

    per_token_loss: (B, T) 张量（或 1-D (T,) 视为单条序列）。
    mask: 可选 0/1 张量，形状与 per_token_loss 相同（或 (T,) 广播到 (B, T)），
          默认全 1。
    loss_normalization:
      - "sequence": 先对每条序列的有效 token 求平均，再对序列求平均
        （标准 GRPO；短序列的每个 token 权重更大）。
        某条序列有效 token 数为 0（或全被 mask 掉）时该序列贡献 0，不能产生
        NaN（分母下限按 1 处理）。1-D 输入时就是有效 token 的平均。
      - "constant": 所有有效 token 损失之和除以固定常数
        C = normalization_constant（每个 token 权重相同，无长度偏差；
        Dr. GRPO / RFT）。C 缺失或 <= 0 时抛 ValueError。
    其它 loss_normalization 字符串抛 ValueError。
    返回 0 维标量张量，保持梯度可反传。
    """
    raise NotImplementedError


def off_policy_clipped_loss(policy_log_probs, old_log_probs, advantages,
                            cliprange: float = 0.2, method: str = "grpo",
                            clip_low: float | None = None,
                            clip_high: float | None = None,
                            mask=None):
    """逐 token 的 off-policy 策略梯度损失（最小化方向），返回 (B, T) 张量。

    policy_log_probs, old_log_probs: (B, T)，当前策略与行为策略的逐 token 对数概率。
    advantages: (B,) 或 (B, 1)，每条 rollout 的标量优势。
    clip_low / clip_high 缺省都取 cliprange（对称 [1 - cliprange, 1 + cliprange]）。
    记 d_t = policy_log_probs_t - old_log_probs_t。
    method:
      - "none"  : loss_t = -A_i * policy_log_probs_{i,t}（忽略 old_log_probs）
      - "noclip": loss_t = -A_i * exp(d_{i,t})（token 级重要性比率，不裁剪）
      - "grpo"  : 令 r_t = exp(d_t)，
                  loss_t = -min(r_t * A_i, clamp(r_t, 1-clip_low, 1+clip_high) * A_i)
      - "gspo"  : 序列级几何平均重要性比率
                  R_i = exp( sum_t m_{i,t} d_{i,t} / sum_t m_{i,t} )，
                  m 为 mask（mask=None 时全 1；有效 token 数按 1 下限保护）；
                  loss_t = -min(R_i * A_i, clamp(R_i, 1-clip_low, 1+clip_high) * A_i)
                  对序列内每个 token 相同（包括被 mask 掉的 token 也输出该值）。
                  必须先对 d 求平均再 exp（数值稳定：正负很大的 d 相互抵消，
                  而不是先算 exp 再相乘导致溢出）。
    mask: 只在 method="gspo" 时用于计算平均对数比率；其余 method 不使用。
          形状 (B, T)（或 (T,) 广播到 B 行）。
    其它 method 字符串抛 ValueError。
    """
    raise NotImplementedError


def rft_loss(policy_token_log_probs, rewards, mask=None,
             normalization_constant: int | None = None,
             threshold: float = 1.0):
    """拒绝采样微调 RFT 损失：只在正确 rollout 上做监督负对数似然。

    返回 (loss, n_kept)：loss 为 0 维标量张量，n_kept 为 Python int。
    - policy_token_log_probs: (B, T)（或 (T,) 视为单条序列）。
    - rewards: (B,)（或 (B, 1)）；保留 reward >= threshold 的 rollout
      （有限样本指示 1{correct}；add2p1 中精确匹配得 1.1、其余 0.1，
      所以 threshold=1.0 恰好只保留正确样本）。
    - mask: 可选 0/1 张量，形状 (B, T)（或 (T,) 广播），默认全 1。
    - loss = -sum_{保留序列的有效 token} policy_token_log_probs / C，
      C = normalization_constant（缺省为 B * T；<= 0 时抛 ValueError）。
    - 没有任何 rollout 被保留时 loss == 0，但必须仍连接计算图：对输入做
      0 权重乘法后再求和，使 loss.backward() 得到全 0 梯度且不报错。
    """
    raise NotImplementedError
'''


# --------------------------------------------------------------------------- #
# AST ban
# --------------------------------------------------------------------------- #
def _dotted(node) -> str | None:
    """Reconstruct a dotted attribute chain like ``torch.nn.functional.relu``."""
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def _torch_banned(dotted: str) -> bool:
    return (dotted == "torch.nn" or dotted.startswith("torch.nn.")
            or dotted == "torch.optim" or dotted.startswith("torch.optim."))


def scan_source(source: str) -> list[str]:
    """Return a list of banned import / usage descriptions (empty = clean)."""
    tree = ast.parse(source)
    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                top = name.split(".")[0]
                if _torch_banned(name) or top in ("importlib",):
                    problems.append(f"line {node.lineno}: banned import {name!r}")
                elif top in REF_MODULES:
                    problems.append(
                        f"line {node.lineno}: banned import of project reference module {name!r}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            top = mod.split(".")[0]
            if _torch_banned(mod) or top == "importlib":
                problems.append(f"line {node.lineno}: banned import from {mod!r}")
            elif mod == "torch":
                for alias in node.names:
                    if alias.name in ("nn", "optim"):
                        problems.append(
                            f"line {node.lineno}: banned import torch.{alias.name}")
            elif top in REF_MODULES:
                problems.append(
                    f"line {node.lineno}: banned import from project reference module {mod!r}")
        elif isinstance(node, ast.Attribute):
            dotted = _dotted(node)
            if dotted is not None and _torch_banned(dotted):
                problems.append(f"line {node.lineno}: banned usage {dotted!r}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("__import__", "eval", "exec"):
                problems.append(f"line {node.lineno}: banned builtin call {node.func.id}()")
            elif (isinstance(node.func, ast.Name) and node.func.id == "getattr"
                  and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)
                  and node.args[1].value in ("nn", "optim", "functional")):
                problems.append(
                    f"line {node.lineno}: banned getattr(torch, {node.args[1].value!r})")
    return problems


# --------------------------------------------------------------------------- #
# Independent test helpers (no imports from losses.py / rl_variants.py)
# --------------------------------------------------------------------------- #
CHECKS: list[tuple[str, object]] = []


def check(name: str):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn
    return deco


def t(values, requires_grad: bool = False) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32, requires_grad=requires_grad)


def expect_close(actual, expected, shape=None, tol: float = 1e-4, label: str = "") -> None:
    if not torch.is_tensor(actual):
        raise AssertionError(f"{label}: expected a torch.Tensor, got {type(actual).__name__}")
    if actual.dtype != torch.float32:
        raise AssertionError(f"{label}: expected dtype float32, got {actual.dtype}")
    if shape is not None and tuple(actual.shape) != tuple(shape):
        raise AssertionError(f"{label}: expected shape {tuple(shape)}, got {tuple(actual.shape)}")
    a = actual.detach().to(torch.float64).reshape(-1)
    e = torch.as_tensor(expected, dtype=torch.float64).reshape(-1)
    if a.numel() != e.numel():
        raise AssertionError(f"{label}: expected {e.numel()} values, got {a.numel()}")
    if a.numel() and not bool(torch.isfinite(a).all()):
        raise AssertionError(f"{label}: non-finite values in output {a.tolist()}")
    diff = (a - e).abs()
    limit = tol * torch.maximum(e.abs(), torch.ones_like(e))
    bad = diff > limit
    if bool(bad.any()):
        idx = int(bad.nonzero()[0].item())
        raise AssertionError(
            f"{label}: mismatch at flat index {idx}: got {a[idx].item():.8g}, "
            f"expected {e[idx].item():.8g} (tol {tol:g})")


def expect_scalar(actual, expected: float, tol: float = 1e-4, label: str = "") -> None:
    if not torch.is_tensor(actual):
        raise AssertionError(f"{label}: expected a 0-d torch.Tensor, got {type(actual).__name__}")
    if actual.ndim != 0:
        raise AssertionError(f"{label}: expected a 0-d scalar, got shape {tuple(actual.shape)}")
    expect_close(actual, [expected], shape=(), tol=tol, label=label)


def expect_value_error(fn, label: str = "") -> None:
    try:
        fn()
    except ValueError:
        return
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(
            f"{label}: expected ValueError, got {type(exc).__name__}: {exc}") from exc
    raise AssertionError(f"{label}: expected ValueError, but nothing was raised")


def _log_sigmoid(x: float) -> float:
    """-log(sigmoid(x)) = log(1 + exp(-x)), stable naive math."""
    if x >= 0:
        return math.log1p(math.exp(-x))
    return -x + math.log1p(math.exp(x))


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


# --------------------------------------------------------------------------- #
# Hidden boundary tests: DPO
# --------------------------------------------------------------------------- #
@check("dpo_margin: hand values, policy==reference gives 0")
def test_dpo_margin(m) -> None:
    lw = t([-1.0, -2.0])
    ll = t([-3.0, -2.5])
    rw = t([-1.5, -2.2])
    rl = t([-2.5, -2.8])
    # (logp_w - logp_l) - (ref_w - ref_l): [2.0 - 1.0, 0.5 - 0.6] = [1.0, -0.1]
    expect_close(m.dpo_margin(lw, ll, rw, rl), [1.0, -0.1], shape=(2,), label="margin")
    expect_close(m.dpo_margin(lw, ll, lw, ll), [0.0, 0.0], shape=(2,), tol=1e-6,
                 label="margin at init")


@check("implicit_reward: beta=0 and relation to margin")
def test_implicit_reward(m) -> None:
    out = m.implicit_reward(t([-1.0, -2.0]), t([-2.0, -1.0]), beta=0.1)
    expect_close(out, [0.1, -0.1], shape=(2,), label="implicit_reward")
    zero = m.implicit_reward(t([-1.0, 0.5]), t([-2.0, -3.0]), beta=0.0)
    expect_close(zero, [0.0, 0.0], shape=(2,), tol=1e-7, label="beta=0")
    out2 = m.implicit_reward(t([-0.5, -1.5]), t([-1.0, -0.5]), beta=0.25)
    expect_close(out2, [0.125, -0.25], shape=(2,), label="beta=0.25")
    # (r_hat_w - r_hat_l) / beta == margin
    lw, ll = t([-0.5, -1.5]), t([-1.5, -1.0])
    rw, rl = t([-1.0, -1.2]), t([-1.0, -0.8])
    beta = 0.25
    lhs = m.dpo_margin(lw, ll, rw, rl)
    rhs = (m.implicit_reward(lw, rw, beta) - m.implicit_reward(ll, rl, beta)) / beta
    expect_close(lhs, rhs.detach(), shape=(2,), label="margin = (r_w - r_l)/beta")


@check("dpo_loss: zero margin == ln 2, beta=0 == ln 2, unscaled margin")
def test_dpo_loss_zero_margin(m) -> None:
    lw = t([-0.5, -1.2, -2.0])
    ll = t([-1.5, -1.0, -3.0])
    loss, margin = m.dpo_loss(lw, ll, lw.clone(), ll.clone(), beta=0.1)
    expect_close(margin, [0.0, 0.0, 0.0], shape=(3,), tol=1e-6, label="init margin")
    expect_scalar(loss, math.log(2.0), tol=1e-5, label="init loss")
    # beta=0 with nonzero margin: loss stays ln 2, margin is still (not beta-scaled)
    loss0, margin0 = m.dpo_loss(t([-0.5]), t([-1.5]), t([-1.0]), t([-1.0]), beta=0.0)
    expect_close(margin0, [1.0], shape=(1,), label="beta=0 margin")
    expect_scalar(loss0, math.log(2.0), tol=1e-5, label="beta=0 loss")


@check("dpo_loss: hand value, reference logps and beta effect")
def test_dpo_loss_hand(m) -> None:
    lw = t([-0.5, -1.5])
    ll = t([-1.5, -1.0])
    rw = t([-1.0, -1.0])
    rl = t([-1.0, -1.0])
    beta = 0.5
    loss, margin = m.dpo_loss(lw, ll, rw, rl, beta=beta)
    expect_close(margin, [1.0, -0.5], shape=(2,), label="margin")
    expected = (_log_sigmoid(0.5 * 1.0) + _log_sigmoid(0.5 * -0.5)) / 2.0
    expect_scalar(loss, expected, tol=1e-5, label="hand loss")

    # shifting reference logp_w up by 0.5 lowers margin by 0.5
    loss2, margin2 = m.dpo_loss(lw, ll, rw + 0.5, rl, beta=beta)
    expect_close(margin2, [0.5, -1.0], shape=(2,), label="ref shift margin")
    expected2 = (_log_sigmoid(0.25) + _log_sigmoid(-0.5)) / 2.0
    expect_scalar(loss2, expected2, tol=1e-5, label="ref shift loss")

    # beta scales the logit
    loss3, _ = m.dpo_loss(lw, ll, rw, rl, beta=2.0)
    expected3 = (_log_sigmoid(2.0) + _log_sigmoid(-1.0)) / 2.0
    expect_scalar(loss3, expected3, tol=1e-5, label="beta=2 loss")

    # changing logp_l moves margin in the opposite direction
    _, margin4 = m.dpo_loss(lw, ll - 0.25, rw, rl, beta=beta)
    expect_close(margin4, [1.25, -0.25], shape=(2,), label="logp_l shift")


@check("dpo_loss: extreme logits finite (logsigmoid stability)")
def test_dpo_loss_stability(m) -> None:
    lw = t([1e4, -1e4, 0.0])
    ll = t([0.0, 0.0, 0.0])
    zeros = t([0.0, 0.0, 0.0])
    loss, margin = m.dpo_loss(lw, ll, zeros, zeros, beta=1.0)
    expect_close(margin, [1e4, -1e4, 0.0], shape=(3,), tol=1e-5, label="margin")
    if not bool(torch.isfinite(loss)):
        raise AssertionError(f"loss not finite for extreme logits: {loss}")
    expect_scalar(loss, (0.0 + 1e4 + math.log(2.0)) / 3.0, tol=1e-5, label="extreme loss")
    loss_b, _ = m.dpo_loss(lw, ll, zeros, zeros, beta=100.0)  # logits +-1e6
    if not bool(torch.isfinite(loss_b)):
        raise AssertionError(f"loss not finite for beta*margin=+-1e6: {loss_b}")
    expect_scalar(loss_b, (0.0 + 1e6 + math.log(2.0)) / 3.0, tol=1e-5,
                  label="extreme beta loss")

    # gradients finite and equal to -sigmoid(-x) / B (x = beta * margin)
    x = t([1e4, -1e4, 0.0], requires_grad=True)
    loss_g, _ = m.dpo_loss(x, zeros, zeros, zeros, beta=1.0)
    loss_g.backward()
    if x.grad is None:
        raise AssertionError("no gradient for dpo_loss")
    expect_close(x.grad, [0.0, -1.0 / 3.0, -0.5 / 3.0], shape=(3,), tol=1e-4,
                 label="extreme grad")


@check("dpo_loss: gradient wrt logp_w at beta*B scale")
def test_dpo_loss_gradient(m) -> None:
    lw = t([-0.5, 1.0], requires_grad=True)
    ll = t([-1.5, -0.5])
    rw = t([-1.0, -1.0])
    rl = t([-1.0, -1.0])
    beta = 0.5
    loss, margin = m.dpo_loss(lw, ll, rw, rl, beta=beta)
    expect_close(margin, [1.0, 1.5], shape=(2,), label="margin")
    loss.backward()
    if lw.grad is None:
        raise AssertionError("no gradient for dpo_loss")
    expected = [-beta / 2.0 * _sigmoid(-beta * mi) for mi in (1.0, 1.5)]
    expect_close(lw.grad, expected, shape=(2,), tol=1e-4, label="dpo grad")


# --------------------------------------------------------------------------- #
# Hidden boundary tests: GRPO group advantages
# --------------------------------------------------------------------------- #
@check("grpo_group_advantages: std normalization hand values, flat reshape, eps")
def test_grpo_std_hand(m) -> None:
    rewards = [1.0, 2.0, 3.0, 4.0]
    mean = 2.5
    std = math.sqrt(((1 - mean) ** 2 + (2 - mean) ** 2 + (3 - mean) ** 2
                     + (4 - mean) ** 2) / 4.0)  # population std ddof=0
    expected = [[(x - mean) / (std + 1e-8) for x in rewards]]
    out = m.grpo_group_advantages(t([rewards]))
    expect_close(out, expected, shape=(1, 4), label="std 2-D")
    out1 = m.grpo_group_advantages(t(rewards))
    expect_close(out1, expected, shape=(1, 4), label="std 1-D -> (1, G)")
    out_flat = m.grpo_group_advantages(t([0.0, 2.0, 10.0, 10.0]), group_size=2)
    expect_close(out_flat, [[-1.0, 1.0], [0.0, 0.0]], shape=(2, 2), label="flat reshape")
    out_eps = m.grpo_group_advantages(t([0.0, 1.0]), advantage_normalizer="std", eps=0.5)
    expect_close(out_eps, [[-0.5, 0.5]], shape=(1, 2), label="custom eps")


@check("grpo_group_advantages: zero-variance / one-sample / all-zero groups")
def test_grpo_degenerate(m) -> None:
    for norm in ("std", "none", "mean"):
        out = m.grpo_group_advantages(t([1.1, 1.1, 1.1]), advantage_normalizer=norm)
        expect_close(out, [[0.0, 0.0, 0.0]], shape=(1, 3), tol=1e-6,
                     label=f"identical rewards ({norm})")
        out_g1 = m.grpo_group_advantages(t([[5.0], [5.0]]), advantage_normalizer=norm)
        expect_close(out_g1, [[0.0], [0.0]], shape=(2, 1), tol=1e-6,
                     label=f"G=1 ({norm})")
        out_zero = m.grpo_group_advantages(t([[0.0, 0.0], [2.0, 2.0]]),
                                           advantage_normalizer=norm)
        expect_close(out_zero, [[0.0, 0.0], [0.0, 0.0]], shape=(2, 2), tol=1e-6,
                     label=f"zero / identical group ({norm})")
    # mixed batch: first group degenerate (zero), second alive
    mixed = m.grpo_group_advantages(t([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0]]))
    expect_close(mixed[0], [0.0, 0.0, 0.0], tol=1e-6, label="mixed degenerate row")
    std2 = math.sqrt(2.0 / 3.0)
    expect_close(mixed[1], [-1.0 / (std2 + 1e-8), 0.0, 1.0 / (std2 + 1e-8)],
                 tol=1e-4, label="mixed alive row")


@check("grpo_group_advantages: mean normalizer (MaxRL), none normalizer, raw")
def test_grpo_mean_none(m) -> None:
    out = m.grpo_group_advantages(t([1.0, 1.0, 0.0, 0.0]), advantage_normalizer="mean")
    expect_close(out, [[1.0, 1.0, -1.0, -1.0]], shape=(1, 4), label="mean [1,1,0,0]")
    out = m.grpo_group_advantages(t([1.0, 0.0, 0.0, 0.0]), advantage_normalizer="mean")
    expect_close(out, [[3.0, -1.0, -1.0, -1.0]], shape=(1, 4), label="mean [1,0,0,0]")
    out = m.grpo_group_advantages(t([1.0, 1.0, 1.0, 0.0]), advantage_normalizer="mean")
    expect_close(out, [[1.0 / 3.0] * 3 + [-1.0]], shape=(1, 4), label="mean [1,1,1,0]")
    out_none = m.grpo_group_advantages(t([1.0, 2.0, 3.0, 4.0]),
                                       advantage_normalizer="none")
    expect_close(out_none, [[-1.5, -0.5, 0.5, 1.5]], shape=(1, 4), label="none")
    raw = m.grpo_group_advantages(t([1.0, 2.0, 3.0, 4.0]), baseline="none",
                                  advantage_normalizer="none")
    expect_close(raw, [[1.0, 2.0, 3.0, 4.0]], shape=(1, 4), label="raw rewards")
    std = math.sqrt(1.25)
    nostd = m.grpo_group_advantages(t([1.0, 2.0, 3.0, 4.0]), baseline="none",
                                    advantage_normalizer="std")
    expect_close(nostd, [[x / (std + 1e-8) for x in (1.0, 2.0, 3.0, 4.0)]],
                 shape=(1, 4), label="baseline none + std")
    meps = m.grpo_group_advantages(t([1.0, 1.0, 0.0, 0.0]),
                                   advantage_normalizer="mean", eps=1.0)
    expect_close(meps, [[1.0 / 3.0, 1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0]],
                 shape=(1, 4), label="mean custom eps")
    mraw = m.grpo_group_advantages(t([[0.0, 0.0], [2.0, 2.0]]), baseline="none",
                                   advantage_normalizer="mean")
    expect_close(mraw, [[0.0, 0.0], [1.0, 1.0]], shape=(2, 2), tol=1e-4,
                 label="baseline none + mean (all-zero guard)")
    expect_value_error(lambda: m.grpo_group_advantages(t([[1.0, 2.0]]), baseline="bogus"),
                       "bad baseline")
    expect_value_error(lambda: m.grpo_group_advantages(t([[1.0, 2.0]]),
                                                       advantage_normalizer="bogus"),
                       "bad normalizer")


# --------------------------------------------------------------------------- #
# Hidden boundary tests: GRPO/PPO clipped surrogate
# --------------------------------------------------------------------------- #
@check("grpo_policy_loss: standard clipping hand values and boundaries")
def test_grpo_policy_hand(m) -> None:
    ratio = t([1.3, 0.5, 1.0, 1.2])
    adv = t([1.0, 1.0, -1.0, -1.0])
    # terms: -min(1.3,1.2)=-1.2; -min(0.5,0.8)=-0.5; -min(-1,-1)=+1.0;
    #        -min(-1.2,-1.2)=+1.2 -> mean 0.125
    loss = m.grpo_policy_loss(ratio, adv, clip_low=0.2, clip_high=0.2)
    expect_scalar(loss, 0.125, tol=1e-5, label="standard clip")
    # out-of-range in the unfavourable direction is NOT clipped for A=-1
    loss2 = m.grpo_policy_loss(t([1.3, 0.5]), t([-1.0, -1.0]), clip_low=0.2, clip_high=0.2)
    expect_scalar(loss2, (1.3 + 0.8) / 2.0, tol=1e-5, label="unclipped worse A=-1")
    # exact boundary 1.2 with A=1 is not clipped; 1.2001 is clipped to 1.2
    loss3 = m.grpo_policy_loss(t([1.2, 1.2001, 0.8, 0.7999]), t([1.0, 1.0, 1.0, 1.0]))
    expect_scalar(loss3, -(1.2 + 1.2 + 0.8 + 0.7999) / 4.0, tol=1e-5, label="boundary")
    # negative advantage lower boundary: 0.8 stays, 0.79 clips to 0.8
    loss4 = m.grpo_policy_loss(t([0.8, 0.79]), t([-1.0, -1.0]))
    expect_scalar(loss4, (0.8 + 0.8) / 2.0, tol=1e-5, label="A=-1 lower boundary")


@check("grpo_policy_loss: clip_higher (asymmetric) hand values")
def test_grpo_policy_clip_higher(m) -> None:
    ratio = t([1.25, 1.3, 0.75, 0.8])
    adv = t([1.0, 1.0, -1.0, -1.0])
    # clamp [0.8, 1.28]: -1.25, -1.28, +0.8, +0.8 -> mean -0.2325
    loss = m.grpo_policy_loss(ratio, adv, clip_low=0.2, clip_high=0.28)
    expect_scalar(loss, (-1.25 - 1.28 + 0.8 + 0.8) / 4.0, tol=1e-5, label="clip_higher")
    loss_default = m.grpo_policy_loss(ratio, adv)
    expect_scalar(loss_default, (-1.2 - 1.2 + 0.8 + 0.8) / 4.0, tol=1e-5,
                  label="default symmetric")


@check("grpo_policy_loss: (N,T) broadcast, KL term, gradient")
def test_grpo_policy_2d_kl_grad(m) -> None:
    ratio = t([[1.3, 0.5, 1.0], [0.9, 1.1, 0.7]], requires_grad=True)
    adv = t([1.0, -1.0])
    loss = m.grpo_policy_loss(ratio, adv, clip_low=0.2, clip_high=0.2)
    expect_scalar(loss, 0.1 / 6.0, tol=1e-5, label="2-D loss")
    loss.backward()
    if ratio.grad is None:
        raise AssertionError("no gradient for grpo_policy_loss")
    expected_grad = [[0.0, -1.0 / 6.0, -1.0 / 6.0], [1.0 / 6.0, 1.0 / 6.0, 0.0]]
    expect_close(ratio.grad, expected_grad, shape=(2, 3), tol=1e-5, label="grad")
    # KL term only when kl is not None
    expect_scalar(m.grpo_policy_loss(t([1.0]), t([1.0]), kl=t(2.0), beta=0.5), 0.0,
                  tol=1e-5, label="kl added")
    expect_scalar(m.grpo_policy_loss(t([1.0]), t([1.0]), kl=t(2.0), beta=0.0), -1.0,
                  tol=1e-5, label="kl beta=0")
    expect_scalar(m.grpo_policy_loss(t([1.0]), t([1.0]), kl=None, beta=0.5), -1.0,
                  tol=1e-5, label="kl None")


# --------------------------------------------------------------------------- #
# Hidden boundary tests: token-level aggregation
# --------------------------------------------------------------------------- #
@check("token_level_aggregation: sequence normalization and zero-mask rows")
def test_token_aggregation_sequence(m) -> None:
    pt = t([[1.0, 2.0, 3.0, 0.0], [4.0, 0.0, 0.0, 0.0]])
    mask = t([[1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    expect_scalar(m.token_level_aggregation(pt, mask=mask, loss_normalization="sequence"),
                  3.0, tol=1e-6, label="variable lengths")
    # equal-length sequences: same as plain mean
    pt2 = t([[1.0, 3.0], [5.0, 7.0]])
    expect_scalar(m.token_level_aggregation(pt2, loss_normalization="sequence"), 4.0,
                  tol=1e-6, label="equal lengths")
    # zero-mask row contributes 0, no NaN; all-masked -> 0
    expect_scalar(m.token_level_aggregation(t([[1.0, 2.0], [3.0, 4.0]]),
                                            mask=t([[0.0, 0.0], [1.0, 1.0]]),
                                            loss_normalization="sequence"),
                  1.75, tol=1e-6, label="masked row")
    expect_scalar(m.token_level_aggregation(t([[1.0, 2.0], [3.0, 4.0]]),
                                            mask=t([[0.0, 0.0], [0.0, 0.0]]),
                                            loss_normalization="sequence"),
                  0.0, tol=1e-6, label="all masked")
    # 1-D input = single sequence
    expect_scalar(m.token_level_aggregation(t([1.0, 2.0, 3.0, 4.0]),
                                            loss_normalization="sequence"),
                  2.5, tol=1e-6, label="1-D sequence")


@check("token_level_aggregation: constant normalization, errors, gradient")
def test_token_aggregation_constant(m) -> None:
    pt = t([[1.0, 2.0, 0.0], [4.0, 0.0, 0.0]])
    mask = t([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    expect_scalar(m.token_level_aggregation(pt, mask=mask, loss_normalization="constant",
                                            normalization_constant=6),
                  7.0 / 6.0, tol=1e-6, label="constant C=6")
    expect_scalar(m.token_level_aggregation(t([1.0, 2.0, 3.0, 4.0]),
                                            loss_normalization="constant",
                                            normalization_constant=8),
                  10.0 / 8.0, tol=1e-6, label="1-D constant")
    expect_value_error(lambda: m.token_level_aggregation(t([[1.0]]),
                                                         loss_normalization="constant"),
                       "constant without C")
    expect_value_error(lambda: m.token_level_aggregation(t([[1.0]]),
                                                         loss_normalization="constant",
                                                         normalization_constant=0),
                       "constant C=0")
    expect_value_error(lambda: m.token_level_aggregation(t([[1.0]]),
                                                         loss_normalization="constant",
                                                         normalization_constant=-3),
                       "constant C<0")
    expect_value_error(lambda: m.token_level_aggregation(t([[1.0]]),
                                                         loss_normalization="bogus"),
                       "unknown normalization")

    x = t([[1.0, 2.0, 0.0], [4.0, 0.0, 0.0]], requires_grad=True)
    loss_seq = m.token_level_aggregation(x, mask=mask, loss_normalization="sequence")
    expect_scalar(loss_seq, 2.75, tol=1e-6, label="seq grad loss")
    loss_seq.backward()
    if x.grad is None:
        raise AssertionError("no gradient for sequence aggregation")
    expect_close(x.grad, [[0.25, 0.25, 0.0], [0.5, 0.0, 0.0]], shape=(2, 3), tol=1e-5,
                 label="sequence grad")
    x2 = t([[1.0, 2.0, 0.0], [4.0, 0.0, 0.0]], requires_grad=True)
    loss_c = m.token_level_aggregation(x2, mask=mask, loss_normalization="constant",
                                       normalization_constant=4)
    expect_scalar(loss_c, 7.0 / 4.0, tol=1e-6, label="const grad loss")
    loss_c.backward()
    if x2.grad is None:
        raise AssertionError("no gradient for constant aggregation")
    expect_close(x2.grad, [[0.25, 0.25, 0.0], [0.25, 0.0, 0.0]], shape=(2, 3), tol=1e-5,
                 label="constant grad")


# --------------------------------------------------------------------------- #
# Hidden boundary tests: off-policy token-level IS + clip, GSPO
# --------------------------------------------------------------------------- #
@check("off_policy_clipped_loss: none / noclip hand values and gradient")
def test_offpolicy_none_noclip(m) -> None:
    policy = t([[-0.5, -1.0], [-1.5, -0.2]])
    old = t([[-0.7, -0.9], [-1.0, -0.4]])
    adv = t([1.0, -0.5])
    none = m.off_policy_clipped_loss(policy, old, adv, method="none")
    expect_close(none, [[0.5, 1.0], [-0.75, -0.1]], shape=(2, 2), label="none")
    noclip = m.off_policy_clipped_loss(policy, old, adv, cliprange=0.2, method="noclip")
    ratio0 = [math.exp(0.2), math.exp(-0.1)]
    ratio1 = [math.exp(-0.5), math.exp(0.2)]
    expected = [[-1.0 * r for r in ratio0], [0.5 * r for r in ratio1]]
    expect_close(noclip, expected, shape=(2, 2), tol=1e-5, label="noclip")
    # advantages as (B, 1) give the same result
    noclip_col = m.off_policy_clipped_loss(policy, old, adv.reshape(2, 1), method="noclip")
    expect_close(noclip_col, expected, shape=(2, 2), tol=1e-5, label="noclip (B,1)")
    # unknown method / GSPO-style ValueError
    expect_value_error(lambda: m.off_policy_clipped_loss(policy, old, adv, method="bogus"),
                       "unknown method")
    # gradient wrt policy for noclip: -A * ratio
    x = t([[-0.5, -1.0], [-1.5, -0.2]], requires_grad=True)
    loss = m.off_policy_clipped_loss(x, old, adv, method="noclip")
    loss.sum().backward()
    if x.grad is None:
        raise AssertionError("no gradient for off_policy_clipped_loss(noclip)")
    expected_grad = [[-r for r in ratio0], [0.5 * r for r in ratio1]]
    expect_close(x.grad, expected_grad, shape=(2, 2), tol=1e-5, label="noclip grad")


@check("off_policy_clipped_loss: grpo token-level clipping boundaries")
def test_offpolicy_grpo_clip(m) -> None:
    ratios = [1.3, 0.5, 1.2, 0.8, 1.0, 1.21]
    log_diff = [math.log(r) for r in ratios]
    policy = t([[d for d in log_diff]])
    old = t([[0.0] * len(ratios)])
    out = m.off_policy_clipped_loss(policy, old, t([1.0]), cliprange=0.2, method="grpo")
    expect_close(out, [[-1.2, -0.5, -1.2, -0.8, -1.0, -1.2]], shape=(1, 6),
                 tol=1e-5, label="grpo A=1")
    out_neg = m.off_policy_clipped_loss(policy, old, t([-1.0]), cliprange=0.2, method="grpo")
    expect_close(out_neg, [[1.3, 0.8, 1.2, 0.8, 1.0, 1.21]], shape=(1, 6),
                 tol=1e-5, label="grpo A=-1")
    # clip_low / clip_high override cliprange
    over = m.off_policy_clipped_loss(t([[math.log(1.3), math.log(1.35)]]),
                                     t([[0.0, 0.0]]), t([1.0]),
                                     cliprange=0.2, method="grpo",
                                     clip_low=0.1, clip_high=0.3)
    expect_close(over, [[-1.3, -1.3]], shape=(1, 2), tol=1e-5, label="clip_high override")
    asym = m.off_policy_clipped_loss(
        t([[math.log(1.15)] * 3, [math.log(0.85)] * 3, [math.log(1.2001)] * 3]),
        t([[0.0] * 3] * 3), t([1.0, -1.0, 1.0]),
        cliprange=0.1, method="grpo")
    # A=1: 1.15->-1.1; A=-1: 0.85->+0.9; A=1: 1.2001->-1.1
    expect_close(asym, [[-1.1] * 3, [0.9] * 3, [-1.1] * 3], shape=(3, 3),
                 tol=1e-5, label="cliprange=0.1")


@check("off_policy_clipped_loss: gspo geometric-mean sequence ratio")
def test_offpolicy_gspo(m) -> None:
    d = math.log(2.0)  # each token ratio 2 -> product 8 -> geometric mean 2
    policy = t([[d, d, d]])
    old = t([[0.0, 0.0, 0.0]])
    out = m.off_policy_clipped_loss(policy, old, t([1.0]), cliprange=0.2, method="gspo")
    expect_close(out, [[-1.2, -1.2, -1.2]], shape=(1, 3), tol=1e-4, label="gspo ratio=2 A=1")
    out_neg = m.off_policy_clipped_loss(policy, old, t([-1.0]), cliprange=0.2, method="gspo")
    expect_close(out_neg, [[2.0, 2.0, 2.0]], shape=(1, 3), tol=1e-4, label="gspo ratio=2 A=-1")
    # non-uniform log-diffs -> exp(mean) in range
    policy2 = t([[0.2, 0.0, -0.1]])
    ratio = math.exp((0.2 + 0.0 - 0.1) / 3.0)
    out2 = m.off_policy_clipped_loss(policy2, old, t([1.0]), method="gspo")
    expect_close(out2, [[-ratio] * 3], shape=(1, 3), tol=1e-5, label="gspo in-range A=1")
    out3 = m.off_policy_clipped_loss(policy2, old, t([-1.0]), method="gspo")
    expect_close(out3, [[ratio] * 3], shape=(1, 3), tol=1e-5, label="gspo in-range A=-1")
    # old == policy -> ratio 1 -> -A per token for grpo and gspo
    pol = t([[-0.5, -1.0], [-1.5, -0.2]])
    adv = t([1.0, -0.5])
    for method in ("grpo", "gspo"):
        identity = m.off_policy_clipped_loss(pol, pol.clone(), adv, method=method)
        expect_close(identity, [[-1.0, -1.0], [0.5, 0.5]], shape=(2, 2), tol=1e-5,
                     label=f"identity {method}")


@check("off_policy_clipped_loss: gspo mask and extreme log-diff stability")
def test_offpolicy_gspo_mask_extreme(m) -> None:
    # mask ignores padded tokens (huge log-diffs) in the geometric mean
    pol = t([[0.2, 0.4, 5.0, -5.0]])
    old = t([[0.0, 0.0, 0.0, 0.0]])
    mask = t([[1.0, 1.0, 0.0, 0.0]])
    out = m.off_policy_clipped_loss(pol, old, t([1.0]), method="gspo", mask=mask)
    expect_close(out, [[-1.2] * 4], shape=(1, 4), tol=1e-4, label="gspo mask A=1")
    ratio = math.exp(0.3)
    out_neg = m.off_policy_clipped_loss(pol, old, t([-1.0]), method="gspo", mask=mask)
    expect_close(out_neg, [[ratio] * 4], shape=(1, 4), tol=1e-4, label="gspo mask A=-1")
    # opposing extreme log-diffs cancel after averaging (no exp overflow)
    ext = t([[100.0, -100.0, 50.0, -50.0]])
    zeros = t([[0.0, 0.0, 0.0, 0.0]])
    out_ext = m.off_policy_clipped_loss(ext, zeros, t([1.0]), method="gspo")
    expect_close(out_ext, [[-1.0] * 4], shape=(1, 4), tol=1e-5, label="gspo cancel A=1")
    out_ext_neg = m.off_policy_clipped_loss(ext, zeros, t([-1.0]), method="gspo")
    expect_close(out_ext_neg, [[1.0] * 4], shape=(1, 4), tol=1e-5, label="gspo cancel A=-1")
    # all-zero mask: denominator guarded to 1 -> mean 0 -> ratio 1
    out_zero = m.off_policy_clipped_loss(t([[0.5, 0.5]]), t([[0.0, 0.0]]), t([1.0]),
                                         method="gspo", mask=t([[0.0, 0.0]]))
    expect_close(out_zero, [[-1.0, -1.0]], shape=(1, 2), tol=1e-5, label="gspo zero mask")


# --------------------------------------------------------------------------- #
# Hidden boundary tests: RFT
# --------------------------------------------------------------------------- #
@check("rft_loss: keeps correct rollouts, hand value, threshold, (B,1) rewards")
def test_rft_basic(m) -> None:
    logp = t([[-0.2, -0.4], [-1.0, -2.0], [-0.5, -0.5]])
    rewards = t([1.1, 0.1, 1.1])
    loss, n_kept = m.rft_loss(logp, rewards)
    if not isinstance(n_kept, int) or isinstance(n_kept, bool):
        raise AssertionError(f"n_kept must be a Python int, got {type(n_kept).__name__}")
    if n_kept != 2:
        raise AssertionError(f"expected n_kept=2, got {n_kept}")
    # kept sum = -0.2 - 0.4 - 0.5 - 0.5 = -1.6, C = B*T = 6
    expect_scalar(loss, 1.6 / 6.0, tol=1e-6, label="rft hand loss")
    loss_col, n_col = m.rft_loss(logp, rewards.reshape(3, 1))
    if n_col != 2:
        raise AssertionError(f"expected n_kept=2 for (B,1) rewards, got {n_col}")
    expect_scalar(loss_col, 1.6 / 6.0, tol=1e-6, label="rft (B,1) rewards")
    # threshold boundary: reward == threshold is kept, 0.999 is not
    logp_t = t([[-0.1, -0.1], [-5.0, -5.0], [-5.0, -5.0]])
    loss_t, n_t = m.rft_loss(logp_t, t([1.0, 0.999, 0.1]))
    if n_t != 1:
        raise AssertionError(f"expected n_kept=1 at threshold boundary, got {n_t}")
    expect_scalar(loss_t, 0.2 / 6.0, tol=1e-6, label="rft threshold boundary")
    # custom threshold
    loss_hi, n_hi = m.rft_loss(logp_t, t([1.0, 0.999, 0.1]), threshold=0.999)
    if n_hi != 2:
        raise AssertionError(f"expected n_kept=2 with threshold=0.999, got {n_hi}")
    expect_scalar(loss_hi, 10.2 / 6.0, tol=1e-5, label="rft custom threshold")


@check("rft_loss: mask, constant override, all-incorrect zero with grad, errors")
def test_rft_mask_and_errors(m) -> None:
    logp = t([[-0.2, -0.4], [-0.3, -0.3]])
    rewards = t([1.1, 1.1])
    mask = t([[1.0, 0.0], [1.0, 1.0]])
    loss, n_kept = m.rft_loss(logp, rewards, mask=mask)  # C = 2*2 = 4
    if n_kept != 2:
        raise AssertionError(f"expected n_kept=2, got {n_kept}")
    expect_scalar(loss, 0.8 / 4.0, tol=1e-6, label="rft mask")
    loss_c, _ = m.rft_loss(logp, rewards, mask=mask, normalization_constant=2)
    expect_scalar(loss_c, 0.8 / 2.0, tol=1e-6, label="rft constant override")
    # all incorrect -> zero loss, graph-connected zero gradient
    x = t([[-0.5, -0.2], [-0.1, -0.3]], requires_grad=True)
    loss_zero, n_zero = m.rft_loss(x, t([0.1, 0.1]))
    if n_zero != 0:
        raise AssertionError(f"expected n_kept=0, got {n_zero}")
    expect_scalar(loss_zero, 0.0, tol=1e-7, label="rft no kept")
    loss_zero.backward()
    if x.grad is None:
        raise AssertionError("rft_loss with no kept rollouts is not graph-connected")
    expect_close(x.grad, [[0.0, 0.0], [0.0, 0.0]], shape=(2, 2), tol=1e-7,
                 label="rft zero grad")
    # gradient from kept sequence only
    y = t([[-0.2, -0.4], [-1.0, -2.0], [-0.5, -0.5]], requires_grad=True)
    loss_g, _ = m.rft_loss(y, t([1.1, 0.1, 1.1]))
    loss_g.backward()
    if y.grad is None:
        raise AssertionError("no gradient for rft_loss")
    expect_close(y.grad, [[-1.0 / 6.0, -1.0 / 6.0], [0.0, 0.0], [-1.0 / 6.0, -1.0 / 6.0]],
                 shape=(3, 2), tol=1e-6, label="rft grad")
    expect_value_error(lambda: m.rft_loss(logp, rewards, normalization_constant=0),
                       "rft C=0")
    expect_value_error(lambda: m.rft_loss(logp, rewards, normalization_constant=-2),
                       "rft C<0")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def cmd_init(impl_path: str) -> int:
    if os.path.exists(impl_path):
        print(f"[SKIP] already exists, not overwriting: {impl_path}")
        return 0
    os.makedirs(os.path.dirname(impl_path), exist_ok=True)
    with open(impl_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(TEMPLATE)
    print(f"[OK] created closed-book template: {impl_path}")
    print("下一步（先闭卷写，再看参考；关闭 AI 自动补全）:")
    print("  1) 只按模板的签名与 docstring 实现各函数，不要使用 torch.nn / torch.optim / 参考模块")
    print("  2) python closed_book.py --check"
          + ("" if impl_path == DEFAULT_IMPL else f" --impl {impl_path}"))
    return 0


def cmd_check(impl_path: str) -> int:
    if not os.path.isfile(impl_path):
        print(f"[FAIL] closed-book impl not found: {impl_path}")
        print("如何开始:")
        print("  1) python closed_book.py --init     # 生成模板（不会覆盖已有文件）")
        print(f"  2) 按模板 docstring 闭卷实现: {impl_path}")
        print("  3) python closed_book.py --check    # AST 禁止项检查 + 隐藏测试")
        print("  也可以用 --impl PATH 指定实现文件；全部通过后写 closed_book_pass.json。")
        return 1
    try:
        with open(impl_path, "r", encoding="utf-8") as f:
            source = f.read()
    except OSError as exc:
        print(f"[FAIL] cannot read {impl_path}: {exc}")
        return 1

    t0 = time.perf_counter()
    try:
        problems = scan_source(source)
    except SyntaxError as exc:
        print(f"[FAIL] AST ban: syntax error at line {exc.lineno}: {exc.msg}")
        return 1
    if problems:
        print(f"[FAIL] AST ban: {len(problems)} banned import/usage found:")
        for p in problems:
            print(f"  - {p}")
        print("说明: 只允许纯 torch 张量运算和 math；禁止 torch.nn / torch.nn.functional /")
        print("torch.optim 以及本项目参考模块（losses / rl_variants / train / ...）。")
        return 1
    print("[PASS] AST ban (no torch.nn / torch.nn.functional / torch.optim / reference imports)")

    try:
        mod = types.ModuleType("closed_book_impl_checked")
        mod.__file__ = impl_path
        exec(compile(source, impl_path, "exec"), mod.__dict__)
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] import: {type(exc).__name__}: {exc}")
        return 1

    passed = 0
    failures: list[tuple[str, str]] = []
    for name, fn in CHECKS:
        try:
            fn(mod)
        except Exception as exc:  # noqa: BLE001
            detail = f"{type(exc).__name__}: {exc}"
            print(f"[FAIL] {name}: {detail}")
            failures.append((name, detail))
        else:
            passed += 1
            print(f"[PASS] {name}")

    total = 1 + len(CHECKS)
    passed_total = 1 + passed
    elapsed = time.perf_counter() - t0
    print(f"{passed_total}/{total} checks passed in {elapsed:.1f}s")
    if failures:
        print(f"closed-book check FAILED ({len(failures)} failing); "
              "closed_book_pass.json not written")
        return 1
    print("All checks PASS")
    payload = {
        "passed": True,
        "passed_count": passed_total,
        "total": total,
        "ast_ban": "pass",
        "time_s": round(elapsed, 2),
        "impl_path": impl_path,
        "checked_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    os.makedirs(os.path.dirname(PASS_JSON), exist_ok=True)
    with open(PASS_JSON, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"wrote {PASS_JSON}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Closed-book from-scratch check for P2 post-training losses.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--init", action="store_true",
                   help="write the implementation template (never overwrites)")
    g.add_argument("--check", action="store_true",
                   help="AST-ban forbidden imports + run hidden boundary tests")
    ap.add_argument("--impl", default=None,
                    help="implementation path (default: workspace/projects/p2_post_training_tiny/closed_book_impl.py)")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    impl_path = os.path.abspath(args.impl) if args.impl else DEFAULT_IMPL
    if args.init:
        return cmd_init(impl_path)
    return cmd_check(impl_path)


if __name__ == "__main__":
    sys.exit(main())

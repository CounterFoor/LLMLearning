"""Closed-book harness for P0 from-scratch components (CS336 A1 style).

学习规则：先闭卷写，再看参考实现；写的时候关闭 AI 自动补全。

用法（仓库根目录执行；也可先 cd 到本目录）：
    python learning_env/projects/p0_nanogpt_bridge/closed_book.py --init
    # 打开 workspace/projects/p0_nanogpt_bridge/closed_book_impl.py，
    # 补全 rmsnorm / swiglu / cross_entropy / cosine_lr / clip_grad_norm_ /
    # adamw_step / save_checkpoint / load_checkpoint 的函数体。
    python learning_env/projects/p0_nanogpt_bridge/closed_book.py --check

--init：
    从内嵌模板生成实现骨架（只有签名与 docstring，函数体 raise NotImplementedError），
    默认写到 workspace/projects/p0_nanogpt_bridge/closed_book_impl.py；
    已存在时绝不覆盖。可用 --impl PATH 改路径（测试/自定义位置）。

--check：
    1) 静态 AST（Abstract Syntax Tree，抽象语法树）检查：禁止 import/使用
       torch.nn、torch.nn.functional、torch.optim；只允许 torch 张量运算、math
       与 Python 标准库；torch.save / torch.load 用于 checkpoint 允许。
    2) 15 项隐藏边界测试 + 1 项 AST 检查，共 16 项检查（零向量、eps、非整除维度、极端 logits、调度端点、
       极小/极大梯度、解耦权重衰减、就地更新、checkpoint 往返等）。
       测试用独立的朴素公式/恒等式核对，容差按 float32。
    3) 逐行打印 [PASS]/[FAIL]，全过写
       workspace/projects/p0_nanogpt_bridge/closed_book_pass.json（附加「闭卷徽章」），
       退出码 0；任何一项失败或缺少实现文件退出码 1。

说明：模板字符串 STUB_TEMPLATE 里只有接口与 docstring，不含参考实现；
下面的校验函数是判分用独立朴素公式，先闭卷写完再读。
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import os
import sys
import tempfile
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DEFAULT_IMPL = os.path.join(REPO_ROOT, "workspace", "projects", "p0_nanogpt_bridge", "closed_book_impl.py")
DEFAULT_JSON = os.path.join(REPO_ROOT, "workspace", "projects", "p0_nanogpt_bridge", "closed_book_pass.json")

FORBIDDEN_PREFIXES = ("torch.nn", "torch.optim")
REQUIRED_FUNCS = (
    "rmsnorm",
    "swiglu",
    "cross_entropy",
    "cosine_lr",
    "clip_grad_norm_",
    "adamw_step",
    "save_checkpoint",
    "load_checkpoint",
)

# --------------------------------------------------------------------------- #
# Embedded stub template (interface + docstrings only; no reference impl)
# --------------------------------------------------------------------------- #
STUB_TEMPLATE = '''"""P0 闭卷实现（由 closed_book.py --init 生成）。

学习规则：先闭卷写（关闭 AI 自动补全），写完再运行：
    python learning_env/projects/p0_nanogpt_bridge/closed_book.py --check

约束：
- 只允许 torch 张量运算、math 与 Python 标准库；
- 禁止 import 或使用 torch.nn、torch.nn.functional、torch.optim（AST 检查）；
- torch.save / torch.load 可用于 checkpoint；
- 全部用 float32 计算；不要改动输入张量（除明确要求就地更新的函数）。

通过后得到附加「闭卷徽章」（写入 workspace/projects/p0_nanogpt_bridge/closed_book_pass.json），
不影响原有 L1-L4 里程碑。
"""
from __future__ import annotations

import math

import torch


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm（Root Mean Square Layer Normalization，均方根层归一化）。

    对 x 的最后一维做归一化，再逐元素乘可学习增益 weight：
        rms = sqrt(mean(x * x, dim=-1, keepdim=True) + eps)
        out = (x / rms) * weight

    参数：
        x: float32 张量，形状 (..., D)，支持 1 维、2 维、3 维及更高维。
        weight: float32 张量，形状 (D,)；与 x 的最后一维对齐并广播到前面的维度。
        eps: 数值稳定项，默认 1e-6。
    返回：
        新张量，形状/设备与 x 相同（float32），不修改 x 与 weight。
    注意：
        - 不减均值（区别于 LayerNorm）；
        - x 全 0 时输出全 0；eps 会改变 rms 的尺度，必须计入。
    """
    raise NotImplementedError


def swiglu(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    """SwiGLU（Swish-Gated Linear Unit，Swish 门控线性单元）前向。

    精确语义（无 bias，权重形状为 (out_dim, in_dim)，与 torch.nn.Linear 的 weight 布局一致）：
        gate   = x @ w_gate.T                     # (..., H)，H 不必等于 C
        up     = x @ w_up.T                       # (..., H)
        hidden = silu(gate) * up                  # silu(z) = z * sigmoid(z) = z / (1 + exp(-z))
        out    = hidden @ w_down.T                # (..., C)
    参数：
        x: float32 张量，形状 (..., C)（支持 1 维、2 维、3 维及更高维）。
        w_gate: float32 张量，形状 (H, C)。
        w_up:   float32 张量，形状 (H, C)。
        w_down: float32 张量，形状 (C, H)。
    返回：
        新张量，形状 (..., C)，float32，不修改输入。
    注意：
        - gate 分支与 up 分支不可交换（门控不对称）；
        - gate 可能取很大/很小的值，sigmoid 需数值稳定。
    """
    raise NotImplementedError


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """带数值稳定的平均交叉熵（CE，Cross-Entropy，交叉熵）。

    参数：
        logits: float32 张量，形状 (..., V)，最后一维是词表维；V 任意。
        targets: int64 张量，形状 (...)，与 logits 去掉最后一维后的形状一致，取值 0..V-1。
    返回：
        0 维标量 tensor（float32）：对**全部位置**取平均，
            L = -(1/N) * sum_i log softmax(logits_i)[targets_i]
        其中 N = targets.numel()。
    注意：
        - 必须对每个位置减去该行最大值（log-sum-exp 技巧），logits 含 ±1e4 时仍须有限；
        - 不要用 log(softmax(...)) 直接算（会下溢/上溢）；
        - 支持任意数量的前导维度（如 (N,V) 与 (B,T,V)）。
    """
    raise NotImplementedError


def cosine_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    """带线性 warmup 的余弦学习率调度（LR，Learning Rate，学习率）。

    参数（step 从 0 开始计数：第 1 次更新是 step=0）：
        step: 当前步编号（0-based，允许超出 total_steps）。
        total_steps: 总步数（>= 1）。
        warmup_steps: warmup 步数，要求 0 <= warmup_steps <= total_steps - 1。
        max_lr: 峰值学习率。
        min_lr: 最终学习率。
    精确规则（端点必须精确命中）：
        1) 若 warmup_steps > 0 且 step < warmup_steps：
               lr = max_lr * (step + 1) / warmup_steps
           （step=0 为 max_lr / warmup_steps；step=warmup_steps-1 恰为 max_lr）
        2) 否则若 step >= total_steps - 1：返回 min_lr
           （最后一步 step=total_steps-1 恰为 min_lr；之后越界也 clamp 为 min_lr）
        3) 否则（warmup 结束后的余弦段）：
               p = (step - warmup_steps) / max(1, total_steps - 1 - warmup_steps)
               p = min(1.0, max(0.0, p))
               lr = min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * p))
    边界：
        - warmup_steps = 0：step=0 走余弦 p=0 -> 恰为 max_lr；
        - total_steps = 1 且 warmup_steps = 0：step=0 是最后一步 -> 返回 min_lr。
    返回：
        Python float（测试用 float(...) 比较，允许返回 0 维 tensor）。
    """
    raise NotImplementedError


def clip_grad_norm_(params, max_norm: float) -> float:
    """按全局 L2 范数就地裁剪梯度（PyTorch / CS336 约定）。

    参数：
        params: 参数张量的可迭代对象（list / generator / 模型 parameters()）；
                每个元素是 torch.Tensor，梯度保存在 p.grad 中（p.grad 可能为 None）。
        max_norm: 允许的最大全局 L2 范数。
    计算：
        total = sqrt( sum_{p.grad 非 None} ||p.grad||_2^2 )   # 跨所有参数拼成一个全局 L2 范数
        若 total > max_norm：
            scale = max_norm / (total + 1e-6)                 # 1e-6 为数值稳定项
            对每个非 None 的 p.grad **原地**执行 p.grad.mul_(scale)（不替换张量对象）
        若 total <= max_norm：不修改任何梯度。
    返回：
        裁剪前的全局范数 total（Python float；测试用 float(...) 比较）。
    注意：
        - 是全局范数，不是逐个张量分别裁剪；
        - p.grad 为 None 的参数跳过；空列表/全 None 返回 0.0；
        - 必须就地修改 p.grad（保持张量对象与 storage 不变）。
    """
    raise NotImplementedError


def adamw_step(
    params,
    grads,
    m,
    v,
    step: int,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    weight_decay: float,
) -> None:
    """单步 AdamW（Adam with decoupled Weight decay，解耦权重衰减的 Adam）更新。

    参数（params / grads / m / v 是等长的平行序列，逐元素一一对应）：
        params: list[torch.Tensor]，参数 p，**原地更新**。
        grads:  list[torch.Tensor | None]，梯度 g；为 None 的条目整条跳过
                （对应的 p、m、v 都不变）。
        m: list[torch.Tensor]，一阶动量估计（beta1 的指数滑动平均），**原地更新**。
        v: list[torch.Tensor]，二阶动量估计（grad^2 的指数滑动平均），**原地更新**。
        step: int，1-based 步编号（第一次更新传 step=1，用于偏差修正）。
        lr: 学习率。
        betas: (beta1, beta2)，例如 (0.9, 0.95)。
        eps: 数值稳定项，加在 sqrt(v_hat) 外面（分母是 sqrt(v_hat) + eps）。
        weight_decay: 解耦权重衰减系数 lambda。
    精确公式（对每个 g 非 None 的条目；beta1, beta2 = betas）：
        m <- beta1 * m + (1 - beta1) * g
        v <- beta2 * v + (1 - beta2) * g * g
        m_hat = m / (1 - beta1 ** step)
        v_hat = v / (1 - beta2 ** step)
        p <- p - lr * ( m_hat / (sqrt(v_hat) + eps) + weight_decay * p )
    注意：
        - 权重衰减是**解耦**的：weight_decay * p 不进入 g、m、v，也不被 sqrt(v_hat) 自适应缩放；
          它使用更新前的 p；
        - 梯度 g 不修改；p / m / v 必须写回调用方传入的张量（原地更新，保持对象 identity）；
        - 返回 None。
    """
    raise NotImplementedError


def save_checkpoint(path, payload: dict) -> None:
    """把 payload 持久化到 path（用于 checkpoint 往返）。

    参数：
        path: str 或 os.PathLike（父目录由调用方保证存在）。
        payload: 任意 dict，可包含 torch.Tensor 与 Python 基本类型（str/int/float/bool/None/list/tuple/dict）。
    行为：
        用 torch.save 写盘（允许 torch.save / torch.load，不使用 torch.nn / torch.optim）。
    返回 None。
    """
    raise NotImplementedError


def load_checkpoint(path) -> dict:
    """读取 save_checkpoint 写出的 checkpoint。

    参数：
        path: str 或 os.PathLike。
    返回：
        与保存时等价的 dict；其中张量恢复到 CPU（map_location="cpu"），值/形状/dtype 保持一致。
    提示：
        torch >= 2.6 的 torch.load 默认 weights_only=True；payload 含非张量 Python 对象时
        通常写成 torch.load(path, map_location="cpu", weights_only=False)。
    """
    raise NotImplementedError
'''


# --------------------------------------------------------------------------- #
# Static AST check
# --------------------------------------------------------------------------- #
def _dotted_from_attribute(node: ast.Attribute) -> str | None:
    parts: list[str] = []
    cur: ast.AST = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return None


def ast_violations(path: str) -> list[tuple[int, str]]:
    """Return forbidden-import/usage violations; empty list means clean."""
    with open(path, encoding="utf-8") as f:
        source = f.read()
    tree = ast.parse(source, filename=path)
    aliases: dict[str, str] = {}
    found: list[tuple[int, str]] = []

    def is_forbidden(dotted: str) -> bool:
        return any(dotted == p or dotted.startswith(p + ".") for p in FORBIDDEN_PREFIXES)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                local = alias.asname or name.split(".")[0]
                if is_forbidden(name):
                    found.append((node.lineno, f"forbidden import: {name}"))
                elif name == "torch":
                    aliases[local] = "torch"
                elif alias.asname:
                    aliases[alias.asname] = name
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if is_forbidden(module):
                found.append((node.lineno, f"forbidden from-import: from {module} import ..."))
                continue
            for alias in node.names:
                if module == "torch" and alias.name in ("nn", "optim", "functional"):
                    found.append((node.lineno, f"forbidden from-import: from torch import {alias.name}"))
                    continue
                local = alias.asname or alias.name
                full = f"{module}.{alias.name}" if module else alias.name
                if module == "torch":
                    aliases[local] = full
                elif alias.asname:
                    aliases[alias.asname] = full
        elif isinstance(node, ast.Attribute):
            dotted = _dotted_from_attribute(node)
            if dotted:
                head, _, tail = dotted.partition(".")
                resolved = aliases.get(head, head)
                full = f"{resolved}.{tail}" if tail else resolved
                if is_forbidden(full):
                    found.append((node.lineno, f"forbidden usage: {dotted}"))
        elif isinstance(node, ast.Name):
            resolved = aliases.get(node.id)
            if resolved and is_forbidden(resolved):
                found.append((node.lineno, f"forbidden usage: {node.id} -> {resolved}"))
    # De-duplicate while keeping source order.
    seen: set[tuple[int, str]] = set()
    unique: list[tuple[int, str]] = []
    for item in sorted(found, key=lambda x: (x[0], x[1])):
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def load_impl(path: str):
    spec = importlib.util.spec_from_file_location("p0_closed_book_impl", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["p0_closed_book_impl"] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- #
# Independent naive reference helpers (float64 / Python loops; harness only)
# --------------------------------------------------------------------------- #
def _naive_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    D = x.shape[-1]
    rows = x.detach().to(torch.float64).reshape(-1, D).tolist()
    w = weight.detach().to(torch.float64).tolist()
    out_rows = []
    for row in rows:
        ms = sum(v * v for v in row) / D
        rms = math.sqrt(ms + float(eps))
        out_rows.append([v / rms * wi for v, wi in zip(row, w)])
    return torch.tensor(out_rows, dtype=torch.float64).reshape(x.shape)


def _silu(z: float) -> float:
    return z / (1.0 + math.exp(-z)) if z >= 0 else z * math.exp(z) / (1.0 + math.exp(z))


def _naive_swiglu(x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor, wd: torch.Tensor) -> torch.Tensor:
    C = x.shape[-1]
    H = wg.shape[0]
    flat = x.detach().to(torch.float64).reshape(-1, C).tolist()
    gate_w = wg.detach().to(torch.float64).tolist()
    up_w = wu.detach().to(torch.float64).tolist()
    down_w = wd.detach().to(torch.float64).tolist()
    out_rows = []
    for row in flat:
        hidden = []
        for h in range(H):
            g = sum(row[c] * gate_w[h][c] for c in range(C))
            u = sum(row[c] * up_w[h][c] for c in range(C))
            hidden.append(_silu(g) * u)
        out_rows.append([sum(hidden[h] * down_w[c][h] for h in range(H)) for c in range(C)])
    return torch.tensor(out_rows, dtype=torch.float64).reshape(x.shape)


def _naive_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    V = logits.shape[-1]
    rows = logits.detach().to(torch.float64).reshape(-1, V).tolist()
    tg = targets.detach().reshape(-1).tolist()
    total = 0.0
    for row, t in zip(rows, tg):
        mx = max(row)
        lse = mx + math.log(sum(math.exp(v - mx) for v in row))
        total += lse - row[int(t)]
    return total / max(1, len(rows))


def _cosine_lr_formula(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= total_steps - 1:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - 1 - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _naive_adamw(params, grads, m, v, step, lr, betas, eps, weight_decay):
    """Return expected (params, m, v) as float64 tensors after one step."""
    beta1, beta2 = betas
    new_params, new_m, new_v = [], [], []
    for p, g, mi, vi in zip(params, grads, m, v):
        p64 = p.detach().to(torch.float64).clone()
        m64 = mi.detach().to(torch.float64).clone()
        v64 = vi.detach().to(torch.float64).clone()
        if g is not None:
            g64 = g.detach().to(torch.float64)
            m64 = beta1 * m64 + (1.0 - beta1) * g64
            v64 = beta2 * v64 + (1.0 - beta2) * g64 * g64
            m_hat = m64 / (1.0 - beta1 ** step)
            v_hat = v64 / (1.0 - beta2 ** step)
            p64 = p64 - lr * (m_hat / (torch.sqrt(v_hat) + eps) + weight_decay * p64)
        new_params.append(p64)
        new_m.append(m64)
        new_v.append(v64)
    return new_params, new_m, new_v


def _assert_close(actual, expected, atol: float, rtol: float, label: str) -> float:
    a = torch.as_tensor(actual).detach().to(torch.float64)
    e = torch.as_tensor(expected).detach().to(torch.float64)
    assert a.shape == e.shape, f"{label}: shape {tuple(a.shape)} != {tuple(e.shape)}"
    assert torch.isfinite(a).all(), f"{label}: non-finite values in output"
    diff = (a - e).abs()
    max_err = float(diff.max()) if diff.numel() else 0.0
    if not torch.allclose(a, e, atol=atol, rtol=rtol):
        raise AssertionError(f"{label}: max|diff|={max_err:.3e} (atol={atol}, rtol={rtol})")
    return max_err


# --------------------------------------------------------------------------- #
# Hidden boundary tests
# --------------------------------------------------------------------------- #
def _test_interface(impl) -> str:
    missing = [name for name in REQUIRED_FUNCS if not callable(getattr(impl, name, None))]
    assert not missing, f"missing callables: {', '.join(missing)}"
    return f"{len(REQUIRED_FUNCS)}/{len(REQUIRED_FUNCS)} functions present"


def _test_rmsnorm_shapes(impl) -> str:
    torch.manual_seed(11)
    worst = 0.0
    for shape, D in [((7,), 7), ((2, 5, 5), 5), ((2, 3, 4, 7), 7)]:
        x = torch.randn(*shape, dtype=torch.float32)
        w = (1.0 + 0.5 * torch.randn(D, dtype=torch.float32))
        x_before = x.clone()
        out = impl.rmsnorm(x, w, eps=1e-6)
        assert isinstance(out, torch.Tensor), "rmsnorm must return a tensor"
        assert out.shape == x.shape and out.dtype == torch.float32, (out.shape, out.dtype)
        assert torch.equal(x, x_before), "rmsnorm must not modify x in place"
        worst = max(worst, _assert_close(out, _naive_rmsnorm(x, w, 1e-6), 2e-4, 2e-4, f"rmsnorm{shape}"))
    return f"4 shapes (incl. D=5,7), max|diff|={worst:.2e}"


def _test_rmsnorm_zero_eps_weight(impl) -> str:
    torch.manual_seed(12)
    D = 6
    w = torch.randn(D, dtype=torch.float32).abs() + 0.5
    zeros = torch.zeros(2, D, dtype=torch.float32)
    out_zero = impl.rmsnorm(zeros, w, eps=1e-6)
    assert float(out_zero.abs().max()) == 0.0, "rmsnorm(0) must be 0"
    assert torch.isfinite(out_zero).all()

    # eps must matter for tiny inputs
    x_tiny = torch.full((3, D), 1e-4, dtype=torch.float32) * torch.tensor(
        [[1.0, -2.0, 0.5, 3.0, -1.0, 0.25]] * 3, dtype=torch.float32
    )
    out_eps_small = impl.rmsnorm(x_tiny, w, eps=1e-6)
    out_eps_big = impl.rmsnorm(x_tiny, w, eps=1.0)
    _assert_close(out_eps_small, _naive_rmsnorm(x_tiny, w, 1e-6), 2e-4, 2e-4, "rmsnorm eps=1e-6")
    _assert_close(out_eps_big, _naive_rmsnorm(x_tiny, w, 1.0), 5e-5, 5e-4, "rmsnorm eps=1.0")
    assert float((out_eps_small - out_eps_big).abs().max()) > 0.1, "eps was ignored"

    # linearity in weight
    x = torch.randn(2, 4, D, dtype=torch.float32)
    out_w = impl.rmsnorm(x, w, eps=1e-6)
    out_2w = impl.rmsnorm(x, 2.0 * w, eps=1e-6)
    _assert_close(out_2w, 2.0 * out_w, 2e-4, 2e-4, "rmsnorm weight scaling")

    # RMS property: weight=1 -> sqrt(mean(out^2)) == 1 up to eps
    out_unit = impl.rmsnorm(x, torch.ones(D, dtype=torch.float32), eps=1e-6)
    rms = torch.sqrt((out_unit * out_unit).mean(dim=-1))
    assert float((rms - 1.0).abs().max()) < 2e-3, f"RMS property violated: {rms}"
    return "zero -> 0; eps sensitivity; weight linearity; RMS ~= 1"


def _test_swiglu_naive(impl) -> str:
    torch.manual_seed(21)
    worst = 0.0
    for shape, C, H in [((5,), 5, 8), ((2, 3, 5), 5, 8), ((2, 4, 12), 12, 7)]:
        x = torch.randn(*shape, dtype=torch.float32)
        wg = torch.randn(H, C, dtype=torch.float32) * 0.5
        wu = torch.randn(H, C, dtype=torch.float32) * 0.5
        wd = torch.randn(C, H, dtype=torch.float32) * 0.5
        x_before = x.clone()
        out = impl.swiglu(x, wg, wu, wd)
        assert isinstance(out, torch.Tensor), "swiglu must return a tensor"
        assert out.shape == x.shape and out.dtype == torch.float32, (out.shape, out.dtype)
        assert torch.equal(x, x_before), "swiglu must not modify x in place"
        worst = max(worst, _assert_close(out, _naive_swiglu(x, wg, wu, wd), 3e-4, 3e-4, f"swiglu{shape}"))
    return f"3 shapes (rectangular C!=H), max|diff|={worst:.2e}"


def _test_swiglu_properties(impl) -> str:
    torch.manual_seed(22)
    C, H = 6, 4
    wg = torch.randn(H, C, dtype=torch.float32)
    wu = torch.randn(H, C, dtype=torch.float32)
    wd = torch.randn(C, H, dtype=torch.float32)
    zeros = torch.zeros(2, C, dtype=torch.float32)
    assert float(impl.swiglu(zeros, wg, wu, wd).abs().max()) == 0.0, "swiglu(0) must be 0"
    x = torch.randn(3, C, dtype=torch.float32)
    out = impl.swiglu(x, wg, wu, wd)
    swapped = impl.swiglu(x, wu, wg, wd)
    assert float((out - swapped).abs().max()) > 1e-3, "gate and up branches must be asymmetric"

    # saturating gates must stay finite and match naive math
    w_big_gate = torch.full((H, C), 10.0, dtype=torch.float32)
    w_big_up = torch.full((H, C), 0.5, dtype=torch.float32)
    w_big_down = torch.full((C, H), 0.25, dtype=torch.float32)
    xs = torch.tensor([[1.0, -1.0, 2.0, 0.0, 0.5, -0.5]] * 2, dtype=torch.float32)
    out_sat = impl.swiglu(xs, w_big_gate, w_big_up, w_big_down)
    assert torch.isfinite(out_sat).all(), "swiglu overflowed on large gate pre-activations"
    _assert_close(out_sat, _naive_swiglu(xs, w_big_gate, w_big_up, w_big_down), 5e-3, 2e-3, "swiglu saturated")
    return "zero -> 0; gate/up asymmetry; saturated gates finite"


def _test_cross_entropy_naive(impl) -> str:
    torch.manual_seed(31)
    worst = 0.0
    for lead, V in [((4,), 7), ((2, 3), 5), ((1,), 2)]:
        logits = torch.randn(*lead, V, dtype=torch.float32) * 2.0
        targets = torch.randint(0, V, lead, dtype=torch.long)
        out = impl.cross_entropy(logits, targets)
        val = float(out)
        exp = _naive_cross_entropy(logits, targets)
        err = abs(val - exp)
        assert err <= 2e-5, f"cross_entropy{lead + (V,)}: {val:.7f} vs naive {exp:.7f} (diff {err:.2e})"
        worst = max(worst, err)
    # uniform logits -> ln(V)
    uni = torch.zeros(3, 4, 9, dtype=torch.float32)
    tg = torch.randint(0, 9, (3, 4), dtype=torch.long)
    got = float(impl.cross_entropy(uni, tg))
    assert abs(got - math.log(9)) < 1e-5, f"uniform logits loss {got} != ln(9)"
    return f"3 shapes + uniform ln(V), max err={worst:.1e}"


def _test_cross_entropy_extreme(impl) -> str:
    logits = torch.tensor(
        [
            [1e4, 0.0, -1e4],
            [-1e4, 1e4, 0.0],
            [1000.0, 1001.0, 1002.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    targets = torch.tensor([0, 1, 2, 1], dtype=torch.long)
    out = impl.cross_entropy(logits, targets)
    val = float(out)
    assert math.isfinite(val), f"cross_entropy returned non-finite {val}"
    exp = _naive_cross_entropy(logits, targets)
    assert abs(val - exp) <= 1e-2 + 1e-4 * abs(exp), f"extreme logits: {val} vs naive {exp}"

    # shift invariance (moderate scale) and stability at ±1e3
    torch.manual_seed(32)
    lg = torch.randn(2, 3, 6, dtype=torch.float32) * 2.0
    tg = torch.randint(0, 6, (2, 3), dtype=torch.long)
    base = float(impl.cross_entropy(lg, tg))
    shifted = float(impl.cross_entropy(lg + 123.5, tg))
    assert abs(base - shifted) < 2e-4, f"shift invariance broken: {base} vs {shifted}"
    big = lg * 500.0  # ±~1000
    big_val = float(impl.cross_entropy(big, tg))
    assert math.isfinite(big_val)
    assert abs(big_val - _naive_cross_entropy(big, tg)) <= 1e-2 + 2e-4 * abs(big_val)
    return f"±1e4 finite ({val:.1f}); shift-invariant; ±1e3 matches"


def _test_cosine_formula(impl) -> str:
    total, warmup, max_lr, min_lr = 101, 10, 1e-3, 1e-4
    samples = [0, 1, 5, 9, 10, 11, 32, 55, 78, 99, 100, 250]
    worst = 0.0
    for step in samples:
        got = float(impl.cosine_lr(step, total, warmup, max_lr, min_lr))
        exp = _cosine_lr_formula(step, total, warmup, max_lr, min_lr)
        assert math.isclose(got, exp, rel_tol=1e-5, abs_tol=1e-9), (
            f"cosine_lr(step={step}): {got} != {exp}"
        )
        worst = max(worst, abs(got - exp))
    # exact endpoints
    assert math.isclose(float(impl.cosine_lr(0, total, warmup, max_lr, min_lr)), max_lr / warmup, rel_tol=1e-5)
    assert math.isclose(float(impl.cosine_lr(warmup - 1, total, warmup, max_lr, min_lr)), max_lr, rel_tol=1e-6)
    assert math.isclose(float(impl.cosine_lr(10, total, warmup, max_lr, min_lr)), max_lr, rel_tol=1e-6)
    # midpoint of cosine span (steps 10..100, span 90 -> p=0.5 at step 55)
    mid = min_lr + 0.5 * (max_lr - min_lr)
    assert math.isclose(float(impl.cosine_lr(55, total, warmup, max_lr, min_lr)), mid, rel_tol=1e-5)
    assert math.isclose(float(impl.cosine_lr(100, total, warmup, max_lr, min_lr)), min_lr, rel_tol=1e-6)
    assert math.isclose(float(impl.cosine_lr(250, total, warmup, max_lr, min_lr)), min_lr, rel_tol=1e-6)
    # monotonicity: warmup nondecreasing, decay nonincreasing
    warm_vals = [float(impl.cosine_lr(s, total, warmup, max_lr, min_lr)) for s in range(warmup)]
    assert all(b >= a - 1e-12 for a, b in zip(warm_vals, warm_vals[1:])), "warmup must be nondecreasing"
    dec_vals = [float(impl.cosine_lr(s, total, warmup, max_lr, min_lr)) for s in range(warmup, total)]
    assert all(b <= a + 1e-12 for a, b in zip(dec_vals, dec_vals[1:])), "cosine tail must be nonincreasing"
    return f"endpoints max/warm, max, min; midpoint; monotone; max err={worst:.1e}"


def _test_cosine_edges(impl) -> str:
    # warmup = 0: step 0 == max_lr, last == min_lr
    assert math.isclose(float(impl.cosine_lr(0, 50, 0, 1e-3, 1e-4)), 1e-3, rel_tol=1e-6)
    assert math.isclose(float(impl.cosine_lr(49, 50, 0, 1e-3, 1e-4)), 1e-4, rel_tol=1e-6)
    assert math.isclose(float(impl.cosine_lr(80, 50, 0, 1e-3, 1e-4)), 1e-4, rel_tol=1e-6)
    vals = [float(impl.cosine_lr(s, 50, 0, 1e-3, 1e-4)) for s in range(50)]
    assert all(b <= a + 1e-12 for a, b in zip(vals, vals[1:])), "warmup=0 schedule must be nonincreasing"
    # single-step run: step 0 is the last step -> min_lr
    assert math.isclose(float(impl.cosine_lr(0, 1, 0, 1e-3, 1e-4)), 1e-4, rel_tol=1e-6)
    # warmup covers everything except the final step
    assert math.isclose(float(impl.cosine_lr(8, 10, 9, 1e-3, 1e-4)), 1e-3, rel_tol=1e-6)
    assert math.isclose(float(impl.cosine_lr(9, 10, 9, 1e-3, 1e-4)), 1e-4, rel_tol=1e-6)
    return "warmup=0, total_steps=1, warmup=total_steps-1"


def _test_clip_basic(impl) -> str:
    p1 = torch.zeros(4, requires_grad=True)
    p2 = torch.zeros(2, 3, requires_grad=True)
    p1.grad = torch.tensor([1.5, -2.0, 0.0, 0.5], dtype=torch.float32)
    p2.grad = torch.tensor([[2.0, 0.0, -1.0], [0.5, 0.25, -0.25]], dtype=torch.float32)
    g1_ref, g2_ref = p1.grad, p2.grad
    g1_before, g2_before = p1.grad.clone(), p2.grad.clone()
    naive_total = math.sqrt(sum(float(v) ** 2 for v in g1_before.reshape(-1).tolist() + g2_before.reshape(-1).tolist()))

    # below max_norm: unchanged, returns exact pre-clip norm
    ret = float(impl.clip_grad_norm_([p1, p2], 10.0))
    assert math.isclose(ret, naive_total, rel_tol=1e-4, abs_tol=1e-5), (ret, naive_total)
    assert torch.equal(p1.grad, g1_before) and torch.equal(p2.grad, g2_before), "grads changed below max_norm"

    # above max_norm: scaled in place, returns pre-clip norm
    ret2 = float(impl.clip_grad_norm_([p1, p2], 1.0))
    assert math.isclose(ret2, naive_total, rel_tol=1e-4, abs_tol=1e-5), (ret2, naive_total)
    assert p1.grad is g1_ref and p2.grad is g2_ref, "clip_grad_norm_ must modify p.grad in place"
    scale = 1.0 / (naive_total + 1e-6)
    _assert_close(p1.grad, g1_before.double() * scale, 1e-5, 1e-4, "clip p1")
    _assert_close(p2.grad, g2_before.double() * scale, 1e-5, 1e-4, "clip p2")
    new_total = math.sqrt(sum(float(v) ** 2 for v in p1.grad.reshape(-1).tolist() + p2.grad.reshape(-1).tolist()))
    assert abs(new_total - 1.0) < 1e-3, f"clipped norm {new_total} != 1.0"
    return f"total={naive_total:.3f} unchanged below; scaled to {new_total:.4f} above (in place)"


def _test_clip_edges(impl) -> str:
    assert float(impl.clip_grad_norm_([], 1.0)) == 0.0
    a = torch.zeros(3, requires_grad=True)
    b = torch.zeros(2, requires_grad=True)
    a.grad = None
    b.grad = torch.tensor([3.0, 4.0], dtype=torch.float32)
    ret = float(impl.clip_grad_norm_([a, b], 10.0))
    assert a.grad is None, "None grad must stay None"
    assert math.isclose(ret, 5.0, rel_tol=1e-5), ret
    assert torch.equal(b.grad, torch.tensor([3.0, 4.0])), "below-threshold grad changed"
    # zero grads
    z = torch.zeros(2, requires_grad=True)
    z.grad = torch.zeros(2)
    assert float(impl.clip_grad_norm_([z], 1.0)) == 0.0
    # global (not per-tensor) clipping: [3] and [4] -> both scaled by 1/5, not each clipped separately
    t1 = torch.zeros(1, requires_grad=True)
    t2 = torch.zeros(1, requires_grad=True)
    t1.grad = torch.tensor([3.0])
    t2.grad = torch.tensor([4.0])
    ret = float(impl.clip_grad_norm_([t1, t2], 1.0))
    assert math.isclose(ret, 5.0, rel_tol=1e-4), ret
    _assert_close(t1.grad, torch.tensor([3.0 / 5.0]), 1e-5, 1e-4, "global clip t1")
    _assert_close(t2.grad, torch.tensor([4.0 / 5.0]), 1e-5, 1e-4, "global clip t2")
    # extreme magnitudes: huge + tiny together must not overflow/underflow to inf/NaN
    h = torch.zeros(1, requires_grad=True)
    l = torch.zeros(1, requires_grad=True)
    h.grad = torch.tensor([1e10], dtype=torch.float32)
    l.grad = torch.tensor([1e-10], dtype=torch.float32)
    ret = float(impl.clip_grad_norm_([h, l], 2.0))
    assert math.isfinite(ret) and abs(ret - 1e10) <= 1e-3 * 1e10, ret
    assert float(h.grad.abs()) <= 2.0 + 1e-3 and float(l.grad.abs()) <= 2.0
    assert torch.isfinite(h.grad).all() and torch.isfinite(l.grad).all()
    norm_after = math.sqrt(float(h.grad) ** 2 + float(l.grad) ** 2)
    assert abs(norm_after - 2.0) < 1e-2, f"norm after extreme clip {norm_after}"
    # tiny grads below threshold stay untouched
    s = torch.zeros(2, requires_grad=True)
    s.grad = torch.tensor([1e-12, -2e-12], dtype=torch.float32)
    s_before = s.grad.clone()
    ret = float(impl.clip_grad_norm_([s], 1.0))
    assert math.isfinite(ret) and ret < 1e-9
    assert torch.equal(s.grad, s_before), "tiny grads should not be modified"
    return "empty/None/zero; global scaling; 1e10+1e-10 finite; tiny below threshold"


def _test_adamw_first_step(impl) -> str:
    torch.manual_seed(41)
    params = [torch.tensor([1.0, -2.0, 0.5], dtype=torch.float32), torch.randn(2, 2, dtype=torch.float32)]
    grads = [torch.tensor([0.5, -0.25, 0.0], dtype=torch.float32), torch.randn(2, 2, dtype=torch.float32)]
    m = [torch.zeros_like(p) for p in params]
    v = [torch.zeros_like(p) for p in params]
    exp_p, exp_m, exp_v = _naive_adamw(params, grads, m, v, step=1, lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    ret = impl.adamw_step(params, grads, m, v, step=1, lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    assert ret is None, "adamw_step should return None"
    for i in range(2):
        _assert_close(params[i], exp_p[i], 1e-5, 1e-4, f"adamw first-step p{i}")
        _assert_close(m[i], exp_m[i], 1e-6, 1e-4, f"adamw first-step m{i}")
        _assert_close(v[i], exp_v[i], 1e-6, 1e-4, f"adamw first-step v{i}")

    # decoupled weight decay with zero gradient: p <- p * (1 - lr * wd), independent of eps/adaptive scale.
    p = [torch.tensor([2.0, -4.0], dtype=torch.float32)]
    g = [torch.zeros(2, dtype=torch.float32)]
    m_wd = [torch.zeros(2, dtype=torch.float32)]
    v_wd = [torch.zeros(2, dtype=torch.float32)]
    impl.adamw_step(p, g, m_wd, v_wd, step=3, lr=0.1, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.5)
    expected = torch.tensor([2.0 * (1 - 0.1 * 0.5), -4.0 * (1 - 0.1 * 0.5)], dtype=torch.float32)
    _assert_close(p[0], expected, 1e-5, 1e-4, "decoupled weight decay")
    assert torch.equal(m_wd[0], torch.zeros(2)) and torch.equal(v_wd[0], torch.zeros(2)), "zero grad must keep m/v zero"
    return "first step bias-corrected formula; zero-grad decoupled decay p*(1-lr*wd)"


def _test_adamw_multistep(impl) -> str:
    torch.manual_seed(42)
    p0 = [torch.randn(3, dtype=torch.float32), torch.randn(2, 2, dtype=torch.float32)]
    params = [x.clone() for x in p0]
    m = [torch.zeros_like(x) for x in p0]
    v = [torch.zeros_like(x) for x in p0]
    m_ref = [torch.zeros_like(x, dtype=torch.float64) for x in p0]
    v_ref = [torch.zeros_like(x, dtype=torch.float64) for x in p0]
    p_ref = [x.double() for x in p0]
    lr, betas, eps, wd = 3e-3, (0.9, 0.95), 1e-8, 0.05
    grad_seq = []
    for step in range(1, 5):
        grads = [torch.randn_like(x) * (0.5 if step == 1 else 1.5) for x in p0]
        grad_seq.append(grads)
        impl.adamw_step(params, grads, m, v, step, lr, betas, eps, wd)
        # advance independent naive reference from the same grads
        beta1, beta2 = betas
        for i in range(len(p0)):
            g64 = grads[i].double()
            m_ref[i] = beta1 * m_ref[i] + (1 - beta1) * g64
            v_ref[i] = beta2 * v_ref[i] + (1 - beta2) * g64 * g64
            m_hat = m_ref[i] / (1 - beta1 ** step)
            v_hat = v_ref[i] / (1 - beta2 ** step)
            p_ref[i] = p_ref[i] - lr * (m_hat / (torch.sqrt(v_hat) + eps) + wd * p_ref[i])
        for i in range(len(p0)):
            _assert_close(params[i], p_ref[i], 2e-5, 2e-4, f"adamw p{i} step{step}")
            _assert_close(m[i], m_ref[i], 2e-5, 2e-4, f"adamw m{i} step{step}")
            _assert_close(v[i], v_ref[i], 2e-5, 2e-4, f"adamw v{i} step{step}")
    # eps must regularize tiny gradients: g=1e-12, lr=1, eps=1e-8 -> update ~ lr*g/(|g|+eps)
    p_t = [torch.zeros(1, dtype=torch.float32)]
    g_t = [torch.full((1,), 1e-12, dtype=torch.float32)]
    m_t = [torch.zeros(1, dtype=torch.float32)]
    v_t = [torch.zeros(1, dtype=torch.float32)]
    impl.adamw_step(p_t, g_t, m_t, v_t, step=1, lr=1.0, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    exp_t = -1e-12 / (1e-12 + 1e-8)
    assert abs(float(p_t[0]) - exp_t) <= 1e-6 * max(1.0, abs(exp_t)), (float(p_t[0]), exp_t)
    return "4 steps x 2 tensors match naive (p/m/v); tiny-grad eps case"


def _test_adamw_skip_inplace(impl) -> str:
    p = [torch.tensor([1.0, 2.0]), torch.tensor([3.0], dtype=torch.float32)]
    g = [torch.tensor([0.5, -0.5]), None]
    m = [torch.zeros(2), torch.zeros(1)]
    v = [torch.zeros(2), torch.zeros(1)]
    p_refs, m_refs, v_refs = list(p), list(m), list(v)
    p1_before, m1_before, v1_before = p[1].clone(), m[1].clone(), v[1].clone()
    p0_storage = p[0].data_ptr()
    impl.adamw_step(p, g, m, v, step=1, lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    assert p[0] is p_refs[0] and m[0] is m_refs[0] and v[0] is v_refs[0], "adamw must update tensors in place"
    assert p[0].data_ptr() == p0_storage, "parameter storage changed"
    assert not torch.equal(p[0], torch.tensor([1.0, 2.0])), "p0 was not updated"
    assert torch.equal(p[1], p1_before) and torch.equal(m[1], m1_before) and torch.equal(v[1], v1_before), (
        "None grad entry must be skipped entirely"
    )
    # gradients are not modified
    g_before = g[0].clone()
    p2 = [p[0].clone()]
    m2 = [m[0].clone()]
    v2 = [v[0].clone()]
    impl.adamw_step(p2, [g[0]], m2, v2, step=2, lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    assert torch.equal(g[0], g_before), "adamw_step must not modify grads"
    return "None grad skipped; p/m/v updated in place; grads untouched"


def _test_checkpoint(impl) -> str:
    with tempfile.TemporaryDirectory(prefix="p0_closed_book_") as tmp:
        payload = {
            "model": torch.randn(3, 4, dtype=torch.float32),
            "step": 7,
            "name": "p0",
            "ok": True,
            "none": None,
            "nested": {
                "w": torch.arange(5, dtype=torch.int64),
                "empty": torch.zeros(0, dtype=torch.float32),
            },
            "items": [1.5, "x", torch.tensor([1.0, 2.0])],
            "pair": (1, 2),
        }
        path = os.path.join(tmp, "ckpt.pt")
        ret = impl.save_checkpoint(path, payload)
        assert ret is None, "save_checkpoint should return None"
        assert os.path.exists(path) and os.path.getsize(path) > 0, "checkpoint file was not written"
        loaded = impl.load_checkpoint(path)
        assert isinstance(loaded, dict), f"load_checkpoint returned {type(loaded)}"
        assert set(loaded.keys()) == set(payload.keys()), "checkpoint keys changed"
        assert loaded["step"] == 7 and loaded["name"] == "p0" and loaded["ok"] is True and loaded["none"] is None
        assert loaded["pair"] == (1, 2)
        t = loaded["model"]
        assert t.device.type == "cpu" and t.dtype == torch.float32 and torch.equal(t, payload["model"])
        assert torch.equal(loaded["nested"]["w"], payload["nested"]["w"])
        assert loaded["nested"]["w"].dtype == torch.int64
        assert loaded["nested"]["empty"].shape == (0,)
        assert loaded["items"][0] == 1.5 and loaded["items"][1] == "x"
        assert torch.equal(loaded["items"][2], payload["items"][2])

        # accepts pathlib.Path and overwrites an existing checkpoint
        path2 = os.path.join(tmp, "ckpt2.pt")
        impl.save_checkpoint(path2, {"step": 1, "t": torch.ones(2)})
        impl.save_checkpoint(path2, {"step": 2, "t": torch.full((2,), 3.0)})
        loaded2 = impl.load_checkpoint(path2)
        assert loaded2["step"] == 2 and torch.equal(loaded2["t"], torch.full((2,), 3.0))
        try:
            from pathlib import Path

            path3 = Path(tmp) / "ckpt3.pt"
            impl.save_checkpoint(path3, {"step": 3})
            assert impl.load_checkpoint(path3)["step"] == 3
        except (TypeError, AttributeError) as exc:
            raise AssertionError(f"save/load should accept os.PathLike (pathlib.Path): {exc}") from None
    return "nested payload roundtrip (tensors/primitives), overwrite, pathlib.Path"


TEST_SPECS = [
    ("interface: 8 required functions callable", _test_interface),
    ("rmsnorm: shapes (1D/3D/4D, D=5,7) match naive", _test_rmsnorm_shapes),
    ("rmsnorm: zero vector, eps sensitivity, weight linearity, RMS~1", _test_rmsnorm_zero_eps_weight),
    ("swiglu: rectangular C!=H shapes match naive", _test_swiglu_naive),
    ("swiglu: zero, gate/up asymmetry, saturated gates", _test_swiglu_properties),
    ("cross_entropy: matches naive loop on 2D/3D + uniform ln(V)", _test_cross_entropy_naive),
    ("cross_entropy: extreme logits (±1e4), shift invariance, finite", _test_cross_entropy_extreme),
    ("cosine_lr: formula, exact endpoints, midpoint, monotonicity", _test_cosine_formula),
    ("cosine_lr: warmup=0, total_steps=1, warmup=total_steps-1 edges", _test_cosine_edges),
    ("clip_grad_norm_: below unchanged, above scaled in place, returns pre-norm", _test_clip_basic),
    ("clip_grad_norm_: empty/None/zero, global norm, 1e10+1e-10 extremes", _test_clip_edges),
    ("adamw_step: first-step formula + decoupled weight decay (zero grad)", _test_adamw_first_step),
    ("adamw_step: 4 steps x 2 tensors match naive (p/m/v) + tiny-grad eps", _test_adamw_multistep),
    ("adamw_step: None grad skipped, in-place p/m/v, grads untouched", _test_adamw_skip_inplace),
    ("save_checkpoint/load_checkpoint: nested roundtrip, overwrite, Path", _test_checkpoint),
]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def cmd_init(target: str) -> int:
    if os.path.exists(target):
        print(f"[SKIP] 已存在，未覆盖: {target}")
        print("      要重新生成可先自行备份并删除该文件，再运行 --init。")
        return 0
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    with open(target, "w", encoding="utf-8") as f:
        f.write(STUB_TEMPLATE)
    print(f"[OK] 已生成闭卷实现骨架: {target}")
    print("下一步：")
    print("  1) 先闭卷写（关闭 AI 自动补全），只改函数体，不要 import torch.nn / torch.nn.functional / torch.optim；")
    print("  2) 完成后运行: python learning_env/projects/p0_nanogpt_bridge/closed_book.py --check")
    print("  3) 全过得附加「闭卷徽章」，写入 workspace/projects/p0_nanogpt_bridge/closed_book_pass.json。")
    return 0


def _write_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def cmd_check(impl_path: str, json_path: str) -> int:
    t0 = time.time()
    if not os.path.exists(impl_path):
        print(f"[ERROR] 找不到实现文件: {impl_path}")
        print("用法：")
        print("  1) python learning_env/projects/p0_nanogpt_bridge/closed_book.py --init")
        print(f"  2) 打开并补全 {impl_path}（只写函数体）")
        print("  3) python learning_env/projects/p0_nanogpt_bridge/closed_book.py --check")
        print("规则：先闭卷写（关闭 AI 自动补全），再看参考实现；禁止 torch.nn / torch.nn.functional / torch.optim。")
        return 1

    print(f"P0 closed-book check | impl={impl_path}")
    print("规则：只允许 torch 张量运算、math、标准库；禁止 torch.nn / torch.nn.functional / torch.optim。")
    results: list[dict] = []
    fails: list[str] = []

    # 1) static AST gate
    try:
        violations = ast_violations(impl_path)
    except SyntaxError as exc:
        print(f"  [FAIL] AST check: 语法错误 {exc}")
        payload = {
            "passed": False,
            "checks_passed": 0,
            "checks_total": len(TEST_SPECS) + 1,
            "impl": impl_path,
            "wall_time_s": round(time.time() - t0, 3),
            "results": [{"name": "AST check (no torch.nn / torch.nn.functional / torch.optim)", "passed": False,
                         "detail": f"SyntaxError: {exc}"}],
        }
        _write_json(json_path, payload)
        print(f"\n0/{len(TEST_SPECS) + 1} PASS；未通过 AST 检查。")
        return 1

    ast_name = "AST check: no torch.nn / torch.nn.functional / torch.optim"
    if violations:
        for lineno, msg in violations:
            print(f"  [FAIL] {ast_name}: line {lineno}: {msg}")
        results.append({"name": ast_name, "passed": False, "detail": "; ".join(f"line {l}: {m}" for l, m in violations)})
        print(f"\n0/{len(TEST_SPECS) + 1} PASS；先删掉被禁用的 import/调用，再运行 --check。")
        payload = {
            "passed": False,
            "checks_passed": 0,
            "checks_total": len(TEST_SPECS) + 1,
            "impl": impl_path,
            "wall_time_s": round(time.time() - t0, 3),
            "results": results,
        }
        _write_json(json_path, payload)
        return 1
    print(f"  [PASS] {ast_name} (clean)")
    results.append({"name": ast_name, "passed": True, "detail": "clean"})

    # 2) import + behavioral tests
    try:
        impl = load_impl(impl_path)
    except Exception as exc:  # noqa: BLE001
        print(f"  [FAIL] import implementation: {type(exc).__name__}: {exc}")
        results.append({"name": "import implementation", "passed": False, "detail": f"{type(exc).__name__}: {exc}"})
        _write_json(json_path, {
            "passed": False,
            "checks_passed": 0,
            "checks_total": len(TEST_SPECS) + 1,
            "impl": impl_path,
            "wall_time_s": round(time.time() - t0, 3),
            "results": results,
        })
        print(f"\n0/{len(TEST_SPECS) + 1} PASS；导入失败，先修语法/顶层错误。")
        return 1

    passed_tests = 0
    for name, fn in TEST_SPECS:
        try:
            detail = fn(impl)
            print(f"  [PASS] {name}" + (f" ({detail})" if detail else ""))
            results.append({"name": name, "passed": True, "detail": detail or ""})
            passed_tests += 1
        except NotImplementedError as exc:
            msg = f"NotImplementedError: {exc or '函数体尚未实现'}"
            print(f"  [FAIL] {name}: {msg}")
            results.append({"name": name, "passed": False, "detail": msg})
            fails.append(name)
        except Exception as exc:  # noqa: BLE001
            msg = f"{type(exc).__name__}: {exc}"
            print(f"  [FAIL] {name}: {msg}")
            results.append({"name": name, "passed": False, "detail": msg})
            fails.append(name)

    total = len(TEST_SPECS) + 1
    passed = not fails
    elapsed = time.time() - t0
    payload = {
        "passed": passed,
        "checks_passed": passed_tests + 1,
        "checks_total": total,
        "impl": impl_path,
        "wall_time_s": round(elapsed, 3),
        "badge": "closed-book",
        "results": results,
    }
    try:
        _write_json(json_path, payload)
    except OSError as exc:
        print(f"  [WARN] 无法写入 {json_path}: {exc}")

    if fails:
        print(f"\n{passed_tests + 1}/{total} PASS，{len(fails)} 项 FAIL（{elapsed:.2f}s）。")
        print(f"修好后重跑 --check；失败详情已写入 {json_path}。")
        return 1
    print(f"\nAll checks PASS ({total}/{total}, {elapsed:.2f}s)")
    print(f"[BADGE] 闭卷徽章已获得：{json_path}")
    print("附加徽章独立于 L1-L4，不影响原里程碑计分板。下一步可试 bpe_lab.py --init、challenge.py 与 QUESTIONS.md。")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="P0 closed-book harness (from-scratch components, no torch.nn/torch.optim)")
    ap.add_argument("--init", action="store_true", help="create the stub implementation (never overwrites)")
    ap.add_argument("--check", action="store_true", help="run AST gate + hidden boundary tests")
    ap.add_argument("--impl", default=None,
                    help="implementation path (default: workspace/projects/p0_nanogpt_bridge/closed_book_impl.py; "
                         "also used as target for --init)")
    ap.add_argument("--json", default=None,
                    help="where --check writes the pass JSON (default: workspace/projects/p0_nanogpt_bridge/closed_book_pass.json)")
    args = ap.parse_args(argv)

    impl_path = os.path.abspath(args.impl) if args.impl else DEFAULT_IMPL
    json_path = os.path.abspath(args.json) if args.json else DEFAULT_JSON

    if args.init and args.check:
        rc = cmd_init(impl_path)
        if os.path.exists(impl_path):
            return cmd_check(impl_path, json_path)
        return rc
    if args.init:
        return cmd_init(impl_path)
    if args.check:
        return cmd_check(impl_path, json_path)

    ap.print_help()
    print("\n快速开始：")
    print("  python learning_env/projects/p0_nanogpt_bridge/closed_book.py --init")
    print("  # 闭卷补全 closed_book_impl.py 后：")
    print("  python learning_env/projects/p0_nanogpt_bridge/closed_book.py --check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

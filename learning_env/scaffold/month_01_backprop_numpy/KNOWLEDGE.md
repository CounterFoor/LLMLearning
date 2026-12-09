# Month 01 知识详解 · 反向传播与梯度检查

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_01_backprop.md`](../../monthly_tasks/month_01_backprop.md)
> 本月代码：[`README.md`](README.md)、[`QA.md`](QA.md)
> 本文讲解本月任务涉及的**知识**，不是任务清单；执行顺序与门禁见任务卡。

## 0. 知识地图

| # | 知识点 | 对应任务/代码 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | 计算图与链式法则 | 手推 forward/backward | 能对任意复合函数写出局部导数相乘 |
| 2 | 两层网络 forward 与形状 | `two_layer_net.py` | 能说出每个中间量的形状和来源 |
| 3 | loss 的 mean/sum 约定 | `gradient_check.py` | 能解释差一个 `1/N` 会怎样 |
| 4 | ReLU 门控与反向 | `backward` | 能写出 `dz1 = da1 * (z1 > 0)` |
| 5 | 数值梯度与相对误差 | `gradient_check.py` | 中心差分 + 相对误差 <1e-4 |
| 6 | 训练循环与收敛诊断 | `train.py` | 能解释不收敛的三类原因 |
| 7 | 梯度范数诊断 | `plot_grad_norms.py` | 能区分爆炸/消失/正常 |

## 1. 计算图与链式法则

神经网络就是一张**有向无环计算图**：每个节点是一个张量，每条边是一个可微算子。反向传播不是新公式，而是链式法则在计算图上的一次反向遍历：

forward：$x\to z_1\to a_1\to z_2\to L$。backward 用链式法则：

$$
\frac{dL}{dx}
=\frac{dL}{dz_2}\cdot\frac{dz_2}{da_1}\cdot\frac{da_1}{dz_1}\cdot\frac{dz_1}{dx}
$$

关键习惯：

- **前向存中间量**：backward 需要 `X, z1, a1, z2`，所以 `forward` 必须把它们缓存（`self.cache`）。
- **局部导数只依赖前向量**：例如 ReLU（Rectified Linear Unit，修正线性单元） 的导数只看 `z1` 的符号，不需要 loss。
- **形状守恒**：`dW` 的形状必须和 `W` 完全一致，这是最快的自检。

## 2. 两层网络 forward 与形状

```text
X:  (N, D)         N = batch，D = 输入维
W1: (D, H)         H = 隐藏维
b1: (H,)
z1 = X @ W1 + b1   (N, H)
a1 = ReLU(z1)      (N, H)
W2: (H, C)         C = 输出维/类别数
b2: (C,)
z2 = a1 @ W2 + b2  (N, C)
```

两个细节：

- 广播：`b1` 是 `(H,)`，NumPy 会自动广播到 `(N,H)`；反向时 `db1` 要沿 batch 维求和回到 `(H,)`。
- `ReLU(z) = max(0, z)`，逐元素，不改变形状。

## 3. Loss 的 mean/sum 约定

设 batch 为 `N`。两种常见写法：

$$
\text{mean}:\ L=\frac{1}{N}\sum_{i=1}^{N}\ell_i,\qquad
\text{sum}:\ L=\sum_{i=1}^{N}\ell_i
$$

任务卡里的实现用 **mean**，所以反向第一步就有 `1/N`：

BCE（Binary Cross-Entropy，二元交叉熵）与 MSE（Mean Squared Error，均方误差）的 logit 梯度：

$$
\text{BCE}+\text{sigmoid}:\quad dz_2=\frac{p-y}{N},\qquad p=\sigma(z_2)
$$
$$
\text{MSE}:\quad dz_2=\frac{2(z_2-y)}{N}
$$

最常见的 bug：前向用 mean，反向忘了 `1/N`（梯度大 N 倍）；或者前向用 sum，反向又除了 `N`（梯度小 N 倍）。**前向和反向必须用同一套约定**。

## 4. Backward 推导

以 `z2 = a1 @ W2 + b2`、loss 对 `z2` 的梯度为 `dz2` 为例：

$$
\begin{aligned}
dW_2 &= a_1^\top\,dz_2 &&(H,C)\\
db_2 &= \sum_{n=1}^{N} dz_2[n] &&(C,)\\
da_1 &= dz_2\,W_2^\top &&(N,H)\\
dz_1 &= da_1\odot\mathbf{1}[z_1>0] &&(N,H)\\
dW_1 &= X^\top\,dz_1 &&(D,H)\\
db_1 &= \sum_{n=1}^{N} dz_1[n] &&(H,)
\end{aligned}
$$

为什么是 `a1ᵀ @ dz2`：`W2[h,c]` 参与了所有样本的第 `c` 个输出，所以它的梯度要把 `N` 个样本的贡献加起来；矩阵写法就是 `(H,N) @ (N,C)`。

ReLU 的局部导数是 0/1 门：`z1 > 0` 处梯度通过，否则截断。**不要在 `a1 > 0` 和 `z1 > 0` 之间随意换**——本实现里两者符号一致，但语义上应基于 `z1`（ReLU 的输入）。

## 5. 数值梯度与相对误差

解析梯度容易写错，用**中心差分**独立验证：

$$
g_{\text{num}}[i]=\frac{L(\theta+\varepsilon e_i)-L(\theta-\varepsilon e_i)}{2\varepsilon},
\qquad \varepsilon\approx10^{-6}
$$

- 前向差分 `(L(θ+ε)-L(θ))/ε` 误差是 O(ε)；中心差分是 O(ε²)，更准。
- 相对误差：

$$
\text{rel}=\frac{\lvert g_{\text{num}}-g_{\text{ana}}\rvert}
{\max\left(\lvert g_{\text{num}}\rvert+\lvert g_{\text{ana}}\rvert,\ 10^{-8}\right)}
$$

- 经验阈值：`rel < 1e-4` 认为通过；`~1e-7` 及以下通常是浮点噪声。
- 如果误差在 `1e-2` 量级，先查 `1/N` 和 ReLU 门控，再查形状/广播。

## 6. 训练循环与收敛诊断

```text
for step in range(steps):
    z2 = forward(X_batch)
    L  = loss(z2, y_batch)
    grads = backward(...)
    W -= lr * dW;  b -= lr * db
```

loss 不下降时按顺序排查：

1. **梯度是否有限**：出现 NaN（Not a Number，非数值）/Inf，先看学习率是否过大、是否除了零。
2. **梯度是否太小**：`|dW|` 长期 ~1e-8，可能是 ReLU 全死、初始化太小或 `1/N` 叠加太多层。
3. **梯度是否太大**：loss 震荡/爆炸，先降学习率或做梯度裁剪。
4. **数据/标签是否对齐**：`X` 和 `y` 的 batch 维是否一致。

单 batch 过拟合是强诊断：取 8–32 个样本反复训练，loss 应能接近 0；做不到说明前向/损失/反向/优化器链路有 bug。

## 7. 梯度范数与预测—校准

- 分别记录 `|dW1|`、`|dW2|`（Frobenius 范数）。常见现象：早期 `|dW2| > |dW1|`，随后差距缩小。
- **预测先行**：训练前写下“前 20% 步快速下降，然后平台”这类可证伪预测，训练后对照，分类为 `基本吻合 / 偏乐观 / 偏悲观 / 方向错误 / 模糊不可判`。
- 预测—校准的价值不在预测对，而在**暴露自己对机制的错误理解**。

## 8. 常见错误清单

- 忘记 ReLU 门控 `(z1 > 0)`。
- loss 用 mean，`dz2` 又忘了 `1/N`。
- 返回顺序写成 `(dW1, dW2, db1, db2)`，与调用方约定不一致。
- `db` 没有沿 batch 维求和，形状从 `(N,H)` 变成 `(H,)` 失败。
- 数值梯度复用同一个参数时没有恢复原值（差分两次必须基于同一基准）。
- 只跑参考实现，没有跑自己的实现。

## 9. 自检

- [ ] 不看书写出两层网络 forward/backward 的六个梯度，并标出形状。
- [ ] 解释 `dW2 = a1ᵀ @ dz2` 中每个维度的来源。
- [ ] 解释 mean 与 sum 约定对 `dz2` 的影响。
- [ ] 说出中心差分比前向差分准的原因。
- [ ] 若 `rel ≈ 1e-2`，列出你的排查顺序。
- [ ] 解释单 batch 过拟合为什么能证明链路正确。

## 10. 延伸

- 本月的链式法则直接用于 Month 02 的 MHA（Multi-Head Attention，多头注意力） backward；softmax 的雅可比是下一站难点。
- 预测—校准的写法见仓库根 `README.md` 的“记录约定”。

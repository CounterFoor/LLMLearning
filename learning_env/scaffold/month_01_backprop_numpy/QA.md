# Month 01 · 问答（反向传播 / 预测记录）

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_01_backprop.md`](../../monthly_tasks/month_01_backprop.md)。
> 项目级问题见 [`../../FAQ.md`](../../FAQ.md)；实验预测记录见
> [`../../templates/predictions_log.md`](../../templates/predictions_log.md)。

### Q1. `predictions.json` 是做什么的？

**A.** `train.py` 启动时调用 `load_or_create_predictions()`：文件不存在就生成模板，存在就读取。它实现“先预测、后观察”：训练前写预期，训练后补实际与偏差。

- 相关：[`train.py`](train.py)、[`artifacts/predictions.json`](artifacts/predictions.json)

### Q2. 为什么一个实验要拆成多个 entry？是不同数据或不同实验次数吗？

**A.** 不是。每个 entry 是**同一个训练实验的不同观测对象**：

- `m1-loss-curve`：loss 曲线形状；
- `m1-grad-w1-vs-w2`：早期 `|dW2|` 与 `|dW1|` 的大小关系。

同一份数据、同一次运行，两个问题。不同数据集/不同实验应在 `id` 里另起条目。

### Q3. `observed` 和 `deviation` 怎么填？

**A.**

- `observed`：实验后该观测量的**事实**（数字/曲线/形状），不写评价。
- `deviation`：**预测 vs 实际的判定**，不是最终实验结果本身。

示例：

```text
观测：loss 曲线
预测：前 20% 步快速下降，然后平台
实际：0.679 → 0.081（step 10）→ 0.0435（step 3000）
判定：偏悲观——实际比预期降得快得多
```

### Q4. `deviation` 四档不够用怎么办？

**A.** 如果预测基本吻合，直接写 `基本吻合`，不要硬塞四档。其余四档：`偏乐观`（实际更差/更慢/更高）、`偏悲观`（实际更好/更快/更低）、`方向错误`（趋势或大小关系反了）、`模糊不可判`（预测太模糊/数据不足/噪声太大）。完整说明见 [`../../../README.md`](../../../README.md) 的“记录约定”。

### Q5. `dW2` 为什么是 `a1.T @ dz2`？

**A.** 前向 `z2 = a1 @ W2`。对 `W2` 求导要把每个样本的 `a1[n,:]` 与 `dz2[n,:]` 做外积再沿样本维累加，矩阵形式就是 `a1.T @ dz2`；形状 `(H,N) @ (N,1) -> (H,1)`。

### Q6. `da1` 为什么是 `dz2 @ W2.T`？

**A.** `a1` 是前向的左操作数，上游梯度 `dz2` 要沿输出维收缩并还原成 `(N,H)`，所以是 `dz2 @ W2.T`。记忆：`Y = A @ B`，则 `dA = G @ B.T`，`dB = A.T @ G`。

### Q7. `db2` 为什么是 `dz2` 的累加？

**A.** `b2` 形状 `(1,1)`，被广播到所有 N 个样本；每个样本都有贡献，所以梯度是 `sum(dz2, axis=0)`。注意 `dz2` 已含 `1/N`（loss 用 mean），不要再求一次 mean。

### Q8. ReLU 没有梯度，能跳过 ReLU 直接算吗？

**A.** 不能。ReLU 在正半轴导数为 1、负半轴为 0，不是“没有梯度”。backward 必须乘门控 `(z1 > 0)`，否则等价于把隐藏层当恒等映射。

### Q9. BCE 对 logit 的导数怎么推？

**A.** $p=\sigma(z)$，$L=-\left[y\log p+(1-y)\log(1-p)\right]$：

$$
\frac{dL}{dp}=-\left(\frac{y}{p}-\frac{1-y}{1-p}\right),\qquad
\frac{dp}{dz}=p(1-p),\qquad
\frac{dL}{dz}=\frac{dL}{dp}\cdot\frac{dp}{dz}=p-y
$$

批量平均后再乘 `1/N`。sigmoid 的导数被 BCE 的分母约掉，这是这套组合的经典性质。

### Q10. `gradient_check.py` 里的 `ReferenceNet` 是重复代码吗？

**A.** 不是。它是**故意内置的答案钥匙**：先用数值梯度验证它自己（证明检查器可信），再用它评判学员实现。正确流程是“先自己推 → 实现 → 跑检查对照”，不是直接抄。

### Q11. `two_layer_net.py` 的 TODO 到底要做什么？

**A.** 只实现 `forward` 与 `backward`：

- `forward(X)`：算 `z1/a1/z2`，把 `X,z1,a1,z2` 存进 `cache`，返回 `z2`；
- `backward(X,y)`：按顺序返回 `(dW1, db1, dW2, db2)`，形状与参数一致。

- 相关：[`README.md`](README.md)

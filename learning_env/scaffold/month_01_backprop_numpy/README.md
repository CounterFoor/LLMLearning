# Month 01 脚手架 · NumPy 两层网络与梯度流向观察

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

对应任务卡：`../../monthly_tasks/month_01_backprop.md`（第 1 月）。

> 本月知识详解见 [`KNOWLEDGE.md`](KNOWLEDGE.md)：计算图、两层网络 forward/backward、loss 约定、数值梯度、收敛诊断。

## 文件说明

| 文件 | 角色 | 你需要做什么 |
| --- | --- | --- |
| `data.py` | 数据生成（已写好） | 不改 |
| `two_layer_net.py` | 两层网络骨架 | **实现 `forward` 与 `backward` 两个 TODO**（仅 NumPy，禁 autograd） |
| `gradient_check.py` | 数值梯度自检（**独立可运行**） | 直接跑 |
| `train.py` | 训练循环＋梯度范数落盘 | 先填预测再跑 |
| `plot_grad_norms.py` | 预期 vs 实际绘图 | 训练后跑 |
| `artifacts/predictions.json` | 训练前预测模板 | 训练前填写 |
| `selfcheck.py` | 参考实现/工具自检 | `python selfcheck.py` |

## 使用顺序（对应任务卡时间盒）

```bash
cd learning_env/scaffold/month_01_backprop_numpy

# 1. 先看正确实现的行为（内置参考实现，与你的 TODO 无关）
python gradient_check.py                 # 工具自检 + 提示你的 TODO 未实现
python train.py --reference              # 参考实现的 loss / 梯度范数曲线
python plot_grad_norms.py                # 预期 vs 实际图的正确形态

# 2. 实现 two_layer_net.py 的 forward / backward（先在纸上推链式法则）

# 3. 自检
python gradient_check.py                 # 期望: YOUR IMPLEMENTATION PASSES

# 4. 训练前先填 artifacts/predictions.json 的 expected / reason / direction

# 5. 训练 + 绘图
python train.py                          # 期望: CONVERGED, test_acc >= 0.95
python plot_grad_norms.py

# 6. 对照曲线填写 predictions.json 的 observed / deviation
#    （四档：偏乐观 | 偏悲观 | 方向错误 | 模糊不可判）
```

## 机制要点（链式法则，供核对）

前向：`z1 = X@W1+b1` → `a1 = relu(z1)` → `z2 = a1@W2+b2` → `p = sigmoid(z2)`，loss 为二元交叉熵。

反向（N 为样本数）：

$$
\begin{aligned}
\frac{dL}{dz_2} &= \frac{\sigma(z_2)-y}{N}\\
dW_2 &= a_1^\top dz_2, & db_2 &= \sum_{n=1}^{N} dz_2[n]\\
da_1 &= dz_2 W_2^\top, & dz_1 &= da_1\odot\mathbf{1}[z_1>0]\\
dW_1 &= X^\top dz_1, & db_1 &= \sum_{n=1}^{N} dz_1[n]
\end{aligned}
$$

## 为什么这一步练判断力

Month 01 的预测—校准：训练**前**在 `artifacts/predictions.json` 写
`expected/reason/direction`，训练后填 `observed`（实际事实）与 `deviation`
（基本吻合 | 偏乐观 | 偏悲观 | 方向错误 | 模糊不可判）。字段说明见仓库 README
的“记录约定”；跨月档案用 `templates/predictions_log.md`。

## 验证状态

本脚手架的验证记录见 `../../VERIFICATION.md`（gradient_check / train --reference / plot 在本机已实跑）。

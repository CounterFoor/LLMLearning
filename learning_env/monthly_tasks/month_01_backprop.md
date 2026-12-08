# 第 01 月 · 反向传播与梯度检查

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> **状态：已完成（保留作回顾）。** `forward/backward` 已通过
> `gradient_check.py`；接下来直接进入第 02 月。本月仍建议补完
> `predictions.json` 的 observed/deviation，并把产物复制到 `workspace/month_01/`。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 01 月（共 18 月） |
| 阶段 | Phase 0 · 基础 |
| 能力重心 | 机制理解 + 判断力起步 |
| 前置 | Python / numpy 环境就绪 |
| 本月主线 | 手写两层网络 → 数值梯度检查 → 训练收敛 → 预测—校准 |
| 下月 | 第 02 月：Transformer 与多头注意力 |

## 2. 本月能力目标

- 用 NumPy 手写两层网络 forward/backward（不用 autograd），在简单数据上收敛。
- 能解释每个中间量的形状、来源与出错征兆（z1/a1/z2/dz2/dz1）。
- 用中心差分数值梯度验证解析梯度，相对误差 <1e-4。
- 训练前写梯度范数预测，训练后对照并分类偏差（偏乐观/偏悲观/方向错误/模糊不可判）。

## 3. 四周安排（回顾）

| 周 | 内容 |
| --- | --- |
| 1 | 读反向传播/链式法则；推两层网络 forward/backward；标形状 |
| 2 | 实现 forward/backward；跑 `gradient_check.py` 到 PASS |
| 3 | 填 `predictions.json`；跑自己的 `train.py`；记录 loss/梯度范数 |
| 4 | 对照预测与实际；写偏差分类；复制产物到 `workspace/month_01/` |

## 4. 交付物（落盘 `workspace/month_01/`）

1. 自己实现的 `two_layer_net.py`（forward/backward）。
2. `gradient_check.py` 输出（PASS，相对误差记录）。
3. `predictions.json`（expected/reason/direction + observed/deviation）。
4. `grad_norms.csv` / `train_log.txt` / 训练曲线。
5. 每周深度块记录与预测—校准回顾。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_01_backprop_numpy/`
- 文件：`two_layer_net.py`（实现）、`gradient_check.py`（判卷）、`train.py`、
  `plot_grad_norms.py`、`data.py`。

```bash
python learning_env/scaffold/month_01_backprop_numpy/gradient_check.py
python learning_env/scaffold/month_01_backprop_numpy/train.py
python learning_env/scaffold/month_01_backprop_numpy/plot_grad_norms.py
```

## 6. 门禁（已完成）

- [x] 自己的实现通过 `gradient_check.py`（相对误差 ~6e-11）。
- [x] 能解释 `dW2 = a1.T @ dz2`、`dz1 = da1 * (z1>0)`、mean/sum 配套。
- [ ] `predictions.json` 的 observed/deviation 已填。
- [ ] 自己的 `train.py` 跑到 CONVERGED，产物已进 `workspace/month_01/`。

## 7. 常见失败模式

- 忘记 ReLU（Rectified Linear Unit，修正线性单元） 门控 `(z1>0)`。
- loss 用 mean，dz2 又忘了 1/N；或 loss 用 sum，dz2 仍除 N。
- 返回顺序写成 `(dW1, dW2, db1, db2)`。
- 只跑参考实现，没跑自己的实现。

## 8. 与前后的关系

- 后续：第 02 月把同样的链式法则扩展到多头注意力。
- 贯穿：预测—校准、深度块、产出只落 `workspace/`。

## 9. 问答记录

学习本月任务时的问题与解答见 [`../scaffold/month_01_backprop_numpy/QA.md`](../scaffold/month_01_backprop_numpy/QA.md)。

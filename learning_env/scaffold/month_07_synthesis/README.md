# Month 07 脚手架 · 综合压力与项目提案

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 本月知识详解见 [`KNOWLEDGE.md`](KNOWLEDGE.md)：FlashAttention/online softmax、白板 MHA、研究提案结构、4h 模拟面。
> 前沿模型连接见 [`KNOWLEDGE.md`](KNOWLEDGE.md) 的 `前沿模型连接`（现代开源架构动物园、FlashAttention-3、P5 小实验）。

> 对应任务卡：`../../monthly_tasks/month_07_synthesis.md`。
> 邻近小项目：P4 [`../../projects/p4_inference_lab/TASK.md`](../../projects/p4_inference_lab/TASK.md)（本月前）、P5 [`../../projects/p5_frontier_config_lab/TASK.md`](../../projects/p5_frontier_config_lab/TASK.md)（本月后、进入 Month 08 前的配置桥接）。
> 本目录是**完整参考实现 + 模板**，不是 TODO 桩。

## 文件

| 文件 | 作用 |
| --- | --- |
| `flash_attention.py` | 精确的 tiled/online-softmax 注意力；与 naive 实现对比 |
| `selfcheck.py` | 等价性 + causal 阻断检查 |
| `proposal_template.md` | 阶段二项目提案模板（变量/预算/停止条件） |

## 命令

```bash
python learning_env/scaffold/month_07_synthesis/selfcheck.py
python learning_env/scaffold/month_07_synthesis/flash_attention.py --demo
```

本机实测：block=8/16/32/64 时 `max|flash-naive|` 约 1e-16 量级；causal 检查
通过。demo 会打印每个 block 的误差。

Mac 48GB：本目录 demo 为纯 NumPy，可直接跑，不需要 GPU/MPS（Metal Performance Shaders，Apple GPU 加速后端）；P5 估算同样不需要 GPU。

## 你要做的

1. 先手推 online softmax 的更新公式（max/sum/acc 三步），再读实现。
2. 改 `block_size`，观察误差与“是否物化 T×T 矩阵”的区别。
3. 用 `proposal_template.md` 写阶段二提案；过 4h 模拟面。
4. 能回答：FlashAttention 为什么不减少 FLOPs、却更快/更省显存？

## 常见错误

- 把 FlashAttention 说成近似算法（它是精确的）。
- 忘记 online softmax 的 rescaling（`acc *= exp(m_old - m_new)`）。
- causal mask 跨 block 时只 mask 块内，忘了全局位置。
- 用 `1/√dk` 缩放 softmax 之后而不是 scores。

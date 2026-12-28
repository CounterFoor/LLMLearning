# Month 10 知识详解 · 第一轮受控消融

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_10_ablation_round1.md`](../../monthly_tasks/month_10_ablation_round1.md)
> 本月代码：[`README.md`](README.md)、[`QA.md`](QA.md)（有提问时创建）
> 本文讲解本月任务涉及的**知识**，不是任务清单；执行步骤与门禁见任务卡。

## 0. 知识地图

| # | 知识点 | 对应材料 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | 受控实验与单变量原则 | `configs.json` | 一次只改一个因素 |
| 2 | token 预算对齐 | `run_ablation.py` | 不按 step 比较 |
| 3 | 多 seed 与方差 | 运行记录 | 不靠单 seed 下结论 |
| 4 | 观测指标与曲线 | loss/grad/throughput | 能解释曲线形状 |
| 5 | 拐点归因 | 归因报告 | 区分数据/优化/噪声 |
| 6 | 假设卡与偏差分类 | `predictions_log.md` | 事前预测、事后对照 |

## 1. 受控实验与单变量原则

消融（ablation）不是“多跑几个配置”，而是**只改一个因素，其余严格固定**：

```text
baseline：数据 A + 配置 P
arm A：   数据 B + 配置 P     # 只改数据
arm B：   数据 A + 配置 Q     # 只改配置
```

如果同时改数据配比和学习率，结果变好/变坏都无法归因。变量 ≤2（最好 1）是实验设计红线。

## 2. Token 预算对齐

不同 arm 的 batch size、seq len 可能不同，按 step 对齐不公平：

$$
\text{steps}=\frac{\text{token\_budget}}{\text{batch\_size}\cdot\text{seq\_len}}
$$

- 固定 token 预算，保证每个 arm 看到同样多的数据；
- 同时固定数据顺序/seed，避免“看到的数据不同”；
- 按 step 比较会让吞吐高的配置显得“训练更久”。

## 3. 多 seed 与方差

单 seed 的差异可能来自初始化、数据顺序、GPU（Graphics Processing Unit，图形处理器） 非确定性。做法：

- 至少 2–3 个 seed；
- 报告均值 ± 标准差，或画置信区间；
- 如果效应量小于种子间方差，结论应写成“未观察到显著差异”。

任务卡点名：**一个 seed 就下结论**是常见失败。

## 4. 观测指标

不要只记最终 loss：

| 指标 | 看什么 |
| --- | --- |
| loss 曲线 | 下降速度、平台、拐点 |
| 梯度范数 | 爆炸/消失、稳定性 |
| 吞吐 | tokens/s、step 时间 |
| 显存 | 峰值、OOM（Out Of Memory，显存不足）风险 |
| eval 切片 | 分能力看，不只看平均 |

曲线比最终点包含更多机制信息；拐点往往对应数据/优化阶段变化。

## 5. 拐点归因

看到 loss 曲线拐点，先列替代解释：

1. **数据效应**：配比切换、重复数据、难样本；
2. **优化效应**：学习率调度（warmup/decay）、梯度范数变化；
3. **噪声**：batch 间方差、评估噪声、seed 差异；
4. **实现效应**：packing 改变、mask 变化、缓存 bug。

归因要求：给出证据 + 排除至少一个替代解释 + 说明下一步验证。只描述“曲线在这里拐了”不算归因。

## 6. 假设卡与偏差分类

实验前写：

```text
观测对象：主 eval 指标
预测：arm A 比 baseline 高 2–5 个点，且 loss 平台更晚
理由：B 数据更难，需要更多 token 才饱和
方向：A > baseline
```

实验后对照，分类为 `基本吻合 / 偏乐观 / 偏悲观 / 方向错误 / 模糊不可判`。价值在于暴露对机制的误解，而不是证明自己预测准。

## 7. 常见错误清单

- 固定 step 而不是 token 预算。
- 一个 seed 就下结论。
- 同时改多个变量，无法归因。
- 只记录最终 loss，没有曲线/梯度/吞吐。
- 拐点归因只有描述，没有替代解释和证据。
- 实验前不写假设，事后编解释。

## 前沿模型连接

以下事实来自 [`../../SOURCES.md`](../../SOURCES.md)（引用前回查原始论文）；P5（[`../../projects/p5_frontier_config_lab/TASK.md`](../../projects/p5_frontier_config_lab/TASK.md)）是 Month 07→08 的桥接，可复用其配置/估算做 micro-ablation；训练仍走 `run_ablation.py` + `month_08_pretrain_ablation/train.py`。

- **MoE（Mixture of Experts，混合专家）均衡**：aux-loss-free balancing 给路由分数加 load-adjusted bias、不用 aux（auxiliary，辅助） loss，验证到 3B/200B tokens，DeepSeek-V3 采用（arXiv:2408.15664）；Switch 用 top-1 + aux load-balancing（arXiv:2101.03961）；Mixtral 用 aux + router z-loss（arXiv:2401.04088）；GLM-4.5 用 loss-free balancing（arXiv:2508.06471）。
- **MHA/GQA/MLA 的 cache-质量权衡**：GQA（Grouped-Query Attention，分组查询注意力）-1=MQA（Multi-Query Attention，多查询注意力）、GQA-h=MHA（Multi-Head Attention，多头注意力），约 5% 预训练算力 uptrain 可达 MHA 质量与 MQA 速度（arXiv:2305.13245）；MLA（Multi-head Latent Attention，多头潜在注意力） 缓存 576 维/token/layer，相对 DeepSeek 67B KV（Key-Value，键-值） cache 减少 93.3%（arXiv:2405.04434）；KV cache 公式 `2·L·H_kv·d_head·bytes/token`（together.ai blog）。
- **FP8（8-bit Floating Point，8 位浮点） vs BF16（Brain Floating Point 16，16 位脑浮点）稳定性**：V3 用 E4M3（Exponent 4, Mantissa 3，4 位指数 + 3 位尾数的 FP8）GEMM（General Matrix Multiply，通用矩阵乘法） + 1×128 激活 tile / 128×128 权重 block scaling，每 128 元素提升到 CUDA（Compute Unified Device Architecture，统一计算设备架构）core 累加，相对 BF16 loss 误差 <0.25%（arXiv:2412.19437）；E4M3 适合权重/前向、E5M2（Exponent 5, Mantissa 2，5 位指数 + 2 位尾数的 FP8）适合梯度（arXiv:2209.05433）。
- **数据消融锚点**：FineWeb 管线消融 1.71B 模型/28B token 样本（arXiv:2406.17557）；DCLM（DataComp-LM，DataComp 语言模型数据集） 400M/8.2B ≈26 H100-hours/run（arXiv:2406.11794）。
- **Mac 48GB**：tiny demo 自动 cuda→mps（Metal Performance Shaders，Apple GPU 加速后端）→cpu；真实 0.1B arm 在 GPU 上跑，固定 token/seed/eval。

## 8. 自检

- [ ] 设计 baseline + 2 个 arm，说明每个 arm 只改了什么。
- [ ] 解释为什么按 token 预算而不是 step 对齐。
- [ ] 说出多 seed 报告的三个数字（均值、标准差、样本数）。
- [ ] 画出一条 loss 曲线并给出至少两个替代解释。
- [ ] 写一张实验前假设卡，包含可证伪的方向。
- [ ] 对一次结果做偏差分类，并说明证据。

## 9. 延伸

- baseline 复现与 eval 冻结见 Month 08 的 [`KNOWLEDGE.md`](../month_08_pretrain_ablation/KNOWLEDGE.md)。
- checkpoint 轨迹与相变见 Month 11 的 [`KNOWLEDGE.md`](../month_11_checkpoint_analysis/KNOWLEDGE.md)。
- 第二轮公平对照见 Month 12 的 [`KNOWLEDGE.md`](../month_12_ablation_round2/KNOWLEDGE.md)。

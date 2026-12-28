# Month 11 知识详解 · Checkpoint 分析

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_11_checkpoint_analysis.md`](../../monthly_tasks/month_11_checkpoint_analysis.md)
> 本月代码：[`README.md`](README.md)、[`QA.md`](QA.md)（有提问时创建）
> 本文讲解本月任务涉及的**知识**，不是任务清单；执行步骤与门禁见任务卡。

## 0. 知识地图

| # | 知识点 | 对应材料 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | checkpoint 保存与固定 eval | `analyze.py` | 所有 checkpoint 同一 harness |
| 2 | 能力轨迹 | 轨迹图 | 能识别相变/饱和/遗忘 |
| 3 | 替代解释 | 检验表 | ≥2 个被实际检验 |
| 4 | 能力出现 vs 指标敏感 | 结论段 | 能区分两者 |
| 5 | 评估噪声与方差 | 统计 | 能给出置信范围 |

## 1. Checkpoint 保存与固定 Eval

在训练过程中按固定间隔保存 checkpoint，并用**同一套 eval harness** 评估所有 checkpoint：

- prompt/解码/指标必须不变；
- 评估数据切片固定；
- 记录每个 checkpoint 的 token 数/step。

只在最终 checkpoint 评估，会错过能力出现的时间和可能的遗忘。

## 2. 能力轨迹

把能力指标画成“token 数或 step 的函数”：

- **相变/涌现**：指标在某个区间快速上升；
- **饱和**：继续训练收益递减；
- **遗忘**：后期某些能力下降（灾难性遗忘、配比变化）。

轨迹的形状比单点更重要；不同能力切片可能在不同时间出现。

## 3. 替代解释

看到“能力在 checkpoint X 出现”，先检验：

| 替代解释 | 检验方法 |
| --- | --- |
| 学习率/调度 | 对照不同 LR（Learning Rate，学习率）的轨迹 |
| 数据顺序 | 换 seed/打乱顺序重跑 |
| 评估噪声 | 多 seed、置信区间 |
| checkpoint 选择 | 不挑 checkpoint，画全轨迹 |
| 指标敏感度 | 换指标/阈值看是否仍在同点出现 |

任务卡要求至少 **2 个替代解释被实际检验**，不是口头说说。

## 4. 能力出现 vs 指标敏感

- **能力真的出现**：换多个指标、多个切片，拐点位置一致，且有机制解释。
- **指标变得敏感**：指标是阈值型/离散型（如 exact match），在小幅提升时突然跨过阈值，看起来像“涌现”。
- 区分方法：用连续指标（log-likelihood、部分匹配）复核，或画更细的 checkpoint 间隔。

“涌现”经常是**评估指标的非线性**，不一定是模型内部突变。

## 5. 评估噪声与方差

- 多个 seed 的同一 checkpoint 指标有波动；单条曲线上的小拐点可能只是噪声。
- 报告：均值、标准差、样本数；必要时画误差带。
- 评估集太小会让方差很大，结论不稳。

## 6. 结论怎么写

一段可信的结论应包含：

```text
在 [条件] 下，能力 X 在 [token 区间] 出现；
证据是 [多指标一致 + 替代解释已排除]；
在 [什么条件] 下这个结论不成立。
```

只挑支持自己假设的 checkpoint 是任务卡点名的失败模式。

## 7. 常见错误清单

- 只在最终 checkpoint 评估。
- 用不同 prompt/解码参数比较不同 checkpoint。
- 把评估噪声当能力相变。
- 只挑支持自己假设的 checkpoint。
- 结论没有边界条件。

## 前沿模型连接

以下事实来自 [`../../SOURCES.md`](../../SOURCES.md)（引用前回查原始论文/技术报告）；P5（[`../../projects/p5_frontier_config_lab/TASK.md`](../../projects/p5_frontier_config_lab/TASK.md)）是 Month 07→08 的桥接，不插在 Month 08—12 之间。公开案例只作“替代解释”的类比，不替代你自己的 checkpoint 证据。

- **精度诊断量级**：DeepSeek-V3 的 FP8（8-bit Floating Point，8 位浮点）相对 BF16（Brain Floating Point 16，16 位脑浮点）loss 误差 <0.25%（arXiv:2412.19437）——比较不同精度 arm 的 checkpoint 曲线时，差异小于该量级不应轻易称为相变（教学解释）。
- **MTP 辅助目标**：V3（arXiv:2412.19437）、GLM-4.5（arXiv:2508.06471）、Qwen3-Next（qwenlm blog 2025-09）都带 MTP（Multi-Token Prediction，多 token 预测）；若加辅助头，按头/按切片记录轨迹。
- **日程即替代解释**：DeepSeek-V3.2-Exp 的 DSA（DeepSeek Sparse Attention，DeepSeek 稀疏注意力）用 lightning indexer 选 top-k=2048 个 KV（Key-Value，键-值）token，1,000 步 dense warmup + 15,000 步稀疏训练（约 943.7B tokens，技术报告 GitHub `deepseek-ai/DeepSeek-V3.2-Exp`）；dense→稀疏切换可能伪装成“能力相变”，应作为日程/优化效应检验。
- **单变量范例**：DeepSeek-V3.2 相对 V3.1-Terminus 的唯一架构变化是 DSA（arXiv:2512.02556）；Mac 48GB 上 `analyze.py` 纯 NumPy 可跑，checkpoint 评估自动 cuda→mps（Metal Performance Shaders，Apple GPU 加速后端）→cpu。

## 8. 自检

- [ ] 设计 checkpoint 间隔与评估切片。
- [ ] 画出能力 vs token 轨迹，标出相变/饱和/遗忘。
- [ ] 列出至少 3 个替代解释及检验方法。
- [ ] 解释“能力出现”与“指标敏感”的区别。
- [ ] 写出一段带边界条件的结论。
- [ ] 说明评估噪声如何影响拐点判断。

## 9. 延伸

- 第一轮消融设计见 Month 10 的 [`KNOWLEDGE.md`](../month_10_ablation_round1/KNOWLEDGE.md)。
- 第二轮消融的公平对照见 Month 12 的 [`KNOWLEDGE.md`](../month_12_ablation_round2/KNOWLEDGE.md)。

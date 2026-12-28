# Month 13 知识详解 · 失败归因

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_13_failure_attribution.md`](../../monthly_tasks/month_13_failure_attribution.md)
> 本月代码：[`README.md`](README.md)、[`QA.md`](QA.md)（有提问时创建）
> 本文讲解本月任务涉及的**知识**，不是任务清单；执行步骤与门禁见任务卡。

## 0. 知识地图

| # | 知识点 | 对应材料 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | 四类失败原因 | `failure_log.py` | 能把“没 work”拆到具体类别 |
| 2 | 低成本验证 | 小模型/短训练/阳性对照/补 seed | 能设计并执行 |
| 3 | 否定结果归档 | 失败日志 | 把负结果当产出 |
| 4 | 证据 vs 猜测 | 日志字段 | 每个结论有证据 |
| 5 | 下一步决策 | 决策记录 | 继续/停止/转向明确 |

## 1. 四类失败原因

“实验没 work”必须拆成可检验的类别：

| 类别 | 含义 | 典型证据 |
| --- | --- | --- |
| 假设错 | 机制本身不成立 | 阳性对照有效，但主变量无效应 |
| 实现错 | 代码/配置有 bug | 单元测试/数值梯度/日志异常 |
| 评估不敏感 | 指标测不出真实差异 | 换指标后出现差异；方差过大 |
| 预算不足 | 训练不够、模型太小 | 延长训练/放大模型后效应出现 |

不分类就无法决定下一步：假设错要换方向，实现错要修代码，评估问题要改指标，预算问题要加资源。

## 2. 低成本验证

在花大预算前，用低成本实验缩小原因空间：

- **小模型/短训练**：看方向是否一致；
- **阳性对照**：用一个已知有效的改动验证实验管线能测出效应；
- **补 seed**：看差异是否大于种子间方差；
- **单元测试/数值梯度**：排除实现错误；
- **消融改动本身**：确认变量真的被应用了（配置生效、代码路径走到）。

任务卡要求至少一个低成本验证**改变了你的判断**——这是归因有效的标志。

## 3. 否定结果归档

被否定的假设是研究产出，不是垃圾：

```text
假设 H：增加数据配比中的代码比例会提升数学能力
结果：3 个 seed 下无显著差异
边界：仅在小模型/短预算下成立
下一步：换更大模型或更长训练再检验
```

归档要写清：条件、预期、实际、证据、边界、下一步。这样后续不会重复踩坑，也能在 memo/面试中展示判断力。

## 4. 证据 vs 猜测

失败日志的每个结论都要有证据：

- “数据不好”不是归因，除非有污染率/重复率/分布对比；
- “模型太小”不是归因，除非有 scaling 或对照实验；
- “随机性”不是归因，除非有方差估计。

日志字段：实验 id、假设、预期、实际、分类、证据、下一步。

## 5. 下一步决策

归因的终点是一个决策：

- **继续**：机制仍可能成立，换条件再试；
- **停止**：假设被否定，归档并转向；
- **转向**：原假设不成立，但发现了新的候选机制。

决策要写明依据和预算，而不是“再看看”。

## 6. 常见错误清单

- 把失败归因于“数据不好”但没有证据。
- 只重跑不改变任何条件。
- 不敢否定自己的假设。
- 失败日志只写结果，不写预期。
- 不做阳性对照，无法区分“假设错”和“实现错”。
- 归因后没有下一步。

## 前沿模型连接

以下都是 `SOURCES.md` 中有出处的公开锚点，用来练习“把失败拆成可检验假设”，不是背模型故事：

- **精度风险**：DeepSeek-V3 用 FP8（8-bit Floating Point，8 位浮点）E4M3（Exponent 4, Mantissa 3，4 位指数 + 3 位尾数的 FP8）GEMM，激活 1×128 tile、权重 128×128 block scaling，每 128 个元素提升到 CUDA（Compute Unified Device Architecture，统一计算设备架构）core 累加；相对 BF16（Brain Floating Point 16，16 位脑浮点）loss 误差 <0.25%（arXiv:2412.19437）。tiny 出现 NaN/抖动时，先查 scaling 与回退。
- **调度敏感**：DeepSeek-V3.2-Exp 的 DSA（DeepSeek Sparse Attention，DeepSeek 稀疏注意力）用 lightning indexer 选 top-k=2048 个 KV（Key-Value，键值）token，1,000 步 dense warmup + 15,000 步稀疏训练（约 943.7B tokens）（V3.2-Exp 技术报告，GitHub `deepseek-ai/DeepSeek-V3.2-Exp`）。复用稀疏/路由改动前先问 warmup 是否足够。
- **RL 偏差**：DAPO（Decoupled Clip and Dynamic sAmpling Policy Optimization，解耦裁剪与动态采样策略优化）用 4 项技巧并去掉 KL（Kullback-Leibler divergence，KL 散度）；Dr. GRPO 指出 GRPO（Group Relative Policy Optimization，组相对策略优化）的长度/难度归一化引入优化偏差（倾向变长）（DAPO / Dr. GRPO 论文 2025）。它们提醒你“指标变好”可能来自长度或归一化，而非能力提升。
- **实验落点**：从 Month 08–12 或 P2 `learning_env/projects/p2_post_training_tiny/`、P3 `learning_env/projects/p3_tiny_moe/` 选一次失败 tiny run，写 3 假设卡；禁止编造任何模型训练的失败复盘（postmortem），版本敏感事实（如 DeepSeek-V4）引用前回查 `SOURCES.md`。

## 7. 自检

- [ ] 把一次失败拆到四类原因中的至少两类，并给出区分方法。
- [ ] 设计一个小模型/短训练的验证实验。
- [ ] 说明阳性对照的作用。
- [ ] 写一条完整的失败日志（含预期、实际、证据、下一步）。
- [ ] 解释为什么负结果也是产出。
- [ ] 给出继续/停止/转向的决策及依据。

## 8. 延伸

- 第二轮消融的设计见 Month 12 的 [`KNOWLEDGE.md`](../month_12_ablation_round2/KNOWLEDGE.md)。
- Scaling 外推的风险见 Month 14 的 [`KNOWLEDGE.md`](../month_14_scaling/KNOWLEDGE.md)。
- 失败如何在 memo 中呈现见 Month 15 的 [`KNOWLEDGE.md`](../month_15_memo_interview/KNOWLEDGE.md)。

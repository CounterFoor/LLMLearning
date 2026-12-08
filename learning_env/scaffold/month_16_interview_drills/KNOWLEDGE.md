# Month 16 知识详解 · 限时面试题库

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_16_interview_drills.md`](../../monthly_tasks/month_16_interview_drills.md)
> 本月代码：[`README.md`](README.md)、[`QA.md`](QA.md)（有提问时创建）
> 本文讲解本月任务涉及的**知识**，不是任务清单；执行步骤与门禁见任务卡。

## 0. 知识地图

| # | 知识域 | 核心题 | 对应详解 |
| --- | --- | --- | --- |
| 1 | 架构 | MHA forward/backward、MQA（Multi-Query Attention，多查询注意力）/GQA（Grouped-Query Attention，分组查询注意力）/MLA（Multi-head Latent Attention，多头潜在注意力）、RoPE（Rotary Position Embedding，旋转位置编码） | Month 02/03 |
| 2 | 后训练 | DPO 推导、PPO（Proximal Policy Optimization，近端策略优化）/GRPO（Group Relative Policy Optimization，组相对策略优化）、RLVR（Reinforcement Learning with Verifiable Rewards，可验证奖励强化学习） | Month 04 |
| 3 | MoE | top-k 路由、aux loss、all-to-all | Month 05 |
| 4 | 系统 | 显存账本、并行、FLOPs（Floating Point Operations，浮点运算次数）/MFU（Model FLOPs Utilization，模型浮点运算利用率） | Month 06 |
| 5 | 数据/评估 | 管线、污染、scaling | Month 09/14 |
| 6 | DeepSeek | MLA/MoE/MTP（Multi-Token Prediction，多 token 预测）/FP8（8-bit Floating Point，8 位浮点）/DualPipe/GRPO | Month 17 |

## 1. 限时目标

| 题 | 时间 | 通过标准 |
| --- | --- | --- |
| MHA forward/backward | 20 min | 公式、形状、mask、softmax 雅可比完整 |
| DPO 推导 | 15 min | 从 BT + KL 到 loss，无提示 |
| GRPO 目标 | 15 min | advantage、ratio、clip、KL 完整 |
| MoE 路由 + 通信估算 | 15 min | 字节/时间公式正确 |
| 显存估算 | 15 min | 7B/70B 账本，误差 ≤25% |
| 2h 混合闭卷 | 2 h | 正确率 ≥80%，时间达标 |

## 2. 答题结构

推导题按固定顺序写，避免漏项：

```text
1. 定义符号与形状
2. 写目标/公式
3. 逐项展开
4. 边界条件（mask、eps、归一化范围）
5. 复杂度/显存
```

估算题先说假设：

```text
假设：BF16（Brain Floating Point 16，16 位脑浮点）、Adam、无 checkpointing、单卡放不下
公式：...
代入：...
结论：...（单位 GB/GiB）
```

## 3. 高频易错点

| 题 | 易错点 |
| --- | --- |
| MHA | 分头 transpose 顺序；mask 在 softmax 后；漏 `1/√dk` |
| Backward | softmax 雅可比写成逐元素乘；mask 梯度未清零 |
| DPO | reference 用当前策略；prompt token 算进 log-prob |
| GRPO | 忘记 eps；单成员组除零；以为不需要采样 |
| MoE | 只算 dispatch；aux loss 定义不一致 |
| 显存 | 漏 optimizer state；GB/GiB 混用 |
| 并行 | PP（Pipeline Parallelism，流水线并行） bubble 用 1/PP；ZeRO-1（Zero Redundancy Optimizer stage 1，零冗余优化器第 1 阶段） 以为切参数 |

## 4. 演练方法

```text
限时闭卷写 → 自评/对照答案 → 记用时与错项 → 错题本 → 隔天二刷
```

- 只“看答案”不算练；必须动笔、计时。
- 录音能暴露表达问题（顺序乱、假设没说、结论绝对化）。
- 错题按“知识缺口 / 计算失误 / 表达不清”分类，分别处理。

## 5. 常见错误清单

- 只看答案不动笔。
- 不计时，考场写不完。
- 背结论，不解释假设。
- 错题不二刷。
- 只练会做的题，回避弱项。

## 6. 自检

- [ ] 20 分钟闭卷写 MHA（Multi-Head Attention，多头注意力） forward/backward。
- [ ] 15 分钟从 BT（Bradley-Terry，Bradley-Terry 模型） + KL（Kullback-Leibler divergence，KL 散度） 推出 DPO（Direct Preference Optimization，直接偏好优化）。
- [ ] 15 分钟写 GRPO（Group Relative Policy Optimization，组相对策略优化） 目标并解释无 critic。
- [ ] 15 分钟算 MoE（Mixture of Experts，混合专家） all-to-all 与显存。
- [ ] 2h 混合闭卷 ≥80%。
- [ ] 错题本按三类归档并二刷。

## 7. 延伸

- 各知识域的详细讲解见对应月份的 `KNOWLEDGE.md`（Month 02–06、09、14、17）。
- 全真模拟见 Month 18 的 [`KNOWLEDGE.md`](../month_18_mock_interview/KNOWLEDGE.md)。

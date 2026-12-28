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
| 7 | 前沿模型 | `questions.json` 的 `frontier` 类别（q046–q060）：GQA vs MLA cache、QK-Norm、iRoPE、DSA、aux-loss-free、FP8 scaling、DualPipe、R1-Zero/DAPO/Dr. GRPO、PD 分离、MTP、Qwen3-Next、Kimi K2/GLM-4.5、NSA | 本月 `前沿模型连接` + Month 17 |

## 1. 限时目标

| 题 | 时间 | 通过标准 |
| --- | --- | --- |
| MHA forward/backward | 20 min | 公式、形状、mask、softmax 雅可比完整 |
| DPO 推导 | 15 min | 从 BT + KL 到 loss，无提示 |
| GRPO 目标 | 15 min | advantage、ratio、clip、KL 完整 |
| MoE 路由 + 通信估算 | 15 min | 字节/时间公式正确 |
| 显存估算 | 15 min | 7B/70B 账本，误差 ≤25% |
| 前沿题（`frontier`） | 10–15 min | 任答 5 题，公式/数字/`SOURCES.md` 出处齐全，版本敏感项标明边界 |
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

## 前沿模型连接

`questions.json` 的 `frontier` 类别 15 题（q046–q060）全部基于 `SOURCES.md`，答题时先公式/假设、再数字、再边界：

- **架构/cache**：GQA（Grouped-Query Attention，分组查询注意力）vs MLA（Multi-head Latent Attention，多头潜在注意力）cache 算例（128 KiB vs 36 KiB/token，教学算例）、QK-Norm（Query-Key Normalization，查询-键归一化）、Llama 4 iRoPE（interleaved Rotary Position Embedding，交错旋转位置编码）、DSA（DeepSeek Sparse Attention，DeepSeek 稀疏注意力）top-k=2048 与 O(L²)→O(L·k)、NSA（27B/3B 激活，64K 解码最高 11.6×）。
- **训练/系统**：aux-loss-free、DeepSeek-V3 FP8 scaling（E4M3，激活 1×128 tile / 权重 128×128 block，相对 BF16 loss 误差 <0.25%）、DualPipe bubble、PD（Prefill-Decode，预填充-解码）分离（DistServe 7.4× 更多请求或 12.6× 更紧 SLO）、MTP（Multi-Token Prediction，多 token 预测）。
- **后训练**：DeepSeek-R1-Zero（规则正确性 + 格式奖励）、R1 多阶段流程（约 80 万 SFT 数据；蒸馏只用 SFT）、DAPO（4 项技巧、去掉 KL）、Dr. GRPO（长度/难度归一化偏差）。
- **开源模型**：Qwen3-Next-80B-A3B（3:1 Gated DeltaNet/Gated Attention、48 层、512 experts：10 routed + 1 shared，262K 原生 / YaRN 到 1M）、Kimi K2（1T/32B、15.5T tokens）与 GLM-4.5（355B/32B、160 experts top-8+1、GQA 96/8 + QK-Norm）。
- **版本与出处纪律**：V3.2 架构同 V3.2-Exp（DSA 相对 V3.1-Terminus 唯一架构变化，arXiv:2512.02556）；V4 仅公开 config/docs（滑窗+CSA/HCA+mHC、1M 上下文、V4-Pro 1.6T/49B、V4-Flash 284B/13B，版本敏感，引用前回查），不要当已核实论文结论。
- **项目证据锚点**：P1 `learning_env/projects/p1_attention_variants_gpt/`（GQA/MLA/RoPE）与 P4 `learning_env/projects/p4_inference_lab/`（KV cache/PagedAttention/投机解码/PD 分离）的 tiny 实验可作为“我做过什么”的证据；Mac 48GB 只跑 tiny，不要把本机时间说成 H100 GPU-hours。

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
- [ ] 能答至少 5 道 `frontier` 题，写出公式/数字并说出 `SOURCES.md` 出处。
- [ ] 2h 混合闭卷 ≥80%。
- [ ] 错题本按三类归档并二刷。

## 7. 延伸

- 各知识域的详细讲解见对应月份的 `KNOWLEDGE.md`（Month 02–06、09、14、17）。
- 全真模拟见 Month 18 的 [`KNOWLEDGE.md`](../month_18_mock_interview/KNOWLEDGE.md)。

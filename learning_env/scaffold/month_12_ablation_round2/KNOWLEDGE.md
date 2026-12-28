# Month 12 知识详解 · 第二轮消融与公平对照

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_12_ablation_round2.md`](../../monthly_tasks/month_12_ablation_round2.md)
> 本月代码：[`README.md`](README.md)、[`QA.md`](QA.md)（有提问时创建）
> 本文讲解本月任务涉及的**知识**，不是任务清单；执行步骤与门禁见任务卡。

## 0. 知识地图

| # | 知识点 | 对应材料 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | 第二轮变量选择 | 设计单 | 与第一轮不同且可归因 |
| 2 | 公平对照的要素 | `compare.py` | token/seed/顺序/eval 一致 |
| 3 | 预期机制与判别指标 | 设计单 | 能区分竞争假设 |
| 4 | 预算与停止条件 | 设计单 | 事前写清继续/停止/转向 |
| 5 | 中期决策 | 运行记录 | 能在预算内做决定 |
| 6 | 与第一轮的可比性 | 对照表 | 曲线/表可并排比较 |

## 1. 第二轮变量选择

第二轮应换一个**与第一轮不同的因素**，例如：

- 优化器：AdamW（Adam with decoupled Weight decay，解耦权重衰减的 Adam） vs Muon/Lion；
- 学习率调度：cosine vs WSD（Warmup-Stable-Decay，预热-稳定-衰减）；
- MoE（Mixture of Experts，混合专家） 路由或专家配置；
- 正则化/初始化。

选择标准：有明确机制假设、能在预算内跑完、有可区分的指标。不要为了“看起来新”而换变量。

## 2. 公平对照的要素

一个公平对照至少固定：

| 要素 | 要求 |
| --- | --- |
| token 预算 | 相同 |
| seed | 相同或多个 seed 对齐 |
| 数据顺序 | 相同 |
| eval harness | 相同 |
| batch/seq len | 相同，或明确说明差异 |
| 硬件/精度 | 相同或记录差异 |

任何一项不同，都可能解释结果差异。任务卡点名的错误：对照的 token 预算不同、同时改优化器和数据配比。

## 3. 预期机制与判别指标

设计单要写：

```text
变量：优化器 A → B
预期机制：B 在早期收敛更快，后期平台相近
判别指标：达到相同 loss 所需 token 数、最终 eval 分数、梯度范数曲线
```

- 机制要具体到“为什么”，不是“B 更好”；
- 判别指标要能区分“B 收敛快”和“B 最终更好”；
- 预注册预测，事后对照偏差。

## 4. 预算与停止条件

事前写清：

- 总预算（GPUh / token 数 / 墙钟时间）；
- 中期检查点（如 25%、50%）；
- 停止条件：loss 明显更差、梯度爆炸、评估无差异；
- 转向条件：机制假设被否定时，下一个候选是什么。

预算超限才想停止条件是失败模式；停止条件应是**实验设计的一部分**。

## 5. 中期决策

在中期检查点回答：

- 曲线是否在预期方向？
- 是否值得用剩余预算跑完？
- 是否需要降规模/换指标？
- 继续 / 停止 / 转向？

决策要记录证据，而不是事后解释。

## 6. 与第一轮的可比性

第二轮结果要和第一轮并排比较：

- 相同的 loss/eval 指标；
- 相同的 token 轴；
- 相同的统计口径（均值/方差）；
- 明确哪些条件不同。

如果两轮的数据配比/基线不同，就不能直接说“第二轮更好”，只能说“在当前设置下”。

## 7. 常见错误清单

- 同时改优化器和数据配比。
- 预算超限才想停止条件。
- 对照的 token 预算不同。
- 只追求“更好看”的指标。
- 中期不检查，跑完才发现方向错。
- 两轮基线不同却直接比较。

## 前沿模型连接

以下事实来自 [`../../SOURCES.md`](../../SOURCES.md)，未收录项标注“以论文/官方 config 为准”；P5（[`../../projects/p5_frontier_config_lab/TASK.md`](../../projects/p5_frontier_config_lab/TASK.md)）是 Month 07→08 的桥接。第二轮无论选哪个变量，都由 `compare.py` 审计单因素与固定 token 预算。

- **MoE 均衡**：aux-loss-free（load-adjusted bias、无 aux（auxiliary，辅助） loss，验证到 3B/200B tokens，V3 采用，arXiv:2408.15664）vs Switch aux load-balancing（arXiv:2101.03961）vs Mixtral aux + router z-loss（arXiv:2401.04088）；GLM-4.5 用 loss-free balancing（arXiv:2508.06471）；DeepSeekMoE 用细粒度专家 + shared expert（arXiv:2401.06066）。
- **优化器**：Kimi K2 使用 Muon（arXiv:2507.20534，**以论文为准**；尚未写入 `SOURCES.md`）——做 AdamW vs Muon 变量前先核对论文设置。
- **调度**：WSD（Warmup-Stable-Decay，预热-稳定-衰减） vs cosine 是阅读方向；`SOURCES.md` 未收录具体结论，以原论文/官方 config 为准，不凭印象引用数字。
- **固定 token 预算**：`steps = token_budget / (batch_size·seq_len·grad_accum)`；预算锚点 0.1B/20B ≈8–11 GPUh/run、0.5B/50B ≈105–140 GPUh/run（SOURCES §4 推导）。
- **实验落点**：训练复用 `run_ablation.py` + `month_08_pretrain_ablation/train.py`；Mac 48GB 上 tiny demo 自动 cuda→mps（Metal Performance Shaders，Apple GPU 加速后端）→cpu，真实第二轮在 GPU 上跑。

## 8. 自检

- [ ] 选一个第二轮变量，写出机制假设与判别指标。
- [ ] 列出公平对照必须固定的六项。
- [ ] 写清预算、中期检查点、停止/转向条件。
- [ ] 设计一张与第一轮并排的对照表。
- [ ] 说明什么情况下第二轮结果不可与第一轮直接比较。

## 9. 延伸

- 第一轮消融与拐点归因见 Month 10 的 [`KNOWLEDGE.md`](../month_10_ablation_round1/KNOWLEDGE.md)。
- 失败归因见 Month 13 的 [`KNOWLEDGE.md`](../month_13_failure_attribution/KNOWLEDGE.md)。

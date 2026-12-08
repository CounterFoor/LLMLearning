# Month 18 知识详解 · 全真模拟与投递

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_18_mock_interview.md`](../../monthly_tasks/month_18_mock_interview.md)
> 本月代码：[`README.md`](README.md)、[`QA.md`](QA.md)（有提问时创建）
> 本文讲解本月任务涉及的**知识**，不是任务清单；执行步骤与门禁见任务卡。

## 0. 知识地图

| # | 知识点 | 对应材料 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | 4h 模拟流程 | `mock.py` | 时间分配与环节完整 |
| 2 | 五维评分 | `rubric.md` | 平均 ≥3.5，单维 ≥3 |
| 3 | 闭卷推导 | 题库 | MHA/DPO/GRPO/MoE/显存 |
| 4 | 项目答辩 | memo/项目 | 证据链与边界 |
| 5 | 投递决策 | 记录 | 投/再补/换方向有依据 |

## 1. 4h 模拟流程

建议分配：

| 时段 | 内容 |
| --- | --- |
| 0–60 min | 闭卷推导（MHA/backward、DPO、GRPO、MoE、显存估算） |
| 60–180 min | 项目答辩：问题—假设—证据—替代—边界—下一步 |
| 180–240 min | 复盘、评分、错题归档 |

- 全程计时、录音；
- 不看资料、不查答案；
- 项目答辩用真实实验，不编数字。

## 2. 五维评分

| 维度 | 1–2 | 3 | 4–5 |
| --- | --- | --- | --- |
| 推导 | 公式错/缺项 | 完整但有小错 | 完整且能解释边界 |
| 估算 | 公式/单位错 | 假设清楚、数量级对 | 能讨论误差来源 |
| 项目 | 只有结论 | 有假设/证据 | 有替代解释与边界 |
| 表达 | 无结构 | 结构清楚 | 能引导追问、承认不确定 |
| 品味 | 问题泛泛 | 问题具体 | 能判断取舍与停止 |

门禁：平均 ≥3.5，单维 ≥3。

## 3. 闭卷推导要点

- MHA（Multi-Head Attention，多头注意力）：形状链、mask、`1/√dk`、softmax 雅可比；
- DPO（Direct Preference Optimization，直接偏好优化）：BT（Bradley-Terry，Bradley-Terry 模型） → KL（Kullback-Leibler divergence，KL 散度） 目标 → 最优策略 → 代回；
- GRPO（Group Relative Policy Optimization，组相对策略优化）：组内 advantage、ratio、clip、KL；
- MoE（Mixture of Experts，混合专家）：路由、aux（auxiliary，辅助）loss、all-to-all；
- 显存：参数/梯度/优化器/激活/KV（Key-Value，键值）cache。

每项按“符号 → 公式 → 展开 → 边界 → 复杂度”写。

## 4. 项目答辩

用固定链条：

```text
问题：要回答什么
假设：为什么这么认为
证据：哪个实验、什么数字、方差多少
替代解释：还有什么解释，怎么排除
边界：什么条件下不成立
下一步：最值得做的验证
```

- 每个 claim 可追溯到实验编号；
- 失败实验是加分项，不是减分项；
- 被问住时承认不确定，给出验证方法。

## 5. 投递决策

模拟后做三选一：

- **投递**：五维达标、材料可追溯；
- **再补一个月**：某一维明显弱，且有可执行的补强计划；
- **换方向**：多轮模拟显示目标岗位与能力不匹配。

决策记录要写依据、时间和下一步，不凭感觉。

## 6. 材料打磨

- 简历每个项目都能追溯到代码/实验/数字；
- memo 与简历口径一致；
- 不写没跑过的实验、不写无法复现的数字；
- 准备一个 3 分钟和 10 分钟版本的项目介绍。

## 7. 常见错误清单

- mock 太简单/自己放水。
- 不录音、不记录时间。
- 简历写未跑过的实验。
- 没达到分数线就投递。
- 项目答辩只讲成功，不讲失败和边界。
- 决策没有依据。

## 8. 自检

- [ ] 完成一次 4h 计时模拟。
- [ ] 五维评分平均 ≥3.5，单维 ≥3。
- [ ] 每个项目 claim 可追溯到实验编号。
- [ ] 简历/memo 无编造数字。
- [ ] 给出投递/再补/换方向的明确决策与依据。
- [ ] 最弱维度有可执行的补强计划。

## 9. 延伸

- 限时题库见 Month 16 的 [`KNOWLEDGE.md`](../month_16_interview_drills/KNOWLEDGE.md)。
- DeepSeek 设计追问见 Month 17 的 [`KNOWLEDGE.md`](../month_17_deepseek_deepdive/KNOWLEDGE.md)。
- memo 与证据表见 Month 15 的 [`KNOWLEDGE.md`](../month_15_memo_interview/KNOWLEDGE.md)。

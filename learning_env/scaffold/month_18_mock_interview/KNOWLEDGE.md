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
| 6 | 前沿架构/DeepSeek 题组 | `questions.json` 的 `frontier` + Month 17 卡片 | 2–3 题能说出公式/数字、`SOURCES.md` 出处与版本边界 |

## 1. 4h 模拟流程

建议分配：

| 时段 | 内容 |
| --- | --- |
| 0–60 min | 闭卷推导（MHA/backward、DPO、GRPO、MoE、显存估算 + 前沿架构/DeepSeek 专项 2–3 题） |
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
- 显存：参数/梯度/优化器/激活/KV（Key-Value，键值）cache；
- 前沿架构/DeepSeek 专项：从 `frontier` 类别或 Month 17 卡片抽 2–3 题（如 GQA vs MLA cache、DSA、aux-loss-free、FP8 scaling、DualPipe、R1-Zero、DAPO、Dr. GRPO、Qwen3-Next、iRoPE），说出 `SOURCES.md` 出处与版本边界（V4 版本敏感，引用前回查）。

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

## 前沿模型连接

- **闭卷块加入前沿架构/DeepSeek 题组**：10–15 min 抽 2–3 题，来源为 Month 16 `questions.json` 的 `frontier` 类别（q046–q060）或 Month 17 的 10 张三层追问卡；锚点包括 DeepSeek-V3（671B/37B、14.8T tokens、2048 H800 ≈2.664M GPU-hours、PP16/EP64/ZeRO-1/无 TP、FP8 loss 误差 <0.25%）、V3.2 与 DSA（top-k=2048，O(L²)→O(L·k)，1,000 dense + 15,000 sparse warmup ≈943.7B tokens；arXiv:2512.02556）、aux-loss-free、DualPipe、R1-Zero/RLVR、DAPO、Dr. GRPO、Qwen3-Next 3:1 混合、Llama 4 iRoPE、Kimi K2/GLM-4.5、MTP、PD 分离、NSA。
- **版本敏感**：V4 滑窗 + CSA/HCA 交错、mHC 多残差流、1M 上下文（V4-Pro 1.6T/49B、V4-Flash 284B/13B）仅来自公开 config/docs，答题必须说“引用前回查”，不能当已核实论文结论或编造数字。
- **评分兼容**：五维仍是推导/估算/项目/表达/品味；前沿题计入前三维，不新增评分维度，`mock.py --check` 与 `--score 4 4 4 3 3` 保持通过。
- **Mac 48GB 上下文**：本机 Mac 48GB 统一内存只跑 tiny 与 P0–P5 项目实验（`learning_env/projects/`），不是 H100 预算口径；项目答辩先声明硬件/预算。H100 锚点：0.1B/20B ≈8–11 H100 GPU-hours/run、DCLM 400M/8.2B ≈26 H100-hours/run、llm.c GPT-2 124M/10B 8×H100 ≈45min（`SOURCES.md` §3–§4）；不要用 Mac 墙钟冒充 H100 GPU-hours，也不要把 48GB 统一内存与 H100 80GB HBM3 混算。

## 7. 常见错误清单

- mock 太简单/自己放水。
- 不录音、不记录时间。
- 简历写未跑过的实验。
- 没达到分数线就投递。
- 项目答辩只讲成功，不讲失败和边界。
- 决策没有依据。
- 把 Mac 48GB 本机墙钟时间说成 H100 GPU-hours。
- 把 V4 的公开 config/docs 当成已核实论文结论。

## 8. 自检

- [ ] 完成一次 4h 计时模拟。
- [ ] 五维评分平均 ≥3.5，单维 ≥3。
- [ ] 闭卷段答 2 道前沿架构/DeepSeek 题，说出公式/数字、`SOURCES.md` 出处与版本边界。
- [ ] 项目 claim 可追溯到实验编号，并声明 Mac 48GB 本机 tiny 与 H100 预算口径。
- [ ] 简历/memo 无编造数字。
- [ ] 给出投递/再补/换方向的明确决策与依据。
- [ ] 最弱维度有可执行的补强计划。

## 9. 延伸

- 限时题库见 Month 16 的 [`KNOWLEDGE.md`](../month_16_interview_drills/KNOWLEDGE.md)。
- DeepSeek 设计追问见 Month 17 的 [`KNOWLEDGE.md`](../month_17_deepseek_deepdive/KNOWLEDGE.md)。
- memo 与证据表见 Month 15 的 [`KNOWLEDGE.md`](../month_15_memo_interview/KNOWLEDGE.md)。

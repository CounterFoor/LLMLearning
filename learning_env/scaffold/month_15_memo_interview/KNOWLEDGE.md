# Month 15 知识详解 · Memo 与追问

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_15_memo_interview.md`](../../monthly_tasks/month_15_memo_interview.md)
> 本月代码：[`README.md`](README.md)、[`QA.md`](QA.md)（有提问时创建）
> 本文讲解本月任务涉及的**知识**，不是任务清单；执行步骤与门禁见任务卡。

## 0. 知识地图

| # | 知识点 | 对应材料 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | Memo 结构 | `memo_builder.py` | 2–3 页写清问题/方法/结果/机制/失败/边界 |
| 2 | Claim—证据表 | `claim_evidence_table.md` | 每个 claim 有强度与编号 |
| 3 | 证据强度 | 强/中/弱 | 能解释判定标准 |
| 4 | 20 个追问 | `questions.md` | 覆盖动机/变量/证据/替代/边界 |
| 5 | 回答结构 | 模拟追问 | 假设—证据—下一步 |

## 1. Memo 结构

一份 2–3 页技术 memo 的骨架：

```text
1. 问题：要回答什么，为什么重要
2. 方法：数据、模型、变量、对照、预算
3. 结果：主指标 + 曲线 + 方差
4. 机制：为什么可能这样，竞争解释
5. 失败：没 work 的实验与归因
6. 边界：结论在什么条件下成立/不成立
7. 下一步：最值得做的验证
```

要点：

- **失败实验也要写**；只写成功结果会被追问击穿。
- 每个数字可追溯到实验编号/配置。
- 结论带边界条件，不写成绝对判断。

## 2. Claim—证据表

```text
| claim | 证据 | 强度 | 边界 |
| 配比 B 提升数学 | exp10 arm B +3.2 点，3 seed | 中 | 仅 0.1B/20B token |
| 优化器 A 收敛更快 | exp12 达到同 loss 少 15% token | 强 | 仅当前 LR（Learning Rate，学习率）范围 |
```

证据强度：

| 强度 | 含义 |
| --- | --- |
| 强 | 多个 seed/多指标一致，替代解释已排除 |
| 中 | 方向一致但方差较大，或只有单一指标 |
| 弱 | 单 seed/探索性，仅作线索 |

## 3. 20 个追问

追问应覆盖五类：

1. **动机**：为什么做这个，不做会怎样；
2. **变量**：为什么选它，怎么控制混杂；
3. **证据**：数字怎么来，方差多大；
4. **替代解释**：还有什么解释，怎么排除；
5. **边界**：什么情况下结论不成立。

准备方式：每个问题写“假设—证据—下一步”三行，而不是背标准答案。

## 4. 回答结构

压力追问下的稳定结构：

```text
假设：我认为 X 是因为 Y
证据：exp10/exp12 显示 Z，方差是 ...
下一步：如果继续，我会做 W 来验证/排除
```

- 不确定时明确说“不确定”，并给出验证方法；
- 不编数字，不把相关性说成因果；
- 每个回答留一个可追问的抓手，而不是封死。

## 前沿模型连接

前沿事实只能按“claim—证据—边界”写，来源以 `SOURCES.md` 为准（引用前回查官方版本）：

- **V3 架构**：671B / 37B 激活，MLA（Multi-head Latent Attention，多头潜在注意力）+ DeepSeekMoE（256 routed + 1 shared，top-8）+ MTP + FP8，14.8T tokens，2048 H800、约 2.664M H800 GPU-hours（arXiv:2412.19437）。
- **V3.2 与 DSA**：V3.2 架构同 V3.2-Exp，DSA（DeepSeek Sparse Attention，DeepSeek 稀疏注意力）是相对 V3.1-Terminus 的唯一架构变化；V3.2-Exp 用 lightning indexer top-k=2048、O(L²)→O(L·k)，1,000 步 dense warmup + 15,000 步稀疏训练（约 943.7B tokens）（arXiv:2512.02556；V3.2-Exp 技术报告）。
- **V4（版本敏感）**：公开 config/docs 显示滑窗 + CSA/HCA 交错、mHC 多残差流、1M 上下文；V4-Pro 1.6T/49B、V4-Flash 284B/13B。只作“公开材料显示”，引用前回查 model card，不能当已核实论文结论。
- **其他模型**：Qwen3-Next-80B-A3B 为 3:1 Gated DeltaNet/Gated Attention 混合、48 层、512 experts（10 routed + 1 shared）、262K 原生 / YaRN 到 1M；Llama 4 iRoPE 为 3 层 chunked RoPE（chunk 8192）+ 1 层 NoPE 全注意力；Kimi K2 为 1T/32B、384 routed + 1 shared top-8、V3 风格 MLA、15.5T tokens（来源见 `SOURCES.md` §2）。
- **claim—证据表示例**：写 `claim | 证据（来源/日期） | 强度（强/中/弱） | 边界`；V4 一行强度标“弱/版本敏感”。memo 中每个前沿数字必须能回溯到 `SOURCES.md`，否则删除。
- **20 个追问的前沿示例**：V3→V3.2 DSA→V4 的架构变化与证据强度；Qwen3-Next 混合与 Llama 4 iRoPE 的取舍；Kimi K2 15.5T / Llama 3 8B 15T 与 Chinchilla 20 tokens/param 复现警告。`questions.md` 保持 20 问模板，可按需自行追加前沿题；完整示例见任务卡 `前沿模型连接`。
- **项目证据来源**：memo 的自家证据来自 Month 08—15 消融与 P0–P5（`learning_env/projects/`，如 P2 `p2_post_training_tiny/`、P3 `p3_tiny_moe/`）的 tiny 实验；不要把前沿论文数字写成自己的实验结果。

## 5. 常见错误清单

- memo 只写成功结果。
- claim 没有边界条件。
- 追问回答变成背论文。
- 录音不复盘。
- 数字无法追溯到实验。
- 把弱证据说成强结论。

## 6. 自检

- [ ] 用 2–3 页写出 memo 六段结构。
- [ ] 为每个 claim 填证据强度与边界。
- [ ] 列出 20 个追问，覆盖五类。
- [ ] 用“假设—证据—下一步”回答任意三个追问。
- [ ] 录音一次 45–60 分钟追问并复盘卡壳点。
- [ ] 指出自己最弱的两个 claim 并补证据。

## 7. 延伸

- 消融与归因见 Month 10/12/13 的 [`KNOWLEDGE.md`](../month_10_ablation_round1/KNOWLEDGE.md)。
- 面试限时演练见 Month 16 的 [`KNOWLEDGE.md`](../month_16_interview_drills/KNOWLEDGE.md)。

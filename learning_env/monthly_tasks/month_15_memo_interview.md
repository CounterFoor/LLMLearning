# 第 15 月 · Memo 与追问

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 15 月（共 18 月） |
| 阶段 | Phase 2 · 小规模预训练研究 |
| 能力重心 | 证据陈述 + 压力表达 |
| 前置 | 第 14 月：Scaling 外推 |
| 项目轨 | 无新项目（P6 已在 Month 14→15 之间完成）；memo 证据来自 Month 08—15 消融、P0–P5 的 tiny 实验与 P6 的 scaling 预算实验（`learning_env/projects/`）；前沿引用须源自 `SOURCES.md` |
| 本月主线 | 2–3 页技术 memo → 20 个追问 → 45–60min 模拟追问 |
| 下月 | 第 16 月：限时面试题库 |

## 2. 本月能力目标

- 能把 3 组消融、失败日志、checkpoint 分析收敛成 2–3 页 memo。
- 每个 claim 标注证据强度与边界条件。
- 能列出 20 个可能追问，并用“假设—证据—下一步”回答。
- 能在 45–60 分钟连续追问中保持结构。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 盘证据；读 `SOURCES.md` 前沿架构变化（V3→V3.2 DSA→V4 滑窗+CSA+HCA+mHC） | 写 memo 骨架 | 核对数字 | 写 Method/Results |
| 2 | 写机制解释/替代解释；读 Qwen3-Next 3:1 Gated DeltaNet/Gated Attention 混合、Llama 4 iRoPE、Kimi K2 1T/32B/15.5T | 补图表 | 检查证据强度 | 完成 memo 初稿 |
| 3 | 列 20 个追问（含 2–3 个前沿架构题） | 做模拟追问 | 录音复盘 | 修 memo |
| 4 | 复习 | 修表述 | 复核边界 | 45–60min mock + 复盘 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_15/`）

1. 2–3 页技术 memo（问题/方法/结果/机制/失败/边界；前沿引用须能从 `SOURCES.md` 查证）。
2. claim—证据表（强度：强/中/弱；边界条件；前沿事实须写来源与版本日期或“版本敏感/引用前回查”）。
3. 20 个追问清单与回答提纲（含 2–3 个前沿架构/DeepSeek 题，示例见第 8 节）。
4. 45–60min 模拟追问录音/记录与复盘。
5. 下一阶段补题计划。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_15_memo_interview/`
- 文件：`memo_builder.py`、`questions.md`、`README.md`
- 命令：

```bash
python learning_env/scaffold/month_15_memo_interview/memo_builder.py --demo
```

- 模板复用 `learning_env/templates/research_statement.md` 与
  `claim_evidence_table.md`。

## 6. 门禁（通过才进入下月新主题）

- [ ] memo ≤3 页，含失败实验与边界条件。
- [ ] 每个 claim 有证据强度 + 实验编号。
- [ ] 20 个追问覆盖动机/变量/证据/替代解释/边界。
- [ ] mock 中每个回答落到“假设—证据—下一步”。

## 7. 常见失败模式

- memo 只写成功结果。
- claim 没有边界条件。
- 追问回答变成背论文。
- 录音不复盘。

## 前沿模型连接

前沿 memo 不靠“最新”取胜，靠 **claim—证据—边界** 可核对。下列示例全部来自 `SOURCES.md`，引用前回查官方版本：

| claim | 证据（`SOURCES.md`） | 强度 / 边界 | 来源 |
| --- | --- | --- | --- |
| DeepSeek-V3 用 MLA（Multi-head Latent Attention，多头潜在注意力）+ DeepSeekMoE（DeepSeek Mixture of Experts，DeepSeek 混合专家；256 routed + 1 shared，top-8）+ MTP（Multi-Token Prediction，多 token 预测）+ FP8（8-bit Floating Point，8 位浮点），671B 总参 / 37B 激活，14.8T tokens | 论文报告 2048 H800、约 2.664M H800 GPU-hours（含上下文扩展/后训练总计 2.788M） | 强（官方报告）；边界：仅该配置 | arXiv:2412.19437 |
| V3.2 相对 V3.1-Terminus 的唯一架构变化是 DSA（DeepSeek Sparse Attention，DeepSeek 稀疏注意力）；DSA 在 V3.2-Exp 为 lightning indexer top-k=2048、O(L²)→O(L·k) | V3.2 架构与 V3.2-Exp 相同；V3.2-Exp 为 1,000 步 dense warmup + 15,000 步稀疏训练（约 943.7B tokens） | 强；版本敏感：引用前回查 V3.2-Exp 报告与 arXiv:2512.02556 | arXiv:2512.02556；DeepSeek-V3.2-Exp 技术报告（GitHub） |
| V4 公开 config/docs 显示滑窗 + CSA、HCA（公开材料未给出全称，见 GLOSSARY）交错、mHC 多残差流、1M 上下文；V4-Pro 1.6T/49B、V4-Flash 284B/13B | 公开 config/docs，未见完整技术报告 | 弱/版本敏感：只作“公开材料显示”，引用前回查 model card，不能当已核实论文结论 | Hugging Face Transformers DeepSeekV4 docs / model card |
| Qwen3-Next-80B-A3B：3:1 Gated DeltaNet/Gated Attention 混合，48 层；512 experts（10 routed + 1 shared）；262K 原生，YaRN 到 1M；MTP | 官方 blog（2025-09） | 中：厂商博客；边界：该模型配置 | qwenlm.github.io/blog/qwen3_next |
| Llama 4 iRoPE（interleaved Rotary Position Embedding，交错旋转位置编码）= 3 层 chunked RoPE（chunk 8192）+ 1 层 NoPE（No Positional Encoding，无位置编码）全注意力；top-1 MoE（Mixture of Experts，混合专家）+ shared expert；Scout 109B/17B、Maverick 400B/17B | Hugging Face blog（2025-04-05） | 中：官方博客；边界：仅 Scout/Maverick | HF blog llama4-release |
| Kimi K2：1T 总参 / 32B 激活；384 routed + 1 shared，top-8；DeepSeek-V3 风格 MLA；15.5T tokens | arXiv:2507.20534 | 强（论文）；边界：参数/激活以论文 config 为准 | arXiv:2507.20534 |

写法要求：

- **claim—证据表必须标来源**：memo 里每个前沿数字后写“（来源，版本/日期）”；无法从 `SOURCES.md` 查证的数字不写。V4 等版本敏感项写“公开 config/docs，引用前回查”，不能用肯定语气编造论文结论。
- **版本敏感**：V3（2024-12）→ V3.2-Exp/V3.2（2025）→ V4（2026，公开 config/docs）是不同版本；不要混用参数/架构数字（如把 V4 的 1M 上下文写到 V3 上）。
- **20 个追问示例（在 `questions.md` 的 20 问基础上补 2–3 个前沿题，可自行追加/替换）**：
  1. V3 的 MLA→V3.2 DSA→V4 滑窗+CSA+HCA+mHC，每一代架构变化分别在解决什么问题？证据强度如何？（答：V3 见 arXiv:2412.19437；V3.2 DSA 见 arXiv:2512.02556；V4 仅公开 config/docs，版本敏感，引用前回查）
  2. Qwen3-Next 的 3:1 Gated DeltaNet/Gated Attention 混合与 Llama 4 iRoPE 各自取舍是什么？（答：线性注意力/混合滑窗降成本 vs 长上下文外推；证据以官方 blog 为主，注意边界）
  3. 你能用哪条 `SOURCES.md` 事实支撑“数据/参数配比影响 scaling”的 claim？（答：Kimi K2 15.5T tokens、Llama 3 8B 15T tokens（约 1,875/param）与 Chinchilla 20 tokens/param 的复现警告——arXiv:2507.20534 / arXiv:2404.10102 / Llama 3 报告）

`questions.md` 是 20 问模板，保持 20 问；前沿题示例放在本卡与 `KNOWLEDGE.md` 的 `前沿模型连接`，需要时可自行在 `questions.md` 追加。

## 8. 与前后的关系

- 前置：第 14 月：Scaling 外推
- 后续：第 16 月：限时面试题库
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。
- 项目轨：P0–P5 已在 Month 02—08 插入、P6 已在 Month 14→15 之间完成（`learning_env/projects/`），本月不新增项目；memo 的证据可回引 P0–P5 的 tiny 实验、P6 的 scaling 预算实验与 Month 08—15 消融。

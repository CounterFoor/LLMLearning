# 第 18 月 · 全真模拟与投递

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 18 月（共 18 月） |
| 阶段 | Phase 3 · 面试形态化 |
| 能力重心 | 综合压力 + 决策 |
| 前置 | 第 17 月：项目追问与 DeepSeek 专项 |
| 项目轨 | 无新项目；模拟面项目段可回引 P0–P5（如 P4 `p4_inference_lab`、P5 `p5_frontier_config_lab`）与 Month 08—15 消融闭环；Mac 48GB 本地 tiny 证据单独标注 |
| 本月主线 | 4h 全真模拟 → 五维评分 → 简历/memo 打磨 → 投递决策 |
| 下月 | 进入投递/下一轮闭环 |

## 2. 本月能力目标

- 能在 4 小时内完成闭卷推导 + 项目答辩 + 复盘。
- 五维评分（推导/估算/项目/表达/品味）平均 ≥3.5，单维度 ≥3。
- 能在闭卷段回答前沿架构/DeepSeek 专项题（DSA、aux-loss-free、FP8 scaling、MTP、Qwen3-Next 混合、R1-Zero/DAPO/Dr. GRPO），并说明版本边界（V4 版本敏感）与 `SOURCES.md` 出处。
- 能根据 mock 结果决定“投递/再补一个月/换方向”。
- 能把简历、memo、项目链接整理成可投递材料。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 复习错题/公式卡（含前沿题） | 修项目代码/复现 | 预跑核心结果（Mac 48GB 只跑 tiny，记录硬件/预算上下文） | 简历/memo 更新 |
| 2 | 模拟面准备（前沿架构/DeepSeek 题卡） | 修演示/图表 | 计时练习 | 找 mock 面试官 |
| 3 | 4h 全真模拟（闭卷段含前沿架构/DeepSeek 类别） | 记录全程 | 评分 | 复盘 |
| 4 | 补最弱维度 | 修材料 | 投递决策 | 下一轮计划 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_18/`）

1. 4h 全真模拟记录与五维评分表（闭卷段含前沿架构/DeepSeek 题）。
2. 简历、memo、项目链接的最终版（注明运行环境：Mac 48GB 本地 tiny 与租卡预算口径分开）。
3. 最弱维度补强计划。
4. 投递决策记录（投哪里/何时/是否需要再补）。
5. 18 个月总体复盘（可选）。
6. 硬件/预算上下文说明：Mac 48GB 只跑 tiny/P0–P5 级实验；H100 预算按 `SOURCES.md` 锚点（0.1B/20B ≈8–11 H100 GPU-hours/run；DCLM 400M/8.2B ≈26 H100-hours/run；llm.c GPT-2 124M/10B 8×H100 ≈45min）——不要把本机墙钟时间写成 H100 GPU-hours。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_18_mock_interview/`
- 文件：`mock.py`、`rubric.md`、`README.md`
- 命令：

```bash
python learning_env/scaffold/month_18_mock_interview/mock.py --check
python learning_env/scaffold/month_18_mock_interview/mock.py --plan
python learning_env/scaffold/month_18_mock_interview/mock.py --score 4 4 4 3 3
```

## 6. 门禁（通过才进入下月新主题）

- [ ] 4h 模拟完成，五维平均 ≥3.5，单维度 ≥3。
- [ ] 闭卷段含至少 2 道前沿架构/DeepSeek 题，能说出 `SOURCES.md` 出处与版本边界。
- [ ] 简历/memo 无编造数字；每个 claim 可追溯。
- [ ] 有明确的投递/再补决策。
- [ ] 最弱维度有可执行的补强计划。

## 7. 常见失败模式

- mock 太简单/自己放水。
- 不录音、不记录时间。
- 简历写未跑过的实验。
- 没达到分数线就投递。

## 前沿模型连接

4h 模拟的闭卷段（0:00–1:30）新增“前沿架构/DeepSeek 专项”题组（10–15 min，2–3 题），从 Month 16 `questions.json` 的 `frontier` 类别（q046–q060）或 Month 17 的 10 张三层追问卡抽取：

- 候选锚点（全部来自 `SOURCES.md`）：GQA（Grouped-Query Attention，分组查询注意力） vs MLA（Multi-head Latent Attention，多头潜在注意力） cache 算账、DeepSeek-V3（671B/37B、14.8T tokens、2048 H800 ≈2.664M H800 GPU-hours、PP=16/EP=64/ZeRO-1/无 TP、FP8（8-bit Floating Point，8 位浮点）loss 误差 <0.25%）、V3.2 与 DSA（DeepSeek Sparse Attention，DeepSeek 稀疏注意力；top-k=2048，O(L²)→O(L·k)，1,000 dense + 15,000 sparse warmup ≈943.7B tokens；arXiv:2512.02556）、aux-loss-free、DualPipe bubble、R1-Zero/RLVR、DAPO、Dr. GRPO、Qwen3-Next 3:1 混合、Llama 4 iRoPE、Kimi K2/GLM-4.5、MTP（Multi-Token Prediction，多 token 预测）、PD（Prefill-Decode，预填充-解码）分离、NSA。
- 版本敏感项：DeepSeek-V4 的滑窗 + CSA/HCA（公开材料未给出全称）交错、mHC 多残差流、1M 上下文（V4-Pro 1.6T/49B、V4-Flash 284B/13B）仅来自公开 config/docs；答题时必须说“公开材料显示、引用前回查”，不能当已核实论文结论或编造数字。
- 五维评分不变：前沿题仍计入“推导正确性/系统估算/研究品味”，不新增维度、不改 `mock.py` 评分接口；`mock.py --check` 与 `--score 4 4 4 3 3` 保持通过。

**Mac 48GB 上下文**：本机 Mac 48GB 统一内存只用于 tiny 与 P0–P5 项目实验（`learning_env/projects/`），不是 H100 预算口径。项目答辩先报硬件/预算：如“本地 Mac 48GB tiny 验证管线，H100 预算按 `SOURCES.md` 锚点估算（0.1B/20B ≈8–11 H100 GPU-hours/run、DCLM 400M/8.2B ≈26 H100-hours/run、llm.c GPT-2 124M/10B 8×H100 ≈45min）”。不要把 Mac 墙钟时间换算成 H100 GPU-hours，也不要把 48GB 统一内存与 H100 80GB HBM3 的数字混用。

## 8. 与前后的关系

- 前置：第 17 月：项目追问与 DeepSeek 专项
- 后续：进入投递/下一轮闭环
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。
- 项目轨：P0–P5 已在 Month 02—08 插入（`learning_env/projects/`），本月不新增项目；模拟面的项目段可回引 P0–P5 的 tiny 实验与 Month 08—15 消融，并声明 Mac 48GB 本机与 H100 预算口径。

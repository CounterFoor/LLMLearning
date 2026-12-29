# 第 11 月 · Checkpoint 分析

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 11 月（共 18 月） |
| 阶段 | Phase 2 · 小规模预训练研究 |
| 能力重心 | 能力轨迹 + 替代解释 |
| 前置 | 第 10 月：第一轮消融 |
| 项目轨 | 无新项目（P0–P5 在 Month 02—08）；轨迹数据来自 Month 08 的 `--save_every` checkpoint |
| 本月主线 | 多 checkpoint 评估 → 能力分化轨迹 → 替代解释检验 |
| 下月 | 第 12 月：第二轮消融 |

## 2. 本月能力目标

- 能在训练过程中保存多个 checkpoint，并用固定 eval harness 评估。
- 能画能力随 token 数/训练进度的轨迹，识别相变/饱和/遗忘。
- 能检验至少 2 个替代解释（学习率、数据顺序、评估噪声、checkpoint 选择）。
- 能区分“能力出现”与“评估指标变得敏感”。
- 能把训练日程/精度变化（如 dense→稀疏 warmup、FP8 vs BF16 误差量级）列为替代解释，而不是直接称为能力相变。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 设计 checkpoint 间隔/评估切片；读现代训练诊断锚点（V3 FP8 vs BF16 loss 误差 <0.25%、MTP、DSA 1,000 步 dense + 15,000 步稀疏约 943.7B tokens 的日程示例；见“前沿模型连接”） | 加 checkpoint 保存/评估 | 跑首批 checkpoint | 写分析计划 + 对照 `EVAL_CHECKLIST.md` 自查评测 |
| 2 | 画能力轨迹 | 实现评估脚本 | 检查相变/饱和；对照 FP8 误差量级判断差异是否值得解读 | 写轨迹报告 |
| 3 | 列替代解释 | 做学习率/数据顺序对照 | 评估噪声/方差；检验“日程切换”替代解释 | 写替代解释表 |
| 4 | 复习 | 修分析 | 复核 | 2h 图表答辩 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_11/`）

1. checkpoint 保存/评估脚本与配置。
2. 能力 vs token/step 轨迹图（至少 2 个能力切片）。
3. 替代解释检验表（≥2 个，含结果）。
4. 2h 图表答辩记录。
5. 对“哪个拐点最可信”的一段话结论。
6. （可选·前沿）用 DSA dense→稀疏日程或 FP8 误差量级写一条“替代解释”检验。
7. 评测审计自查记录：按 `EVAL_CHECKLIST.md` 对本月 eval harness 逐项勾选（评测集版本/指纹与留存、切片覆盖、污染检查、pass@k、grader 一致性、多种子 95% CI、holdout 纪律），并附 `eval_audit.py --demo` 的报告要点。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_11_checkpoint_analysis/`
- 文件：`analyze.py`、`selfcheck.py`、`eval_audit.py`、`EVAL_CHECKLIST.md`、`README.md`
- 命令：

```bash
python learning_env/scaffold/month_11_checkpoint_analysis/analyze.py --demo
python learning_env/scaffold/month_11_checkpoint_analysis/selfcheck.py
python learning_env/scaffold/month_11_checkpoint_analysis/eval_audit.py --check
python learning_env/scaffold/month_11_checkpoint_analysis/eval_audit.py --demo \
    --out learning_env/scaffold/month_11_checkpoint_analysis/artifacts/eval_audit_demo.json
```

- 演示用合成的 checkpoint 曲线；真实分析接 `month_08` 保存的 checkpoint。
- 小项目回看：P5 `learning_env/projects/p5_frontier_config_lab/TASK.md`（Month 07→08 桥接）。
- Mac 48GB：`analyze.py --demo` 为纯 NumPy 可跑；真实 checkpoint 评估接 `month_08_pretrain_ablation/eval.py`，设备自动 cuda→mps（Metal Performance Shaders，Apple GPU 加速后端）→cpu。

### 评测审计（CS336 Evaluation 借鉴）

借鉴 Stanford CS336 Spring 2026 lecture 12 / A4 的评测实践，检查评测数字本身是否可信
（缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)）：

- 工具：[`../scaffold/month_11_checkpoint_analysis/eval_audit.py`](../scaffold/month_11_checkpoint_analysis/eval_audit.py)
  —— `--check` 跑 12 项确定性自检（期望 `All 12 checks PASS`，约 0.3 s）；`--demo` 用合成评测集
  （60 题 = 5 个 domain 切片 × 12，seed=0）跑完整审计并写 JSON 到 `artifacts/eval_audit_demo.json`（约 0.35 s）。
- 清单：[`../scaffold/month_11_checkpoint_analysis/EVAL_CHECKLIST.md`](../scaffold/month_11_checkpoint_analysis/EVAL_CHECKLIST.md)
  —— A 固定评测集与版本、B 切片、C 污染、D pass@k（Pass at k，k 次采样中至少一次通过）、
  E grader（评分器）一致性、F 多种子与 95% CI（Confidence Interval，置信区间）、G 报告差异、
  H holdout 纪律、I 复现；每条附理由与对应函数/JSON 字段，末尾列明诚实边界。
- Demo 指标（seed=0，合成数据，不是任何真实模型能力的证据）：评测集指纹 `818deae4fa40...`
  重建匹配、v2 留存 59/60（98.3%）、覆盖 100%（每切片 12 题）、n=4 词 n-gram 污染 2/60（3.3%，
  flagged `code-004`、`math-002`）、pass@1/5/10 = 0.453/0.937/1.000（n=10）、按切片 pass@1
  web 0.617 / dialogue 0.492 / wiki 0.458 / code 0.358 / math 0.342、grader A-vs-B agreement 0.933
  （kappa 0.865）、B 重复 0.867（kappa 0.733）、多种子 n=5：baseline 0.415±0.010、treatment
  0.454±0.002、delta +0.040 CI [+0.030,+0.049]、math 切片 delta +0.004 CI 含 0、告警 2 条。
- 真实使用时：把合成输入换成真实评测题、训练语料、grader 标签与多种子运行，直接 import
  `eval_audit.py` 中的函数，并逐项对照 `EVAL_CHECKLIST.md`。

## 6. 门禁（通过才进入下月新主题）

- [ ] 至少 2 个替代解释被实际检验（不是口头说说）。
- [ ] 能指出一个拐点并给出证据/反证。
- [ ] 评估 harness 在所有 checkpoint 上一致。
- [ ] 结论包含“在什么条件下不成立”。
- [ ] `eval_audit.py --check` 12/12 PASS；对照 `EVAL_CHECKLIST.md` 能说出本月评测在评测集版本、切片覆盖、污染、grader 一致性、多种子 CI、holdout 纪律上各缺什么。
- [ ] （可选·前沿）能说出一个公开日程/精度变化锚点（如 V3 FP8 误差 <0.25%、DSA warmup 日程），并把它转成一个可检验的替代解释。

## 7. 常见失败模式

- 只在最终 checkpoint 评估。
- 用不同 prompt/解码参数比较不同 checkpoint。
- 把评估噪声当能力相变。
- 只挑支持自己假设的 checkpoint。
- 报告 delta 不带置信区间；评测集改题不记版本/指纹；把 pass@k 随 k 增大说成模型提升。

## 前沿模型连接

以下事实来自 `../SOURCES.md`（引用前回查原始论文/技术报告）；P5（`../projects/p5_frontier_config_lab/TASK.md`）是 Month 07→08 的桥接，不插在 Month 08—12 之间。公开训练案例只作为“替代解释/日程敏感性”的类比，不替代你自己的 checkpoint 证据。

- **精度诊断量级**：DeepSeek-V3 的 FP8（8-bit Floating Point，8 位浮点）相对 BF16（Brain Floating Point 16，16 位脑浮点）loss 误差 <0.25%（arXiv:2412.19437）——比较不同精度 arm 的 checkpoint 曲线时，差异小于该量级不应轻易称为相变（教学解释）。
- **MTP 辅助目标**：DeepSeek-V3（arXiv:2412.19437）、GLM-4.5（arXiv:2508.06471）、Qwen3-Next（qwenlm.github.io/blog/qwen3_next，2025-09）都带 MTP（Multi-Token Prediction，多 token 预测）；若自己加辅助头，按头/按能力切片记录轨迹。
- **日程即替代解释**：DeepSeek-V3.2-Exp 的 DSA（DeepSeek Sparse Attention，DeepSeek 稀疏注意力）用 lightning indexer 选 top-k=2048 个 KV（Key-Value，键-值）token，1,000 步 dense warmup + 15,000 步稀疏训练（约 943.7B tokens）（DeepSeek-V3.2-Exp 技术报告，GitHub `deepseek-ai/DeepSeek-V3.2-Exp`）；dense→稀疏切换可能在曲线上伪装成“能力相变”，应作为日程/优化效应检验。
- **单变量范例**：DeepSeek-V3.2 相对 V3.1-Terminus 的唯一架构变化是 DSA（arXiv:2512.02556），适合对照“单变量改动 + 轨迹分析”的写法。
- **实验落点**：Month 08 的 `--save_every N` 生成 `artifacts/checkpoints/step_XXXXXX.pt`，用固定 harness 评估后写入 CSV，再交给 `analyze.py`；Mac 48GB 上自动 cuda→mps→cpu。

## 8. 与前后的关系

- 前置：第 10 月：第一轮消融
- 后续：第 12 月：第二轮消融
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。
- 项目轨：无新项目插入（P0–P5 在 Month 02—08）；轨迹数据来自 Month 08 的 `--save_every` checkpoint 与固定 eval harness。

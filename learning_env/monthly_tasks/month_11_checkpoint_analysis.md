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
| 1 | 设计 checkpoint 间隔/评估切片；读现代训练诊断锚点（V3 FP8 vs BF16 loss 误差 <0.25%、MTP、DSA 1,000 步 dense + 15,000 步稀疏约 943.7B tokens 的日程示例；见“前沿模型连接”） | 加 checkpoint 保存/评估 | 跑首批 checkpoint | 写分析计划 |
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

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_11_checkpoint_analysis/`
- 文件：`analyze.py`、`README.md`
- 命令：

```bash
python learning_env/scaffold/month_11_checkpoint_analysis/analyze.py --demo
```

- 演示用合成的 checkpoint 曲线；真实分析接 `month_08` 保存的 checkpoint。
- 小项目回看：P5 `learning_env/projects/p5_frontier_config_lab/TASK.md`（Month 07→08 桥接）。
- Mac 48GB：`analyze.py --demo` 为纯 NumPy 可跑；真实 checkpoint 评估接 `month_08_pretrain_ablation/eval.py`，设备自动 cuda→mps（Metal Performance Shaders，Apple GPU 加速后端）→cpu。

## 6. 门禁（通过才进入下月新主题）

- [ ] 至少 2 个替代解释被实际检验（不是口头说说）。
- [ ] 能指出一个拐点并给出证据/反证。
- [ ] 评估 harness 在所有 checkpoint 上一致。
- [ ] 结论包含“在什么条件下不成立”。
- [ ] （可选·前沿）能说出一个公开日程/精度变化锚点（如 V3 FP8 误差 <0.25%、DSA warmup 日程），并把它转成一个可检验的替代解释。

## 7. 常见失败模式

- 只在最终 checkpoint 评估。
- 用不同 prompt/解码参数比较不同 checkpoint。
- 把评估噪声当能力相变。
- 只挑支持自己假设的 checkpoint。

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

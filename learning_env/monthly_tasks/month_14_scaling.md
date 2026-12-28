# 第 14 月 · Scaling 外推

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 14 月（共 18 月） |
| 阶段 | Phase 2 · 小规模预训练研究 |
| 能力重心 | 拟合 + 风险判断 |
| 前置 | 第 13 月：失败归因 |
| 项目轨 | 无新项目；10× 方案可回引 P5 `p5_frontier_config_lab` 的配置/估算模板；Mac 48GB 上只跑 tiny/0.05B–0.1B 级 smoke |
| 本月主线 | 拟合小曲线 → 设计 10× 算力方案 → 重估成本 → 列风险 |
| 下月 | 第 15 月：Memo 与追问 |

## 2. 本月能力目标

- 能用 3–5 个点拟合幂律/Chinchilla 式曲线，说明拟合假设。
- 能设计一个 10× 算力的放大方案（模型/数据/并行/预算）。
- 能指出外推风险：数据瓶颈、超参未缩放、评估污染、架构变化。
- 能给出“如果趋势成立，应该看到什么”的可检验预测。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 读 Chinchilla/Kaplan/复现警告；对照 `SOURCES.md` 锚点（V3 671B/37B/14.8T ≈2.664M H800 GPU-hours；Llama 3 405B 最高 16,384 H100、38–43% BF16（Brain Floating Point 16，16 位脑浮点）算力利用率） | 跑 `fit_scaling.py` demo | 拟合小曲线 | 写拟合假设 |
| 2 | 设计 10× 方案 | 估算显存/FLOPs（Floating Point Operations，浮点运算次数）/成本；对照 DCLM 400M/8.2B ≈26 H100-hours/run、llm.c GPT-2 124M/10B 8×A100 ≈90min / 8×H100 ≈45min | 检查可行性（Mac 48GB 只跑 tiny smoke） | 写方案草稿 |
| 3 | 列风险与验证点；对照 Kimi K2 1T/32B/15.5T tokens 的数据/参数比 | 做敏感性分析 | 找外推反例 | 写风险清单 |
| 4 | 复习 | 修拟合 | 复核 | 2h 外推题答辩 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_14/`）

1. 小规模曲线拟合（至少 3 个点）与参数/残差。
2. 10× 算力放大方案（模型、数据、并行、预算；用 `SOURCES.md` 锚点校准量级，并分开标注 Mac 48GB 本地 tiny 与 H100/租卡口径）。
3. 外推风险清单与可检验预测。
4. 2h 外推题答辩记录。
5. 成本重估表（按 H100 989 TFLOPS dense BF16、30–40% MFU 与 2026 年末约 $3.25–3.45/h；跑前重新询价）。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_14_scaling/`
- 文件：`fit_scaling.py`、`selfcheck.py`、`README.md`
- 命令：

```bash
python learning_env/scaffold/month_14_scaling/selfcheck.py
python learning_env/scaffold/month_14_scaling/fit_scaling.py --demo
```

## 6. 门禁（通过才进入下月新主题）

- [ ] 拟合假设明确（哪些量固定、哪些按规则缩放）。
- [ ] 10× 方案有预算/显存/数据量估算。
- [ ] 至少 3 个外推风险，且可检验。
- [ ] 能说出“趋势不成立时应该看到什么”。

## 7. 常见失败模式

- 把小子模型曲线无条件外推。
- 忽略数据瓶颈/重复 epoch。
- 超参没有随规模调整。
- 只给预测，不给验证点。

## 前沿模型连接

`SOURCES.md` 中可直接用于校准 10× 方案的公开 scaling 锚点（引用前回查官方来源）：

| 锚点 | 数字 | 来源 |
| --- | --- | --- |
| DeepSeek-V3 | 671B 总参 / 37B 激活；14.8T tokens；2048 H800；约 2.664M H800 GPU-hours（含上下文扩展/后训练总计 2.788M）；PP（Pipeline Parallelism，流水线并行）=16、EP（Expert Parallelism，专家并行）=64、ZeRO（Zero Redundancy Optimizer，零冗余优化器）-1、无 TP（Tensor Parallelism，张量并行） | arXiv:2412.19437 |
| Llama 3 405B | 最高 16,384 H100；38–43% BF16 MFU（Model FLOPs Utilization，模型浮点运算利用率）；总计 30.84M H100-hours | arXiv:2407.21783 |
| DCLM（DataComp-LM，DataComp 语言模型数据集） | 400M 参数 / 8.2B tokens ≈ 26 H100-hours/run；400M 模型能可靠区分数据质量 | arXiv:2406.11794 |
| llm.c GPT-2 | 124M / 10B FineWeb tokens：8×A100 约 90 分钟（约 $20），8×H100 约 45 分钟 | github.com/karpathy/llm.c |
| Kimi K2 | 1T / 32B 激活；384 routed + 1 shared，top-8；DeepSeek-V3 风格 MLA（Multi-head Latent Attention，多头潜在注意力）；15.5T tokens | arXiv:2507.20534 |
| 复现警告 | Chinchilla 常数不一致；部署最优常远超 20 tokens/param；Llama 3 8B 用 15T tokens（~1,875/param） | arXiv:2404.10102；Llama 3 报告 |

10× 方案与 Mac 48GB 口径：

- 预算锚点（H100 dense BF16 989 TFLOPS、MFU 30–40%，不是 1,979 稀疏峰值）：0.1B/20B tokens 约 8–11 H100 GPU-hours/run；0.05B/10B tokens 按 6ND 推导约 2–3 GPU-hours/run；0.5B/50B tokens 约 105–140 GPU-hours/run（`SOURCES.md` §3–§4）。
- Mac 48GB（本机统一内存，不属于 `SOURCES.md` 事实）只做 tiny 与 0.05B–0.1B 级 smoke/配置演练（可回引 P5 `learning_env/projects/p5_frontier_config_lab/`）：0.1B 模型混合精度 Adam 状态按 16 B/param 约 1.6 GB，加激活/临时缓冲可放进 48 GB；但本机吞吐不是 H100，墙钟时间不能换算成 H100 GPU-hours。
- 10× 方案至少对齐一个公开锚点（如 DCLM 400M/8.2B ≈26 H100-hours/run 或 0.1B/20B ≈8–11 GPU-hours/run），写清 MFU、数据重复率与评估污染风险；不要用 Mac 墙钟或 tiny 曲线直接外推到 0.4B 以上。

## 8. 与前后的关系

- 前置：第 13 月：失败归因
- 后续：第 15 月：Memo 与追问
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。
- 项目轨：P0–P5 已在 Month 02—08 插入（`learning_env/projects/`），本月不新增项目；10× 方案可回引 P5 的配置/估算模板，Mac 48GB 只作 tiny 演练。

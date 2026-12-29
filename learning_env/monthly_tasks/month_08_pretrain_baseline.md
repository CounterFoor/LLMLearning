# 第 08 月 · 预训练立项与 baseline

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 08 月（共 18 月） |
| 阶段 | Phase 2 · 小规模预训练研究 |
| 能力重心 | 问题定义 + 实验设计 |
| 前置 | 第 07 月：综合压力与项目提案 + P5（`p5_frontier_config_lab`） |
| 项目轨 | P5 `p5_frontier_config_lab`（Month 07→08，前置完成）；任务卡见 `learning_env/projects/p5_frontier_config_lab/TASK.md` |
| 本月主线 | 选课题 → 复现 baseline → 固定 eval harness → 立项答辩 |
| 下月 | 第 09 月：数据与训练管线 |

## 2. 本月能力目标

- 能把一个宽泛方向收窄成可证伪假设、≤2 个变量、明确预算的课题。
- 能复现一个 0.05B–0.1B 级 baseline，并固定 token 预算/seed/eval。
- 能写清楚“什么结果会让你停止或转向”。
- 能解释 baseline 的每个配置选择，而不是照抄。
- 能把本地 baseline 的规模/预算对照现代预训练配方锚点（DeepSeek-V3、Llama 3、Kimi K2、Qwen3、DCLM（DataComp-LM，DataComp 语言模型数据集）、llm.c），并说明差异。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 读 2–3 篇候选课题论文；读现代预训练配方锚点（DeepSeek-V3、Llama 3、Kimi K2、Qwen3、DCLM、llm.c；见“前沿模型连接”） | 跑 `month_08` tiny 配置 | 复现 baseline loss 曲线；Mac 48GB 用 MPS（Metal Performance Shaders，Apple GPU 加速后端）跑 tiny/debug_1m 测内存/吞吐（真实训练在 GPU（Graphics Processing Unit，图形处理器）） | 写立项一页纸 |
| 2 | 设计变量与对照 | 固定 eval harness/日志 | 跑 100 step smoke | 写实验设计单 |
| 3 | 预注册假设与预测 | 搭数据/配置冻结 | 预算与时间估算（对照“前沿模型连接”的 GPUh 锚点；跑前重新询价） | 立项答辩 |
| 4 | 复习 | 修管线 | 复核 baseline | 2h 立项答辩 + 复盘 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_08/`）

1. 立项一页纸：问题、竞争假设、变量 ≤2、预算、停止条件。
2. 可复现 baseline：配置、seed、token 预算、eval harness、日志。
3. 100 step smoke test 记录。
4. 2h 立项答辩记录与修改后的提案。
5. `workspace/month_08/` 下的配置与日志。
6. （可选·前沿）一个公开预训练配方/小规模锚点的对照表（模型、数据 tokens、硬件、预算、可复现级别）。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_08_pretrain_ablation/`
- 文件：`model.py`、`config.py`、`data.py`、`train.py`、`eval.py`、`selfcheck.py`、`README.md`
- 命令：

```bash
python learning_env/scaffold/month_08_pretrain_ablation/selfcheck.py
python learning_env/scaffold/month_08_pretrain_ablation/train.py --preset tiny --steps 100
python learning_env/scaffold/month_08_pretrain_ablation/eval.py --batches 5
```

- 真实数据用 uint16 `.bin`；tiny 是合成周期任务，只验证管线。
- 设备自动选择：CUDA → MPS（Metal Performance Shaders，Apple GPU 加速后端）→ CPU；`--device` 可显式覆盖。autocast 仅 CUDA 开启，CPU/MPS 保持 float32。
- Mac 48GB：用 `--preset tiny` 或 `debug_1m` 做 smoke 并记录峰值内存/吞吐；`small_100m`/`medium_300m` 的真实训练需要租用 NVIDIA GPU。
- 前置小项目：P5 `learning_env/projects/p5_frontier_config_lab/TASK.md`（Month 07→08 桥接）。
- 固定 eval harness 的评测审计清单见 Month 11 的 [`../scaffold/month_11_checkpoint_analysis/EVAL_CHECKLIST.md`](../scaffold/month_11_checkpoint_analysis/EVAL_CHECKLIST.md) 与工具 [`../scaffold/month_11_checkpoint_analysis/eval_audit.py`](../scaffold/month_11_checkpoint_analysis/eval_audit.py)（评测集版本/指纹与留存、切片覆盖、污染检查、pass@k（Pass at k，k 次采样中至少一次通过）、grader 一致性、多种子 95% CI（Confidence Interval，置信区间）、holdout 纪律）。

## 6. 门禁（通过才进入下月新主题）

- [ ] 假设可证伪；变量 ≤2；预算 ≤500 GPUh；有停止条件。
- [ ] baseline 在固定 token 预算/seed 下可复跑。
- [ ] eval harness 的 prompt/解码/指标已冻结（对照 Month 11 [`EVAL_CHECKLIST.md`](../scaffold/month_11_checkpoint_analysis/EVAL_CHECKLIST.md) 自查：评测集指纹/留存、切片覆盖、污染、多种子 CI）。
- [ ] `selfcheck.py` 5/5 PASS。
- [ ] （可选·前沿）能把 tiny baseline 的规模/预算对照一个公开锚点（DCLM 400M/8.2B 或 llm.c GPT-2 124M/10B），并注明模型/数据/硬件差异。

## 7. 常见失败模式

- 课题太大，8 个月做不完。
- baseline 没复现就改模型。
- eval 没固定，结果不可比。
- 没有停止条件，无限加实验。

## 前沿模型连接

以下事实来自 `../SOURCES.md`（引用前回查原始论文/model card）；P5（`../projects/p5_frontier_config_lab/TASK.md`）是 Month 07→08 的桥接，不插在 Month 08—12 之间。本月的 baseline 与预算设计可直接对照下列锚点，但不要拿大模型数字冒充本地 baseline。

- **训练配方（大模型）**：DeepSeek-V3 671B/37B，14.8T tokens + MLA（Multi-head Latent Attention，多头潜在注意力） + MoE（Mixture of Experts，混合专家，256 routed + 1 shared，top-8） + FP8（8-bit Floating Point，8 位浮点） + MTP（Multi-Token Prediction，多 token 预测） + aux-loss-free balancing（arXiv:2408.15664） + DualPipe（Dual Pipeline，双向流水线）；2048 H800、约 2.664M H800 GPU-hours（arXiv:2412.19437）。Llama 3 8B 用 15T tokens（约 1,875 tokens/param），405B 最高 16,384 H100、38–43% BF16（Brain Floating Point 16，16 位脑浮点）MFU（Model FLOPs Utilization，模型浮点运算利用率）（arXiv:2407.21783）。Kimi K2 15.5T tokens（arXiv:2507.20534）。Qwen3 32K 原生，YaRN（Yet another RoPE extensioN，另一种 RoPE 扩展方法） + Dual Chunk Attention 到 131K（arXiv:2505.09388）。
- **公开小规模锚点**：DCLM 400M/8.2B tokens 约 26 H100-hours/run，400M 模型能可靠区分数据质量（arXiv:2406.11794）；llm.c 复现 GPT-2 124M/10B FineWeb tokens，8×A100 约 90 分钟、8×H100 约 45 分钟（github.com/karpathy/llm.c）。
- **预算锚点**：0.1B/20B tokens 约 1.2e19 FLOPs（Floating Point Operations，浮点运算次数），H100 dense 989 TFLOPS（Tera Floating Point Operations per Second，每秒万亿次浮点运算）、MFU 30–40% 时约 8–11 GPUh/run，10 runs 约 80–110 GPUh（SOURCES §4 推导）；0.5B/50B tokens 约 105–140 GPUh/run。
- **实验钩子**：Mac 48GB 上用 MPS 跑 `tiny`/`debug_1m` 预设，记录峰值内存与吞吐（设备顺序 cuda→mps→cpu；autocast 仅 CUDA）；真实 0.1B 级 baseline 在租用 GPU 上跑，用 `--tokens` 固定 token 预算。
- **P5 衔接**：`learning_env/projects/p5_frontier_config_lab/TASK.md` 的配置/估算卡可作为立项时“为什么选这些超参”的对照。

## 8. 与前后的关系

- 前置：第 07 月：综合压力与项目提案；P5 小项目（`learning_env/projects/p5_frontier_config_lab/TASK.md`）
- 后续：第 09 月：数据与训练管线
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。
- 项目轨：P5 在 Month 07→08 之间完成，结论带回本月立项；Month 08 之后没有新项目插入。

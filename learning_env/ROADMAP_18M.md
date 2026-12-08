# 18 个月路线（Month 01—18，2026-12 → 2028-06）

> 缩写全称见 [`GLOSSARY.md`](GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 依据：`../DS_jd_target.md`（原始 18 个月目标）＋2025–2026 公开资料核查
> （见 `SOURCES.md`，事实与推测分开标注）。
>
> 命名：任务卡 `month_XX_能力.md`，脚手架 `month_XX_能力/`。旧 12 个月研究材料
> 已删除，不再作为主线。

## 0. 起点

路线从 Month 01（反向传播与梯度检查）开始。Month 01 是前置基础；完成后按
Month 02—18 的顺序执行。每月的任务卡、脚手架和门禁都在对应文件里，不在此处
记录个人进度。

## 1. 运行点与时间

`DS_jd_target.md` 假设每周 5 条 × 2h ≈ 10h/周。本路线：

- **主运行点**：18 个月、5 条/周（工作日 2 条 D/C，周末 3 条 E/R/Q）。
- **压缩选项**：每周 7 条 → 约 12–14 个月；阶段二消融闭环不能省。
- **最低可行**：每周 3 条 → 约 28–30 个月；只适合保持连续性。

按 **每月 4 周 × 18 个月 = 72 周 + 6 周缓冲 = 78 周**：

```
Month 01—07   week 1–28    → 2027-06-21
Month 08—15   week 29–60   → 2028-01-31
Month 16—18   week 61–72   → 2028-04-24
缓冲           week 73–78   → 2028-06-05
```

## 2. Month 01—18 路线表

`D`=推导/阅读，`C`=编码，`E`=实验/诊断，`R`=复盘/写作，`Q`=测验。

### Phase 1 · 架构内化与系统手感（Month 01—07）

| 月 | 主题 | 关键产出 / 脚手架 | 硬门禁 |
| --- | --- | --- | --- |
| 01 | 反向传播与梯度检查 | `month_01_backprop_numpy`；预测—校准 | 自己的训练 CONVERGED；predictions 有 observed |
| 02 | Transformer / MHA | `month_02_transformer_mha`；forward/backward、方差/Pre-LN、显存估算 | 对齐 PASS；梯度 <1e-4；显存误差 ≤20% |
| 03 | 注意力变体 | `month_03_attention_variants`；GQA/MQA/MLA/RoPE/cache | 白板 MLA cache；GQA cache 手算；trade-off |
| 04 | 后训练 / RL | `month_04_post_training`；DPO/GRPO/PPO/RLVR | 闭卷 2h 完整推导；组大小 vs 方差 |
| 05 | MoE | `month_05_moe`；路由/aux/均衡/EP 通信 | 2h 估算 + 诊断设计 |
| 06 | 分布式 / 显存 | `month_06_systems` + `simulations/`；FSDP/OOM/吞吐 | 显存/FLOPs 误差 ≤25%；3 个瓶颈 |
| 07 | 综合压力 / 提案 | `month_07_synthesis` + `month_16_interview_drills` | 4h 模拟每项 ≥3/5；提案变量 ≤2、≤500 GPUh |

**Phase 1 出口**：20 分钟白板 MHA 核心；解释 sequence/batch、FP16→FP8 的显存/计算变化。

### Phase 2 · 小规模预训练研究（Month 08—15）

| 月 | 主题 | 关键产出 / 脚手架 | 硬门禁 |
| --- | --- | --- | --- |
| 08 | 立项与 baseline | `month_08_pretrain_ablation`；baseline/eval/日志 | 假设可证伪；变量 ≤2；预算明确 |
| 09 | 数据与管线 | `month_09_data_pipeline`；去重/哈希划分/配比/packing/污染 | 他人可复现；eval 固定；100 step |
| 10 | 第一轮消融 | `month_10_ablation_round1`；3 arms/固定 token/seed | 变量受控；解释一个拐点 |
| 11 | Checkpoint 分析 | `month_11_checkpoint_analysis`；能力轨迹/替代解释 | ≥2 个替代解释被检验 |
| 12 | 第二轮消融 | `month_12_ablation_round2`；公平对照/停止条件 | 对照公平；有停止条件 |
| 13 | 失败归因 | `month_13_failure_attribution`；失败日志/低成本验证 | 讲清“为什么没 work” |
| 14 | Scaling 外推 | `month_14_scaling`；拟合/10× 方案/风险 | 假设明确；风险可检验 |
| 15 | Memo 与追问 | `month_15_memo_interview`；2–3 页 memo/20 问 | 回答保持“假设—证据—下一步” |

### Phase 3 · 面试形态化（Month 16—18）

| 月 | 主题 | 关键产出 / 脚手架 | 硬门禁 |
| --- | --- | --- | --- |
| 16 | 限时面试题库 | `month_16_interview_drills`；MHA/DPO/GRPO/MoE/显存 | 正确率 ≥80%，时间达标 |
| 17 | 项目追问 + DeepSeek 专项 | `month_17_deepseek_deepdive`；三层追问卡 | 每答有假设—证据—下一步；能答替代方案 |
| 18 | 全真模拟与投递 | `month_18_mock_interview`；4h 模拟/评分 | 平均 ≥3.5/5，单维度 ≥3 |

## 3. 旧 12 个月材料

旧 12 个月研究任务卡与脚手架已删除，不再保留归档。当前主线全部在
`monthly_tasks/month_01..18` 与 `scaffold/month_01..18`；其中 Month 06 已包含
原来有用的 Ring All-Reduce / 1F1B / ZeRO NumPy 模拟（`month_06_systems/simulations/`）。

## 4. 18 个脚手架（全部已实现并本机验证）

| 月 | 脚手架 | 覆盖 | 验证 |
| --- | --- | --- | --- |
| 01 | `month_01_backprop_numpy` | 两层网络、梯度检查、训练循环 | 学员实现 PASS |
| 02 | `month_02_transformer_mha` | MHA forward/对齐 + backward + 消融 | selfcheck PASS |
| 03 | `month_03_attention_variants` | MQA/GQA/MLA、RoPE、KV cache | 7/7 |
| 04 | `month_04_post_training` | DPO/GRPO/PPO | 9/9 |
| 05 | `month_05_moe` | 路由/均衡/all-to-all | 7/7 |
| 06 | `month_06_systems` | 显存/FLOPs/planner + 模拟 | 11/11 |
| 07 | `month_07_synthesis` | FlashAttention + 提案模板 | selfcheck PASS |
| 08 | `month_08_pretrain_ablation` | PyTorch 预训练/评估 | 5/5 + tiny 训练 |
| 09 | `month_09_data_pipeline` | 数据管线 | 5/5 |
| 10 | `month_10_ablation_round1` | 消融运行器 | 3 arms |
| 11 | `month_11_checkpoint_analysis` | checkpoint 分析 | 4/4 |
| 12 | `month_12_ablation_round2` | 公平对照审计 | 3/3 |
| 13 | `month_13_failure_attribution` | 失败日志 | 3/3 |
| 14 | `month_14_scaling` | 幂律拟合/外推 | 5/5 |
| 15 | `month_15_memo_interview` | memo + 20 问 | demo OK |
| 16 | `month_16_interview_drills` | 45 题 + mock | `--check` OK |
| 17 | `month_17_deepseek_deepdive` | 6 个设计点三层追问 | `--check` OK |
| 18 | `month_18_mock_interview` | 4h 评分器 | `--check` OK |

**仍需真实环境（不是脚手架缺失）**：

- Month 06 的 FSDP/OOM/吞吐 lab：需要 torch + GPU（或 CPU offload）。
- Month 08—15 的真实预训练：需要 uint16 token 数据 + 租用 GPU。
- Month 09 的真实 tokenizer/近重复：可换 `tiktoken`/MinHash。

## 5. 算力与成本（现实检查）

### 5.1 推荐配置（两种口径）

保守教学口径：400 TFLOPS/GPU、MFU 0.4。H100 实际口径：989 TFLOPS dense BF16、
MFU 30–40%（1,979 是稀疏峰值，不能用于 dense 训练估算）。

| 规模 | 每 run FLOPs | 保守 GPUh（400T×0.4） | H100 GPUh（989T×0.3–0.4） | 用途 |
| --- | --- | --- | --- | --- |
| 0.05B / 10B tokens | 3e18 + attn | ~7 | ~2–3 | 预算极紧的管线演练 |
| 0.1B / 20B tokens | 1.2e19 + attn | ~29 | **~8–11** | 主推荐：9–10 runs |
| 0.3B / 10B tokens | 1.8e19 + attn | ~50 | ~14–19 | 更强信号 |
| 0.5B / 50B tokens | 1.5e20 + attn | — | ~105–140 | 4 arms 约 420–560 GPUh |

### 5.2 预算结论

- 0.1B/20B tokens：H100 每 run 约 8–11 GPUh；baseline + 3 arms × 3 seeds（10 runs）
  约 **80–110 GPUh**，在 200–500 GPUh 预算内很宽裕。
- DCLM 400M/8.2B 公开锚点约 **26 H100-hours/run**；10 个 400M 级 run 约 260 GPUh。
- 0.5B/50B 单 run 约 105–140 GPUh；4 arms 约 420–560 GPUh，接近上限。
- 2026 年末 H100 80GB on-demand 中位约 **$3.25–3.45/h**；0.1B 十 run 约 $300–400，
  0.5B 四臂约 $1.4k–1.8k。价格波动，跑前重新询价。
- **算力不是主要约束**：数据质量、固定 eval harness、实验设计和工程时间才是。

## 6. 每周节奏与门禁

- **5 条/周**：工作日 D/C，周末 E/R/Q；每条必须有产出物。
- **第 4 周只做测验 + 复盘**；不过不进入下月新主题，用下月前两条补测。
- **预测—校准**：每个实验前写可证伪预测；事后分类偏差（偏乐观/偏悲观/方向错误/模糊不可判）。
- **深度块**：每周 2–3h 不产出，重读记录、更新问题清单。

## 7. 明确不做/降级

1. 不把机制可解释性当主线（可选外部工具）。
2. 不写论文投稿闭环；memo + mock 追问替代。
3. 不追多模态/世界模型，除非目标岗位明确。
4. 不要求 nanoGPT 大训练本地跑通；主训练用 Month 08 或租卡。
5. 不保留“12 个月 + 5 条/周”的隐含假设。

## 8. 开始方式

1. 打开 `monthly_tasks/month_01_backprop.md`，按任务卡完成 Month 01 的门禁。
2. 按顺序进入 Month 02—18；每月先读任务卡“能力目标/门禁”，再跑对应脚手架。
3. 每月产出落 `workspace/month_XX/`；实验前写预测，月末复盘。
4. 真实预训练/FSDP 需要 GPU；先用 tiny 配置跑通管线。

## 9. 风险与停止条件

| 风险 | 信号 | 应对 |
| --- | --- | --- |
| 算力不足 | 4 周内做不完 baseline | 降到 0.05B/10B 或先做管线演练 |
| 时间不足 | 连续 2 个月门禁未过 | 降到 3 条/周并延长；不砍阶段二 |
| 只背面试题 | 项目追问无边界 | 回到 Month 08—15 补失败归因 |
| 追热点 | 名词多但不会估算/推导 | 用 Month 02—06 硬门禁筛掉 |
| 过拟合面试 | mock 高但项目弱 | memo 必须来自真实实验；禁止编造 |

## 10. 岗位现实检查（2026-12）

- DeepSeek 2026 预训练研究员 JD 分算法与数据两条线；加分项含一作 100+ 引用论文、
  竞赛奖牌、顶校前 5%、顶实验室核心团队经历；无硬性学历门槛，博士优先。
- 面试（候选人报告，非官方）：一次笔试 + 三轮面试；笔试约 3h（单选/多选/
  ACM 编程）；技术面 1.5–2h，考 ML 基础、手写 MHA、DPO 推导、MoE 通信、
  推理加速、DeepSeek 论文。2026-09 社招高级岗改系统设计、去掉 ACM 编程。
- 竞争强度：DeepSeek 33 个岗位据报收到 1 万+ 简历；Anthropic 官方 2026-10
  报告显示 junior 技术岗占比下降；第三方估计 onsite→offer <1%（推断性）。
- 算力不是主要壁垒：0.1B 十 run 约 80–110 H100 GPUh；真正的壁垒是**一个真实、
  受控、能讲清边界的研究闭环** + 限时推导/估算熟练度。

来源与不确定标注见 `SOURCES.md` §4。

---

**一句话**：Month 02—07 建立架构/系统手感，Month 08—15 做一次真实消融闭环，
Month 16—18 把它转成面试表达。其他都是为这三件事服务。

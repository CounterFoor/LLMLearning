# Month 11 知识详解 · Checkpoint 分析

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_11_checkpoint_analysis.md`](../../monthly_tasks/month_11_checkpoint_analysis.md)
> 本月代码：[`README.md`](README.md)、[`QA.md`](QA.md)（有提问时创建）
> 本文讲解本月任务涉及的**知识**，不是任务清单；执行步骤与门禁见任务卡。

## 0. 知识地图

| # | 知识点 | 对应材料 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | checkpoint 保存与固定 eval | `analyze.py` | 所有 checkpoint 同一 harness |
| 2 | 能力轨迹 | 轨迹图 | 能识别相变/饱和/遗忘 |
| 3 | 替代解释 | 检验表 | ≥2 个被实际检验 |
| 4 | 能力出现 vs 指标敏感 | 结论段 | 能区分两者 |
| 5 | 评估噪声与方差 | 统计 | 能给出置信范围 |
| 6 | 评测审计（CS336 Evaluation 借鉴） | `eval_audit.py` / `EVAL_CHECKLIST.md` | 能对评测数字做固定集/切片/污染/pass@k/grader/多种子 CI 审计 |

## 1. Checkpoint 保存与固定 Eval

在训练过程中按固定间隔保存 checkpoint，并用**同一套 eval harness** 评估所有 checkpoint：

- prompt/解码/指标必须不变；
- 评估数据切片固定；
- 记录每个 checkpoint 的 token 数/step。

只在最终 checkpoint 评估，会错过能力出现的时间和可能的遗忘。

## 2. 能力轨迹

把能力指标画成“token 数或 step 的函数”：

- **相变/涌现**：指标在某个区间快速上升；
- **饱和**：继续训练收益递减；
- **遗忘**：后期某些能力下降（灾难性遗忘、配比变化）。

轨迹的形状比单点更重要；不同能力切片可能在不同时间出现。

## 3. 替代解释

看到“能力在 checkpoint X 出现”，先检验：

| 替代解释 | 检验方法 |
| --- | --- |
| 学习率/调度 | 对照不同 LR（Learning Rate，学习率）的轨迹 |
| 数据顺序 | 换 seed/打乱顺序重跑 |
| 评估噪声 | 多 seed、置信区间 |
| checkpoint 选择 | 不挑 checkpoint，画全轨迹 |
| 指标敏感度 | 换指标/阈值看是否仍在同点出现 |

任务卡要求至少 **2 个替代解释被实际检验**，不是口头说说。

## 4. 能力出现 vs 指标敏感

- **能力真的出现**：换多个指标、多个切片，拐点位置一致，且有机制解释。
- **指标变得敏感**：指标是阈值型/离散型（如 exact match），在小幅提升时突然跨过阈值，看起来像“涌现”。
- 区分方法：用连续指标（log-likelihood、部分匹配）复核，或画更细的 checkpoint 间隔。

“涌现”经常是**评估指标的非线性**，不一定是模型内部突变。

## 5. 评估噪声与方差

- 多个 seed 的同一 checkpoint 指标有波动；单条曲线上的小拐点可能只是噪声。
- 报告：均值、标准差、样本数；必要时画误差带。
- 评估集太小会让方差很大，结论不稳。

## 6. 评测审计（CS336 Evaluation 借鉴）

轨迹和拐点分析回答“能力怎么变”，评测审计回答“这些数字本身可不可信”。参考 Stanford
CS336 Spring 2026 lecture 12 / Assignment 4 的评测实践，[`eval_audit.py`](eval_audit.py)
把以下检查做成函数 + 合成 demo + `--check` 自检，逐项清单与理由见 [`EVAL_CHECKLIST.md`](EVAL_CHECKLIST.md)。

| 审计项 | 关键做法/公式 | 工具（函数 → JSON 字段 / demo 数值） |
| --- | --- | --- |
| 固定评测集 + 版本/哈希 | 按 `id` 排序的规范化 JSON（JavaScript Object Notation，JavaScript 对象表示法）做 SHA-256（Secure Hash Algorithm 256-bit，安全哈希算法 256 位）；改题升版本并报留存率 | `fingerprint_items` → `eval_set.v1.fingerprint`（`818deae4fa40...`）、`rebuilt_fingerprint_matches=True`、`v2.fingerprint`；`retention_report` → 59/60=98.3% |
| domain 切片 | 事先声明切片（如 C4（Colossal Clean Crawled Corpus，大型清洗网页语料） 的约 100 个 domain；demo 简化为 5 个），总体与切片同时报告，检查最小样本数 | `coverage_report` → 100%、12 题/切片；`pass_at_k_report.by_domain`；`seed_variance.by_domain` |
| 污染检查 | 训练文档与评测 item 分词后取 n-gram（n 个连续 token 片段）集合求交；有命中即告警并人工复核 | `contamination_report(items, docs, n=4)` → 2/60（3.3%），flagged `code-004`、`math-002`，命中率 0.0179 |
| pass@k | 无偏组合估计量：`pass@k = 1 − C(n−c, k)/C(n, k)`；不直接用 `1−(1−c/n)^k` | `pass_at_k` → pass@1 0.453、pass@5 0.937、pass@10 1.000（n=10） |
| grader 一致性与稳定性 | 一致率 + 随机一致修正：`kappa = (p_o − p_e)/(1 − p_e)`；同一 grader 重复标注查噪声 | `cohen_kappa` → A-vs-B 0.933/κ=0.865，B 重复 0.867/κ=0.733（<0.9 告警） |
| 多种子 + 95% CI | 均值区间 `mean ± t_{0.975,n−1}·s/√n`（s 用 ddof=1）；差异用 Welch 区间 `delta ± t·sqrt(s_t²/n_t+s_b²/n_b)` 与 Welch–Satterthwaite 自由度 | `mean_ci_95`、`welch_delta_ci` → baseline 0.415±0.010，treatment 0.454±0.002，delta +0.040 CI [+0.030, +0.049]（排除 0）；math 切片 CI 含 0 |
| 报告 delta 与不确定性 | delta 必带 CI、n_seeds、`excludes_zero`；区分“显著”（CI 排除 0）与“重要”；切片多重比较要说明 | `seed_variance.overall.delta`、`summary.nonsignificant_domain_deltas=["math"]`、`summary.warnings`（2 条） |
| holdout 纪律 | 评测集只做最终报告，不用于调超参/挑 checkpoint/改 prompt；保留未见 holdout；记录指纹/step/代码版本 | 清单 H 组（流程约束，非代码） |

- **Demo 是合成数据**：`simulate_samples`、`simulate_grader_labels`、`seed_variance_report` 用固定随机
  种子抽样；上面的数字只证明流程与报告结构，不是任何真实模型的能力证据。真实使用时换成真实评测题、
  训练语料、grader 标签与多种子运行。
- **诚实边界**：词级 n-gram 只抓逐字重叠（抓不到改写/翻译/编码，也会对常见短语误报）；pass@k 依赖
  采样独立同分布与 grader 正确；kappa 只衡量一致性不衡量正确性；n_seeds=5 时 t 临界值 2.776，区间
  较宽且依赖近似正态；`--check` 12/12 只验证实现逻辑，不验证评测集质量。
- **和 Month 11 主线的关系**：Month 08 的固定 eval harness、本月的多 checkpoint 轨迹、`analyze.py`
  的 seed 噪声比较，都默认“评测数字可信”；`eval_audit.py` + `EVAL_CHECKLIST.md` 就是检查这个前提。

## 7. 结论怎么写

一段可信的结论应包含：

```text
在 [条件] 下，能力 X 在 [token 区间] 出现；
证据是 [多指标一致 + 替代解释已排除]；
在 [什么条件] 下这个结论不成立。
```

只挑支持自己假设的 checkpoint 是任务卡点名的失败模式。

## 8. 常见错误清单

- 只在最终 checkpoint 评估。
- 用不同 prompt/解码参数比较不同 checkpoint。
- 把评估噪声当能力相变。
- 只挑支持自己假设的 checkpoint。
- 结论没有边界条件。
- 报告 delta 不带置信区间；评测集改题不记版本/指纹；把 pass@k 随 k 增大说成模型提升。

## 前沿模型连接

以下事实来自 [`../../SOURCES.md`](../../SOURCES.md)（引用前回查原始论文/技术报告）；P5（[`../../projects/p5_frontier_config_lab/TASK.md`](../../projects/p5_frontier_config_lab/TASK.md)）是 Month 07→08 的桥接，不插在 Month 08—12 之间。公开案例只作“替代解释”的类比，不替代你自己的 checkpoint 证据。

- **精度诊断量级**：DeepSeek-V3 的 FP8（8-bit Floating Point，8 位浮点）相对 BF16（Brain Floating Point 16，16 位脑浮点）loss 误差 <0.25%（arXiv:2412.19437）——比较不同精度 arm 的 checkpoint 曲线时，差异小于该量级不应轻易称为相变（教学解释）。
- **MTP 辅助目标**：V3（arXiv:2412.19437）、GLM-4.5（arXiv:2508.06471）、Qwen3-Next（qwenlm blog 2025-09）都带 MTP（Multi-Token Prediction，多 token 预测）；若加辅助头，按头/按切片记录轨迹。
- **日程即替代解释**：DeepSeek-V3.2-Exp 的 DSA（DeepSeek Sparse Attention，DeepSeek 稀疏注意力）用 lightning indexer 选 top-k=2048 个 KV（Key-Value，键-值）token，1,000 步 dense warmup + 15,000 步稀疏训练（约 943.7B tokens，技术报告 GitHub `deepseek-ai/DeepSeek-V3.2-Exp`）；dense→稀疏切换可能伪装成“能力相变”，应作为日程/优化效应检验。
- **单变量范例**：DeepSeek-V3.2 相对 V3.1-Terminus 的唯一架构变化是 DSA（arXiv:2512.02556）；Mac 48GB 上 `analyze.py` 纯 NumPy 可跑，checkpoint 评估自动 cuda→mps（Metal Performance Shaders，Apple GPU 加速后端）→cpu。

## 9. 自检

- [ ] 设计 checkpoint 间隔与评估切片。
- [ ] 画出能力 vs token 轨迹，标出相变/饱和/遗忘。
- [ ] 列出至少 3 个替代解释及检验方法。
- [ ] 解释“能力出现”与“指标敏感”的区别。
- [ ] 写出一段带边界条件的结论。
- [ ] 说明评估噪声如何影响拐点判断。
- [ ] 跑 `eval_audit.py --check`（12/12 PASS）与 `--demo`，能解释评测集指纹、留存率、污染率、pass@1/5/10、kappa、delta 95% CI 的含义。
- [ ] 对照 `EVAL_CHECKLIST.md` 检查一条真实评测结论：评测集版本、切片覆盖、污染、grader 一致性、多种子 CI、holdout 纪律各缺什么。

## 10. 延伸

- 第一轮消融设计见 Month 10 的 [`KNOWLEDGE.md`](../month_10_ablation_round1/KNOWLEDGE.md)。
- 第二轮消融的公平对照见 Month 12 的 [`KNOWLEDGE.md`](../month_12_ablation_round2/KNOWLEDGE.md)。

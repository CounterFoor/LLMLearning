# Month 14 知识详解 · Scaling 外推

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_14_scaling.md`](../../monthly_tasks/month_14_scaling.md)
> 本月代码：[`README.md`](README.md)、[`QA.md`](QA.md)（有提问时创建）
> 本文讲解本月任务涉及的**知识**，不是任务清单；执行步骤与门禁见任务卡。

## 0. 知识地图

| # | 知识点 | 对应代码 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | 幂律拟合 | `fit_scaling.py` | 能用 3–5 点拟合并说明假设 |
| 2 | Kaplan vs Chinchilla | 任务卡第 1 周 | 能说出计算最优配比差异 |
| 3 | 10× 方案设计 | 任务卡第 2 周 | 有模型/数据/并行/预算 |
| 4 | 外推风险 | 风险清单 | ≥3 个可检验风险 |
| 5 | 敏感性分析 | 拟合残差 | 能说明预测的置信边界 |

## 1. 幂律拟合

损失随模型规模/数据量的常见形式：

$$
L(N)=c+aN^{-\alpha}
$$
$$
L(N,D)=E+\frac{A}{N^{\alpha}}+\frac{B}{D^{\beta}}
$$

- 在 log 空间拟合通常更稳；
- 至少 3–5 个点，且这些点的其他因素（数据配比、超参）保持一致；
- 报告参数、残差、拟合区间；残差大说明模型形式不匹配。

## 2. Kaplan vs Chinchilla

- **Kaplan 等（2020）**：早期结论偏向“模型越大越好”，数据相对不足。
- **Chinchilla（2022）**：在固定算力下，模型和数据应同比扩展；计算最优约 **20 tokens / 参数**。
- 实践含义：小模型 + 更多数据往往比大模型 + 少数据更划算；但推理成本、延迟、部署约束会改变最优选择。
- “20 tokens/param”是拟合结论，不是物理定律；数据质量、重复、架构都会改变系数。

## 3. 10× 方案设计

放大方案要同时给出：

| 项 | 内容 |
| --- | --- |
| 模型 | 参数量、层数/头数/宽度 |
| 数据 | token 数、配比、去重/污染处理 |
| 并行 | DP（Data Parallelism，数据并行）/TP（Tensor Parallelism，张量并行）/PP（Pipeline Parallelism，流水线并行）/EP（Expert Parallelism，专家并行） 组合与卡数 |
| 预算 | GPUh、墙钟时间、成本 |
| 超参 | LR（Learning Rate，学习率）、batch size 随规模如何调整 |

10× 不只是“参数 ×10”：数据、batch、学习率、并行策略都要相应调整。

## 4. 外推风险

| 风险 | 表现 | 检验 |
| --- | --- | --- |
| 数据瓶颈 | 高质量 token 不足、重复 epoch | 看数据供给与重复率 |
| 超参未缩放 | 小模型最优 LR 不适用于大模型 | 做 LR sweep 或缩放规则 |
| 评估污染 | 大模型记住了 eval | 污染检查、去重 |
| 架构变化 | 小模型结论不迁移 | 在目标架构上验证 |
| 分布外 | 长上下文/多语种能力突变 | 分切片评估 |

风险要写成**可检验预测**：如果趋势成立，应该看到什么；如果不成立，应该看到什么。

## 5. 敏感性分析与预测

- 改变拟合点的子集，看参数/预测是否稳定；
- 报告外推点的置信区间或区间范围；
- 给出“趋势不成立时”的判别信号；
- 不要把小子模型曲线无条件外推到 100×。

## 6. 常见错误清单

- 把小子模型曲线无条件外推。
- 忽略数据瓶颈/重复 epoch。
- 超参没有随规模调整。
- 只给预测，不给验证点。
- 用不同数据配比/评估的点放在同一条拟合曲线上。
- 把 Chinchilla 的 20 tokens/param 当绝对定律。

## 前沿模型连接

`SOURCES.md` 中的公开锚点可直接用来校准幂律外推与 10× 方案（引用前回查官方来源）：

- DeepSeek-V3：671B 总参 / 37B 激活、14.8T tokens、2048 H800、约 2.664M H800 GPU-hours（含上下文扩展/后训练合计 2.788M）；PP=16、EP=64、ZeRO-1、无 TP（arXiv:2412.19437）。
- Llama 3 405B：最高 16,384 H100、38–43% BF16（Brain Floating Point 16，16 位脑浮点）MFU（Model FLOPs Utilization，模型浮点运算利用率）、总计 30.84M H100-hours（arXiv:2407.21783）；DCLM（DataComp-LM，DataComp 语言模型数据集）400M/8.2B ≈26 H100-hours/run，且 400M 能可靠区分数据质量（arXiv:2406.11794）。
- llm.c 复现 GPT-2 124M/10B FineWeb tokens：8×A100 约 90 分钟（约 $20），8×H100 约 45 分钟（github.com/karpathy/llm.c）；Kimi K2：1T / 32B 激活、384 routed + 1 shared top-8、V3 风格 MLA（Multi-head Latent Attention，多头潜在注意力）、15.5T tokens（arXiv:2507.20534）。
- 复现警告：Chinchilla 常数不一致，部署最优常远超 20 tokens/param，Llama 3 8B 用 15T tokens（约 1,875 tokens/param）（arXiv:2404.10102；Llama 3 报告）——写 10× 方案时不要只按 20 tokens/param 推。
- Mac 48GB 口径：本机统一内存只跑 tiny/0.05B–0.1B 级 smoke 与配置演练（可回引 P5 `learning_env/projects/p5_frontier_config_lab/`）；按 16 B/param（混合精度 Adam，arXiv:1910.02054）0.1B 训练状态约 1.6 GB，但 Mac 墙钟时间不是 H100 GPU-hours，不能拿本机时间做 scaling 拟合点。
- H100 预算口径：989 TFLOPS dense BF16、MFU 30–40% 下，0.1B/20B ≈8–11 GPU-hours/run、0.5B/50B ≈105–140 GPU-hours/run；不要用 1,979 稀疏峰值（`SOURCES.md` §3–§4）。

## 7. 自检

- [ ] 写出 `L(N,D)` 的 Chinchilla 形式，解释每一项。
- [ ] 说明 Kaplan 与 Chinchilla 的结论差异及原因。
- [ ] 用 3–5 个点拟合幂律，报告参数与残差。
- [ ] 设计一个 10× 方案，含模型/数据/并行/预算。
- [ ] 列出至少 3 个外推风险及检验方法。
- [ ] 给出一个“趋势不成立时应该看到什么”的预测。

## 8. 延伸

- 失败归因见 Month 13 的 [`KNOWLEDGE.md`](../month_13_failure_attribution/KNOWLEDGE.md)。
- memo 中如何陈述 scaling 结论见 Month 15 的 [`KNOWLEDGE.md`](../month_15_memo_interview/KNOWLEDGE.md)。

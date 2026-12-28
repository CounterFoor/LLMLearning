# Month 07 知识详解 · FlashAttention、综合压力与项目提案

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_07_synthesis.md`](../../monthly_tasks/month_07_synthesis.md)
> 本月代码：[`README.md`](README.md)、[`QA.md`](QA.md)（有提问时创建）
> 本文讲解本月任务涉及的**知识**，不是任务清单；执行步骤与门禁见任务卡。

## 0. 知识地图

| # | 知识点 | 对应代码/材料 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | FlashAttention 的 IO-aware 分块 | `flash_attention.py` | 能解释为什么省显存不省 FLOPs |
| 2 | online softmax | `flash_attention.py` | 能手推 running max/sum 更新 |
| 3 | 20 分钟白板 MHA | 任务卡第 2 周 | 能闭卷写出 forward/backward 核心 |
| 4 | 研究提案的结构 | `proposal_template.md` | 变量 ≤2、预算、停止条件 |
| 5 | 4h 模拟面的评分逻辑 | Month 16 的 `mock_interview.md` | 五维各 ≥3/5 |

## 1. FlashAttention：问题在哪

标准注意力的中间矩阵：

$$
S=\frac{QK^\top}{\sqrt{d_k}}\ (B,H,T,T),\qquad
P=\operatorname{softmax}(S),\qquad
O=PV\ (B,H,T,d_k)
$$

`T` 很大时，`S`、`P` 的 `T²` 元素必须写回 HBM（High Bandwidth Memory，高带宽显存） 再读出来。**瓶颈不是 FLOPs（Floating Point Operations，浮点运算次数），而是 HBM 读写**。

FlashAttention 的核心：把 Q/K/V 切成块，块内计算放在 SRAM（Static Random-Access Memory，静态随机存取存储器，片上高速缓存），避免把完整的 `S/P` 写回 HBM。显存从 `O(T²)` 降到 `O(T)`（或 `O(T·d)`），**FLOPs 基本不变**。

它不是近似算法：数学上仍算完整的 softmax 注意力，只是换了计算顺序。

## 2. Online softmax

分块计算时，softmax 的归一化需要全局最大值和全局和，但块是流式到达的。用 running 统计量增量更新：

$$
\begin{aligned}
m_{\text{new}} &= \max\left(m_{\text{old}},\operatorname{rowmax}(S_{\text{block}})\right)\\
\ell_{\text{new}} &= e^{m_{\text{old}}-m_{\text{new}}}\,\ell_{\text{old}}
+\sum\exp\left(S_{\text{block}}-m_{\text{new}}\right)\\
\text{acc}_{\text{new}} &= e^{m_{\text{old}}-m_{\text{new}}}\,\text{acc}_{\text{old}}
+\sum\exp\left(S_{\text{block}}-m_{\text{new}}\right)V_{\text{block}}
\end{aligned}
$$

最后 `O = acc / l`。

关键点：

- 每次新块的 `max` 变大时，旧累积量要乘 `exp(m_old - m_new)` 重新缩放；
- 数值稳定：始终减当前最大值，避免 `exp` 溢出；
- 与标准 softmax 数学等价，不是近似。

## 3. 20 分钟白板 MHA

面试白板要能按顺序写出：

1. `Q = XWq, K = XWk, V = XWv`，标形状；
2. 分头 `reshape + transpose`；
3. `S = QKᵀ/√dk`；
4. causal mask（softmax 前）；
5. `A = softmax(S)`；
6. `O_h = A V`，合头，`O = concat @ Wo`；
7. backward 的 softmax 雅可比与 `dQ/dK/dV/dW`。

白板稿的价值是**顺序和形状不出错**，而不是写得多。

## 4. 研究提案的结构

一个可执行的小规模研究提案至少包含：

| 要素 | 要求 |
| --- | --- |
| 问题 | 一句话，具体到可测量 |
| 竞争假设 | 至少两个互斥解释 |
| 变量 | ≤2 个，其余固定 |
| 预算 | ≤500 GPUh（本路线约束） |
| 指标 | 主指标 + 判别指标 + 噪声估计 |
| 停止条件 | 什么结果让你停止/转向 |
| 风险 | 最可能失败的两个点 |

常见错误：提案写成“研究 MoE（Mixture of Experts，混合专家）”“提升推理能力”这种无法证伪的方向；变量太多导致无法归因；没有停止条件，无限加实验。

## 5. 4h 模拟面

五维评分：

| 维度 | 看什么 |
| --- | --- |
| 推导 | 公式、形状、边界条件 |
| 估算 | 显存/FLOPs/通信，假设是否说清 |
| 项目 | 问题—假设—证据—替代解释—边界 |
| 表达 | 结构、取舍、承认不确定 |
| 品味 | 问题选择、实验设计、停止判断 |

每项 ≥3/5 才过门禁。准备方式不是背答案，而是**限时动笔 + 录音复盘**。

## 6. 常见错误清单

- 把 FlashAttention 说成近似算法。
- 说 FlashAttention“减少 FLOPs”（它主要减少 HBM IO）。
- online softmax 忘记旧的 `acc/l` 要按 `exp(m_old-m_new)` 重缩放。
- 提案变量 >2、预算不写、没有停止条件。
- 白板时分头/合头的 transpose 顺序写反。
- 模拟面只背结论，不写假设和边界。

## 前沿模型连接

以下事实来自 [`../../SOURCES.md`](../../SOURCES.md)（引用前回查原始论文/model card）；P4（[`../../projects/p4_inference_lab/TASK.md`](../../projects/p4_inference_lab/TASK.md)）在进入本月前完成，P5（[`../../projects/p5_frontier_config_lab/TASK.md`](../../projects/p5_frontier_config_lab/TASK.md)）是 Month 07→08 的动手桥接。

- **现代开源架构动物园**：DeepSeek-V3（671B/37B，MLA（Multi-head Latent Attention，多头潜在注意力） + 256+1 top-8 MoE（Mixture of Experts，混合专家） + MTP（Multi-Token Prediction，多 token 预测） + FP8（8-bit Floating Point，8 位浮点），14.8T tokens，arXiv:2412.19437）、Llama 3（GQA（Grouped-Query Attention，分组查询注意力） 8 KV（Key-Value，键-值）头 + RoPE（Rotary Position Embedding，旋转位置编码） theta 500,000，arXiv:2407.21783）、Llama 4（iRoPE（interleaved Rotary Position Embedding，交错旋转位置编码） + top-1 MoE + shared，HF blog）、Qwen3（128 experts top-8 无 shared + QK-Norm（Query-Key Normalization，查询-键归一化），arXiv:2505.09388）、Kimi K2（1T/32B，384+1 top-8，arXiv:2507.20534）、GLM-4.5（arXiv:2508.06471）、Qwen3-Next（3:1 Gated DeltaNet/Gated Attention 混合，qwenlm blog）。
- **稀疏与混合方向**：DeepSeek-V3.2-Exp DSA（DeepSeek Sparse Attention，DeepSeek 稀疏注意力）（lightning indexer top-k=2048，1,000 步 dense warmup + 15,000 步稀疏约 943.7B tokens）、NSA（Native Sparse Attention，原生稀疏注意力）（arXiv:2502.11089）、gpt-oss 的 attention sinks（model card）、Mamba-2/Jamba/Nemotron-H（arXiv:2405.21060 / 2403.19887 / 2504.03624）。
- **FlashAttention-3**：Hopper TMA（Tensor Memory Accelerator，张量内存加速器）/WGMMA + FP8，1.5–2× FA2 前向，约 740 TFLOPs/s FP16（arXiv:2407.08608）。
- **小实验（P5）**：用 KV cache `2·L·H_kv·d_head·bytes/token`（together.ai blog）与 FLOPs ≈ 6ND + 长上下文注意力项 `12·L·H·d·s`（Kaplan / PaLM 附录 B）对比 2–3 个开源模型的 cache 与计算量；Mac 48GB 上纯 NumPy/算术可跑。

## 7. 自检

- [ ] 画出现代 GPU（Graphics Processing Unit，图形处理器） 的 HBM/SRAM 层次，解释 FlashAttention 的 IO 优化。
- [ ] 手推 online softmax 的三行更新公式。
- [ ] 解释为什么 FlashAttention 显存降为 O(T) 而 FLOPs 不变。
- [ ] 20 分钟内闭卷写 MHA（Multi-Head Attention，多头注意力） forward/backward 核心。
- [ ] 写出一页提案：问题、竞争假设、≤2 变量、预算、停止条件。
- [ ] 说出 4h 模拟面五维评分各自看什么。

## 8. 延伸

- MHA 的完整公式见 Month 02 的 [`KNOWLEDGE.md`](../month_02_transformer_mha/KNOWLEDGE.md)。
- 显存/FLOPs 估算见 Month 06 的 [`KNOWLEDGE.md`](../month_06_systems/KNOWLEDGE.md)。
- 限时面试题库见 Month 16 的 [`KNOWLEDGE.md`](../month_16_interview_drills/KNOWLEDGE.md)。

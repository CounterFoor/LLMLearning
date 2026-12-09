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

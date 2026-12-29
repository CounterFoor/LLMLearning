# P1 书面题 · 注意力变体、RoPE 与 KV cache

> 学习规则：**先闭卷写再看参考实现**。答题时关闭 AI 自动补全，不翻 `model.py` / `KNOWLEDGE.md`，限时约 40 分钟；写完用 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 自评，再对照 [`KNOWLEDGE.md`](KNOWLEDGE.md) 与 [`TASK.md`](TASK.md) §9 订正。
> 缩写：MHA（Multi-Head Attention，多头注意力）、GQA（Grouped-Query Attention，分组查询注意力）、MQA（Multi-Query Attention，多查询注意力）、MLA（Multi-head Latent Attention，多头潜在注意力）、RoPE（Rotary Position Embedding，旋转位置编码）、QK-Norm（Query-Key Normalization，查询-键归一化）、RMSNorm（Root Mean Square Layer Normalization，均方根层归一化）、KV cache（Key-Value cache，键值缓存）、CE（Cross-Entropy，交叉熵）。

## 使用方式

- 共 5 题，每题 3 分，满分 15 分；可写公式、形状与具体数字，不要求跑代码。
- 建议先写第 1—3 题（推导与账本），再写第 4—5 题（设计与等价性）；每题先写“结论一句话”，再写推导或例子。
- 评分见 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)（0—3 分档 + 关键得分点）。12 分以上视为通过；低于 9 分先回到对应 `KNOWLEDGE.md` 小节重读，再重做。

## Q1. RoPE 为什么只依赖相对位置（3 分）

本项目采用 **split-half（前后半配对）** 约定：对 `head_dim = d` 的向量，令 `half = d/2`，`x1 = x[..., :half]`、`x2 = x[..., half:]`，位置 `m` 的旋转为

```text
out = concat([x1 * cos(mθ) - x2 * sin(mθ),  x1 * sin(mθ) + x2 * cos(mθ)])
θ_i = base^(-2i/d),  i = 0 .. half-1
```

(a) 写出 `apply_rope` 对 Q、K 的公式，并证明 `q_m · k_n` 只依赖相对偏移 `n - m`（说明旋转矩阵的正交性与角度相减）。
(b) `build_rope_tables(seq_len, head_dim, base)` 返回的 `cos/sin` 形状、第 0 个位置的值是什么？为什么 RoPE 不增加可学习参数？为什么只旋转 Q、K，不旋转 V？
(c) cached decode 时为什么新 token 必须用绝对位置 `position_offset` 取表，而不能总是用 0？如果把 `position_offset` 传 0，全序列等价性会怎样？

## Q2. GQA / MQA 的分组映射与 KV cache 账本（3 分）

记 `H = n_head`、`G = n_kv_head`、`dk = head_dim`、`r = H / G`。

(a) 写出 `repeat_kv` 的形状变换与 query head `h` 到 KV head `g` 的映射；说明 `k_proj/v_proj` 的输出维度与 `q_proj` 有何不同。
(b) 写出每 token KV cache 字节数公式（含 `2`、`G`、`dk`、层数、`dtype_bytes` 的含义），并手算 32 层、32 query heads、8 KV heads、`head_dim = 128`、fp16 的 Llama-3-8B 风格 GQA：每 token 多少 KiB？8K 上下文多少 GiB？与同配置 MHA、MQA 的倍数关系是多少？
(c) 为什么 cache 必须存 `repeat_kv` 之前的 K/V？为什么 K 必须在写入 cache 前就做 RoPE？从“质量 vs 显存/带宽”角度说明 GQA 的取舍，并给出一个论文锚点（MQA 或 GQA 任选其一，带来源）。

## Q3. QK-Norm 与 sliding window：两种“限制注意力”的手段（3 分）

(a) attention logits 是 `q·k / √dk`。解释 Q/K 幅值变大为什么会导致 softmax 饱和与训练不稳定；QK-Norm 如何把 `|q·k|` 限制在 `O(dk)` 量级（写出 RMSNorm 公式与 Cauchy-Schwarz 思路）。
(b) 本项目 QK-Norm 的顺序、归一化类型与参数量代价是什么（每层多少参数）？它与原始 QK-Norm 工作（LayerNorm）以及 Gemma 2 的 soft-cap 有何区别？各说出一个使用 QK-Norm 的前沿模型（带来源）。
(c) sliding window（滑窗注意力）的 mask 条件是什么？单层窗口 `w`、堆 `L` 层后的感受野约为多少？全注意力与滑窗的 attention 分数计算量量级、每层 cache 随序列长度 `T` 的量级各是多少？举一个 local-global 混合的前沿例子（gpt-oss 或 Llama 4 iRoPE）。

## Q4. Cached decode 的等价条件与失败模式（3 分）

(a) 写出 prefill 与逐 token decode 的流程：cache 的形状（含每维含义）、拼接沿哪一维、新 token 的 K 是否旋转、`position_offset` 如何递增。
(b) chunk decode 一次喂 `T_new > 1` 个 token 时，scores 形状与 mask 形状是什么？为什么单 token decode 不需要上三角 mask，而 chunk decode 需要？给出相对绝对位置的 mask 条件（含滑窗下界）。
(c) cached 与全序列前向在 float32 下逐位不相等但 `max|diff| < 1e-5`，原因是什么？列出至少 4 种会破坏等价性的实现错误，并说明各自会出现什么现象（数值/形状/静默错误）。复杂度上，cached 相比 uncached 省掉的是什么、没有省掉的是什么？

## Q5. MLA 的 latent 瓶颈：576 元素与解耦 RoPE（3 分）

(a) 写出 MLA 的 cache 公式与 DeepSeek-V2 的数字（latent 维度、解耦 RoPE key 维度、元素/token/层、相对 DeepSeek 67B 的 KV cache 缩减比例、上下文长度与训练 token 数，带来源）。教学配置 60 层 fp16 下每 token 多少 bytes？与 128 头 × 128 维 MHA 每层的元素数之比是多少（注明这是同配置教学算术比，不是 93.3%）？
(b) MLA 为什么不是“更极端的 MQA”？从共享粒度、每头表达能力、位置信息三方面比较；为什么需要“解耦 RoPE”，若直接对缓存的 `c_kv` 或投影后的 `K_C` 做 RoPE 会破坏什么？
(c) 写出 MLA 的 `c_kv`、`K_C`、`V_C`、`K_R`、`Q_C`、`Q_R` 的投影关系（可简写矩阵名）；Q 是否被缓存？推理时“矩阵吸收”省掉了什么、cache 仍然存什么？latent 宽度 `d_c` 变小/变大分别牺牲/换取什么？

# Month 03 知识详解 · 注意力变体与 KV cache

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_03_attention_variants.md`](../../monthly_tasks/month_03_attention_variants.md)
> 本月代码：[`README.md`](README.md)、[`QA.md`](QA.md)
> 本文讲解本月任务涉及的**知识**，不是任务清单；实现步骤与门禁见任务卡。

## 0. 知识地图

| # | 知识点 | 对应代码 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | MHA / MQA / GQA 与 `n_kv_heads` | `variants.py` | 能白板画出三种 KV 共享方式 |
| 2 | KV cache 公式 | `cache_bytes_per_token` | 给定配置手算误差为 0 |
| 3 | MLA：低秩 latent + 解耦 RoPE | `mla_lab.py` | 能解释 576 个元素与 93.3% |
| 4 | RoPE 与相对位置 | `apply_rope` | 能推旋转公式与相对性 |
| 5 | 长上下文外推：PI / NTK / YaRN | 任务卡第 2 周 | 能说出适用条件与失效边界 |
| 6 | 稀疏 / 滑窗 / 线性注意力 | 任务卡第 3 周 | 能做选型表 |
| 7 | cache/吞吐 sweep | `demo.py` | 能解释曲线形状 |

## 1. MHA / MQA / GQA 的原理与架构

### 1.1 先看三者的共同骨架

MHA（Multi-Head Attention，多头注意力）、MQA（Multi-Query Attention，多查询注意力）、GQA（Grouped-Query Attention，分组查询注意力） 都是同一个 scaled dot-product attention，只改 **K/V 有几组、从哪来**。记：

```text
X: (B, T, d_model)
H  = n_heads          # query 头数，三者都不变
dk = d_model / H      # 每个头的维度
```

标准 MHA 的完整数据流：

```text
X ──Wq(d_model, H*dk)──> Q (B,T,H*dk) ──reshape──> (B,H,T,dk)
  ──Wk(d_model, H*dk)──> K (B,T,H*dk) ──reshape──> (B,H,T,dk)
  ──Wv(d_model, H*dk)──> V (B,T,H*dk) ──reshape──> (B,H,T,dk)

每个头 h 独立计算：
  S_h = Q_h @ K_h^T / sqrt(dk)      # (B,T,T)
  A_h = softmax(S_h)                # 行方向归一化
  O_h = A_h @ V_h                   # (B,T,dk)

concat(O_1..O_H) -> (B,T,d_model) -> @ Wo -> 输出
```

关键：**MHA 中每个 query head 都有自己独立的一组 K_h/V_h**，一共 `H` 组 K/V。

### 1.2 MQA：所有 query head 共享一组 K/V

MQA（Multi-Query Attention）只改 K/V 的投影：

```text
Wq: (d_model, H*dk)   # 仍是 H 个 query head
Wk: (d_model, 1*dk)   # 只有 1 个 key head
Wv: (d_model, 1*dk)   # 只有 1 个 value head
```

计算变成：

$Q_1,\dots,Q_H$ 各自不同；$K,V$ 只有一份，被所有 query head 共用。每个头 $h$：

$$
S_h=\frac{Q_hK^\top}{\sqrt{d_k}},\qquad
A_h=\operatorname{softmax}(S_h),\qquad
O_h=A_hV
$$

可以理解为：**K/V 是一块共享的“记忆”，Q 是 H 个不同的“查询视角”**。每个头仍能学到不同的注意力模式，因为它们用的是不同的 Q；但它们查的是同一份 K、读的是同一份 V。

- KV（Key-Value，键值）cache 每层每 token 只存 1 组 K/V。
- 代价：K/V 的表达能力被所有头摊薄，质量通常比 MHA 差，训练也更不稳定。

### 1.3 GQA：query head 分组，组内共享 K/V

GQA（Grouped-Query Attention）是 MHA 和 MQA 的插值：

```text
G = n_kv_heads       # K/V 的组数
r = H / G            # 每组包含多少个 query head（group size）
Wq: (d_model, H*dk)
Wk: (d_model, G*dk)
Wv: (d_model, G*dk)
```

连续分组最常见：

```text
query head:  0 1 2 3 | 4 5 6 7 | 8 9 10 11 | ...
KV head:        0     |    1    |     2     | ...
                 r=4        r=4       r=4
```

即 query head `h` 使用 KV head：

$$
g=\left\lfloor\frac{h}{r}\right\rfloor
=\left\lfloor\frac{h}{H/G}\right\rfloor,\qquad
S_h=\frac{Q_hK_g^\top}{\sqrt{d_k}},\qquad
O_h=A_hV_g
$$

实现上常写一个 `repeat_kv`：

```python
# K: (B, G, T, dk) -> (B, H, T, dk)
K_rep = repeat_kv(K, r)   # 每个 KV head 沿 head 维复制 r 次
V_rep = repeat_kv(V, r)
# 之后就是标准 MHA 的批量矩阵乘
```

注意 `repeat_kv` 只是**逻辑上对齐形状**，推理时不会真的把 cache 复制 r 份；真实框架让 r 个 query head 直接索引同一块 KV cache。

### 1.4 三者的关系：一个参数 `n_kv_heads` 统一

| 变体 | `n_kv_heads` | 每组 query 头数 `r=H/G` | KV cache 相对 MHA |
| --- | --- | --- | --- |
| MHA | `H` | 1 | 1× |
| GQA | `G`（1<G<H） | `H/G` | `G/H` |
| MQA | `1` | `H` | `1/H` |

所以：

```text
MHA = GQA-H     （每个 query head 一组 K/V）
MQA = GQA-1     （所有 query head 共用一组 K/V）
GQA = 两者之间的连续谱
```

**MHA 和 MQA 是 GQA 的两个端点，GQA 是统一写法。** 代码上只需要一个 `n_kv_heads` 参数，三种架构就是同一份实现的不同配置。

参数量（只算 attention 的四个投影）：

$$
\begin{aligned}
W_q &: d_{\text{model}}\cdot H\cdot d_k = d_{\text{model}}^2\\
W_k &: d_{\text{model}}\cdot G\cdot d_k = d_{\text{model}}^2\cdot\frac{G}{H}\\
W_v &: d_{\text{model}}\cdot G\cdot d_k = d_{\text{model}}^2\cdot\frac{G}{H}\\
W_o &: d_{\text{model}}\cdot d_{\text{model}} = d_{\text{model}}^2
\end{aligned}
$$

合计：

$$
2d_{\text{model}}^2+2d_{\text{model}}^2\cdot\frac{G}{H}
$$

- MHA（G=H）：$4d_{\text{model}}^2$
- MQA（G=1）：$2d_{\text{model}}^2+2d_{\text{model}}^2/H$
- GQA：介于两者之间

KV cache（每层每 token）：

$$
2\cdot G\cdot d_k\cdot\text{dtype\_bytes}
$$

相对 MHA 的比例就是 `G/H`。Llama-3-8B：`H=32, G=8, r=4`，cache 降到 1/4。

### 1.5 为什么这样设计有效

1. **K/V 存在冗余**：不同 query head 学到的注意力模式不同，但它们需要的“被查内容”高度重叠。让多个 query head 共享 K/V，损失的信息比想象中小。
2. **decode 是 memory-bandwidth bound**：自回归每生成一个 token，都要把历史上所有 K/V 从显存读一遍。读的量正比于 `n_kv_heads`。减少 KV 头数直接减少带宽，解码更快、长上下文更省显存。
3. **质量—成本可调**：MQA 最省但质量下降明显；GQA 用 `G` 控制折中。GQA 论文报告，用约 5% 预训练算力把 MHA 模型 uptrain 成 GQA，可以接近 MHA 质量、接近 MQA 速度。
4. **prefill 与 decode 不同**：prefill 是 compute-bound，GQA 对它的加速有限；GQA 的主要收益在 decode 和长上下文。

### 1.6 常见误解

- “GQA/MQA 减少了 query 头。” —— 没有。Q 始终是 `H` 个头，减少的只有 K/V 头。
- “attention 矩阵变小了。” —— 没有。score 矩阵仍是 `H × T × T`，每个 query head 都有自己的注意力分布。
- “`repeat_kv` 会把 KV cache 复制 r 份。” —— 不会。cache 只存 `G` 组；复制只发生在计算时的逻辑视图里。
- “MQA 就是只有一个头。” —— 不是。MQA 仍有 `H` 个 query head，只是共享一组 K/V。
- “GQA 改了 attention 公式。” —— 没改。仍是 `softmax(QK^T/√dk)V`，只是 K/V 的来源变少。
- 分组索引必须一致：`repeat_kv` 的复制顺序要和 `h // r` 的映射对得上，否则 query head 会读到错误的 KV 组。

## 2. KV cache 公式

推理时只缓存会被后续 token 重复读取的 K/V：

$$
\text{cache\_per\_token\_bytes}
=2\cdot n_{\text{kv\_heads}}\cdot d_k\cdot n_{\text{layers}}\cdot\text{dtype\_bytes}
$$

- `2`：K 和 V 两份；
- `n_kv_heads * head_dim`：每层每 token 的 K（或 V）元素数；
- `n_layers`：每层都有 cache；
- `dtype_bytes`：fp16=2，fp8=1，bf16=2。

手算 Llama-3-8B（`n_kv_heads=8, head_dim=128, n_layers=32, fp16`；假设 batch=1、上下文 T=8192，即 8K）：

$$
2\times8\times128=2048\ \text{elements/layer/token}
$$
$$
2048\times32\times2=131072\ \text{bytes}=128\ \text{KiB/token}
$$
$$
8192\ \text{tokens}\times128\ \text{KiB}=1\ \text{GiB}
$$

这里的 `8192` 是**示例上下文长度**（8×1024），不是从模型结构推导出来的；换成任意 T，cache 就是 `T × 128 KiB`（batch 再乘 B）。

**Q 不缓存**：第 t 步只需要当前 token 的 Q，过去位置的 Q 不会再被读；K/V 会被之后每个 token 重复读取。详见 [`QA.md`](QA.md) Q5。

## 3. MLA：低秩压缩 + 解耦 RoPE

MLA（Multi-head Latent Attention，多头潜在注意力） 不保存完整 K/V，而是保存一个共享 latent 加一个解耦位置 key：

$$
\begin{aligned}
c_{\text{kv}} &= XW_{\text{DKV}} &&(d_{\text{model}}\to d_c)\\
K_C &= c_{\text{kv}}W_{\text{UK}} &&(d_c\to H d_k)\\
V_C &= c_{\text{kv}}W_{\text{UV}} &&(d_c\to H d_k)\\
K_R &= \operatorname{RoPE}\left(XW_{\text{KR}}\right) &&(d_{\text{model}}\to d_{\text{rope}})
\end{aligned}
$$

$Q_C/Q_R$ 由低秩 query 上投影得到。

cache 公式：

$$
\text{cache\_per\_token\_bytes}=(d_c+d_{\text{rope}})\cdot n_{\text{layers}}\cdot\text{dtype\_bytes}
$$

DeepSeek-V2：`d_c=512`、`d_rope=64`，每 token 每层 576 个元素；官方报告相对 DeepSeek 67B 的 KV cache 减少 93.3%。

**为什么不是“更极端的 MQA”**：

| 维度 | MQA | MLA |
| --- | --- | --- |
| 共享粒度 | 所有 query 共享同一组完整 K/V | 共享低秩 latent，再上投影出每头 K/V |
| 每头表达能力 | 只剩共享的一组，损失大 | latent 可重建每头不同的 K/V |
| 位置信息 | 混在 K 里 | 解耦的 `K_R` 单独保留 |
| 代价 | 实现最简单 | 多一组 down/up 投影，kernel 更复杂 |

MLA 的“省”来自缓存 `c_kv + K_R`，不是去掉 Q；Q 只是也做了一次低秩投影，目的是省训练激活/计算。`d_cq` 可以比 `d_c` 大（DeepSeek-V2 用 1536 vs 512），因为 Q 需要更多表达能力。

## 4. RoPE 与相对位置

RoPE（Rotary Position Embedding，旋转位置编码） 把每个位置的 Q/K 按位置角旋转，使点积只依赖相对距离：

对 $d_k$ 维向量按相邻对 $(x_{2i},x_{2i+1})$ 旋转：

$$
\begin{aligned}
\begin{bmatrix}x'\\y'\end{bmatrix}
&=
\begin{bmatrix}
\cos(m\theta_i) & -\sin(m\theta_i)\\
\sin(m\theta_i) & \cos(m\theta_i)
\end{bmatrix}
\begin{bmatrix}x\\y\end{bmatrix}\\
\theta_i &= \text{base}^{-2i/d_k}
\end{aligned}
$$

关键性质：

$$
q_m\cdot k_n=f(m-n)
$$

即注意力分数只取决于相对位置 `m-n`，与绝对位置无关。这带来长度外推的潜力，但训练长度之外仍会退化。

- RoPE **只作用于 Q/K**，不作用于 V。
- 实现有 split-half 与 interleaved 两种约定，差一个固定置换；本脚手架用 split-half。
- `base` 越大，低频分量变化越慢，长上下文外推越好；Llama-3 用 `base=500000`。

## 5. 长上下文外推：PI / NTK / YaRN

| 方法 | 做法 | 优点 | 边界 |
| --- | --- | --- | --- |
| PI（位置插值） | 把位置 `m` 压缩成 `m * L_train/L_new` | 实现简单 | 高频信息被压缩，短上下文可能变差 |
| NTK-aware | 调大 `base`，低频外推、高频保持 | 不改结构 | 需要按目标长度调参 |
| YaRN | NTK-by-parts + 注意力温度缩放 + 分段频率 | 长上下文效果较好 | 仍有训练长度外的分布外风险 |

要点：这些方法都是**在不重新训练或少量微调的前提下扩展位置编码**；它们不改变注意力的 `O(T²)` 复杂度，长上下文的显存/速度问题仍需滑窗、稀疏或线性注意力解决。

## 6. 稀疏 / 滑窗 / 线性注意力

| 方案 | 复杂度 | 核心思想 | 代表 |
| --- | --- | --- | --- |
| 全注意力 | `O(T²)` | 每个 token 看所有 token | 标准 Transformer |
| 滑窗注意力 | `O(T·w)` | 只看最近 `w` 个 token | Mistral 的 SWA |
| 稀疏注意力 | 亚二次 | 只连部分位置（局部+全局/随机） | Longformer, BigBird |
| 线性注意力 | `O(T)` | 用核函数重写 softmax，先聚合 K/V | Performer, Linear Transformer |
| 状态空间模型 | `O(T)` | 用递推状态代替注意力 | Mamba |

选型不是“越省越好”：滑窗会丢长程依赖，线性注意力是近似，可能掉点。任务卡要求做 seq len 2K/8K/32K 的 cache/吞吐 sweep，用数据说话。

## 7. cache / 吞吐 sweep 怎么读

- cache 随 `seq_len` 线性增长；不同变体的斜率比等于 `n_kv_heads` 之比。
- decode 吞吐在长上下文下通常被 cache 读取带宽限制：cache 越大，每 token 越慢。
- prefill 吞吐受 `T²` 计算限制，decode 受带宽限制；两者瓶颈不同，不能混为一谈。

## 8. 常见错误清单

- 把 `n_heads` 当 `n_kv_heads`，`Wk/Wv` 输出维度错。
- RoPE 加到 V 上；只有 Q/K 需要旋转。
- cache 公式漏乘 `n_layers` 或 `dtype_bytes`。
- 把 `2 * n_kv_heads * head_dim` 里的 2 漏掉（K 和 V 各一份）。
- 只背“MLA 省 93.3%”，说不出 576 个元素和低秩瓶颈。
- 把 MLA 说成“去掉 Q”或“极端 MQA”。
- 用理论 cache 直接当显存预算，忽略 allocator 碎片和临时 buffer。

## 9. 自检

- [ ] 白板画出 MHA / MQA / GQA 的 KV 共享关系。
- [ ] 推导 `cache_per_token = 2·n_kv_heads·head_dim·n_layers·bytes`。
- [ ] 手算 32Q/8KV/128/32层/fp16 的 cache，误差为 0。
- [ ] 推导 MLA cache `= (d_c + d_rope)·n_layers·bytes`，解释每一项。
- [ ] 解释 MLA 为什么不是极端 MQA，质量/cache/复杂度三个维度。
- [ ] 写出 RoPE 的旋转公式，证明 `q_m·k_n` 只依赖 `m-n`。
- [ ] 说出 PI（Position Interpolation，位置插值） / NTK（Neural Tangent Kernel，神经正切核） / YaRN（Yet another RoPE extensioN，另一种 RoPE 扩展方法） 各解决什么问题、何时失效。
- [ ] 给定场景（长文档、低延迟、单卡）选择注意力方案并说明理由。

## 10. 前沿模型连接

- **来源**：以下事实见 [`../../SOURCES.md`](../../SOURCES.md) §2；GQA 已是现代开源模型默认（Llama 3 8B/70B/405B 均 8 KV heads，arXiv:2407.21783）。
- **QK-Norm 稳定**：Qwen3 全系 QK-Norm（arXiv:2505.09388）；GLM-4.5 GQA 96/8 + QK-Norm（arXiv:2508.06471）；Gemma 3 由 Gemma 2 的 soft-cap attention logits 50 / 最终 logits 30 改用 QK-Norm（arXiv:2408.00118 / arXiv:2503.19786）。
- **位置编码混合**：Llama 4 iRoPE（interleaved Rotary Position Embedding，交错旋转位置编码）= 3 层 chunked RoPE（chunk 8192）+ 1 层 NoPE（No Positional Encoding，无位置编码）全注意力（Hugging Face blog llama4-release，2025-04-05）；gpt-oss 滑窗与全注意力交替 + attention sinks + YaRN×32 到 128K（OpenAI gpt-oss model card，2025-08-05）。
- **稀疏 / 线性 / 混合**：NSA（Native Sparse Attention，原生稀疏注意力）= 压缩块 + 选中块 + 滑动窗口 + 学习 gate，27B/3B 激活在 64K 解码最高 11.6× 加速（arXiv:2502.11089）；DeepSeek-V3.2-Exp DSA（DeepSeek Sparse Attention，DeepSeek 稀疏注意力）用 lightning indexer 选 top-k=2048 KV token，O(L²)→O(L·k)（DeepSeek-V3.2-Exp 技术报告；V3.2 架构同，arXiv:2512.02556）；Qwen3-Next-80B-A3B 用 3:1 Gated DeltaNet/Gated Attention 混合、48 层（qwenlm.github.io/blog/qwen3_next）；MiniMax-01 用 7/8 层 lightning linear attention + 1/8 softmax，1M 训练 / 4M 推理（arXiv:2501.08313）。
- **动手**：在 P1（[`../../projects/p1_attention_variants_gpt/TASK.md`](../../projects/p1_attention_variants_gpt/TASK.md)）里加滑窗/QK-Norm 小对比或写一页 variant 选型对比；更深入的前沿 attention 实现见 P1 与后续月份，本月核心门禁不变。

## 11. 延伸

- 基础 MHA 的 forward/backward 见 Month 02 的 [`KNOWLEDGE.md`](../month_02_transformer_mha/KNOWLEDGE.md)。
- FlashAttention 与 IO-aware 分块见 Month 07 的 [`KNOWLEDGE.md`](../month_07_synthesis/KNOWLEDGE.md)。

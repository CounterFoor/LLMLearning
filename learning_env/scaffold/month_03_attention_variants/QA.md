# Month 03 · 问答（注意力变体 / MLA）

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_03_attention_variants.md`](../../monthly_tasks/month_03_attention_variants.md)。
> 项目级问题见 [`../../FAQ.md`](../../FAQ.md)。

### Q1. MLA 分头时切的是什么？是像 MHA 那样 `d_model // n_heads` 吗？

**A.** 不是直接切 `X`，也不是切压缩后的 latent。要区分两层：

1. **`attention_scratch.py` 里的 `dk = d_model // n_heads` 是标准 MHA/GQA**：`X @ Wq`
   输出 `(B,T,n_heads*dk)`，再 reshape 成 `(B,T,H,dk)` 并 transpose 成
   `(B,H,T,dk)`。实际框架也是这样做的：一次大 GEMM + reshape，比每个头单独
   `Linear` 更快，但数学上等价。
2. **MLA 的分头发生在“上投影之后”**：
   - 先把 `X` 压成共享 latent：`c = X W_DKV`，形状 `(B,T,d_c)`，例如 `d_c=512`；
   - 再上投影出每个头的 K/V：`K_C = c W_UK`、`V_C = c W_UV`，形状
     `(B,T,H*dk)`，然后才 reshape 成 `(B,H,T,dk)`；
   - 解耦 RoPE key：`K_R = RoPE(X W_KR)`，形状 `(B,T,d_rope)`，通常是**所有头共享**
     的一份 key，广播/拼接到每个头上，不按头切。

所以：

- **MHA** 常见 `H*dk = d_model`，所以看起来是“把特征维除以头数”；
- **MLA** 的 `d_c` 是独立瓶颈（512），`H*dk` 是上投影后的维度（如 128×128=16384），
  两者不相等；分头切的是上投影后的 `K_C/V_C`，不是 `d_c`，也不是原始 `X`。

实际使用中，MLA 的 down/up projection 常被 kernel 融合，但语义仍是“共享 latent →
上投影 → 分头”。张量并行时头会分到不同 rank，latent 的复制/切分方式取决于实现。

- 相关：[`variants.py`](variants.py)、[`README.md`](README.md)

### Q2. `c = X @ W_DKV` 是什么？`d_c`、`H·dk`、`d_rope` 为什么是这些数？

**A.** 以 DeepSeek-V2 的 MLA 为例：

$$
\begin{aligned}
c_t &= W_{\text{DKV}}h_t &&(d_{\text{model}}\to d_c)\\
K_C &= W_{\text{UK}}c_t &&(d_c\to H d_k)\\
V_C &= W_{\text{UV}}c_t &&(d_c\to H d_k)\\
K_R &= \operatorname{RoPE}\left(W_{\text{KR}}h_t\right) &&(d_{\text{model}}\to d_{\text{rope}})
\end{aligned}
$$

- `c` 不是 K/V 本身，而是一个**低秩潜向量**：把 K/V 的共同信息压到 `d_c` 维，
  缓存 `c` 就能在需要时还原 K/V；
- `W_DKV` 是 **down-projection**（D=down, KV=key/value），形状 `(d_model, d_c)`；
  `W_UK/W_UV` 是 **up-projection**，形状 `(d_c, H·dk)`；
- `d_c` 是**独立瓶颈**：它不等于 `d_model/H`，也不等于 `H·dk`，而是单独选的压缩
  维度（DeepSeek-V2 取 512），控制 cache 大小和表达能力；
- `H·dk` 是上投影后的 K/V 维度：128 个头 × 每头 128 = 16384。它可以大于
  `d_model`（5120），因为它是从 latent **扩张**出来的，不是把 `d_model` 切分；
  分头发生在这个 16384 维上；
- `d_rope=64` 是解耦 RoPE key 的维度：单独一份位置 key，所有头共享，不按头切。
  64 是论文/config 的设计选择（RoPE 需要偶数维），不是从 `d_model` 推出来的。

所以三个维度分别回答不同问题：`d_c` 管“压缩多少内容”，`H·dk` 管“每个头还原
多少 K/V”，`d_rope` 管“位置 key 留多少维”。具体值以论文/config 为准。

**项目覆盖**：Month 03 已新增 `mla_lab.py`，包含共享 KV latent、上投影、解耦 RoPE key 的完整 forward；`variants.py` 仍负责 MHA/GQA/MQA 与 cache 记账。MLA 作为 MHA 的架构改进放在 Month 03，而不是把 Month 02 的基础课撑大。

- 相关：[`variants.py`](variants.py)、[`README.md`](README.md)

### Q3. MLA 是不是把 Q 去掉了？为什么可以去掉？

**A.** 没有去掉。MLA 仍然有 Q，只是 Q 也走低秩压缩：

$$
\begin{aligned}
c_q &= XW_{\text{DQ}} &&(d_{\text{model}}\to d_{cq})\\
Q_C &= c_qW_{\text{UQ}}\\
Q_R &= \operatorname{RoPE}\left(c_qW_{\text{QR}}\right)\\
Q &= \operatorname{concat}(Q_C,Q_R)
\end{aligned}
$$

- 注意力分数是 `QKᵀ`；没有 Q 就没有“当前 token 想找什么”，无法计算注意力。
- **任何注意力都不缓存 Q**：标准推理只缓存 K/V，Q 是当前 token 现算的。MLA 的“省”来自缓存 `c_kv + K_R`，不是去掉 Q。
- MLA 压缩 Q 的目的是减少训练激活/计算，而不是省 KV cache；因此 `d_cq` 可以比 `d_c` 大（DeepSeek-V2 用 1536 vs 512），Q 需要更多表达能力。
- 真正被压缩并缓存的是 `c_kv = X W_DKV`（KV 共享 latent）和解耦的 `K_R`；K/V 再上投影到 `H·dk`，Q 再上投影到 `H·dk`。

一句话：MLA 去掉的是“每个头各存一份 K/V 的 cache”，不是 Q；Q 只是也做了一次低秩投影。

- 相关：[`mla_lab.py`](mla_lab.py)、[`README.md`](README.md)

### Q4. `K_R = RoPE(W_KR h_t)` 里的 `W_KR` 是什么？512/64/128 是设计选择的超参数吗？

**A.**

- **`W_KR`** 是一个**可学习的线性投影**，形状 `(d_model, d_rope)`：把每个 token 的 hidden state `h_t` 映射成 `d_rope` 维小向量，再由 RoPE 旋转成共享的 `K_R`。RoPE 本身没有可学习参数；`W_KR` 有参数、要训练。
- 它单独存在是为了**解耦**：`K_C` 从压缩 latent `c_kv` 上投影还原，`K_R` 从 `h_t` 单独投影，再拼到每个头的 K 上。这样位置信息不经过 KV 低秩压缩。
- `d_c=512`、`d_rope=64`、`H=128`、`dk=128` 都是**配置超参数/设计选择**，不是从公式推导出来的。它们分别控制：latent 压缩程度与 cache、位置 key 容量、头数、每头维度；部分有工程约束（`d_rope` 需偶数、`dk` 常取硬件友好值）。具体值以 DeepSeek-V2 论文/config 为准，换模型版本可能不同。

- 相关：[`mla_lab.py`](mla_lab.py)、[`README.md`](README.md)

### Q5. 为什么 Transformer 推理时只缓存 K/V，不缓存 Q？

**A.** 因为 Q 在后续步骤中**不会被再次读取**，缓存它没有复用价值。

自回归解码第 t 步的注意力输出是：

$$
\text{out}_t=\operatorname{softmax}\left(\frac{Q_tK_{1:t}^\top}{\sqrt{d_k}}\right)V_{1:t}
$$

- 新 token 的输出只需要**当前 token 的 Q_t**（现算），加上过去所有位置的 K/V；
- 过去位置 `i < t` 的 `Q_i` 只用于计算位置 i 的输出，而那个输出在时刻 i 已经算完，之后不会再被任何计算读取；
- causal mask 保证位置 t 看不到未来，所以也不存在“未来步骤需要回读旧 Q”的路径。

对比 K/V：`K_i`/`V_i` 会被**之后每一个 token**的注意力反复读取，复用次数随序列长度增长，因此值得缓存。KV cache 名字里的“K/V”不是随意的——只有会被重复读取的张量才需要存，Q 是一次性的。

补充：Q 也会占显存，但它是当前 batch 的**临时激活**，算完即释放，不随已生成 token 数增长；KV cache 才是 per-token 线性增长的那部分。

- 相关：[`README.md`](README.md)、[`mla_lab.py`](mla_lab.py)

### Q6. GQA / MQA 是什么？为什么要这么设计？代码里怎么实现？

**A.** 三者只差一个参数：**K/V 的头数 `n_kv_heads`**（query 头数 `n_heads` 不变）。

```text
MHA：n_kv_heads = n_heads   # 每个 query head 有自己的一组 K/V
MQA：n_kv_heads = 1         # 所有 query head 共享唯一一组 K/V
GQA：1 < n_kv_heads < n_heads  # query 头分组，组内共享一组 K/V
```

**为什么要设计**：decode 阶段是 **memory-bandwidth bound**，每生成一个 token 都要读取全部历史 K/V。KV cache 随序列长度线性增长，`n_kv_heads` 直接决定每 token 每层的 cache 大小：

$$
\text{cache\_per\_token\_bytes}
=2\cdot n_{\text{kv\_heads}}\cdot d_k\cdot n_{\text{layers}}\cdot\text{dtype\_bytes}
$$

- MHA → GQA 省 `n_heads / n_kv_heads` 倍（Llama-3-8B 为 `32/8 = 4x`，cache 128 KiB/token）；
- MHA → MQA 省 `n_heads` 倍，但所有 query 共享同一组 K/V，表达能力下降更明显；
- GQA 是质量与 cache 的折中：GQA 论文报告用约 5% 预训练算力 uptrain 可接近 MHA 质量、接近 MQA 速度。

**代码实现**（[`variants.py`](variants.py)）：

1. `Wq` 输出 `n_heads * dk`，`Wk/Wv` 只输出 `n_kv_heads * dk`（省掉的就是不存在的 KV 头参数）；
2. K/V 先按 `n_kv_heads` 分头，再 `repeat_kv(x, n_rep=n_heads // n_kv_heads)` 扩展成 `n_heads` 组，让 query head `h` 读 KV head `h // n_rep`；
3. 之后的 `QKᵀ`、softmax、`attn @ V` 与 MHA 完全相同。

注意：`repeat_kv` 是**逻辑上的广播**，让多个 query head 读同一份 K/V；真实推理框架不会真的复制 cache，而是在 kernel 里让多个 head 读同一块显存。`repeat_kv` 的复制只是 NumPy 里表达“共享”的最简写法。

**和 MLA 的关系**：GQA/MQA 从“减少 KV 头数”省 cache；MLA 从“压缩 KV 内容”省 cache（存 latent + 解耦 RoPE key），是两条不同的路线，见 Q1–Q4。

其他月份的引用（Month 06 显存估算、Month 08 模型配置、Month 16/17 面试题）都以本条为准。

- 相关：[`variants.py`](variants.py)、[`README.md`](README.md)、[`demo.py`](demo.py)

### Q7. `8192 tokens × 128 KiB = 1 GiB` 里的 8192 是怎么来的？

**A.** `8192` 不是从模型结构算出来的，而是**示例上下文长度**：8×1024 = 8K tokens。

```text
Llama-3-8B: 128 KiB/token (fp16)
T = 8192 tokens
128 KiB × 8192 = 1,048,576 KiB = 1 GiB
```

换成任意上下文长度 T：

```text
cache = T × 128 KiB × batch
```

例如 4K → 0.5 GiB，32K → 4 GiB（batch=1）。batch 再线性乘上去。

- 相关：[`KNOWLEDGE.md`](KNOWLEDGE.md)、[`variants.py`](variants.py)

### Q8. `heads` 和 `KV heads` 不一样吗？为什么我算出来 cache 是 2GB？

**A.** 不一样：

- `heads = 32` 是 **Query 头数**；
- `KV heads = 8` 是 **K/V 头数**（GQA：每 4 个 Query 头共享 1 组 K/V）。

KV cache 只按 **KV 头数**存，不是按 Query 头数存：

```text
cache/token = 2 (K,V) × n_layers × n_kv_heads × head_dim × dtype_bytes
            = 2 × 32 × 8 × 128 × 2
            = 131072 B = 128 KiB
8192 tokens × 128 KiB = 1 GiB
```

Q 头没有独立的 K/V cache；计算时把 8 个 KV 头 `repeat_kv` 成 32 份供 32 个 Query 头使用，cache 不复制。

算出 2GB 的常见原因：

- 用了 `n_heads=32` 而不是 `n_kv_heads=8`（但这样会得到 4GiB）；
- 只算了 K 或 V 一份（漏了公式里的 `2`）；
- `batch=2` 或 `fp32`（2 bytes → 4 bytes）；
- 上下文用了 16K 而不是 8K；
- 把 `d_model=4096` 当成每层 KV 维度。

- 相关：[`README.md`](README.md)、[`variants.py`](variants.py)

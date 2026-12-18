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

### Q9. DeepSeek-V2 的 576、KV cache 减少 93.3%、5.76× 最大吞吐是怎么算的？

**A.** 三个数不是同一个层面，分别是**每 token 每层 cache 元素数**、**含量化与层数差异的总 cache 对比**、**实测吞吐**。

**1）576 来自 MLA 的缓存对象**

$$
\text{cache\_elements\_per\_layer\_per\_token}
=d_c+d_h^R=512+64=576
$$

DeepSeek-V2 配置：$n_h=128$、$d_h=128$、$d_c=512$、$d_h^R=64$、60 层。cache 存的是压缩 latent $c_t^{KV}$（512 维）和解耦 RoPE key $K_R$（64 维），不存上投影后的每头 K/V。

**2）93.3% 相对 DeepSeek 67B，且包含 6-bit KV 量化**

DeepSeek 67B 是 GQA：95 层、8 个 KV 头、每头 128 维、16-bit：

$$
\begin{aligned}
\text{V2 elements/token} &= 576\times60=34560\\
\text{67B elements/token} &= 2\times8\times128\times95=194560\\
\text{V2 bits/token} &= 34560\times6=207360\\
\text{67B bits/token} &= 194560\times16=3112960\\
\text{reduction} &= 1-\frac{207360}{3112960}\approx93.34\%
\end{aligned}
$$

论文 3.2.3 节说明实际部署的 DeepSeek-V2 把 KV cache 每个元素平均量化到 6 bit，所以 93.3% 不是纯结构元素比。只比元素数（都用 16-bit）是 $1-34560/194560\approx82.2\%$。

**3）5.76× 是实测最大生成吞吐，不是公式推导**

论文 3.2.3 节：用实际部署 DeepSeek 67B 服务的 prompt/生成长度分布，在**单节点 8×H800** 上测；DeepSeek-V2 生成吞吐超过 50K tokens/s，是 DeepSeek 67B 最大生成吞吐的 5.76 倍（反推 67B 约 8.7K tokens/s）。部署时还用了 FP8 权重和 6-bit KV 量化，更大的可用 batch 只是收益来源之一；吞吐还受计算、权重带宽、MoE 通信和调度限制，所以 5.76× 小于仅按 cache 体积反推的 $1/(1-93.3\%)\approx14.9\times$。

- 相关：[`README.md`](README.md)、[`KNOWLEDGE.md`](KNOWLEDGE.md)

### Q10. DeepSeek-V2 为什么用 6-bit 量化 KV cache？不会掉精度吗？16-bit 怎么压到 6-bit？

**A.** 论文只写了“KV cache 每个元素平均量化到 6 bit”，并引用 KVQuant（Hooper et al., 2024）和 Atom（Zhao et al., 2023），没有公开具体 bit 分配；下面区分通用原理与论文明确信息。

**为什么是 6-bit 左右**

- decode 每步都要读取历史 KV cache，主要瓶颈是显存容量和 HBM 带宽。MLA 已把每 token 每层压到 576 个元素，再量化就是在这个基础上再乘一个压缩倍数。
- 相对 16-bit：8-bit 有 2× 压缩且通常较稳；4-bit 有 4× 压缩但误差/异常值风险更大；6-bit 平均约 $16/6\approx2.67\times$，是容量、带宽、精度之间的折中。
- “平均 6 bit”通常意味着混合精度或带缩放元数据后的有效位数，而不是硬件原生 6-bit 数据类型。

**精度影响**

有损是肯定的：量化误差会进入 attention logits，再经 softmax 放大或改变分布。实践中靠以下手段控制：

- Key 比 Value 更敏感：Key 常用 per-channel/分组缩放并保留异常值高精度，Value 可用 per-token 更激进的量化；
- 分组缩放、非对称量化、把 scale/zero-point 用 FP16 存；
- 对 RoPE key、异常通道等保留更高精度。

所以 6-bit 平均通常能在评测上做到接近无损，但不是数学上无损；长上下文、长尾任务、分布外输入更容易暴露误差。论文没有给出详细量化配置和逐项精度消融，不能据此承诺“零影响”。

**16-bit 如何压到 6-bit**

不是直接截断 16 位二进制，而是把实数映射到较少的量化级：

$$
\begin{aligned}
q &= \operatorname{clamp}\left(\operatorname{round}\left(\frac{x-z}{s}\right),q_{\min},q_{\max}\right)\\
\hat{x} &= s q + z
\end{aligned}
$$

- 对称量化常取 $z=0$，$s=\max\lvert x\rvert/(2^{b-1}-1)$；$b=6$ 时有符号整数范围是 $-32\ldots31$（64 个等级），无符号是 $0\ldots63$。
- **分组量化**：每 $g$ 个元素共用一个 FP16 scale（和可选的 zero-point）。有效位数约为 $b+\text{元数据位数}/g$。例如 4-bit 数值 + 每 8 个元素一个 FP16 scale，有效约 $4+16/8=6$ bit；或 4-bit + 每 16 个元素一个 FP16 scale + zero-point，也约 6 bit；4-bit 与 8-bit 各占一半平均也是 6 bit。
- **打包与解码**：6 bit 不是字节对齐的，可以把 4 个 6-bit 码打包成 3 个字节，或用 4/8-bit 混合方案；attention kernel 读取时解包并乘 scale 还原成近似值，再做点积/乘 V。

按 DeepSeek-V2 的 576 个元素/token/层、60 层算：16-bit 约 $34560\times16/8=67.5$ KiB/token，6-bit 约 $34560\times6/8=25.3$ KiB/token。这只是模型 cache 体积；实际推理还有 allocator 对齐等开销。

- 相关：[`KNOWLEDGE.md`](KNOWLEDGE.md)、[`README.md`](README.md)

### Q11. 6-bit 不是字节对齐的，具体怎么打包？

**A.** 量化先得到 6-bit 整数码（0..63 或加偏移后的 -32..31），再把这些码紧密拼进字节流；scale/zero-point 单独存。论文没公开 DeepSeek-V2 的具体打包格式，常见做法是**多个 6-bit 码拼成整字节**。

4 个码正好 $4\times6=24$ bit = 3 字节：

```text
码:   [ a:6 ][ b:6 ][ c:6 ][ d:6 ]       共 24 bit
字节: [   byte0   ][   byte1   ][ byte2   ]
```

按小端位序，`word = a | (b << 6) | (c << 12) | (d << 18)`，再写成 3 个字节：

```python
def pack4(a, b, c, d):
    w = a | (b << 6) | (c << 12) | (d << 18)
    return w.to_bytes(3, "little")

def unpack4(buf):
    w = int.from_bytes(buf, "little")
    return [(w >> (6 * i)) & 0x3F for i in range(4)]
```

8 个码可以拼成 48 bit = 6 字节。GPU kernel 读取后用移位和掩码（`>>`、`& 0x3F`）解包，再乘 scale 还原。因为 6 不是 2 的幂，解包比 4-bit/8-bit 多几次位运算；工程上会按 4 或 8 个元素对齐分组，避免跨行。DeepSeek-V2 的 576 个元素/token/层能被 8 整除，打包后正好 432 字节/token/层（不含 scale）。

另一种绕开 6-bit 打包的做法是混合精度：一半 4-bit、一半 8-bit，平均 6 bit；4-bit 两个码拼 1 字节，8-bit 直接存字节，不需要非对齐位打包。

- 相关：[`README.md`](README.md)、[`KNOWLEDGE.md`](KNOWLEDGE.md)

### Q12. MHA/GQA/MQA 切头时，Query 和 KV 的头数到底是什么关系？

**A.** 关键：**Query 头数在三种机制里都不变，始终是 $n_h$；变的只是 KV 头数 $n_{kv}$。**

| 机制 | Q 头数 | KV 头数 | 每个 KV 头被多少 Q 头共享 | KV cache（元素/层/token） |
| --- | --- | --- | --- | --- |
| MHA | $n_h$ | $n_h$ | 1 | $2n_hd_k$ |
| GQA | $n_h$ | $n_{kv}$，且 $1<n_{kv}<n_h$ | $n_h/n_{kv}$ | $2n_{kv}d_k$ |
| MQA | $n_h$ | 1 | $n_h$ | $2d_k$ |

- MHA：Q、K、V 都按 $n_h$ 切头，每个 Q 头对应自己的 K/V 头；
- MQA：Q 仍按 $n_h$ 切，K/V 只投影出 1 个头，所有 Q 头共享它；
- GQA：Q 仍按 $n_h$ 切；K/V 按 $n_{kv}$ 切，计算时把每组 KV 重复或广播给对应的 $n_h/n_{kv}$ 个 Q 头。

所以“GQA 的 Query 头少于 MQA”不对：两者 Query 头数相同。GQA 比 MQA 多的是 KV 头；比 MHA 少的是 KV 头，不是 Query 头。另外 $n_h$、$n_{kv}$ 是头数，$d_k$ 才是每头维度。

- 相关：[`variants.py`](variants.py)、[`README.md`](README.md)

### Q13. 最新开源模型还切分 Query 吗？既然少 KV 头是为了省显存，那切分 Query 是为了什么？

**A.** 主流开源模型仍然保留很多 Query 头，只是减少 KV 头（GQA）或用 MLA 压缩 cache。Q 头数基本仍是 $n_h$；GQA 节省显存靠的是减少 $n_{kv}$，不是减少 Q 头。

**为什么切 Query**

1. **多个独立注意力分布**：每个 Q 头有自己的 $W_Q$，在同一位置可以关注不同 token/关系（如局部、检索、句法、位置模式）。所有头权重都来自 softmax，单个头只能给出一组“注意力分配”，多个头可以同时读取多个位置的信息。
2. **多个表示子空间**：各头输出拼接后经 $W_O$ 融合，相当于让模型在不同子空间里提取不同特征，比单头只在一个空间里做加权平均更有表达力。
3. **不省显存所以没必要砍**：Q 只在当前 token 计算一次，不进 KV cache；砍 Q 头既省不了 cache，也可能反而损失质量。固定 $d_{model}$ 下，注意力的主要 FLOPs 约为 $O(T^2d_{model})$，Q 头数变化对总算力影响也不大。
4. **头数 vs 每头维度是设计权衡**：$n_h$ 多、$d_k$ 小能提供更多注意力模式；$d_k$ 太小又会限制每个头的匹配能力。常见 $d_k=64/128$。

“尽量多个维度表达语言”方向对，但更准确说是**多个注意力头和表示子空间**，不是简单把向量切碎。现代模型例子：Llama 3 70B 64 Q 头/8 KV 头；Qwen2.5 72B 64 Q/8 KV；DeepSeek-V3/R1 用 MLA，仍有 128 个 Q 头，只是 K/V 缓存压缩成 latent。趋势是压缩 KV 或混合稀疏/线性注意力，而不是放弃多 Q 头。

- 相关：[`README.md`](README.md)、[`KNOWLEDGE.md`](KNOWLEDGE.md)

### Q14. `dk` 到底是什么？怎么记？

**A.** `dk`（也写 $d_k$、`head_dim`、`d_head`）是**单个注意力头里一个 Q/K 向量的长度**，不是头数，也不是整个模型的隐藏维度。

记法：`d` = dimension（维度），`k` = key 侧；可以直接记成“**每个头的向量有多长**”。

三层结构：

```text
d_model = 整个 token 表示的宽度
n_heads = Q 头数；n_kv_heads = K/V 头数
dk      = 每个头自己的向量长度（每头维度）
```

典型关系（标准 MHA/GQA）：

$$
n_{heads}\cdot d_k=d_{model}
$$

例如 `d_model=4096, n_heads=32`，则 `dk=4096/32=128`。代码里 `variants.py:104`：

```python
dk = Wq.shape[1] // n_heads
```

就是先从 `Wq` 输出宽度 `n_heads * dk` 反推出每头维度。之后：

- `Wq: (d_model, n_heads * dk)`
- `Q: (B, n_heads, T, dk)`
- `Wk/Wv: (d_model, n_kv_heads * dk)`
- `K/V: (B, n_kv_heads, T, dk)`

为什么公式里要除 $\sqrt{d_k}$：一个 Q 头和 K 头做点积，要乘加 $d_k$ 项，维度越大点积方差越大，所以要缩放。

cache 公式里的 `dk` 是同一个：

$$
\text{cache/layer/token}=2\cdot n_{kv}\cdot d_k
$$

Llama-3-8B 是 `2 × 8 × 128 = 2048` 元素/层/token。注意 MLA 里每头维度不一定满足标准等式，例如 DeepSeek-V2 的 Q/K 头维度是 $128+64$（内容维 + RoPE 维），V 头维度是 128，论文用 $d_h$、$d_h^R$ 区分。

- 相关：[`variants.py`](variants.py)、[`README.md`](README.md)

### Q15. 为什么 `attention_forward` 新增了 `past_kv` 但调用处没传？这个练习到底改哪些文件？

**A.** 因为 `past_kv=None`、`return_kv=False` 是**带默认值的可选参数**。现有 `demo.py` 和 `selfcheck.py` 的调用不传它们，自动使用默认值，行为和以前完全一样；只有你自己写的 cached-decode 验证脚本需要传。

练习只需要改 **`variants.py` 的 `attention_forward`**，不要改 `demo.py`/`selfcheck.py`。验证脚本可以新建临时文件，例如 `decode_check.py`（不属于 scaffold 必须提交的文件）。

改动清单：

1. 签名加 `past_kv=None, return_kv=False`；
2. 只对当前输入 `X` 算 `Q_new/K_new/V_new`，RoPE 位置从 `position_offset` 开始；
3. `past_kv` 不为 `None` 时沿 `axis=2` 拼接 `K_full=concat([K_past,K_new])`、`V_full=concat([V_past,V_new])`；cache 存的是 `repeat_kv` 前的 `n_kv_heads` 版本；
4. 用 `K_full/V_full` 做 attention 时才 `repeat_kv`；scores 宽度是 `T_past+T`，T=1 decode 无需 causal mask；
5. `return_kv=True` 返回 `(out, attn, (K_full,V_full))`，否则保持 `(out, attn)`。

验证方式：先用 `X[:, :P]` 做 prefill 拿 cache 和 `out_pre`，再对 `i=P..T-1` 用 `X[:, i:i+1]`、`position_offset=i`、`past_kv=cache` 逐个 decode；与全序列 causal 前向的对应位置 `out` 做 `np.allclose`。

- 相关：[`README.md`](README.md)、[`variants.py`](variants.py)

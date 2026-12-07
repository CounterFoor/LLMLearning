# Month 03 · 问答（注意力变体 / MLA）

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

```text
c_t = W_DKV h_t          # (d_model → d_c)，所有头共享的 KV 压缩 latent
K_C = W_UK c_t           # (d_c → H·dk)，上投影还原每个头的 K
V_C = W_UV c_t           # (d_c → H·dk)，上投影还原每个头的 V
K_R = RoPE(W_KR h_t)     # (d_model → d_rope)，解耦的位置 key
```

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

```text
c_q = X W_DQ          # query latent，(d_model -> d_cq)
Q_C = c_q W_UQ        # 每个头的内容 query
Q_R = RoPE(c_q W_QR)  # 每个头的 RoPE query
Q   = concat(Q_C, Q_R)
```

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


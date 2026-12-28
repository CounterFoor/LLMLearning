# Month 02 知识详解 · Transformer 与多头注意力

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_02_transformer_mha.md`](../../monthly_tasks/month_02_transformer_mha.md)
> 本月代码：[`README.md`](README.md)、[`QA.md`](QA.md)
> 本文讲解本月任务涉及的**知识**，不是任务清单；实现步骤与门禁见任务卡。

## 0. 知识地图

| # | 知识点 | 对应代码 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | 自注意力的动机与 Q/K/V | `attention_scratch.py` | 能解释为什么不用固定权重聚合 |
| 2 | 缩放点积注意力与 `√dk` | 同上 | 能推 `QKᵀ` 的方差 |
| 3 | 多头：分头、拼接、`Wo` | 同上 | 能画出形状变换链 |
| 4 | causal mask | 同上 | 能解释为什么在 softmax 前 |
| 5 | 位置编码 | 同上 | 能区分加在 X 与加在 Q/K |
| 6 | Pre-LN / Post-LN | 任务卡第 3 周 | 能说明梯度稳定性差异 |
| 7 | MHA backward | `backward_lab.py` | 能写 softmax 雅可比 |
| 8 | 显存估算 | 任务卡第 4 周 | 能算 attention 的 `T²` 项与 KV cache |
| 9 | 对齐与过拟合诊断 | `test_attention_alignment.py` | 能定位 forward/backward bug |

## 1. 自注意力：为什么需要 Q/K/V

序列建模的核心问题是：**每个位置应该从哪些位置聚合信息、聚合多少**。

- 固定权重（如 CNN 的卷积核）无法随内容变化；
- 自注意力让每个 token 自己决定“我要找什么”（Query），再和所有 token 的“我有什么”（Key）比对，按相似度对“我能给什么”（Value）加权求和。

$$
Q=XW_q,\qquad K=XW_k,\qquad V=XW_v
$$
$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

`Wq/Wk/Wv` 是同一输入的三套可学习投影；`X` 已经是 embedding 之后的张量 `(B,T,d_model)`，分词与 embedding 在上一层完成，不在注意力模块里。

## 2. 缩放点积注意力与 `√dk`

$$
\text{scores}=\frac{QK^\top}{\sqrt{d_k}}\ (B,H,T,T),\qquad
\text{attn}=\operatorname{softmax}(\text{scores}),\qquad
\text{out}=\text{attn}\,V\ (B,H,T,d_k)
$$

**为什么除以 `√dk`**：假设 `q`、`k` 的各分量独立、均值 0、方差 1，则

$$
q\cdot k=\sum_{i=1}^{d_k}q_i k_i,\qquad
\operatorname{Var}(q\cdot k)=\sum_{i=1}^{d_k}\operatorname{Var}(q_i k_i)=d_k
$$

点积的方差随 `dk` 线性增长。不缩放时，`dk=64` 的 logits 标准差约 8，softmax 会饱和成近似 one-hot，梯度接近 0。除以 `√dk` 把方差拉回 1 附近。

注意：真实模型经过训练后分布会变，`1/√dk` 是**稳定初始化阶段的尺度**，不是严格不变式。

## 3. 多头注意力

```text
Q: (B, T, d_model) → reshape (B, T, H, dk) → transpose (B, H, T, dk)
K, V 同理；dk = d_model / H
scores = Q @ K.transpose(0,1,3,2) / √dk     # (B,H,T,T)
attn   = softmax(scores)
out_h  = attn @ V                           # (B,H,T,dk)
concat = out_h.transpose(0,2,1,3).reshape(B,T,H*dk)
out    = concat @ Wo                        # (B,T,d_model)
```

要点：

- **分头不是数学上的拆矩阵**：`X @ Wq` 一次算完 `d_model` 维，再 reshape 成 H 组；每个头在自己的 `dk` 子空间里独立做注意力。
- **reshape 与 transpose 的顺序**：拆头先 `reshape(B,T,H,dk)` 再 `transpose(0,2,1,3)`；合头先 `transpose` 再 `reshape`。3 维以上数组的 `.T` 会反转所有轴，几乎总是错的。
- **`Wo` 不可省**：它负责把 H 个头的信息交叉混合并映射回 `d_model`；直接求和会丢失跨头组合且维度不对。
- 并行实现里 `dk = d_model / H`，但 MLA（Multi-head Latent Attention，多头潜在注意力） 等变体里分头维度不一定是 `d_model/H`（Month 03）。

## 4. Causal mask

自回归生成时，位置 `t` 只能看 `<= t` 的位置：

```text
S = Q Kᵀ / √dk
future = triu(ones(T,T), k=1)     # j > i
S = where(future, -1e9, S)
A = softmax(S, axis=-1)
```

- **必须在 softmax 前**：softmax 分母是整行指数和；先把未来位置变成 `-∞`（实现用 `-1e9`），`exp(-1e9)≈0`，剩余位置仍归一化。先 softmax 再置零会破坏行和为 1。
- **`k=1` 保留对角线**：token 可以看自己；`k=0` 会把自己也屏蔽。
- `-1e9` 而不是 `-inf`：避免 `inf` 参与运算产生 NaN（Not a Number，非数值）；每行至少有自己合法，不会整行 `-inf`。
- 与 padding mask 区分：causal 管时间顺序，padding 管 batch 补齐。

## 5. 位置编码

注意力本身对顺序不敏感：打乱 token 顺序，$QK^\top$ 只是行列重排，输出也重排。必须注入位置信息。

本月脚手架的写法是**把位置直接加到 Q/K**：

$$
Q=XW_q+P_{\text{pos}},\qquad
K=XW_k+P_{\text{pos}},\qquad
V=XW_v
$$

标准 Transformer 的写法是**加到 X 上**：

$$
X=\text{token\_emb}+P_{\text{pos}},\qquad
Q=XW_q,\quad K=XW_k,\quad V=XW_v
$$

两种都能让注意力分数对位置敏感。区别：标准写法下 V 会**间接**含位置信息；脚手架写法下 V 保持纯内容。**V 不应直接加位置编码**——V 只被加权聚合，加位置会把位置混进内容。RoPE（Rotary Position Embedding，旋转位置编码） 只旋转 Q/K、不碰 V，也是同一原则。

## 6. Pre-LN 与 Post-LN

LN（Layer Normalization，层归一化）放在子层前或后，分别叫 Pre-LN（Pre-Layer Normalization，前置层归一化）与 Post-LN（Post-Layer Normalization，后置层归一化）：

$$
\text{Post-LN}:\ x=\operatorname{LN}\left(x+\operatorname{Sublayer}(x)\right)
$$
$$
\text{Pre-LN}:\ x=x+\operatorname{Sublayer}\left(\operatorname{LN}(x)\right)
$$

- **Post-LN** 是原始 Transformer：残差后归一化。深层时梯度要穿过所有 LN，容易不稳，通常需要 warmup。
- **Pre-LN** 是现在的主流：残差主干上不归一化，梯度可以沿残差流直接回传，训练更稳、对 warmup 不敏感；代价是最终表达可能略弱，有时在输出前再补一个 LN。
- 任务卡的“推导 Pre/Post-LN 梯度差异”重点是：Pre-LN 的残差路径没有 LN 雅可比连乘，梯度尺度更稳定。

## 7. MHA backward

设 `A = softmax(S)`，`S = QKᵀ/√dk`，上游梯度 `dOut`：

$$
\begin{aligned}
dW_o &= \text{concat}^\top d\text{Out}\\
d\text{concat} &= d\text{Out}\,W_o^\top\\
dO_h &= d\text{concat}_h \quad(\text{head slice})\\
dA &= dO\,V^\top,\qquad dV=A^\top dO\\
dS &= \frac{A\odot\left(dA-\operatorname{rowsum}(dA\odot A)\right)}{\sqrt{d_k}}\\
dQ &= dS\,K,\qquad dK=dS^\top Q\\
dW_q &= X^\top dQ,\quad dW_k=X^\top dK,\quad dW_v=X^\top dV
\end{aligned}
$$

两个易错点：

1. **softmax 雅可比不是逐元素乘**。完整形式是 `dS_i = A_i (dA_i - Σ_j A_j dA_j)`，矩阵写法就是上面的 `A ⊙ (dA − row_sum(dA⊙A))`。
2. **mask 位置的梯度要置零**：被 mask 的位置 `A=0`，公式自然给出 0；但若手动改过 mask，要显式清零。

用 `backward_lab.py --check` 做数值梯度验证，相对误差应到 `1e-9` 量级。

## 8. 显存估算

训练时（未用 FlashAttention）注意力会显式物化 `T×T` 分数矩阵：

训练激活（每层）与推理 KV cache（每序列）：

$$
\text{scores/attn}\approx B\cdot H\cdot T^2\cdot\text{bytes}
$$
$$
\text{KV cache}\approx2\cdot L\cdot H_{\text{kv}}\cdot d_k\cdot T\cdot\text{bytes}
$$

- 训练激活随 `T²` 增长，长序列时是主要显存项；FlashAttention 通过分块避免物化，见 Month 07。
- 推理 KV cache 随 `T` 线性增长，`n_kv_heads` 决定大小，见 Month 03。
- 常见错误：只算参数和梯度，漏掉 `T²` 激活或 KV cache。

## 9. 对齐与诊断

```bash
python test_attention_alignment.py --self-test   # 验证测试工具本身
python test_attention_alignment.py               # 你的实现 vs torch / NumPy
python backward_lab.py --check                   # 数值梯度检查
```

对齐不过时的排查顺序：

1. 缩放 `1/√dk` 有没有？
2. mask 是否在 softmax 前？
3. 分头是否 `reshape(B,T,H,dk).transpose(0,2,1,3)`？
4. 位置编码是否误加到 V？
5. 合头是否先 transpose 再 reshape？

单 batch 过拟合（loss 明显降到接近 0）能证明前向、损失、反向、优化器整条链路一致，是对齐测试之外的重要补充。

## 10. 常见错误清单

- 分头把 `(B,T,H,dk)` 当 `(B,H,T,dk)`，忘记 transpose。
- causal mask 放在 softmax 之后。
- 忘记 `1/√dk`，或其中 `dk` 用了 `d_model`。
- 位置编码加到了 V。
- backward 忘记 softmax 雅可比，或忘了 `1/√dk`。
- 显存估算漏掉 `T²` 项或 KV cache。
- 只跑对齐、不做梯度检查：forward 对不代表 backward 对。

## 11. 自检

- [ ] 推导 `Var(q·k) = dk`，并解释 `√dk` 的作用。
- [ ] 白板写出 MHA（Multi-Head Attention，多头注意力） forward 的完整形状链。
- [ ] 解释 causal mask 为什么必须在 softmax 前。
- [ ] 写出 softmax 的 backward 公式，并解释 `row_sum(dA⊙A)` 的来源。
- [ ] 给定 `B,T,H,dk,L,bytes`，手算 attention 激活与 KV cache。
- [ ] 说出 Pre-LN 与 Post-LN 的梯度路径差异。
- [ ] 在 20 分钟内闭卷写出 MHA forward/backward 核心。

## 12. 前沿模型连接

- **nanoGPT / GPT 架构对应**：GPT 是 decoder-only（仅解码器）架构：token/position embedding → 多层 Pre-LN（Pre-Layer Normalization，前置层归一化）block（LN → causal MHA → residual → LN → MLP → residual）→ final LN → lm_head；本月的 MHA forward/backward 是其中核心模块。
- **现代组件**（来源 [`../../SOURCES.md`](../../SOURCES.md) §2）：Pre-LN 稳定训练、减少 warmup（arXiv:2002.04745）；RMSNorm（Root Mean Square Layer Normalization，均方根层归一化）只按均方根归一化，被 Llama/Qwen/DeepSeek/Gemma/Mistral 采用（arXiv:1910.07467）；SwiGLU（Swish-Gated Linear Unit，Swish 门控线性单元）为 `SiLU(W1x)*W3x` 再 `W2`，同算力下质量更好（arXiv:2002.05202）。
- **QK-Norm（Query-Key Normalization，查询-键归一化）**：arXiv:2302.05442 在 22B ViT（Vision Transformer，视觉 Transformer）中观察到 attention logits 超过 50,000、约 8B 发散，对 Q/K 做 LayerNorm 稳定训练；Gemma 3 改用 QK-Norm（arXiv:2503.19786）。
- **动手**：P0（[`../../projects/p0_nanogpt_bridge/TASK.md`](../../projects/p0_nanogpt_bridge/TASK.md)）从零实现 nanoGPT，把 MHA 与现代组件放进完整 GPT；更深的注意力变体见 Month 03。

## 13. 延伸

- 注意力变体：MQA（Multi-Query Attention，多查询注意力）/GQA（Grouped-Query Attention，分组查询注意力）/MLA、RoPE、KV（Key-Value，键值）cache 的计算见 Month 03 的 [`KNOWLEDGE.md`](../month_03_attention_variants/KNOWLEDGE.md)。
- FlashAttention 的分块与 online softmax 见 Month 07 的 [`KNOWLEDGE.md`](../month_07_synthesis/KNOWLEDGE.md)。

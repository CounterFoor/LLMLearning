# Month 02 · 问答（Transformer / MHA）

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_02_transformer_mha.md`](../../monthly_tasks/month_02_transformer_mha.md)。
> 项目级问题见 [`../../FAQ.md`](../../FAQ.md)。

### Q1. `attention_scratch.py` 的 TODO 要做什么？

**A.** 实现 `MultiHeadAttention.forward`：Q/K/V、分头、$QK^\top/\sqrt{d_k}$、causal mask、softmax、`attn @ V`、拼接、`Wo`。`__init__` 的投影矩阵和位置编码已给好；`reference_attention.py` 是参考实现，不要改。

- 相关：[`attention_scratch.py`](attention_scratch.py)

### Q2. MHA backward 的核心是什么？

**A.**

$$
\begin{aligned}
dW_o &= \text{concat}^\top dY\\
d\text{concat} &= dY\,W_o^\top\\
dO_h &= d\text{concat}_h \quad(\text{head slice})\\
dA &= dO\,V^\top,\qquad dV=A^\top dO\\
dS &= \frac{A\odot\left(dA-\operatorname{rowsum}(dA\odot A)\right)}{\sqrt{d_k}}\\
dQ &= dS\,K,\qquad dK=dS^\top Q\\
dW_q &= X^\top dQ,\quad dW_k=X^\top dK,\quad dW_v=X^\top dV
\end{aligned}
$$

两个易错点：softmax 雅可比不是逐元素乘；causal mask 位置的 `dS` 要置零。用 [`backward_lab.py`](backward_lab.py) 的 `--check` 验证。

### Q3. 为什么 `--self-test` 以前还会检查我的实现？

**A.** 旧版测试脚本在 Step 2 固定实例化学员类，导致 `--self-test` 仍打印 TODO。已修复：`--self-test` 现在用 `ReferenceAttention` 作为被测对象，能完整验证测试工具本身。

- 相关：[`test_attention_alignment.py`](test_attention_alignment.py)

### Q4. `ablation_hypotheses.json` 的字段怎么填？

**A.** 每个 entry 是一个消融实验的一个观测对象（前 4 维 MSE），不是不同数据集/重复实验。

- 消融前：`hypothesis`（一句话可证伪）、`reason`（为什么这么预测）；
- 消融后：`observed`（实际 MSE）、`verdict`（成立 / 不成立 / 部分成立）。

- 相关：[`artifacts/ablation_hypotheses.json`](artifacts/ablation_hypotheses.json)

### Q5. 为什么 V 不需要加位置编码？

**A.** 注意力输出是 $out=\operatorname{softmax}\left(QK^\top/\sqrt{d_k}\right)V$：

- Q、K 决定“谁看谁”，位置信息必须进入 Q/K，注意力分数才会对顺序敏感；
- V 只是被加权聚合的**内容**，不参与权重计算。给 V 加位置编码会把位置混进输出内容，而不是只影响“看哪里”；权重均匀时输出还会带绝对位置偏移。
- RoPE 只旋转 Q/K、从不旋转 V，也是同一原则。

注意区分设计：

- **标准 Transformer**：位置编码加在 `X` 上（`X = token_emb + pos`），Q/K/V 都由 X 投影，V 会**间接**含位置；
- **本脚手架**：`X` 是纯 token embedding，位置直接加在 Q/K 上（`Q = XWq + pos`，`K = XWk + pos`，`V = XWv`），所以 V 保持干净。

- 相关：[`attention_scratch.py`](attention_scratch.py)、[`reference_attention.py`](reference_attention.py)

### Q6. 为什么 `X` 能直接点乘三个权重矩阵？tokenizer / embedding 在哪？

**A.** 这里的 `X` 已经是 embedding 之后的张量，不是原始文本。完整链路：

```text
text → tokenizer → token ids (B,T)
     → Embedding(vocab, d_model) → X (B,T,d_model)
     → Q = X @ Wq, K = X @ Wk, V = X @ Wv
```

`Wq/Wk/Wv/Wo` 的形状都是 `(d_model, d_model)`，所以
`(B,T,d_model) @ (d_model,d_model) → (B,T,d_model)` 合法。`B/T` 只是批量维，
同一个权重矩阵独立作用于每个 token，不需要循环。

Month 02 的 `attention_scratch.py` 只实现注意力组件，测试里的 `X` 是随机生成的
`(2,8,16)`；完整模型里 `X` 来自 `nn.Embedding`（Month 08 的 `GPT.forward`
先 `tok_emb` 再进 block）。分词器/Embedding 不在这个组件文件里。

- 相关：[`attention_scratch.py`](attention_scratch.py)、[`test_attention_alignment.py`](test_attention_alignment.py)

### Q7. 分头后为什么还要 reshape / transpose？对应的矩阵计算原理是什么？

**A.** 投影后 `Q = X @ Wq` 的形状是 `(B,T,H*dk)`，最后一维的内存布局是
`[head0 的 dk 个特征, head1 的 dk 个特征, …]`。

- `reshape(B,T,H,dk)`：只是把最后一维拆成 `(H,dk)`，不改变数值；
- `transpose(0,2,1,3)`：把 H 移到 T 前面，得到 `(B,H,T,dk)`。这一步不是数学变换，
  只是改变轴顺序（strides），让后面的矩阵乘把 `B,H` 都当作 batch 维；
- `Qh @ Khᵀ` 是一次 **batched GEMM**：`(B,H,T,dk) @ (B,H,dk,T) -> (B,H,T,T)`，
  每个头独立算自己的 T×T 注意力；
- `attn @ Vh -> (B,H,T,dk)`，再 transpose 回 `(B,T,H,dk)`、reshape 成
  `(B,T,H*dk)` 拼接，最后 `@ Wo`。

如果直接 reshape 成 `(B,H,T,dk)` 而不 transpose，会把 T 和 H 的轴错误重解释；
所以必须“先 reshape 拆特征，再 transpose 换轴”。语义上等价于 `np.einsum` 的
`bhqd,bhkd->bhqk`，transpose 只是为了高效 batched GEMM。

**项目覆盖**：GEMM 不是单独一课，所有 `Linear`/`@` 都是 GEMM；GQA/MQA 在 Month 03
的 `variants.py` 里（`n_kv_heads` 参数化）；MLA 在 Month 03 只做 cache 记账，
完整 forward 目前是练习，不是参考实现。

- 相关：[`attention_scratch.py`](attention_scratch.py)、[`README.md`](README.md)

### Q8. causal mask 为什么是“在 softmax 前把未来位置设成 -inf”？具体怎么实现？

**A.** 对 query 位置 `i`，只允许看 key 位置 `j <= i`；`j > i` 是未来，必须屏蔽。

```text
S = Q Kᵀ / √dk                 # (B,H,T,T)
future = triu(ones(T,T), k=1)  # 严格上三角 = j > i
S = where(future, -1e9, S)     # 或 S + where(future, -1e9, 0)
A = softmax(S, axis=-1)        # exp(-1e9) ≈ 0
out = A V
```

- **为什么在 softmax 前**：softmax 的分母是整行指数和。先把未来位置变成 `-∞`（实现用 `-1e9`），`exp(-1e9) ≈ 0`，这些位置的权重严格为 0，剩余位置仍然归一化。如果先 softmax 再把未来位置置零，行和不再为 1，输出尺度会错。
- **为什么用 `-1e9` 而不是 `-inf`**：数学上 `-inf` 更准确；工程上用足够大的负数避免 `inf` 参与运算产生 NaN。因果掩码每行至少有自己（`j=i`）是合法的，所以不会整行 `-inf`。
- **`triu(k=1)`**：严格上三角，保留对角线（自己可以看自己）。用 `k=0` 会把对角线也屏蔽，错误。
- **没有掩码会怎样**：训练时每个位置都能看到未来 token，模型可以“抄答案”，loss 很低但生成时未来 token 不存在，训练/推理分布不一致。
- **不要和 padding mask 混**：causal mask 处理时间顺序；padding mask 处理 batch 里的补齐 token。

- 相关：[`attention_scratch.py`](attention_scratch.py)、[`reference_attention.py`](reference_attention.py)

### Q9. `np.where` 和 `np.triu` 各有什么用？“上三角”是右上角吗？

**A.**

- `np.triu(a, k=0)`：保留矩阵的**上三角**，把对角线以下清零。行是往下、列是往右，所以“上三角”视觉上就是**右上区域**（包含主对角线）。
  - `k=0`：包含主对角线（`j >= i`）；
  - `k=1`：不含主对角线（`j > i`），正是因果掩码要屏蔽的“未来位置”。

```text
np.triu(ones(3,3), k=0)     np.triu(ones(3,3), k=1)
[[1 1 1]                    [[0 1 1]
 [0 1 1]                     [0 0 1]
 [0 0 1]]                    [0 0 0]]
```

- `np.where(condition, x, y)`：逐元素选择，`condition` 为 True 取 `x`，否则取 `y`。它支持广播。

```python
future = np.triu(np.ones((T, T), dtype=bool), k=1)
scores = np.where(future, -1e9, scores)
# True（未来位置）→ -1e9；False（合法位置）→ 原 scores
```

等价写法：`scores + np.where(future, -1e9, 0.0)`。

`future` 是 `(T,T)`，`scores` 是 `(B,H,T,T)`，`np.where` 会自动把 mask 广播到每个 batch/head。

- 相关：[`attention_scratch.py`](attention_scratch.py)

### Q10. `if heads is not None: zero the attention of every head NOT in the list` 是什么意思？

**A.** `heads` 是“只保留哪些头”的列表：

- `heads=None`：所有头都参与；
- `heads=[1,2,3]`：只保留 1/2/3 号头，把 0 号头的注意力**置零**。

实现是一个布尔 keep 掩码：

```python
if heads is not None:
    keep = np.zeros(H, dtype=bool)
    keep[list(heads)] = True
    attn = attn * keep.reshape(1, H, 1, 1)   # 被丢弃的头整张注意力图变 0
```

之后 `out_h = attn @ V`，被丢弃头的输出就是 0；concat 后这些头的位置仍是 0，`Wo` 形状不变。

**为什么置零而不是删掉头**：这是消融实验，要保持张量形状/参数矩阵不变，只改变“这个头是否贡献信息”，这样和 baseline 的对比才公平。如果真把 head 维删掉，`Wo` 和后续形状都要改，变量就不止一个了。

注意：置零发生在 softmax **之后**，所以被丢弃头的 `attn` 行不再是概率分布（全 0），但它的输出贡献也是 0；这正是消融想要的效果，不是正常推理行为。

- 相关：[`attention_scratch.py`](attention_scratch.py)、[`ablation_switches.py`](ablation_switches.py)

### Q11. 为什么是 `out_h = attn @ V`，然后 `concat(out_h) @ Wo`？`np.concat(out_h)` 直接这样可以吗？

**A.** 这是多头注意力的“合并头 + 输出投影”：

```text
attn  (B,H,T,T)
V     (B,H,T,dk)
out_h = attn @ V              # (B,H,T,dk)：每个头对 V 的加权和
out_h.transpose(0,2,1,3)      # (B,T,H,dk)：把头维移回特征位置
      .reshape(B,T,H*dk)      # (B,T,H*dk)：沿特征维拼接所有头
out = concat @ Wo             # (B,T,d_model)：Wo (H*dk,d_model)
```

- `attn @ V`：每个头独立地按注意力权重对 value 做加权平均，得到该头的输出。
- 拼接（concat）：H 个头各自是 `dk` 维子空间，先保留成 `H*dk` 维，不丢头的信息。
- `@ Wo`：可学习的输出投影，把 `H*dk` 映射回 `d_model`，同时让不同头的信息**交叉混合**。如果直接按头求和，就没有可学习的跨头组合，且输出维度不对。

**你现在的代码有问题**：

```python
out = np.concat(out_h) @ self.Wo
```

`np.concat` 默认 `axis=0`，会把 `(B,H,T,dk)` 沿 batch/head 维拼，而不是沿特征维；而且没有先把 H 移回 T 后面。正确写法：

```python
out = out_h.transpose(0, 2, 1, 3).reshape(B, T, self.n_heads * self.dk) @ self.Wo
```

`np.concat` 是 NumPy 2.x 的别名，但仍要指定正确的轴/顺序；直接 `np.concat([out_h[:, h] for h in range(H)], axis=-1)` 也能拼，但 transpose+reshape 更直接。

- 相关：[`attention_scratch.py`](attention_scratch.py)、[`reference_attention.py`](reference_attention.py)

### Q12. `Wo` 是什么？V 什么时候乘？`out_h[:, h]` 能切到第三维吗？`np.concatenate(..., axis=-1)` 是什么意思？

**A.** 对应公式：

$$
\text{head}_i=\operatorname{softmax}\left(Q_iK_i^\top/\sqrt{d_k}\right)V_i,
\qquad
\text{MultiHead}=\operatorname{Concat}\left(\text{head}_1,\dots,\text{head}_H\right)W_O
$$

顺序：

1. Q/K/V 投影并分头；
2. $\text{scores}=QK^\top/\sqrt{d_k}$；
3. mask + softmax → `attn`；
4. **`out_h = attn @ V`**：每个头对 V 做加权求和，形状 `(B,H,T,dk)`；
5. 拼接所有头 → `(B,T,H*dk)`；
6. **`out = concat @ Wo`**：`Wo` 形状 `(H*dk,d_model)`（标准 MHA 里 `H*dk=d_model`），是可学习的输出投影，负责混合不同头的信息并映射回 `d_model`。

所以 **V 是在第 4 步乘的**，不是最后；`Wo` 乘在拼接之后。

- `out_h` 是 `(B,H,T,dk)`。`out_h[:, h]` 的 `:` 是第 0 维（B），`h` 是**第 1 维（H，头）**；剩下第 2/3 维保留，结果 `(B,T,dk)`。它切的是“头”这一维，不是第三维（T），也不是最后的 dk 维。要切 dk 维应写 `out_h[..., h]`。
- `heads_list = [out_h[:, h] for h in range(H)]`：按 head 0..H-1 取出 H 个 `(B,T,dk)`；`np.concatenate(heads_list, axis=-1)` 沿**最后一维**拼接，得到 `(B,T,H*dk)`，顺序与 `Wo` 的列对应。`axis=-1` 就是 `axis=2`（对 3D 数组）。

等价写法：`out_h.transpose(0,2,1,3).reshape(B,T,H*dk) @ Wo`。

- 相关：[`attention_scratch.py`](attention_scratch.py)、[`reference_attention.py`](reference_attention.py)

### Q13. `transpose` 和 `reshape` 怎么配合？为什么有时先 reshape 后 transpose，有时反过来？

**A.** 看你是“拆维”还是“合维”：

| 目标 | 顺序 | 代码 |
| --- | --- | --- |
| 拆头：`(B,T,H*dk)` → `(B,H,T,dk)` | **先 reshape 拆特征，再 transpose 换轴** | `x.reshape(B,T,H,dk).transpose(0,2,1,3)` |
| 合头：`(B,H,T,dk)` → `(B,T,H*dk)` | **先 transpose 让 H 回到 T 后面，再 reshape 合并** | `x.transpose(0,2,1,3).reshape(B,T,H*dk)` |

原因：

- `reshape` 不改变元素的线性顺序，只是把维度重新分组/拆分。它能安全地拆开/合并**相邻且顺序正确**的轴。
- `transpose` 只改变逻辑轴顺序（strides），不移动数据。
- 拆维时，H 还不存在，必须先 `reshape` 造出 `H,dk`，再用 `transpose` 把 H 移到 T 前。
- 合维时，H 已经在 T 前面；必须先 `transpose` 成 `(B,T,H,dk)`，让 H 和 dk 相邻，再 `reshape` 合并成 `H*dk`。如果直接 `reshape(B,T,H*dk)`，会把 H 和 T 的线性顺序混在一起。

常见错误：

```python
# 错：直接 reshape 成 (B,H,T,dk)，只是把 (T,H,dk) 重新解释，轴含义错了
x.reshape(B,H,T,dk)

# 错：直接 reshape 成 (B,T,H*dk)，把 H 和 T 混在一起
x.reshape(B,T,H*dk)

# 对
x.reshape(B,T,H,dk).transpose(0,2,1,3)   # 拆头
x.transpose(0,2,1,3).reshape(B,T,H*dk)   # 合头
```

PyTorch 里 `transpose` 后通常不是 contiguous，用 `.reshape()` 或 `.contiguous().view()`；NumPy 的 `reshape` 会在需要时自动复制。

- 相关：[`attention_scratch.py`](attention_scratch.py)、[`reference_attention.py`](reference_attention.py)

### Q14. `B, T, _ = X.shape` 在做什么？`forward` 到底返回什么？

**A.** 第 59 行不是 return，而是**元组解包**：

```python
B, T, _ = X.shape   # X: (B, T, d_model)
```

- `X.shape` 返回 `(B, T, d_model)`，例如 `(2, 8, 16)`；
- `B` = batch size，`T` = 序列长度，`_` = `d_model`（`_` 是 Python 惯例，表示“暂不使用、占位”）。

`forward` 真正返回的是最后一行的 `return out, attn`：

- `out`：`(B, T, d_model)`，注意力层输出；
- `attn`：`(B, n_heads, T, T)`，softmax 之后的注意力权重。

当前 TODO 未实现时，调用会先抛 `NotImplementedError`，不会有返回值。

- 相关：[`attention_scratch.py`](attention_scratch.py)

### Q15. Q/K/V 矩阵是怎么来的？Attention 公式和 NumPy 转置怎么写？

**A.** Q/K/V 是输入 X 乘上**可学习投影矩阵**得到的，不是固定数据：

$$
Q=XW_q+P_{\text{pos}},\qquad
K=XW_k+P_{\text{pos}},\qquad
V=XW_v
$$

- `Wq/Wk/Wv/Wo` 形状都是 `(d_model, d_model)`，是训练出来的参数；脚手架的 `__init__` 只是随机初始化，供对齐测试用；
- 三者是同一个 X 的三种角色：Query（找什么）、Key（有什么）、Value（给什么）；
- `X @ Wq` 就是对 T 个 token 各乘一次 Wq 的批量写法，数学上等价于逐 token `x_t @ Wq`。

注意：`d_model` 是整个特征维，`dk = d_model // n_heads` 是分头之后每个头的维度；`X @ Wq` 输出 `(B,T,d_model)`，之后才 reshape 分头。

**Attention 公式**：

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

$\sqrt{d_k}$ 缩放防止点积方差随维度变大、softmax 饱和；causal mask 在 softmax 前把未来位置设为 `-1e9`；`attn @ V` 按权重聚合内容。

**NumPy 转置**：

| 场景 | 写法 |
| --- | --- |
| 2D 转置 | `A.T`（等价 `A.transpose()` / `np.transpose(A)`）|
| 多维指定轴序 | `A.transpose(0, 2, 1, 3)` |
| 交换两轴 | `np.swapaxes(A, 1, 2)` |
| 注意力里 K 转置 | `K.transpose(0, 1, 3, 2)` |

坑：对 3 维以上数组，`.T` 会**反转全部轴顺序**（`(B,T,H,dk) → (dk,H,T,B)`），多数情况不是想要的；必须显式写轴顺序。等价写法是 `np.einsum('bhqd,bhkd->bhqk', Q, K)`。

- 相关：[`attention_scratch.py`](attention_scratch.py)、[`test_attention_alignment.py`](test_attention_alignment.py)

### Q16. 分词器和 embedding 也是神经网络模型吗？

**A.** 分开看：

| 组件 | 是否神经网络 | 说明 |
| --- | --- | --- |
| 分词器（BPE/WordPiece/SentencePiece） | **不是** | 确定性算法 + 词表，离线统计构建，不参与反向传播。SentencePiece Unigram 是概率模型（EM 训练），但仍不是神经网络 |
| LLM 内的 embedding 层 | **是** | `(vocab_size, d_model)` 参数矩阵，按 id 查行；等价于 one-hot @ 矩阵，参数由梯度训练，属于网络的一层 |
| 独立的 embedding 模型（BGE、text-embedding-3） | 是 | 一个完整编码器网络，输出句子/文档向量，与 LLM 内部 embedding 层不是一回事 |

分工与约束：

```text
分词器：文本 ↔ token id（算法 + 词表，不可训练）
embedding 层：token id ↔ 向量（可训练参数层）
attention：向量 ↔ 向量（可训练参数层）
```

- 分词器词表大小决定 embedding 行数；embedding 的 `d_model` 必须等于 attention 的输入维，否则形状报错；
- 即使形状相同，跨模型混用分词器/embedding/attention 也会破坏“id 语义 → 向量空间 → 注意力模式”的绑定关系，可能不报错但输出是垃圾（静默失败）；
- embedding 层和 LM head 常做 weight tying，两者形状都是 `(vocab_size, d_model)`。

- 相关：[`attention_scratch.py`](attention_scratch.py)、[`README.md`](README.md)

### Q17. Transformer 的 decode 阶段是什么？为什么叫“自回归”？它描述的是哪个过程？

**A.** 先区分两个层面：

- **网络结构**：Transformer 只有一套权重，没有独立的“decode 网络”。
- **推理流程**：decode 是自回归生成循环里的逐 token 前向阶段。

#### 1. 推理分两段：prefill + decode

设 prompt 为 `x_1..x_T`：

| 阶段 | 输入 | 做什么 | 输出 |
| --- | --- | --- | --- |
| prefill | 整个 prompt，`(B,T)` | 一次并行前向，缓存每层 K/V | 第 `T+1` 个 token 的 logits |
| decode | 上一步新 token，`(B,1)` | 当前 token 的 Q 读取全部历史 K/V | 下一个 token 的 logits |

```python
ids = tokenize(prompt)
cache = None
for step in range(max_new_tokens):
    inp = ids if step == 0 else ids[:, -1:]   # prefill 喂整段；decode 只喂新 token
    logits, cache = model(inp, cache)
    next_id = sample(logits[:, -1])
    ids = cat([ids, next_id], dim=1)
```

形状变化（单层）：

```text
prefill:  Q (B,H,T,d)   K/V (B,H,T,d)     scores (B,H,T,T)
decode:   Q (B,H,1,d)   K/V (B,H,T+1,d)   scores (B,H,1,T+1)
```

decode 每步只算一个新 token，但要读取全部历史 K/V，所以通常是 **memory-bandwidth bound**；这也是 GQA/MQA/MLA 减少 KV cache 的动机（Month 03）。

#### 2. “自回归”描述的是什么

数学上，语言模型把序列概率分解为：

$$
p(x_1,\dots,x_N)=\prod_{t=1}^{N}p(x_t\mid x_{<t})
$$

- **auto**：用模型自己上一步生成的 `x_t` 作为下一步输入；
- **regressive**：递推，把输出反馈回输入；
- 所以“自回归”不是“自动回归”，而是“用自身输出做下一步条件”。

它描述的是**逐 token 的生成循环**，以及训练目标里的**因果条件分解**；不是某个层，也不是 attention 本身。

#### 3. 为什么训练能并行、推理必须串行

训练时给完整序列，causal mask 保证位置 `t` 只能看 `<= t`，一次前向同时算出所有位置的下一个 token 概率（teacher forcing）：

```text
输入  x_1 x_2 x_3 x_4
预测  x_2 x_3 x_4 x_5
```

推理时 `x_{t+1}` 依赖上一步采样结果，采样是离散随机操作，无法提前知道，所以只能串行。**causal mask 的作用，就是让训练时的并行计算模拟推理时的条件依赖。**

#### 4. 常见误区

- “decode 是 Transformer 的第二个网络” → 不是，同一套权重逐 token 调用。
- “训练也是一个 token 一个 token” → 不是，训练一次前向处理整段。
- “自回归就是 attention” → 不是；自回归是使用方式，attention 是层内计算。
- “decode 每步重算整个序列” → 有 KV cache 时只算新 token；prefill 才处理整段。
- “KV cache 也缓存 Q” → 不缓存；Q 是一次性的，K/V 会被后续每一步复用。

一句话：**自回归描述“把上一步生成的 token 追加到输入，再预测下一个”的推理循环；decode 是这个循环中逐 token 前向的阶段，prefill 是它的第一次整段前向。**

- 相关：[`attention_scratch.py`](attention_scratch.py)、[`../month_03_attention_variants/KNOWLEDGE.md`](../month_03_attention_variants/KNOWLEDGE.md)

### Q18. prefill 和 decode 是并行进行的吗？为什么 decode 要读全部历史 K/V？Agent 只给系统提示词时也要 decode 吗？PD 分离是什么？

**A.** 分四个问题回答。

#### 1. prefill 与 decode 的并行关系

**同一个请求：严格串行。**

```text
prefill(prompt) → 采样第 1 个输出 token
→ decode(第 1 个 token) → 采样第 2 个
→ decode(第 2 个 token) → ...
```

- prefill 没完成，就没有第一个 token，decode 无法开始；
- 第一个 token 的 logits 由 prefill 最后一个位置给出；经 softmax 得到概率分布并采样后，才得到第 1 个输出 token。decode 负责后续 token。

**不同请求之间：可以并发。** 推理服务器用 continuous batching 把多个请求拼进同一批：

- 有的请求处于 prefill，有的处于 decode；
- GPU 一次前向可以同时处理它们（变长 batch）；
- chunked prefill 把长 prompt 切成小块，和 decode 交错执行，避免 decode 被长 prefill 卡住。

所以：

- **token 级**：prefill 内部 T 个 token 并行；decode 对单个请求是逐 token 串行；
- **请求级**：prefill 和 decode 可以在同一 GPU/同一 batch 中并发，但会互相争资源；
- **同一请求**：不能并行，因果依赖决定了顺序。

#### 2. 为什么 decode 要读全部历史 K/V

第 t 步的注意力：

$$
q_t=h_tW_q,\qquad
s_{t,i}=\frac{q_t k_i^\top}{\sqrt{d}},\qquad
o_t=\operatorname{softmax}\left(s_{t,1:t}\right)V_{1:t}
$$

- 当前 token 只产生一个 `q_t`；
- 但 softmax 要对**所有历史位置** `1..t` 打分，所以必须读取每层缓存的 `K_{1:t}` 和 `V_{1:t}`；
- 这些 K/V 不重新计算，直接从 KV cache 读；每层都有自己的一份；
- 没有 cache 就要每步重算整个前缀的 K/V，复杂度从 $O(T)$ 读放大到 $O(T^2)$ 计算。

每步读取量近似：

$$
\text{KV bytes/step}\approx\sum_{l=1}^{L}2\,n_{\text{kv\_heads}}\,d_k\,t\,\text{dtype\_bytes}
$$
$$
\text{weights bytes/step}\approx N_{\text{params}}\,\text{dtype\_bytes}
$$

decode 的矩阵乘是“瘦”的（$1\times d$ 乘 $d\times d$），算术强度低，主要时间花在从 HBM 搬 weights 和 KV，所以叫 **memory-bandwidth bound**。$t$ 越大，KV 占比越高；这就是 GQA/MQA/MLA 和长上下文优化的核心。MLA 读的是压缩 latent + 解耦 RoPE key，不是每头完整的 K/V，但语义上仍覆盖全部历史位置。

#### 3. Agent 只输入系统提示词，也要 decode 吗

要。prefill 只处理输入、算出最后一个位置的 logits（用于第一个输出 token）；**任何生成都要 decode**。

```text
system prompt (可能很长) → prefill → 第 1 个 token
→ decode → 第 2 个 token
→ decode → ...
```

- 只给系统提示词，prefill 的内容就是系统提示词；输出仍要逐 token decode；有些 chat 模板要求至少一个 user 消息，那只是模板约束，不改变 PD 的本质；
- 如果输出只有一个 token（如单个分类标签），也至少有 1 个 decode step，然后遇 EOS 停止；
- Agent 的一次工具调用也是一串 token（JSON/函数名/参数），由 decode 生成；
- 工具执行完把结果追加到上下文，下一次模型调用又要 prefill（有 prefix cache 时只 prefill 新增部分）→ decode，形成多轮 PD 循环。

所以 Agent 的延迟 = 多轮（prefill + decode）之和；系统提示词很长时，TTFT 主要花在 prefill，输出很长或工具调用很多时，decode 占比上升。

#### 4. PD 分离是什么

PD = Prefill-Decode。传统部署把两类请求放在同一组 GPU 上，用 continuous batching 混跑；PD 分离把它们拆到不同资源池：

```text
prefill pool (compute-bound) --KV cache transfer--> decode pool (bandwidth-bound)
```

- prefill worker 处理 prompt，算出并保存 KV；
- 通过 NVLink/RDMA/IB 把 KV 传给 decode worker；
- decode worker 持有 cache，逐 token 生成；
- 两边可以独立扩缩容、用不同的并行策略（prefill 偏 TP，decode 偏 DP/EP + 大 batch）。

为什么拆：

- prefill 是 compute-bound，decode 是 memory-bandwidth-bound，资源画像不同；
- 混跑时长 prefill 会拉高 decode 的 ITL（Inter-Token Latency，token 间延迟），影响 SLO；
- 拆开后 TTFT（Time To First Token，首 token 延迟）和 ITL 可以分别优化，集群利用率更高。

代价：

- KV cache 传输量大（长上下文可到 GB 级），依赖高速互联；
- 调度、负载均衡、cache 交接、故障恢复更复杂；
- 需要额外内存/带宽，传输不好会抵消收益。

常见替代/配套：chunked prefill + continuous batching（单池内交错）、prefix caching（复用系统提示词/历史前缀的 KV）。代表性系统有 DistServe、Splitwise、Mooncake；vLLM 也提供 disaggregated prefill 模式。

**一句话**：同一请求的 prefill→decode 串行；不同请求可以并发。decode 读全部历史 K/V 是因为因果注意力要对所有过去位置打分。只给系统提示词也要 decode，prefill 只负责输入和第一个 token 的 logits。PD 分离是把 compute-bound 的 prefill 和 bandwidth-bound 的 decode 拆到不同资源池，用 KV 传输衔接。

- 相关：[`../month_03_attention_variants/KNOWLEDGE.md`](../month_03_attention_variants/KNOWLEDGE.md)、[`../../monthly_tasks/month_06_systems.md`](../../monthly_tasks/month_06_systems.md)

### Q19. chunked prefill 为什么能把 prompt 切块？和 MHA 分头是一回事吗？softmax 为什么必须看全部历史？prefill 给的是 logits 还是分布？decode 什么时候停？

**A.** 分四点。

#### 1. chunked prefill 为什么可以切

因为 causal mask 决定了：位置 `i` 的输出只依赖 `j <= i`，**后面的 chunk 不会影响前面 chunk 的输出**。把 prompt 切成 `[0:C1]`、`[C1:C2]`、…：

```text
chunk 1: 算自己的 Q/K/V，causal 注意力只看 chunk 内 + 前缀 cache（此时为空）
         算完把 K/V 追加进 cache
chunk 2: 算自己的 Q/K/V，chunk 内 causal + 读 chunk 1 的 K/V cache
         算完追加
...
```

这不是近似，结果和一次性整段 prefill 相同；区别只是把计算和显存分成多步。好处：

- 每一步的计算量/激活显存有上界，长 prompt 不会一次性打爆显存；
- 调度器可以把 prefill chunk 和 decode 请求交错，缩短 decode 的等待（改善 ITL）；
- 更容易和 prefix caching 配合。

代价：chunk 边界有 kernel 启动/调度开销，GPU 利用率可能略降，TTFT 可能略微变差；chunk 太小反而得不偿失。

**和 MHA 分头不是一回事**，两者切的是正交的轴：

| 机制 | 切什么 | 是否并行 | 目的 |
| --- | --- | --- | --- |
| MHA 分头 | 特征维 `d_model → H × dk` | 各 head 并行 | 多个表示子空间 |
| chunked prefill | 序列/token 维 `T → chunks` | chunk 之间按因果顺序推进，chunk 内并行 | 调度、显存上界、延迟 |
| context parallel | 序列维切到多卡 | 多卡并行 + 注意力通信 | 超长上下文 |
| FlashAttention 分块 | $T\times T$ 分数矩阵分块 | 核内 tiling | 省 HBM 读写 |

MHA 的每个 head 仍然看**全部 T 个 token**；chunked prefill 的每个 chunk 是**部分 query 位置**，但仍然用全部 head。不要把它们混为一谈。

#### 2. softmax 为什么必须对全部历史位置打分

注意力输出是“对允许位置的加权平均”：

$$
\alpha_{t,i}=
\frac{\exp\left(q_t\cdot k_i/\sqrt{d}\right)}
{\sum_{j=1}^{t}\exp\left(q_t\cdot k_j/\sqrt{d}\right)},
\qquad
o_t=\sum_{i=1}^{t}\alpha_{t,i}v_i
$$

- 分母要对**所有** `j <= t` 求和，分子要对每个 `i <= t` 算 `q_t · k_i`；
- 不先算每个历史位置的分数，就不知道该给谁多少权重，也无法归一化；
- 这是内容寻址：当前 token 可能需要对任意一个历史 token 取信息，无法预先知道哪个有用；dense attention 就只能全算；
- causal mask 把范围限制在 `1..t`；如果是 BERT 那种双向注意力，范围就是全部位置；
- sparse/linear attention 通过“只选 top-k”或“压缩历史”来近似，才不必全算；标准 softmax 注意力必须全看。

这也解释了 KV cache：`K_{1:t}` 用来算分数，`V_{1:t}` 用来加权求和，`Q_t` 只有当前 token 需要，所以只缓存 K/V。

#### 3. prefill 给的是 logits 还是分布

你说得对，精确说法是 **logits**：

```text
prefill:  prompt → hidden states (B,T,d)
          → LM head → logits (B,T,vocab)
          取最后一个位置 → logits (B,vocab)
          → softmax → 概率分布 → 采样 → 第 1 个输出 token
decode:   第 1 个 token → logits → 采样 → 第 2 个 token → ...
```

- “分布”是 logits 经过 softmax 之后的结果；日常说“prefill 给出第一个 token 的分布”是简写，严格说 prefill 给出的是最后一个位置的 logits；
- 训练时会对所有 T 个位置的 logits 算 loss；推理时通常只取最后一个位置，很多框架也只对最后位置算 LM head 以省计算；
- 第 1 个输出 token 是**采样/取 argmax** 得到的，不是 prefill 直接“生成”的。

#### 4. decode 什么时候停

单个序列的停止条件：

| 条件 | 说明 |
| --- | --- |
| EOS / end-of-turn token | 采样到序列结束符（如 `<eos>`、`<|im_end|>`）就停 |
| `max_new_tokens` / `max_tokens` | 硬上限，防止无限生成 |
| stop strings / stop sequences | API 层检测到指定字符串就停（通常不包含在返回文本里） |
| 上下文长度上限 | prompt + 已生成达到模型最大位置 |
| Agent 的完整工具调用 | 解析到完整 JSON/函数调用后结束本轮；工具执行完再发起下一轮 prefill+decode |

- 如果既没采样到 EOS、也没设上限，模型可能一直生成到上下文上限；所以服务端必须有 `max_tokens`；
- batch serving 里每个序列独立结束：一条停了，其他继续，腾出的 slot 由新请求补上（continuous batching）；
- `min_new_tokens` 可以强制至少生成若干 token 才允许 EOS；`ignore_eos` 常用于压测。

**一句话**：chunked prefill 沿 token 维切、按因果顺序推进，和 MHA 沿特征维分头是正交的；softmax 要对全部历史打分是因为分母和权重都需要每个位置的分数；prefill 精确地说是给出最后一个位置的 logits，采样后才是第 1 个输出 token；decode 在 EOS、长度上限或 stop 条件满足时停止。

- 相关：[`../month_03_attention_variants/KNOWLEDGE.md`](../month_03_attention_variants/KNOWLEDGE.md)、[`../../monthly_tasks/month_06_systems.md`](../../monthly_tasks/month_06_systems.md)

### Q20. chunked prefill 按 query 序列切，会不会把词切坏、导致显示不对？

**A.** 不会，前提是**先分词、再按 token ID 切**。

正确流程：

```text
原始文本 → tokenizer → token ids [t0, t1, ..., t_{T-1}]
→ 按 token 位置切成 chunk：[0:C1], [C1:C2], ...
```

- chunk 是**连续 token ID 的切片**，不是把原始字符串切开再分别分词；
- 每个 chunk 的 token 使用**绝对位置编号**（chunk k 的第 i 个 token 位置是 offset + i），RoPE/位置编码才不会错；
- chunk k 的注意力读前面 chunk 的 KV cache，并只对本 chunk 做 causal mask。

一个“词”可能由多个 subword token 组成，chunk 边界可能落在词中间；这没关系：

- 模型只看 token，不看“词”；
- 前面的 subword 在 KV cache 里，后面的 subword 仍能通过注意力读到；
- 最后 detokenize 时会把 subword 拼回词。

真正的坑：

| 错误做法 | 后果 |
| --- | --- |
| 先切原始文本，再对每个 chunk 单独 tokenize | BPE 在边界处少了跨 chunk 的 merge，token id 变了，模型看到的内容确实变了 |
| 每个 chunk 的位置从 0 重新编号 | RoPE/位置编码错乱，输出不对 |
| 不传前面 chunk 的 KV cache | 后面的 token 看不到前缀，等于丢上下文 |
| 多请求 packing 时不加 block-diagonal mask | 不同请求互相 attend |

显示层面的“词不对”通常是另一个问题：byte-level BPE 的 token 可能是半个 UTF-8 字符，流式逐 token 解码会短暂显示乱码/半个词；用增量 detokenizer 缓冲未完成的字节即可，和 chunked prefill 无关。

- 相关：[`../../monthly_tasks/month_09_data_pipeline.md`](../../monthly_tasks/month_09_data_pipeline.md)、[`../month_03_attention_variants/KNOWLEDGE.md`](../month_03_attention_variants/KNOWLEDGE.md)

### Q21. FlashAttention 的分块是怎么分的？“核内 tiling”在做什么？为什么能省 HBM 读写？

**A.** 先看标准 attention 的问题：

$$
S=QK^\top,\qquad
P=\operatorname{softmax}(S),\qquad
O=PV
$$

$S$、$P$ 都是 $T\times T$，长序列下显存 $O(T^2)$，而且反复读写 HBM，带宽成为瓶颈。

FlashAttention 的做法：

1. 把 Q 按行切成 $B_r$ 大小的 block，K/V 按列切成 $B_c$ 大小的 block；
2. 每个 Q block 与所有 K/V block 在 **SRAM** 里计算 $S_{\text{block}}=Q_{\text{block}}K_{\text{block}}^\top$；
3. 用 **online softmax** 增量更新每行的最大值 $m$、归一化和 $\ell$、输出累加器 $O$；
4. 永远不把完整的 $T\times T$ 的 $S/P$ 写回 HBM，只写最终 $O\ (T\times d)$ 和每行的 $m/\ell$。

online softmax 的核心：

$$
\begin{aligned}
m_{\text{new}} &= \max\left(m_{\text{old}},\ \operatorname{rowmax}(S_{\text{block}})\right)\\
\ell_{\text{new}} &= e^{m_{\text{old}}-m_{\text{new}}}\,\ell_{\text{old}}
+\sum\exp\left(S_{\text{block}}-m_{\text{new}}\right)\\
O_{\text{new}} &= e^{m_{\text{old}}-m_{\text{new}}}\,O_{\text{old}}
+\exp\left(S_{\text{block}}-m_{\text{new}}\right)V_{\text{block}}
\end{aligned}
$$

全部 block 处理完后 $O=O/\ell$。

**核内 tiling**：这些 block 循环发生在**一个融合 CUDA kernel 内部**，block 数据放在 shared memory/寄存器里，不经过 HBM，也不是启动多个 kernel、更不是把序列分到多张卡。它是“按存储层次分块计算”。

省 HBM 的原因：

- 标准实现要把 $T\times T$ 的 $S/P$ 写出去再读回来，HBM 流量与 $T^2$ 成正比；
- FlashAttention 只让 Q/K/V/O 进出 HBM，S/P 的 block 留在片上；
- 论文给出的 HBM 访问量约为 $O(T^2d^2/M)$（$M$ 是 SRAM 大小），标准实现是 $O(T^2+Td)$；常见 $d$ 和 SRAM 下显著更少；
- 显存从 $O(T^2)$ 降到 $O(T)$。

注意：**FLOPs 不变**，仍然是 $O(T^2d)$；FlashAttention 优化的是 memory I/O，不是计算量。causal 场景还会跳过完全被 mask 的 block，顺带省掉约一半计算。

和 chunked prefill 的区别：chunked prefill 是**调度层**按 token 切序列；FlashAttention tiling 是**kernel 层**按矩阵块切计算；两者可以同时用。

- 相关：[`../../monthly_tasks/month_07_synthesis.md`](../../monthly_tasks/month_07_synthesis.md)、[`../month_07_synthesis/KNOWLEDGE.md`](../month_07_synthesis/KNOWLEDGE.md)

### Q22. prefill 里的 logits 具体指什么？

**A.** logits 是 LM head 的输出，softmax 之前的**未归一化分数**：

$$
h_t\in\mathbb{R}^{d_{\text{model}}},\qquad
\operatorname{logits}_t=h_tW_{\text{lm}}+b\in\mathbb{R}^{|V|},\qquad
p_t=\operatorname{softmax}\left(\operatorname{logits}_t/\tau\right)
$$

其中 $\tau$ 是 temperature。

- 词表里每个 token 对应一个 logit；数值可正可负、可大可小，不满足概率归一化；
- softmax 后才变成概率分布；temperature、top-k、top-p 都在这个阶段作用；
- 对位置 `t` 的 logits，训练目标是预测 `x_{t+1}`；所以 logits 是“下一个 token 的分数”；
- prefill 会算出所有位置 `t=1..T` 的 hidden state；训练时对所有位置算 cross-entropy；推理时只取最后一个位置 `t=T` 的 logits，用来采样第 1 个输出 token；
- LM head 常与 token embedding 权重共享（weight tying），此时 $\text{logits}=hE^\top$。

区分三个东西：

| 名称 | 形状 | 含义 |
| --- | --- | --- |
| hidden state | $d_{\text{model}}$ 维 | 模型内部表示 |
| logits | $\lvert V\rvert$ 维 | 每个词条的未归一化分数 |
| probability | $\lvert V\rvert$ 维 | softmax 后的分布，和为 1 |

所以“prefill 给出第一个 token 的 logits”是精确说法；“分布”是 logits 经 softmax 后的结果。

- 相关：[`../../monthly_tasks/month_08_pretrain_baseline.md`](../../monthly_tasks/month_08_pretrain_baseline.md)、[`../month_08_pretrain_ablation/KNOWLEDGE.md`](../month_08_pretrain_ablation/KNOWLEDGE.md)

### Q23. EOS 是采样出来的吗？达到上下文长度上限会清空上下文吗？

**A.**

**EOS 是采样结果。** 每步模型对词表（包括 EOS/end-of-turn token）输出 logits，softmax 后 EOS 也有概率：

- 采样可能选中 EOS，选中即停止该序列；
- greedy 时如果 EOS 的 logit 最大，也会停；
- chat 模型常用 `<|im_end|>`、`<|eot_id|>` 等 end-of-turn token 充当 EOS；
- `min_new_tokens` 可以在此之前屏蔽 EOS；`ignore_eos` 可以强制不停（压测常用）。

batch serving 中每条序列独立停止：一条遇到 EOS，其他继续，空出的 slot 由新请求补上。

**上下文长度上限不会“清空后继续”。** 上下文窗口 = prompt tokens + 已生成 tokens（+ 特殊 token）。达到上限时：

| 情况 | 常见行为 |
| --- | --- |
| 生成中达到上限 | 停止生成（截断），返回已有内容；不会重置上下文接着生成 |
| prompt 本身超限 | 请求被拒绝，或按 API/框架规则截断 prompt |
| 请求结束 | 该请求的 KV cache 被释放，供其他请求复用；这不是“清空上下文继续” |
| 想继续更长 | 应用层截断/滑动窗口/摘要压缩，或使用长上下文扩展（RoPE scaling、YaRN 等） |

一些模型采用 sliding-window attention（如 Mistral 系列），会主动丢弃最老的 KV；这是**模型架构/推理策略**的选择，不是通用行为。Agent 场景中，上下文管理（保留 system prompt、截断旧消息、摘要）通常由 Agent 框架完成，模型本身只看到传给它的 token。

如果新请求与旧请求共享前缀，prefix caching 可能复用部分 KV；这是复用，不是清空续写。

**一句话**：EOS 是词表里的一个 token，可能被采样到；达到上下文上限通常是停止或截断，不会自动清空上下文继续生成。

- 相关：[`../../monthly_tasks/month_06_systems.md`](../../monthly_tasks/month_06_systems.md)、[`../../monthly_tasks/month_09_data_pipeline.md`](../../monthly_tasks/month_09_data_pipeline.md)

### Q24. prefill 之后 decode 是从第 t+1 个 token 开始吗？KV cache 是怎么填充和读取的？

**A.** 大方向对，但有一个 off-by-one：

```text
prompt = x_1..x_t

prefill:
  输入 x_1..x_t，一次前向
  每层算 Q/K/V，causal attention
  把每层 K/V 写入 cache（长度 t）
  位置 t 的 logits → 采样 y_1 = 第 t+1 个 token

decode step 1:
  输入 y_1（1 个 token）
  算 y_1 的 q/k/v，k/v 追加到 cache（长度 t+1）
  q_{y1} 对 cache 里 1..t+1 的 K 做点积 → softmax → 加权 V
  logits → 采样 y_2 = 第 t+2 个 token

decode step 2:
  输入 y_2，cache 长度 t+2，...
```

- 第 t+1 个 token 的 **logits 是 prefill 最后一个位置算出来的**；decode 的第一个前向输入是 t+1，输出 t+2；
- 如果术语上把“从 prefill logits 采样出 t+1”也算进 decode 阶段，那可以说 decode 产出 t+1；但前向计算归属 prefill。

Attention（decode 第 s 步）：

$$
\text{score}_{s,i}=\frac{q_s\cdot k_i}{\sqrt{d_k}},\quad i=1..s,
\qquad
\alpha_{s,i}=\operatorname{softmax}_i\left(\text{score}_{s,i}\right),
\qquad
o_s=\sum_{i=1}^{s}\alpha_{s,i}v_i
$$

- 只有当前 token 的一个 query 行，对**所有历史 key（含当前 token）**打分；
- 不是所有 token 两两算；过去 query 的输出已经算完，不再需要；
- prefill 则是 $t$ 个 query 行、下三角 mask，形成一个 $t\times t$ 的分数矩阵；
- “相关性”是直觉说法，实际是可学习的 scaled dot-product 相似度，不是统计相关系数。

KV cache：

- 每层、每个 KV head 存 $K/V$，形状约 $(B,\,n_{\text{kv\_heads}},\,s,\,d_k)$；
- 只存 K/V，不存 Q；
- prefill 分配并写入 prompt 的 K/V（不是“清零初始化”）；
- decode 每步追加当前 token 的 K/V，并读取全部历史 K/V；所以 decode 是 memory-bandwidth bound。

**一句话**：prefill 处理 prompt 并给出第 t+1 个 token 的 logits；decode 从第 t+1 个 token 作为输入开始，逐步产出 t+2、t+3……每一步只用当前 query 对全部历史 K/V 做注意力。

- 相关：[`../month_03_attention_variants/KNOWLEDGE.md`](../month_03_attention_variants/KNOWLEDGE.md)、[`../../monthly_tasks/month_06_systems.md`](../../monthly_tasks/month_06_systems.md)

### Q25. `Q = X Wq` 里的 `X` 是 `d×T` 吗？

**A.** 取决于约定；代码里不是 `d×T`。

**本脚手架/NumPy 行向量约定**（每个 token 是一行）：

```text
X  (B, T, d_model)       # 单条序列可看作 (T,d)
Wq (d_model, d_model)
Q  = X @ Wq              # (B,T,d_model)
```

`X @ Wq` 是 `(T,d) @ (d,d) -> (T,d)`；T 个 token 在同一批矩阵乘里一起算，不是循环。

**论文常见的列向量约定**（每个 token 是一列）：

```text
X  (d_model, T)
Q  = Wq X                # (d_model, T)
```

两种写法互为转置；不要混用。若把 `X` 转成 `(d,T)`，公式也要相应变成 `Wq @ X`（具体 W 是否再转置取决于 W 的定义），不能继续写 `X @ Wq`。

注意力同理：

```text
行向量: Q,K,V (T,d)；scores = Q Kᵀ (T,T)；out = softmax(scores) V (T,d)
列向量: Q,K,V (d,T)；scores = Qᵀ K (T,T)；out = V softmax(scores)ᵀ (d,T)
```

关键不是 X 必须是哪一种，而是**整条链路保持同一约定**。

- 相关：[`attention_scratch.py`](attention_scratch.py)、[`reference_attention.py`](reference_attention.py)


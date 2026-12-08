# Month 02 · 问答（Transformer / MHA）

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_02_transformer_mha.md`](../../monthly_tasks/month_02_transformer_mha.md)。
> 项目级问题见 [`../../FAQ.md`](../../FAQ.md)。

### Q1. `attention_scratch.py` 的 TODO 要做什么？

**A.** 实现 `MultiHeadAttention.forward`：Q/K/V、分头、`QKᵀ/√dk`、causal mask、softmax、`attn @ V`、拼接、`Wo`。`__init__` 的投影矩阵和位置编码已给好；`reference_attention.py` 是参考实现，不要改。

- 相关：[`attention_scratch.py`](attention_scratch.py)

### Q2. MHA backward 的核心是什么？

**A.**

```text
dWo = concatᵀ dY
dconcat = dY Woᵀ
dO = dconcat（按 head 切片）
dA = dO Vᵀ；dV = Aᵀ dO
dS = A ⊙ (dA − row_sum(dA ⊙ A)) / √dk
dQ = dS K；dK = dSᵀ Q
dWq = Xᵀ dQ；dWk = Xᵀ dK；dWv = Xᵀ dV
```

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

**A.** 注意力输出是 `out = softmax(QKᵀ/√dk) @ V`：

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

```text
head_i = softmax(Q_i K_iᵀ / √dk) V_i
MultiHead = Concat(head_1, …, head_H) W_O
```

顺序：

1. Q/K/V 投影并分头；
2. `scores = QKᵀ/√dk`；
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

```text
Q = X @ Wq + pos
K = X @ Wk + pos
V = X @ Wv
```

- `Wq/Wk/Wv/Wo` 形状都是 `(d_model, d_model)`，是训练出来的参数；脚手架的 `__init__` 只是随机初始化，供对齐测试用；
- 三者是同一个 X 的三种角色：Query（找什么）、Key（有什么）、Value（给什么）；
- `X @ Wq` 就是对 T 个 token 各乘一次 Wq 的批量写法，数学上等价于逐 token `x_t @ Wq`。

注意：`d_model` 是整个特征维，`dk = d_model // n_heads` 是分头之后每个头的维度；`X @ Wq` 输出 `(B,T,d_model)`，之后才 reshape 分头。

**Attention 公式**：

```text
Attention(Q,K,V) = softmax(Q Kᵀ / √dk) V
```

`√dk` 缩放防止点积方差随维度变大、softmax 饱和；causal mask 在 softmax 前把未来位置设为 `-1e9`；`attn @ V` 按权重聚合内容。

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


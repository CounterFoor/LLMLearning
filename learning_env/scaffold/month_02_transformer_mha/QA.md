# Month 02 · 问答（Transformer / MHA）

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


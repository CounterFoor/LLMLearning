# Month 03 脚手架 · 注意力变体、RoPE 与 KV cache

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 本月知识详解见 [`KNOWLEDGE.md`](KNOWLEDGE.md)：MHA/MQA/GQA、KV cache 公式、MLA、RoPE、长上下文外推、稀疏/线性注意力。

> 对应任务卡：`../../monthly_tasks/month_03_attention_variants.md`。本目录是**完整参考实现 + 练习**，不是 TODO 桩——先读代码、手推公式、改参数做实验，再尝试 README 末尾的扩展练习。

## 文件

| 文件 | 作用 |
| --- | --- |
| `variants.py` | MHA / MQA / GQA 前向（可切换 `n_kv_heads`）、RoPE、KV cache 计算 |
| `mla_lab.py` | 简化 MLA forward：共享 KV latent + 上投影 + 解耦 RoPE key |
| `selfcheck.py` | 8 项自检：RoPE、GQA=MHA、causal、cache、MLA forward |
| `demo.py` | 打印 MHA/GQA/MQA/MLA 的 cache 对比表和形状检查 |

## 快速验证

```bash
python selfcheck.py     # 期望：All checks PASS
python demo.py          # 期望：MHA 4x GQA、32x MQA；Llama-3-8B 8K ctx = 1.0 GiB
python mla_lab.py --check   # 期望：6 项 MLA 形状/causal/cache 全 PASS
```

本机实测（2026-12）：8 项全 PASS；demo 中 Llama-3-8B GQA 的 cache 为
`128 KiB/token`，8K context batch=1 为 `1.00 GiB`。

## 先手推，再运行

### 1. 标准 KV cache

每层每个 token 保存 K 和 V 两组向量，每组有 `n_kv_heads * head_dim` 个元素：

$$
\text{cache\_per\_token\_bytes}
=2\cdot n_{\text{kv\_heads}}\cdot d_k\cdot n_{\text{layers}}\cdot\text{dtype\_bytes}
$$

Llama-3-8B：`n_kv_heads=8, head_dim=128, n_layers=32, fp16`：

$$
2\times8\times128=2048\ \text{elements/layer/token}
$$
$$
2048\times32\times2\ \text{bytes}=131072\ \text{bytes}=128\ \text{KiB/token}
$$
$$
8192\ \text{tokens}\times128\ \text{KiB}=1\ \text{GiB}
$$

### 2. GQA/MQA 的节省倍数

`MHA / GQA = n_heads / n_kv_heads`；`MHA / MQA = n_heads`。Llama-3-8B 是
`32/8 = 4x`。代价是多个 query head 共享同一组 K/V，表达能力下降；GQA 是
质量与 cache 的折中，MQA 更省但通常掉点更明显。

### 3. MLA 的 cache

MLA 不保存完整的 K/V，而是保存一个压缩潜向量（latent）加一个解耦的 RoPE key：

$$
\text{cache\_per\_token\_bytes}
=(d_c+d_{\text{rope}})\cdot n_{\text{layers}}\cdot\text{dtype\_bytes}
$$

DeepSeek-V2 论文（arXiv:2405.04434）给出的配置是 `d_c=512`、`d_rope=64`，
**每 token 每层 576 个元素**；官方报告称相对 DeepSeek 67B 的 KV cache
减少 **93.3%**，并给出 5.76× 最大生成吞吐。`demo.py` 里的
`MLA (illustrative)` 行是教学配置，层数/头数按 60 层量级设置，不是官方
benchmark；引用具体数字时以论文和模型 config 为准。

## MLA forward lab（扩展到 MHA 之后）

`mla_lab.py` 是 DeepSeek-V2 分解的教学实现：

$$
\begin{aligned}
c_{\text{kv}} &= XW_{\text{DKV}}\\
K_C &= c_{\text{kv}}W_{\text{UK}}\\
V_C &= c_{\text{kv}}W_{\text{UV}}\\
K_R &= \operatorname{RoPE}\left(XW_{\text{KR}}\right)
\end{aligned}
$$
$$
\text{out}=\operatorname{softmax}\left(\frac{[Q_C;Q_R][K_C;K_R]^\top}{\sqrt{d_k+d_{\text{rope}}}}\right)V_C\,W_o
$$

- `d_c` 是共享 latent 的瓶颈维度，不是 `H*dk`；
- 分头发生在上投影后的 `H*dk` 维；`K_R` 不按头切；
- cache 每 token 每层是 `d_c + d_rope`，不是 `2*H*dk`；
- **Q 没有被去掉**：`c_q = X W_DQ` 是查询的低秩压缩，`Q_C/Q_R` 仍按头上投影；只有 `c_kv`/`K_R` 被缓存，Q 从来不在 KV cache 里。
- **`W_KR` 是可学习投影**：形状 `(d_model, d_rope)`，把 `h_t` 映射为小向量后由 RoPE 旋转成共享 `K_R`；RoPE 无参数，`W_KR` 有参数。
- **`d_c/d_rope/H/dk` 是配置超参数**：不是公式推导值；DeepSeek-V2 取 512/64/128/128，具体以论文/config 为准。

```bash
python mla_lab.py --check
python mla_lab.py --demo
```

## 练习

1. **先预测后运行**：不跑代码，算出 7B 模型（32 层、32 heads、8 KV heads、
   head_dim 128）在 `batch=1, seq=8192, fp16` 下的 cache，再和 `demo.py` 对照。
2. **带 cache 的解码**：改 `variants.py` 的 `attention_forward`（约第 80 行；`demo.py`/`selfcheck.py` 不动）。
   - 新增 `past_kv=None`：`(K_past, V_past)`，各 `(B, n_kv_heads, T_past, dk)`，K 已做 RoPE；建议加 `return_kv=False`（True 时返回 `(out, attn, (K_full, V_full))`）。
   - 新 token 只算自己的 Q/K/V；把新 K/V 拼到 past 后面（**cache 存 `n_kv_heads` 版本**，计算 attention 时再 `repeat_kv`）。
   - `past_kv=None` 时 prefill；之后每次传 `X[:, i:i+1]`、`past_kv=(Kc,Vc)`、`position_offset=i`（RoPE 绝对位置）逐个 decode。
   - 验证：全序列 causal 前向 vs “prefill 前 P 个 + 逐个 decode”，各位置 `out` 应 `allclose`。
3. **实现 MLA forward**：down-projection `W_dkv`、up-projection `W_uk/W_uv`、
   解耦 RoPE key 的拼接；对比 MLA 与 MHA 的参数量和 cache。
4. **YaRN / 长上下文**：把 RoPE 的 `base` 调大或实现 NTK/YaRN 缩放，观察
   超出训练长度时 attention logits 的变化；解释为什么“外推”会失效。
5. **面试题**：为什么 MLA 不是“更极端的 MQA”？压缩潜变量和共享 KV 的
   信息损失方式有什么不同？

## 常见错误

- 把 `n_kv_heads` 当成 `n_heads`：GQA 的 Wk/Wv 输出维度是
  `n_kv_heads * dk`，不是 `n_heads * dk`。
- RoPE 加到 V 上：只有 Q、K 需要旋转。
- 分头时忘记 `transpose(0,2,1,3)`，把 `(B,T,H,dk)` 当成 `(B,H,T,dk)`。
- cache 公式漏乘 `n_layers` 或 `dtype_bytes`（fp16=2，fp8=1）。
- 用“理论 cache”直接当显存预算：真实框架还有 allocator 碎片、临时 buffer
  和 beam/search 的额外副本。

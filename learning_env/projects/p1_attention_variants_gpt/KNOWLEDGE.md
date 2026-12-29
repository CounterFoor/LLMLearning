# P1 知识详解 · 把小 GPT 改装成 GQA/MQA/MLA + RoPE + KV cache

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。
> 对应任务卡：[`TASK.md`](TASK.md)；代码与命令：[`README.md`](README.md)。
> 原理先修：Month 03 [`KNOWLEDGE.md`](../../scaffold/month_03_attention_variants/KNOWLEDGE.md)。
> 学习规则（闭卷）：先关闭 AI 自动补全，自己推导/实现再看参考；闭卷 harness、书面题与挑战赛见 [`README.md`](README.md) 与 §11。
> 本文讲解本项目涉及的**知识**，不是任务清单。

## 0. 知识地图

| # | 知识点 | 对应代码 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | RoPE 原理与相对性 | `model.py`: `precompute_rope` / `apply_rope` | 能推旋转公式，说明 `q_m·k_n` 只依赖 `m-n` |
| 2 | GQA/MQA 的 head 映射与 cache 公式 | `model.py`: `repeat_kv`；`mla_lab.py`: `cache_accounting` | 给定配置手算 bytes/token，误差 0 |
| 3 | cached decode：prefill/decode 与位置偏移 | `GPT.forward` / `cached_decode_logits` / `generate` | 能说清 cache 形状、拼接维与 `position_offset` |
| 4 | causal mask 与 past 拼接 | `Attention.forward` | 能写出 `T_new × (T_past+T_new)` 的 mask |
| 5 | QK-Norm 稳定 logits | `Attention.q_norm` / `k_norm` | 能解释 logits 爆炸与 RMSNorm 的作用 |
| 6 | sliding window / local-global | `ModelConfig.window_size` | 能写 mask 条件、算感受野、讨论 cache 截断 |
| 7 | MLA：latent + 解耦 RoPE + 576 元素 | `mla_lab.py`: `MLAttention` | 能解释 576、93.3% 与 cache 形状 |
| 8 | 前沿连接：NSA / DSA / 混合架构 | `TASK.md` §9 | 能各说出一个设计点与来源 |
| 9 | 闭卷自测与挑战赛 | `closed_book.py` / `challenge.py` / `QUESTIONS.md` | 不看参考通过 13 项隐藏测试；书面题自评 ≥ 12/15 |

## 1. RoPE：旋转 Q/K，让点积只依赖相对位置

### 1.1 公式

RoPE（Rotary Position Embedding，旋转位置编码，arXiv:2104.09864）把位置 `m` 的 Q/K 向量按位置角旋转。对 `head_dim = d_k` 维向量，按相邻对 `(x_{2i}, x_{2i+1})` 旋转：

$$
\begin{bmatrix} x'_{2i} \\ x'_{2i+1} \end{bmatrix}
=
\begin{bmatrix}
\cos(m\theta_i) & -\sin(m\theta_i)\\
\sin(m\theta_i) & \cos(m\theta_i)
\end{bmatrix}
\begin{bmatrix} x_{2i} \\ x_{2i+1} \end{bmatrix},
\qquad
\theta_i = \text{base}^{-2i/d_k}
$$

本项目与 Month 03 一样用 **split-half** 约定：把前一半 `x1 = x[..., :d/2]` 与后一半 `x2 = x[..., d/2:]` 配对，`apply_rope` 返回

```text
concat([x1 * cos - x2 * sin,  x1 * sin + x2 * cos])
```

它与原论文的 interleaved 约定只差一个固定置换，注意力结果等价。`precompute_rope(T, d_k)` 返回 `(cos, sin)`，形状都是 `(T, d_k/2)`；第 0 个位置的 `cos=1, sin=0`，即不旋转。

### 1.2 为什么只依赖相对位置

记旋转矩阵为 $R_m$（把每个二维通道对旋转 $m\theta_i$）。旋转后

$$
q_m = R_m q,\qquad k_n = R_n k
$$

两个旋转矩阵满足 $R_m^\top R_n = R_{n-m}$（正交矩阵，角度相减；同一对通道的旋转可交换），于是

$$
q_m \cdot k_n = (R_m q)^\top (R_n k) = q^\top R_m^\top R_n k = q^\top R_{n-m} k
$$

只取决于相对偏移 $n-m$。`selfcheck.py` 第 1 项固定 `delta = n - m`、变化 `m`，测点积漂移；float32 实测漂移约 `9.5e-07`（阈值 `< 1e-4`）。

### 1.3 工程要点

- **只作用于 Q、K，不作用于 V**。V 是“被读取的内容”，不需要位置旋转。
- **位置是绝对的，效果是相对的**：每个 token 用自己的绝对位置 `m` 取 `cos/sin`；cached decode 时新 token 必须用绝对位置 `position_offset`，否则它和 cache 里旧 K 的相对偏移就错了。
- **`base`**：默认 10000。Llama 3 8B/70B/405B 用 `theta = 500,000`（arXiv:2407.21783）；`base` 越大，低频通道旋转越慢，越利于长上下文外推。
- **无参数**：RoPE 不增加任何可学习参数，只改前向计算；这也是 `--use_rope 0` 对照里参数量不变的原因。
- **长上下文外推**（Month 03 已讲）：PI（Position Interpolation，位置插值）把位置缩放到训练范围（LLaMA 2K→32K，最多 1,000 步微调，arXiv:2306.15595）；NTK（Neural Tangent Kernel，神经正切核）调大 base；YaRN（Yet another RoPE extensioN，另一种 RoPE 扩展方法）用 NTK-by-parts + attention temperature，4K→128K 约 10× 更少 token、2.5× 更少 step（arXiv:2309.00071）。
- **前沿变体**：gpt-oss 用 YaRN×32 扩到 128K（OpenAI gpt-oss model card，2025-08-05）；Llama 4 Scout/Maverick 的 iRoPE（interleaved Rotary Position Embedding，交错旋转位置编码）是 3 层 chunked RoPE（chunk 8192）+ 1 层 NoPE（No Positional Encoding，无位置编码）全注意力（HF blog llama4-release，2025-04-05）。

## 2. GQA / MQA：head 映射与 cache 公式

### 2.1 一个参数统一三者

记 `H = n_head`（query 头数）、`G = n_kv_head`（KV 头数）、`dk = head_dim = n_embd / H`、`r = H / G`（每组 query 头数）。

```text
X: (B, T, d_model)
Wq: (d_model, H*dk)     -> Q (B, H, T, dk)
Wk: (d_model, G*dk)     -> K (B, G, T, dk)   # 只有 G 组
Wv: (d_model, G*dk)     -> V (B, G, T, dk)
Wo: (H*dk, d_model)
```

| 变体 | `n_kv_head` | `r = H/G` | KV cache 相对 MHA |
| --- | --- | --- | --- |
| MHA（Multi-Head Attention，多头注意力） | `H` | 1 | 1× |
| GQA（Grouped-Query Attention，分组查询注意力） | `1 < G < H` | `H/G` | `G/H` |
| MQA（Multi-Query Attention，多查询注意力） | `1` | `H` | `1/H` |

注意：GQA/MQA **不减少 query 头**，也不改变 `softmax(QK^T/√dk)V` 公式；只减少 K/V 的组数。

### 2.2 head 映射与 `repeat_kv`

连续分组：query head `h` 读取 KV head

$$
g = \left\lfloor \frac{h}{r} \right\rfloor
$$

`repeat_kv(k, r)` 把 `(B, G, T, dk)` 视图扩展成 `(B, H, T, dk)`：第 `g` 组 KV 在 head 维上重复 `r` 次，正好让 `h = g*r ... g*r+r-1` 读到 `g`。实现用 `x[:, :, None].expand(B, G, r, T, dk).reshape(B, H, T, dk)`，与 `torch.repeat_interleave(x, r, dim=1)` 完全等价（`selfcheck.py` 第 2 项验证）。

映射必须一致：如果把 GQA 的 `k_proj/v_proj` 权重按 `repeat_interleave` 展开成 MHA 的权重，两个模型的前向与 logits 应该逐位接近（`selfcheck.py` 第 4 项，`max|diff| = 0.0`）。如果 `repeat_kv` 的顺序和 `h // r` 对不上，query head 会读到错误的 KV 组。

### 2.3 KV cache 公式

只缓存会被后续 token 反复读取的 K/V（Q 不缓存）：

$$
\text{cache\_per\_token\_bytes}
= 2 \cdot n_{\text{kv\_heads}} \cdot d_k \cdot n_{\text{layers}} \cdot \text{dtype\_bytes}
$$

- `2`：K 与 V 各一份；
- `n_kv_heads * d_k`：每层每 token 的 K（或 V）元素数；
- `n_layers`：每层各有一份 cache；
- `dtype_bytes`：fp16/bf16 = 2，fp32 = 4，fp8 = 1。

手算（与 Month 03 一致）：

| 配置（32 层，32 query heads，head_dim 128，fp16） | elem/token/层 | bytes/token | 8K 上下文 |
| --- | --- | --- | --- |
| MHA（32 KV heads，8B-style） | `2·32·128 = 8192` | 524,288 B = 512 KiB | 4.000 GiB |
| GQA（8 KV heads，Llama-3-8B） | `2·8·128 = 2048` | 131,072 B = 128 KiB | 1.000 GiB |
| MQA（1 KV head，8B-style） | `2·1·128 = 256` | 16,384 B = 16 KiB | 0.125 GiB |

倍数：`MHA / GQA = 32/8 = 4.0×`，`MHA / MQA = 32×`。`bench.py` 把 `elem/layer`、`elem/token`、`bytes/token` 分列打印：`elem/token = elem/layer × n_layers`。tiny 模型的 fp32 账本：`n_layer=2, n_head=4, head_dim=16` 时 MHA 1024 B/token、GQA(2) 512 B/token、MQA 256 B/token。

### 2.4 为什么 decode 在意 cache

decode 阶段每生成 1 个 token，都要把模型权重和整份历史 K/V 从显存读一遍，属于 memory-bandwidth bound；`n_kv_heads` 越小，读的字节越少。已知锚点：

- MQA 论文（arXiv:1911.02150）：Shazeer 2019 在 TPUv2 上把增量解码从 46 μs/token 降到 3.8 μs/token，BLEU 26.5 vs 26.7。
- GQA 论文（arXiv:2305.13245）：用约 5% 预训练算力把 MHA uptrain 成 GQA，可达 MHA 质量、MQA 速度。
- 本机 `bench.py`（tiny 模型，CPU，prompt=128，new=128）：cached decode 相对 no-cache 中位加速约 2.1×（2 层 64 维小模型）；MHA/GQA/MQA 三者 cached 吞吐差异在 CPU 上很小且受噪声影响——因为小模型 decode 主要耗在算子启动开销，而不是读 KV 字节。**cache 字节数的比例是精确的（4×/2×），吞吐加速比要在目标设备和长上下文上实测**，不要把两者混为一谈。

## 3. Cached decode：prefill、decode 与位置偏移

### 3.1 两阶段流程

**Prefill（预填充）**：输入整段 prompt `(B, P)`，一次前向算出所有位置的 Q/K/V，做 `P×P` causal attention，把每层的 K、V 写入 cache；用最后一个位置的 logits 采样第一个新 token。

**Decode（逐 token 解码）**：输入上一个新 token `(B, 1)`，绝对位置 `t = position_offset`：

1. 只对新输入算 Q/K/V（token 数从 P 变成 1）；
2. 若开 RoPE，用绝对位置 `t` 的 `cos/sin` 旋转新 Q、新 K（表切片 `[t : t+1]`）；
3. 新 K/V 沿**时间维**拼到 cache 后面：`K_full = cat([K_past, K_new], dim=2)`，`V_full` 同理；
4. 对 `K_full/V_full` 做 `repeat_kv` 得到 `H` 个头（只在这一步逻辑复制，cache 仍存 `G` 份）；
5. scores 形状 `(B, H, 1, T_past+1)`，新 token 在最后，天然看不到未来，无需上三角 mask；
6. 用新 logits 采样下一个 token，把新 K/V 写回 cache，`position_offset += 1`，重复。

**多 token chunk decode**：一次喂 `T_new > 1` 个 token（如投机解码的验证、chunked prefill），scores 为 `(B, H, T_new, T_past + T_new)`：过去全可见，chunk 内部是下三角。本 lab 的 `cached_decode_logits(..., chunk=3)` 与 `selfcheck.py` 第 5 项验证了 chunk=1 与 chunk=3 都与全序列等价。

### 3.2 cache 存什么、什么形状

每层一份 `(K, V)`：

```text
K, V: (B, n_kv_head, T_total, head_dim)     # repeat_kv 之前
K 已经做过 RoPE；V 不做 RoPE；Q 不进 cache
```

- **为什么存 `repeat_kv` 之前**：GQA/MQA 的全部意义就是 cache 只存 `G` 组；如果存 `H` 组，显存账本变成 MHA，`n_kv_head` 白设。
- **为什么 K 存“已旋转”的版本**：每个 token 的 K 只旋转一次（写入时）；decode 新 token 时旧 K 直接复用，只需旋转新的 Q 和新 K 的自身位置。因为 RoPE 是逐位置独立的旋转，旋转与“存起来再读”可交换。
- **Q 为什么不存**：过去位置的 Q 不会再参与任何后续计算（每个新 token 只用自己的 Q 去查所有历史 K）。

### 3.3 `position_offset` 与绝对位置

`position_offset` 是新输入第一个 token 的绝对位置，在完整 cache 语义下等于 `T_past`（`GPT.forward` 会检查 `T_past == position_offset`）。Attention 里：

```text
T_total  = T_past + T
key_start = position_offset - (T_past)     # 完整 cache 时为 0
q_pos[i] = position_offset + i             # (T, 1)
k_pos[j] = key_start + j                   # (1, T_total)
allowed[i, j] = (k_pos[j] <= q_pos[i])     # causal
```

RoPE 表按 `position_offset + T` 生成长度后切片 `[position_offset : position_offset + T]`。本 lab 的 `key_start` 写法也兼容“只保留最近窗口的截断 cache”，但当前实现始终返回完整 cache，避免与全序列对比时产生歧义。

### 3.4 为什么 cached 与全序列等价

全序列前向对每个位置 `i` 算出的 Q/K/V 与旋转角度，和 cached 路径逐 token 算出的完全相同；把新 K/V 依次拼到 cache 后面，拼出的 `K_full/V_full` 与全序列一次算出的 K/V 顺序一致；mask 的允许集合也一致（被 mask 的位置 softmax 概率为 0）。唯一差异是 float32 矩阵乘的累加顺序，`selfcheck.py` 实测 6 种配置（MHA/GQA/MQA、QK-Norm、sliding window、no-RoPE）chunk=1/3 的 `max|diff| = 2.4e-07`，远小于 1e-5。

会破坏等价性的典型错误：`position_offset` 传 0 或传错；cache 里的 K 没旋转（或旋转了两次）；沿 head 维拼接；mask 用 cache 内相对下标而不是绝对位置；sliding window 的窗口下界仍按 0 起算。

### 3.5 生成：`generate(use_cache=True/False)`

- `use_cache=False`：每步把“prompt + 已生成 token”重新前向一次，第 t 步计算 t 个 token 的 Q/K/V 与 attention。
- `use_cache=True`：prefill 一次 prompt，之后每步只前向 1 个新 token，并复用 cache。
- 贪心解码（`temperature <= 0`）两者应逐 token 相同；`selfcheck.py` 与 `train.py` 都用 `torch.equal` 检查。复杂度上，uncached 每步 O(t)，总计算 O(T²·层)（按 token 前向次数）；cached 每步 O(1) 个 token 前向，但 attention 仍需读 t 个历史 K/V，总 attention 仍是 O(T²)，单步延迟从 O(T²) 降到 O(T)。

## 4. Causal mask 与 past 拼接

scores 在经过 `repeat_kv` 后形状是 `(B, H, T_new, T_total)`。mask 条件：

$$
\text{allowed}(i, j) \iff k\_pos_j \le q\_pos_i
\;\land\; \bigl(w = 0 \;\lor\; k\_pos_j \ge q\_pos_i - w + 1\bigr)
$$

`w` 为 `window_size`，0 表示全因果。实现用 `scores.masked_fill(~allowed, float("-inf"))` 再 `softmax(dim=-1)`；每行至少有对角线（`j = T_past + i`）可见，不会出现全 `-inf` 行。被 mask 的位置概率精确为 0（`selfcheck.py` 用 `abs().max() == 0.0` 检查）。

常见形状对照：

| 场景 | Q 长度 | K 长度 | mask |
| --- | --- | --- | --- |
| 全序列 prefill（无 cache） | T | T | `T×T` 下三角 |
| 单 token decode | 1 | T_past + 1 | 全可见（1 行） |
| chunk decode（T_new 个） | T_new | T_past + T_new | 过去全可见 + chunk 内下三角 |
| sliding window decode | 1 | T_past + 1 | 只看最后 `w` 个位置 |

拼接沿时间维：`K` 是 `(B, G, T, dk)`，所以 `torch.cat([k_past, k], dim=2)`；`dim=1` 是 head 维，拼错后要么报形状错，要么静默算错。

## 5. QK-Norm：让 attention logits 不爆炸

attention logits 是 `q·k / √dk`。如果 Q/K 的幅值随训练变大（深层网络、较大学习率、缺少归一化），logits 会爆炸 → softmax 饱和成 one-hot → 梯度几乎为 0 或数值发散。

**QK-Norm（Query-Key Normalization，查询-键归一化）** 的做法：在分头之后、RoPE 之前，对每个头的 Q 和 K 各做一次 RMSNorm（Root Mean Square Layer Normalization，均方根层归一化，arXiv:1910.07467），再乘可学习的 `head_dim` 维权重。本项目 `Attention`：

```text
q: (B, H, T, dk) -> RMSNorm(dk, 每头共享权重) -> RoPE
k: (B, G, T, dk) -> RMSNorm(dk, 每头共享权重) -> RoPE
```

- **作用**：归一化后每个头的 Q/K 向量 RMS 约为 1（权重初始化为 1 时 `‖q‖ = √dk`），由 Cauchy-Schwarz，`|q·k| ≤ dk`，logits `≤ √dk`（再乘可学习权重的影响），不会随训练无限增大。
- **代价**：每层只多 `2·head_dim` 个参数（Q、K 各一个 `head_dim` 权重向量，GQA/MQA 下 K 的 norm 在 KV 头上共享）。`selfcheck.py` 实测：`n_layer=2, head_dim=8` 时多 32 个参数、梯度有限。
- **实现细节**：本 lab 按 Qwen3 风格用 per-head RMSNorm、在 RoPE 之前；原始 QK-Norm 工作（arXiv:2302.05442）用 Q/K LayerNorm（减均值），二者数值不完全相同但目的相同。顺序与归一化类型会影响逐位结果，做模型复现时要对齐 config。
- **前沿事实**：QK-Norm 来自 22B ViT 诊断——attention logits 超过 50,000、约 8B 训练发散，Q/K LayerNorm 稳定训练（arXiv:2302.05442）；Gemma 2 改用 soft-cap 50 限制 attention logits（arXiv:2408.00118），Gemma 3 改用 QK-Norm（arXiv:2503.19786）；Qwen3 全系 QK-Norm（arXiv:2505.09388）；GLM-4.5 用 GQA 96/8 + QK-Norm（arXiv:2508.06471）。
- **实验**：`python train.py --preset smoke --steps 200 --qk_norm 1`。小模型上 val loss 与基线接近是正常的——QK-Norm 的收益主要在更大模型/更大学习率下防发散（本机 smoke：0.3211 vs 基线 0.3235，参数 +64 个）。

## 6. Sliding window 与 local-global

**全注意力**：位置 `t` 看 `0..t`。**sliding window（滑窗注意力）**：位置 `t` 只看最近 `w` 个位置 `[t-w+1, t]`。mask 多加一条下界 `k_pos >= q_pos - w + 1`（`window_size = w`；`w = 1` 只看自己）。本 lab 的实现仍计算 `T×T` scores 再把窗口外的位置 mask 成 `-inf`——教学上简单、与 cache 等价性直接可验；真正的滑窗 kernel 只算 `T×w` 个分数。

- **感受野**：单层窗口 `w` 时，位置 `t` 的输出只受 `[t-w+1, t]` 输入影响；堆 `L` 层后，影响范围每层最多向过去扩展 `w-1`，约为 `1 + L·(w-1)` 个 token。`selfcheck.py` 第 6 项用 1 层、`w=3` 验证：扰动位置 0 只改变位置 ≤ 2 的输出，位置 ≥ 3 不变。
- **cache 截断**：滑窗下未来 token 最多只需要最近 `w` 个（严格说 `w-1` 个历史 + 自己）K/V，因此真实框架可以淘汰更老的 cache 项，cache 从 O(T) 变成 O(w)。本 lab 的 `forward` 保留完整 cache 以便与全序列逐位对比；如果要做截断，必须同步维护 cache 的起始绝对位置（`position_offset - T_past`）。
- **训练行为**：`--window_size 4` 的字符级小模型仍能学好局部词形，但跨长距离的模板结构会受影响（本机 smoke 200 步：val 0.3486 vs 基线 0.3235）；窗口太小（如 1–2）会明显掉点。滑窗不是“越省越好”，是用长程依赖换显存/计算。
- **local-global 混合**（前沿）：
  - gpt-oss-120b/20b：GQA；滑窗与全注意力交替；attention sinks；YaRN×32 到 128K（OpenAI gpt-oss model card，2025-08-05）。
  - Llama 4 Scout/Maverick：iRoPE = 3 层 chunked RoPE（chunk 8192）+ 1 层 NoPE 全注意力（HF blog llama4-release，2025-04-05）——局部 chunk 注意力 + 全局无位置编码层。
  - NSA（Native Sparse Attention，原生稀疏注意力）：压缩块 + 选中块 + 滑动窗口 + 学习 gate；27B/3B 激活在 64K 解码最高 11.6× 加速（arXiv:2502.11089）。
  - DSA（DeepSeek Sparse Attention，DeepSeek 稀疏注意力）：DeepSeek-V3.2-Exp 用 lightning indexer 选 top-k=2048 个 KV token，复杂度 O(L²)→O(L·k)；训练为 1,000 步 dense warmup + 15,000 步稀疏训练（约 943.7B tokens）（DeepSeek-V3.2-Exp 技术报告，GitHub deepseek-ai/DeepSeek-V3.2-Exp）；DeepSeek-V3.2 架构与 V3.2-Exp 相同，DSA 是相对 V3.1-Terminus 的唯一架构变化（arXiv:2512.02556）。
  - Qwen3-Next-80B-A3B：3:1 Gated DeltaNet/Gated Attention 混合，48 层；512 experts（10 routed + 1 shared）；262K 原生，YaRN 到 1M；MTP（qwenlm.github.io/blog/qwen3_next，2025-09）——只有约 1/4 的层是 softmax 注意力需要 KV cache。
  - DeepSeek-V4（2026，版本敏感）：公开 config/docs 显示滑窗 + CSA + HCA 交错、mHC 多残差流、1M 上下文（HF Transformers DeepSeekV4 docs；引用前回查）。

## 7. MLA：latent + 解耦 RoPE + 576 元素

### 7.1 结构（`mla_lab.py` 的简化实现）

MLA（Multi-head Latent Attention，多头潜在注意力，DeepSeek-V2 提出，arXiv:2405.04434）不缓存完整 K/V，而是把 K/V 压到一个共享 latent 再上投影，并单独缓存一个小的解耦 RoPE key：

$$
\begin{aligned}
c_q &= x W_{DQ}, &
Q_C &= c_q W_{UQ}, &
Q_R &= \operatorname{RoPE}(c_q W_{QR})\\
c_{kv} &= x W_{DKV}, &
K_C &= c_{kv} W_{UK}, &
V_C &= c_{kv} W_{UV}\\
K_R &= \operatorname{RoPE}(x W_{KR})
\end{aligned}
$$

$$
\mathrm{out}=\operatorname{softmax}\left(\frac{[Q_C;Q_R]\,[K_C;K_R]^\top}{\sqrt{d_k+d_{\text{rope}}}}\right)V_C\,W_o
$$

其中 `K_R` 是**所有头共享**的 `d_rope` 维 key，计算时广播到每个头；`Q_R` 是每头 `d_rope` 维。`Q = [Q_C; Q_R]`、`K = [K_C; K_R]` 拼接后做常规 causal attention，值仍是 `V_C`。

### 7.2 cache 公式与 576

$$
\text{cache\_per\_token\_bytes}
= (d_c + d_{\text{rope}}) \cdot n_{\text{layers}} \cdot \text{dtype\_bytes}
$$

DeepSeek-V2 的事实（SOURCES.md §1，arXiv:2405.04434）：512 维 latent + 64 维解耦 RoPE = **576 元素/token/层**；相对 DeepSeek 67B 的 KV cache 减少 **93.3%**；支持 128K 上下文，8.1T 训练 token，236B 总参数/21B 激活。DeepSeek-V3（arXiv:2412.19437）沿用 MLA（671B/37B，256 routed + 1 shared top-8，MTP + FP8，14.8T tokens）；Kimi K2 也用 DeepSeek-V3 风格 MLA（arXiv:2507.20534）。

教学算术（`bench.py` / `mla_lab.py --check`）：`n_layers=60` 是教学近似，不是官方层数；fp16 下 `576 × 60 × 2 = 69,120 bytes/token ≈ 67.5 KiB/token`，8K 上下文约 0.527 GiB。同一套教学对比里，`H=128, dk=128` 的 MHA 每层每 token 要 `2·128·128 = 32,768` 个元素，MLA 的 576 个元素小 `32768/576 ≈ 56.9×`——这是两个配置的算术比，**不要**和官方“相对 DeepSeek 67B 减少 93.3%”混为一谈（后者是跨模型对比）。

### 7.3 为什么不是“更极端的 MQA”

| 维度 | MQA | MLA |
| --- | --- | --- |
| 共享粒度 | 所有 query 头共享同一组完整 K/V | 共享低秩 latent `c_kv`，再上投影出每头不同的 K_C/V_C |
| 每头表达能力 | K/V 只剩一份，损失大 | latent 可重建每头不同的 K/V，表达能力更强 |
| 位置信息 | 混在共享的 K 里 | 解耦的 `K_R` 单独缓存并旋转 |
| 代价 | 实现最简单 | 多一组 down/up 投影，kernel 更复杂 |

### 7.4 为什么要“解耦 RoPE”

如果对缓存的 `c_kv` 或上投影后的 `K_C` 直接做 RoPE，那么每次新 token 都要把全部历史 latent 重新上投影/旋转才能得到位置相关的 K，缓存就失去意义（或需要额外技巧）。解耦做法单独保留一个小的、**共享**的、可缓存的 `K_R = RoPE(x W_KR)`：它只有 `d_rope` 维（DeepSeek-V2 为 64），位置信息由它携带，内容部分 `K_C` 不需要旋转。

另外两点常见误解：

- **Q 没有被去掉**：Q 只是也做了低秩压缩（`c_q = x W_DQ` 再上投影），目的是省训练激活/计算；Q 从不进 KV cache，MLA 省的是 K/V 侧。
- **本 lab 的缓存解码**：cache 只存 `(c_kv, K_R)`，K_R 已经旋转；decode 时对完整 latent 历史做 `W_UK/W_UV` 上投影再算 attention。`selfcheck.py` 与 `mla_lab.py --check` 验证它与全序列前向等价（`max|diff| ≈ 1e-7`）。真实推理实现可以进一步把 `W_UK` 吸收进 Q 的投影、把 `W_UV` 吸收进输出投影（矩阵吸收），不必显式还原每头 K/V，但 cache 仍然只存 `d_c + d_rope` 个元素。

## 8. 常见错误清单

- 把 `n_kv_head` 当 `n_head`：`k_proj/v_proj` 输出维度错，cache 形状与显存账本全错。
- cache 存 `repeat_kv` 之后的 K/V：显存按 `H` 算，GQA/MQA 白做。
- decode 时 `position_offset` 传 0（忘记加历史长度）：输出能跑但不等价。
- `torch.cat` 沿 head 维（`dim=1`）而不是时间维（`dim=2`）拼接 K/V。
- cache 场景继续用 `T×T` 上三角 mask；或 sliding window 用 cache 内相对下标判断窗口。
- RoPE 加到 V 上；把 Q 也写进 cache；对 cache 里的 K 再次旋转。
- QK-Norm 权重形状写成 `n_embd`；把 RMSNorm 与 LayerNorm 混用还声称逐位复现 Qwen3。
- 滑窗截断 cache 但 `position_offset` 仍按完整 cache 长度使用。
- 用单次计时或 `selfcheck.py` 断言吞吐；CPU 噪声会造成假失败/假加速。
- 把 MLA 说成“去掉 Q”或“极端 MQA”；把 56.9×（教学同配置算术比）与 93.3%（相对 DeepSeek 67B）混用。
- 用理论 cache 数字直接当显存预算：真实框架还有 allocator 碎片、临时 buffer 与 beam/search 副本（Month 03 已提醒）。

## 9. 自检

- [ ] 写出 RoPE 的旋转公式（split-half），证明 `q_m·k_n` 只依赖 `m-n`。
- [ ] 给定 `n_heads / n_kv_heads / head_dim / n_layers / dtype_bytes` 手算 bytes/token，误差 0：Llama-3-8B GQA = 128 KiB/token，8K = 1 GiB；MHA 8B-style = 512 KiB/token；MQA = 16 KiB/token。
- [ ] 说出 cache 每层形状 `(B, n_kv_head, T, head_dim)`、为什么存 `repeat_kv` 之前、K 什么时候旋转、Q 为什么不缓存。
- [ ] 写出 cache 场景下的 mask 公式（含 chunk decode 与 sliding window），说明为什么单 token decode 不需要上三角 mask。
- [ ] 解释 `position_offset` 的作用，以及 cached decode 与全序列等价的条件。
- [ ] 解释 QK-Norm 防 logits 爆炸的原理、顺序（RoPE 前）与参数量代价（每层 `2·head_dim`）。
- [ ] 解释 sliding window 的 mask 条件、多层感受野、cache 截断为什么能把 O(T) 变成 O(w)，并说出 gpt-oss / Llama 4 iRoPE 的 local-global 做法。
- [ ] 写出 MLA 的 cache = `(d_c + d_rope)·n_layers·bytes`，解释 576、93.3%（arXiv:2405.04434）以及 MLA 与 MQA 的区别。
- [ ] 说出 NSA、DSA、Qwen3-Next 3:1 混合各解决什么问题，并各给出一个 `SOURCES.md` 来源。
- [ ] 关闭 AI 自动补全与参考实现，独立写出 9 个闭卷接口并通过 `closed_book.py --check`（13/13 PASS，AST 干净）。
- [ ] 闭卷回答 `QUESTIONS.md`（RoPE 相对性、GQA/MQA cache、QK-Norm 与滑窗、cached decode 等价/失败模式、MLA），对照 `WRITEUP_RUBRIC.md` 自评 ≥ 12/15。

## 10. 延伸

- Month 03 知识详解：[`../../scaffold/month_03_attention_variants/KNOWLEDGE.md`](../../scaffold/month_03_attention_variants/KNOWLEDGE.md)（MHA/MQA/GQA、MLA、RoPE、长上下文外推）。
- Month 06 系统估算：[`../../scaffold/month_06_systems/README.md`](../../scaffold/month_06_systems/README.md)（显存/FLOPs/吞吐估算）。
- Month 07 综合与 FlashAttention：[`../../scaffold/month_07_synthesis/README.md`](../../scaffold/month_07_synthesis/README.md)（IO-aware 分块与 online softmax）。
- 事实核查与来源：[`../../SOURCES.md`](../../SOURCES.md)。

## 11. 闭卷自测、书面题与挑战赛（CS336 风格）

**学习规则**：先关闭 AI 自动补全，自己写/推导，再看参考实现或 `model.py`；卡住时先只查接口 docstring。

- **闭卷实现（`closed_book.py`）**：`--init` 在 `workspace/projects/p1_attention_variants_gpt/closed_book_impl.py` 生成 9 个函数的骨架与精确约定；`--check` 先做 AST 政策扫描（禁用 `torch.nn` / `torch.nn.functional` / `torch.optim`、`.softmax` / `.log_softmax`、import 本项目参考模块），再跑 13 项隐藏边界测试，用独立的 NumPy float64 朴素实现与恒等式做 float32 容差比对，结果写入 `closed_book_pass.json`。9 个函数与本文对应关系：`rmsnorm` / `qk_norm`（§5）、`build_rope_tables` / `apply_rope`（§1）、`repeat_kv` / `gqa_attention`（§2）、`scaled_dot_product_attention`（手写 softmax + 右对齐 causal，§4）、`causal_mask`（§4、§6）、`cached_decode_step`（§3，cache 存 repeat 之前、K 已旋转、`T_past == position_offset`）。
- **书面题（`QUESTIONS.md` + `WRITEUP_RUBRIC.md`）**：5 题闭卷 40 分钟，每题 0–3 分，总分 15，≥12 通过；评分要点含具体数字与来源（如 Llama-3-8B GQA 128 KiB/token、MLA 576 元素/93.3%、QK-Norm 每层 `2·head_dim` 参数）。
- **挑战赛（`challenge.py`）**：训练挑战在墙钟预算内跑 smoke 预设 GQA GPT，按最佳 val CE 发牌（金 ≤ 0.33、银 ≤ 0.45、铜 ≤ 0.75；随机基线 `ln(23)=3.1355`）；解码挑战在 tiny MHA/GQA/MQA 上比较 cached 与 uncached 的贪心解码速度，先验证 token 一致，再取跨变体中位加速比发牌（金 ≥ 1.70×、银 ≥ 1.45×、铜 ≥ 1.20×）。榜单与个人最佳写入 `challenge_leaderboard.json`。这些是加练徽章（`[CB]`、`[LB]`、`[W]`），不影响 L1—L4 里程碑与门禁；阈值在本机 CPU 校准，共享机器计时噪声大，绝对 tok/s 仅供参考。
- **与知识点的关系**：挑战赛不是新知识，而是把 §1—§7 的数值约定（split-half RoPE、pre-repeat cache、右对齐 causal、滑窗条件、latent 576）变成可执行、可自测的闭环；能背公式 ≠ 能写对边界，闭卷测试专门覆盖 `seq_len=1`、奇数头数、GQA == repeated-KV MHA、chunk decode 等价、masking 量级等易错点。

# P1 书面题评分量规（WRITEUP_RUBRIC）

> 配合 [`QUESTIONS.md`](QUESTIONS.md) 使用。规则：**先闭卷作答，再自评，最后才看参考实现/讲义**；自评时逐条对照“关键得分点”，不要只看结论是否眼熟。
> 缩写：MHA（Multi-Head Attention，多头注意力）、GQA（Grouped-Query Attention，分组查询注意力）、MQA（Multi-Query Attention，多查询注意力）、MLA（Multi-head Latent Attention，多头潜在注意力）、RoPE（Rotary Position Embedding，旋转位置编码）、QK-Norm（Query-Key Normalization，查询-键归一化）、RMSNorm（Root Mean Square Layer Normalization，均方根层归一化）、KV cache（Key-Value cache，键值缓存）、CE（Cross-Entropy，交叉熵）。

## 通用 0—3 分档

| 分数 | 档位 | 判定标准 |
| --- | --- | --- |
| 3 | 完整正确 | 结论、公式/形状、数字或推导、边界条件都正确；关键得分点覆盖 ≥ 90%，表述可让面试官直接听懂 |
| 2 | 基本正确 | 主结论与核心公式正确，覆盖 60%—90% 得分点；有 1 处小错（系数、单位、形状笔误）或遗漏一个边界条件 |
| 1 | 部分正确 | 只答对方向或某一小问；存在关键概念混淆（如 MLA 说成 MQA、cache 存 repeat 之后、把 RoPE 加到 V 上） |
| 0 | 缺失/错误 | 未作答，或核心结论错误且推导无法自洽 |

总分为 5 题之和（0—15）。建议判定：≥ 12 分通过；9—11 分订正后重做错题；< 9 分回到对应 `KNOWLEDGE.md` 小节重读再重答。若某题拿到 3 分但关键数字靠猜，按 2 分计——数字与推导必须能自己复算。

## Q1. RoPE 相对性（3 分）

**关键得分点**

1. 公式：对相邻/前后半通道对 `(x1, x2)` 旋转 `mθ_i`，`θ_i = base^(-2i/d)`；本 lab 用 split-half：`out = [x1*cos - x2*sin, x1*sin + x2*cos]`；`cos/sin` 形状 `(T, d/2)`，位置 0 为 `cos=1, sin=0`。
2. 相对性证明：记 `R_m` 为分块旋转矩阵（每对通道旋转 `mθ_i`），正交且可交换，`R_m^T R_n = R_{n-m}`；因此 `(R_m q)·(R_n k) = q^T R_m^T R_n k = q^T R_{n-m} k`，只依赖 `n - m`。
3. 无参数：RoPE 只修改前向的旋转角度（由 `base` 与位置确定），不引入可学习权重，所以 `--use_rope 0` 参数量不变。
4. 只作用于 Q、K：V 是“被读取的内容”，不参与位置匹配；旋转 V 会污染聚合结果且无相对位置意义。
5. `position_offset`：cached decode 中新 token 的绝对位置是 `T_past`，必须用切片 `[position_offset : position_offset + T]` 取表；传 0 会让新 Q/K 只用位置 0 的角度，与 cache 中旧 K 的相对偏移全部错位，cached logits 与全序列不再等价（`max|diff|` 会远超 1e-5），但模型仍可能生成看似正常的文本（静默错误）。
6. 可提：`base` 默认 10000；Llama 3 用 500,000（arXiv:2407.21783）；split-half 与 interleaved 只差固定置换。

**常见扣分**：只说“RoPE 是位置编码”没有推导；把 `R_m^T R_n` 写成 `R_{m-n}` 方向反了；忘记 `cos/sin` 只有 `d/2` 列；认为 RoPE 也旋转 V。

## Q2. GQA/MQA 映射与 KV cache 账本（3 分）

**关键得分点**

1. 投影维度：`Wq: d_model × (H·dk)`，`Wk/Wv: d_model × (G·dk)`；输出形状 `Q (B,H,T,dk)`、`K,V (B,G,T,dk)`。
2. `repeat_kv(x, n_rep)`：`(B,G,T,dk) -> (B,G·n_rep,T,dk)`，query head `h` 读 KV head `g = h // n_rep`（与 `repeat_interleave(x, n_rep, dim=1)` 等价）；`n_rep = H / G`，MHA 时 `n_rep = 1`，MQA 时 `G = 1`。
3. 公式：`bytes_per_token = 2 · n_kv_heads · head_dim · n_layers · dtype_bytes`；`2` 为 K 与 V，`dtype_bytes` fp16=2 / fp32=4 / fp8=1；Q 不缓存。
4. 手算：32 层、32 Q heads、8 KV heads、`head_dim=128`、fp16：每层 `2·8·128 = 2048` 元素 → 每 token `2048·32 = 65,536` 元素 → `×2 = 131,072 B = 128 KiB/token`；8K = `128 KiB × 8192 = 1 GiB`。MHA（32 KV）：`2·32·128·32·2 = 524,288 B = 512 KiB/token`，8K = 4 GiB，为 GQA 的 4×；MQA（1 KV）：`16 KiB/token`，8K = 0.125 GiB，为 MHA 的 32×。
5. 存 `repeat_kv` 之前：GQA 的全部收益是 cache 只保留 `G` 组；若存 `H` 组，显存与带宽账本退化为 MHA。`repeat_kv` 只在计算 scores 前逻辑复制。
6. K 写入前已 RoPE：每个 token 的 K 只在写入时旋转一次，后续 decode 直接复用；RoPE 是逐位置独立旋转，与“先存后读”可交换（新 Q 只旋转自身绝对位置）。
7. 取舍 / 论文锚点（任一即可）：GQA 论文（arXiv:2305.13245）用约 5% 预训练算力把 MHA uptrain 成 GQA，可达 MHA 质量与 MQA 速度；MQA（arXiv:1911.02150）在 TPUv2 把增量解码从 46 μs/token 降到 3.8 μs/token，BLEU 26.5 vs 26.7；代价是 KV 表达能力下降、小模型可能略掉点。

**常见扣分**：把 `n_kv_head` 当 `n_head`；忘乘 `2` 或层数；单位混乱（KiB vs KB、8K 上下文算成 bytes）；认为 GQA 也减少 query 头或改变 softmax 公式。

## Q3. QK-Norm 与 sliding window（3 分）

**关键得分点**

1. logits 爆炸：`q·k` 幅值随训练/深度增大 → logits 很大 → softmax 饱和成 one-hot → 梯度趋近 0 或数值发散；原始 QK-Norm 动机来自 22B ViT 中 attention logits 超过 50,000、约 8B 训练发散（arXiv:2302.05442）。
2. RMSNorm：`out = x · rsqrt(mean(x²) + eps) · weight`（不减均值）；每头归一化后 `‖q‖ ≈ √dk`（权重为 1 时），由 Cauchy-Schwarz `|q·k| ≤ dk`，logits `≤ √dk` 量级（再乘可学习权重）。
3. 本项目实现：分头之后、RoPE 之前，每头共享一个 `head_dim` 权重的 RMSNorm（Qwen3 风格）；每层仅多 `2·head_dim` 参数（Q、K 各一个；`selfcheck` 在 `head_dim=8, n_layer=2` 时实测 +32 参数）；不增加 KV cache（cache 仍只存 K/V）。
4. 区别与前沿：原始 QK-Norm 用 LayerNorm（减均值）；Gemma 2 用 soft-cap 50 限制 attention logits（arXiv:2408.00118），Gemma 3 改用 QK-Norm（arXiv:2503.19786）；Qwen3 全系 QK-Norm（arXiv:2505.09388）；GLM-4.5 用 GQA 96/8 + QK-Norm（arXiv:2508.06471）。
5. 滑窗 mask：`allowed(i, j) ⟺ j ≤ q_pos(i) 且 j ≥ q_pos(i) - w + 1`；`w = 1` 只看自己；`w = 0` 表示全因果（本项目约定）。
6. 感受野：单层窗口 `w` 时位置 `t` 依赖 `[t-w+1, t]`；堆 `L` 层后最多向前扩展 `L·(w-1)`，感受野约 `1 + L·(w-1)` 个 token（`selfcheck` 1 层 `w=3`：位置 0 只影响输出位置 ≤ 2）。
7. 复杂度：全注意力 scores 为 `T×T`，计算量 `O(T²·dk)`、cache `O(T)`/层；滑窗理想实现只算 `T×w` 个分数，计算量 `O(T·w·dk)`、cache 可截断为 `O(w)`/层（本 lab 教学实现仍先算 `T×T` 再 mask，但等价性可验；截断 cache 需同步维护起始绝对位置）。
8. local-global 例子：gpt-oss-120b/20b 用 GQA、滑窗与全注意力交替、attention sinks、YaRN×32 到 128K（OpenAI gpt-oss model card，2025-08-05）；Llama 4 Scout/Maverick 的 iRoPE = 3 层 chunked RoPE（chunk 8192）+ 1 层 NoPE 全注意力（HF blog llama4-release，2025-04-05）。

**常见扣分**：把 RMSNorm 与 LayerNorm 混为一谈还声称逐位复现 Qwen3；权重形状写成 `n_embd`；滑窗 mask 用 cache 内相对下标；把“算 `T×T` 再 mask”与“只算 `T×w`”混为一谈。

## Q4. Cached decode 等价与失败模式（3 分）

**关键得分点**

1. 流程：prefill 输入 `(B,P)` 一次前向，算出所有 Q/K/V 与 `P×P` causal attention，把每层 K/V 写入 cache，用最后一个位置 logits 采样；decode 输入 `(B,1)`（或 chunk `(B,T_new)`），绝对位置 `position_offset = T_past`，只用该位置旋转新 Q/K（表切片 `[t : t+T_new]`），把新 K/V 沿时间维 `dim=2` 拼到 cache 后面。
2. cache 形状：每层 `(K,V)` 各 `(B, n_kv_head, T_total, head_dim)`（`repeat_kv` 之前；K 已旋转、V 未旋转、Q 不进 cache）；拼接 `torch.cat([k_past, k], dim=2)`（`dim=1` 是 head 维，拼错会报形状错或静默算错）。
3. chunk decode：scores `(B,H,T_new,T_past+T_new)`；mask 形状 `(T_new, T_past+T_new)`，允许条件 `k_pos ≤ q_pos`（滑窗再加 `k_pos ≥ q_pos - w + 1`，`q_pos = position_offset + i`、`k_pos = j`，完整 cache 时 `key_start = 0`）。单 token decode 时 `T_new=1`，新 token 在最后，所有历史 key 都在其左侧，天然无需上三角 mask（滑窗时仍需下界）。
4. 数值非逐位相等但 `< 1e-5`：数学上 Q/K/V、旋转角度、可见集合与全序列前向完全一致，差异只来自 float32 矩阵乘/softmax 的累加顺序；本 lab 实测 6 种配置 chunk=1/3 的 `max|diff| ≈ 2.4e-07`。
5. 失败模式（至少 4 个）：
   - `position_offset` 传 0（或 chunk 内相对偏移）：新 token 的 RoPE 角度错误，与全序列不等价，但 loss/生成看似正常；
   - cache 存 `repeat_kv` 之后的 K/V：显存变成 `H` 份，GQA/MQA 白做（形状/账本错）；
   - cache 里 K 未旋转，或 decode 时对旧 K 再旋转一次：attention 结果错；
   - 沿 `dim=1`（head 维）拼 cache：形状错误或 head 对应错乱；
   - cache 场景继续用 `T×T` 上三角 mask：形状不匹配，或屏蔽掉本来可见的历史；
   - 滑窗下界用 cache 内相对下标而不是绝对位置：窗口错位；
   - 把 RoPE 加到 V 上，或把 Q 缓存起来。
6. 复杂度：uncached 每步重新前向 `prompt + 已生成`（第 t 步约 t 个 token 的前向，总前向 token 数 `O(T²)`）；cached 每步只前向 1 个新 token（总前向 token 数 `O(T)`），省掉重复的线性投影与全序列重算；但每步 attention 仍需读 `t` 个历史 K/V，attention 的读取总量仍是 `O(T²)`（单步从 `O(t²)` 降到 `O(t)`），显存换时间。

**常见扣分**：mask 写成 `T_new × T_new`；忘记滑窗下界；说 cached 把 attention 复杂度降到 `O(T)`（只省了每步重复前向，长上下文读取仍在增长）；漏掉至少 4 种失败模式中的一半。

## Q5. MLA latent 瓶颈与 576 元素（3 分）

**关键得分点**

1. 公式：`cache_per_token_bytes = (d_c + d_rope) · n_layers · dtype_bytes`。DeepSeek-V2（arXiv:2405.04434）：`d_c = 512`、`d_rope = 64` → **576 元素/token/层**；相对 DeepSeek 67B 的 KV cache 减少 **93.3%**；128K 上下文、8.1T 训练 token、236B 总参数/21B 激活。教学配置 60 层 fp16：`576 × 60 × 2 = 69,120 B/token = 67.5 KiB/token`（8K ≈ 0.527 GiB）。128 头 × 128 维 MHA 每层 `2·128·128 = 32,768` 元素，与 576 的比约 **56.9×**；这是同配置教学算术比，不是 93.3%（后者是相对 DeepSeek 67B 的跨模型对比）。
2. 与 MQA 的区别：MQA 所有 query 头共享同一组完整 K/V（每头表达能力受损）；MLA 共享低秩 latent `c_kv` 再上投影出每头不同的 `K_C/V_C`（表达能力更强）；位置信息由单独共享的 `K_R` 携带，而非混在共享 K 里；代价是多一组 down/up 投影，kernel 更复杂。
3. 解耦 RoPE：若对缓存的 `c_kv` 或上投影后的 `K_C` 直接做 RoPE，每次新 token 都要把全部历史 latent 重新上投影/旋转才能得到位置相关的 K，cache 失去意义（或需额外技巧）；单独缓存小的共享 `K_R = RoPE(x W_KR)`（`d_rope = 64`）携带位置信息，内容部分 `K_C` 不旋转。
4. 投影关系：`c_q = x W_DQ`，`Q_C = c_q W_UQ`，`Q_R = RoPE(c_q W_QR)`；`c_kv = x W_DKV`（缓存），`K_C = c_kv W_UK`，`V_C = c_kv W_UV`；`K_R = RoPE(x W_KR)`（共享、缓存）；`Q = [Q_C; Q_R]`、`K = [K_C; K_R 广播到每头]`，softmax 缩放 `√(dk + d_rope)`，值仍为 `V_C`。
5. Q 不被缓存：Q 只用于当前 token 查询历史，后续 token 不会读取过去位置的 Q；MLA 也压缩 Q（低秩）是为省训练激活/计算，省 cache 的是 K/V 侧。
6. 矩阵吸收：推理时把 `W_UK` 吸收进 Q 投影、`W_UV` 吸收进输出投影，不必显式还原每头 K/V；cache 仍只存 `(c_kv, K_R)`，即 `d_c + d_rope` 个元素。
7. `d_c` 取舍：变小进一步省 cache、但压缩瓶颈限制可重建的每头 K/V 表达能力、可能掉点；变大提升表达能力、cache 线性增加；DeepSeek-V2 取 512 latent + 64 RoPE 是表达能力与 cache 的折中（本 lab 教学默认 `d_c=16, d_rope=8` 仅为演示）。

**常见扣分**：把 93.3% 当成 576 与 `2·H·dk` 的比值；说 MLA 去掉了 Q 或等价于 MQA；认为 cache 存上投影后的 K/V；把教学 60 层当成官方层数。

## 自评记录模板

```text
日期：
Q1: __/3  漏掉/混淆：
Q2: __/3  漏掉/混淆：
Q3: __/3  漏掉/混淆：
Q4: __/3  漏掉/混淆：
Q5: __/3  漏掉/混淆：
总分：__/15   下一步（重读哪节 / 重做哪题）：
```

# P4 知识详解 · 推理加速：KV 量化、6-bit 打包、投机解码与缓存复用

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 KV = Key-Value，键值；MHA = Multi-Head Attention，多头注意力）。
>
> 对应任务卡：[`TASK.md`](TASK.md)；代码与命令：[`README.md`](README.md)。
> 书面练习：[`QUESTIONS.md`](QUESTIONS.md) · 评分细则：[`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)（学习规则：关闭 AI 自动补全，先闭卷写再看参考实现/答案要点）。
> 本文讲知识；实现步骤、交付物与门禁见任务卡。

## 0. 知识地图

| # | 知识点 | 对应代码 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | prefill 与 decode 的瓶颈 | `bench.py` | 能说清谁 compute-bound、谁 memory-bandwidth-bound，TTFT / TPOT 定义 |
| 2 | KV cache 字节公式 | `tiny_gpt.py`、`bench.py` | 能对任意 MHA / GQA / MQA / MLA 配置手算每 token 字节与总 cache |
| 3 | 对称量化与 group scale | `quant.py` | 能写量化/反量化公式、误差上界 `s/2`、有效位数与元数据开销 |
| 4 | 6-bit 打包与解包 | `quant.py` | 能手推 4 码 → 3 字节位运算，知道对齐要求 |
| 5 | 量化误差对 attention 的影响 | `quant.py`、`bench.py` | 能解释 Key / Value 误差的不同传播路径，会报告 logit 误差 |
| 6 | 投机解码：greedy 等价与 rejection sampling | `speculative.py` | 能证明 rejection sampling 分布不变，算接受率与期望产出 |
| 7 | prefix cache 与 radix 复用 | `prefix_cache.py` | 能算复用节省、解释 trie / radix tree 与 LRU |
| 8 | PagedAttention 与 continuous batching | `prefix_cache.py` | 能解释碎片来源与迭代级调度 |
| 9 | PD 分离 | `bench.py`（prefill / decode 分别计时） | 能解释为什么分开、代价是什么 |

## 1. prefill 与 decode 的瓶颈

自回归推理分两段：

- **prefill（预填充）**：一次并行处理整个 prompt 的 `T_p` 个 token，计算各层 Q/K/V 与 causal attention，产出最后一个位置的 logits 和全部 KV cache。矩阵乘规模大、GPU 利用率高，是 **compute-bound（算力受限）**；决定 **TTFT（Time To First Token，首 token 延迟）**。
- **decode（解码）**：每步只输入 1 个新 token，读全部权重 + 历史 KV cache，算 1 个 token。每步是“小矩阵 × 向量 / 小矩阵”，算术强度低，是 **memory-bandwidth-bound（显存带宽受限）**；决定 **TPOT（Time Per Output Token，每输出 token 时间）**，与 ITL（Inter-Token Latency，token 间延迟）：
  $$\text{TPOT} = \frac{\text{E2E} - \text{TTFT}}{\text{output\_len} - 1}$$

算术强度视角：prefill 读一次权重可服务 `T_p` 个 token，decode 读一次权重只服务 1 个 token。由此推出三条加速路线：

1. **少读字节**：KV cache 量化（int8 / 6-bit / FP8），或权重 INT4（GPTQ / AWQ）。
2. **每步多出 token**：投机解码（一次 target 前向验证 K+1 个位置）、continuous batching（多请求拼 batch）。
3. **少读 token**：前缀缓存复用（跳过重复 prefill）、稀疏注意力（DSA 只读 top-k）。

本项 `bench.py` 的直接观测：tiny GPT（约 1.75M 参数）在 CPU 上 prefill 约 1.2–1.7 万 tok/s，带 KV cache 的 decode 约 136–207 tok/s，无 cache 重算的 decode 约 48–78 tok/s；小模型上框架调用开销占比大，加速比（约 2.6–2.8×）远低于大模型（无 cache 时每步重算 `T` 个 token 的 attention，`O(T²)` → `O(T)`，LLM 长上下文下差距更大）。

## 2. KV cache 字节公式

每层存 K 和 V 两份，每份形状 `[B, H_kv, T, d_head]`：

$$\text{cache\_bytes} = 2 \cdot B \cdot T \cdot L \cdot H_{kv} \cdot d_{head} \cdot \text{bytes\_per\_elem}$$

其中 `B` 批大小，`T` 序列长度，`L` 层数，`H_kv` KV 头数，`d_head` 每头维度。每 token 每层 = `2 · H_kv · d_head · bytes`。

| 架构 | `H_kv` | 相对 MHA 的 KV 缩减 |
| --- | --- | --- |
| MHA（Multi-Head Attention，多头注意力） | `H` | 1× |
| GQA（Grouped-Query Attention，分组查询注意力） | `H / g` | `g×` |
| MQA（Multi-Query Attention，多查询注意力） | 1 | `H×` |
| MLA（Multi-head Latent Attention，多头潜在注意力） | 存 latent `(d_c + d_rope)` | 见下 |

锚点（`SOURCES.md`）：

- Llama-3-8B：`L=32`，`H_kv=8`，`d_head=128`，FP16 → 每 token `2·8·128·2·32 = 131072 B = 128 KiB`，8K 上下文 = 1 GiB。
- Qwen2.5-0.5B：`L=24`，`H_kv=2`，`d_head=64`，FP16 → 每 token `2·2·64·2·24 = 12288 B = 12 KiB`，32K 上下文 = 384 MiB。
- DeepSeek-V2 MLA：每 token 每层缓存 `c_kv`（512 维）+ 解耦 RoPE key（64 维）= 576 个元素；60 层 16-bit 约 67.5 KiB/token，6-bit 约 25.3 KiB/token；相对 67B 稠密模型 KV cache 减少 93.3%（含 6-bit KV 量化，arXiv:2405.04434）。
- 本项 `bench.py`（`BENCH_CFG`：`L=4`、`H=4`、`H_kv=2`、`d_head=48`，`T=160`，FP16）：MHA 480 KiB，GQA 240 KiB，MQA 120 KiB —— 正好 4 : 2 : 1。

量化后的有效字节：

$$\text{bytes\_per\_elem} = \underbrace{\frac{b}{8}}_{\text{码}} + \underbrace{\frac{\text{scale\_bytes}}{g}}_{\text{scale 元数据}}$$

例：`head_dim` / group 的大小就是 `g`。int8 per-token、`g = d_head = 48`、scale 用 fp32 时 `1 + 4/48 = 1.083 B/elem`（相对 fp16 1.85×）；6-bit group-16、fp16 scale 时 `0.75 + 2/16 = 0.875 B/elem`（相对 fp16 2.29×）；int4 group-16、fp16 scale 时 `0.5 + 0.125 = 0.625 B/elem`（相对 fp16 3.2×）。

## 3. 对称量化与 group scale

**对称（symmetric）量化**：选缩放因子 `s`，令

$$q = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{x}{s}\right),\ q_{\min},\ q_{\max}\right), \qquad \hat{x} = s \cdot q$$

`s = max|x| / q_max`。不同位宽：

| 位宽 | 码范围 | `q_max` | 说明 |
| --- | --- | --- | --- |
| int8 | `-128..127` | 127 | 对称量化实际用 `-127..127` |
| int4 | `-8..7`（对称 `-7..7`） | 7 | 4 bit 共 16 码，对称只用 15 个 |
| 6-bit | 打包用无符号 `0..63`（对称 `-31..31` 加偏移 32） | 31 | 6 bit 共 64 码，对称用 63 个 |

**粒度**（scale 的形状决定轴）：

- per-tensor：整个张量一个 scale，最省元数据但 outlier 会撑大 scale，误差最大。
- per-token：每行（特征维）一个 scale，作用于 `axis=-1`；常做 Key/Value 的 per-token 量化，配合 `head_dim` 当组大小。
- per-channel：每列一个 scale，`axis=-2`；权重或 K 的离群通道场景。
- group-wise：每 `g` 个元素一组一个 scale；小 `g` 降低误差、增加元数据。DeepSeek-V3 的 FP8 训练就是按 1×128 激活 tile、128×128 权重块做 block scaling（arXiv:2412.19437）。

**非对称（asymmetric）量化**额外存零点 `z`：`q = round(x/s) + z`，`x_hat = s(q − z)`，多一个元数据，适合分布明显偏移的数据；本项目只实现对称版。

**误差**：round-to-nearest 给出确定性上界

$$|\hat{x} - x| \le \frac{s}{2}$$

常用误差指标：`max_abs`、`mean_abs`、`rmse`、`rel_l2 = ‖x − x̂‖₂ / ‖x‖₂`。Gaussian 数据的经验 `rel_l2`：int8 约 0.005，6-bit 约 0.02，int4 group 约 0.07–0.09。注意：`rel_l2` 与 `group_size`、数据分布强相关，自检阈值放宽（int4 < 0.10）避免把浮点细节当正确性。

**实现细节**：

- 全零行 `max|x| = 0` 时 `s = 0` 会除零；用 `np.finfo(scale_dtype).tiny` 做下限。
- 把 scale cast 到 fp16 时，太小的 scale 会下溢成 0，同样处理。
- MPS 上不要用 float64；`quant.py` 在 CPU 上用 NumPy 计算，再把结果搬回输入所在设备。

## 4. 6-bit 打包与解包

每 4 个 6-bit 码共 24 bit = 3 字节。设码 `a, b, c, d ∈ [0, 63]`：

$$w = a \;|\; (b \ll 6) \;|\; (c \ll 12) \;|\; (d \ll 18)$$
$$\text{bytes} = [\,w \,\&\, 0xFF,\ (w \gg 8) \,\&\, 0xFF,\ (w \gg 16) \,\&\, 0xFF\,] \quad(\text{小端})$$

解包逆运算：`a = w & 0x3F`，`b = (w >> 6) & 0x3F`，`c = (w >> 12) & 0x3F`，`d = (w >> 18) & 0x3F`。

- 要求最后一维长度是 4 的倍数；576 个元素 → `576 / 4 × 3 = 432` 字节（DeepSeek-V2 每 token 每层 576 元素正好是 4 的倍数）。
- signed 码先 `+32` 映射到 `[0, 63]`，解包后再 `−32`。
- 6-bit 不是硬件原生类型，需要软件位运算解包；工程上可用“半 4-bit 半 8-bit 平均 6 bit”的混合精度方案避免非对齐打包，或把组对齐到 4/8/32 个元素。
- 对比：int4 打包 2 码 → 1 字节（`lo | hi << 4`），无 scale 时正好 0.5 B/elem；6-bit 无 scale 时 0.75 B/elem。

## 5. 量化误差对 attention 的影响

Attention 打分与输出：

$$\text{score}_i = \frac{q \cdot k_i}{\sqrt{d}}, \qquad o = \sum_i \text{softmax}(\text{score})_i \, v_i$$

- **Key 误差**：`δscore_i ≤ ‖q‖ · ‖δk_i‖ / √d`。score 偏移经过 softmax 会改变注意力权重；softmax 对输入平移不变，但对不同位置 score 的相对差敏感。误差在长上下文里对所有位置累加，可能被放大。
- **Value 误差**：直接线性进入输出：`o = Σ a_i (v_i + δv_i) = o_exact + Σ a_i δv_i`，量级约为 `‖δv‖` 的加权平均，通常比 Key 误差温和。
- **Outlier 通道**：真实 LLM 的 K 常有少数大幅值通道，per-tensor scale 会被撑大导致其余通道精度崩塌；per-channel scale、分组量化或保留离群通道高精度是常见对策。
- **本项 bench 的观测**（随机初始化 tiny 模型，单次 next-token logits）：int8 per-token max|Δlogit| ≈ 0.0004，6-bit group-16 ≈ 0.002，int4 group-16 ≈ 0.008；argmax 均未改变。这些绝对值不代表真实 LLM，只用于对比方法相对敏感度与验证代码正确性。
- 真实评测除了 logit 误差，还应看 PPL（Perplexity，困惑度）与下游任务分数；本项目不做 PPL。

## 6. 投机解码：greedy 等价与 rejection sampling

设定：目标模型分布 `p`（target），草稿模型分布 `q`（draft：小模型、n-gram 查表、自投机等），每轮草稿自回归生成 `K` 个 token，目标模型**一次并行前向**验证 `K` 个位置，并在全部接受时额外给出第 `K+1` 个 bonus token（整个验证前向共算 `K+1` 个位置）。

### 6.1 Greedy 验证

在第 `i` 位比较目标 argmax 与草稿 token：一致则接受并继续；第一个不一致的位置用目标 argmax 替换并结束本轮；全接受则从目标分布取 bonus token。

- 正确性：目标模型喂进去的前缀与普通贪心解码完全相同，因此第一个不一致处的 target argmax 就是普通贪心会选的 token。于是**输出与目标贪心逐 token 完全相同**。
- 实现要点：验证前向的输入是 `[ctx[-1]] + draft_tokens`，KV cache 只到 `ctx[:-1]`，一次前向得到 `K+1` 行 logits，对应位置不能错位；最后一个位置的 logits 作为 bonus。

### 6.2 Rejection sampling 验证

第 `i` 位，目标与草稿分布为 `p, q`，草稿 token 为 `d ~ q`：

1. 以概率 `min(1, p(d)/q(d))` 接受 `d`；
2. 否则拒绝，从残差分布 `norm(max(0, p − q))` 重新采样，结束本轮；
3. 若 `K` 个全接受，从 `p_{K}` 采 bonus token。

**分布不变证明**（单步）：记拒绝概率 `Z = Σ_y q(y)(1 − min(1, p(y)/q(y))) = Σ_y max(0, q(y) − p(y)) = Σ_x max(0, p(x) − q(x))`。对任意输出 `x`：

$$P(\text{emit } x) = q(x)\min\!\left(1, \frac{p(x)}{q(x)}\right) + Z \cdot \frac{\max(0, p(x) - q(x))}{Z} = \min(p(x), q(x)) + \max(0, p(x) - q(x)) = p(x)$$

且 `Z > 0` 时残差分布归一化良好。自回归逐位重复时，因为此前缀的分布已与目标一致，整条序列分布等于目标模型分布。Greedy 验证是 `p` 为 one-hot 的特例，不需要随机数也能保持“分布”（确定性输出）。

### 6.3 接受率与产出

- 单步接受率 `α = Σ_x min(p(x), q(x)) = 1 − TV(p, q)`，其中 `TV` 为总变差距离。`p = q` 时 `α = 1`。
- 上界：`q = p` 且 greedy 时每轮接受 `K` 个 + 1 个 bonus，`tokens/target call = K + 1`（本项 `K=4` → 上界 5）。
- 期望每轮接受数（Leviathan et al.）：约 `(1 − α^{K+1}) / (1 − α)`；但**端到端加速比**还要除以草稿成本与验证成本：若草稿相对目标单步成本为 `c`，一轮成本约 `1 + cK`，加速比约 `tokens_per_round / (1 + cK)`。`α` 太低或 `c` 太大都会负收益。
- 本项教学数字（见 `speculative.py` demo）：Markov 目标 / 草稿 `noise=0.5` 时 `α=0.242` 但 greedy 仍 exact，1.94 tokens/call；`noise=0`（同分布草稿）`α=1.000`，4.92 tokens/call（64 token 用 13 次 target call）；rejection 模式解码 `α=0.706`，3.76 tokens/call；周期 tiny GPT + n-gram 草稿 `α=1.000`，4.80 tokens/call（5 vs 24 次 target call）。真实模型 T5-XXL 报告 2–3×（arXiv:2211.17192）。

## 7. Prefix cache 与 radix 复用

多请求共享前缀（system prompt、工具 schema、few-shot、多轮历史）时，每请求都重算同一段 prefill 是浪费。prefix cache 把历史 KV 按 token 序列组织成 trie（前缀树）/ radix tree（压缩前缀树），新请求查最长匹配前缀，复用其 KV，只 prefill 后缀。

- 复用节省：`savings = Σ reused / Σ prompt_len`；`computed = Σ (prompt_len − reused)`；unique cache tokens 等于所有请求合计新计算的 token 数（每个新 token 只 prefill 一次）。
- 本项 demo：6 个请求（共享 16 token system + 8 token tool + 各请求 user 段），prompt 长度 30, 30, 34, 21, 24, 32，合计 171；复用 121；计算 50；savings = 121/171 = **70.8%**。
- 前缀必须连续匹配：中间改一个 token，后面全部失效，所以系统提示词放最前、变化内容放最后收益最大。
- SGLang RadixAttention（arXiv:2312.07104）：radix tree 节点指向 KV 块，配合 LRU 淘汰与引用计数支持并发共享，报告最高 5×（v1）/ 6.4×（NeurIPS）吞吐提升。真实系统还涉及驱逐策略、并发写时复制、与 paged KV 的块映射。
- 注意：prefix cache 省的是 prefill（TTFT/算力），不改变 decode 的每步成本；它也不是语义缓存（不是相似问答匹配）。

## 8. PagedAttention 与 continuous batching

**PagedAttention**（vLLM，arXiv:2309.06180）：

- 把 KV cache 切成固定尺寸 block（如 16 token），每条序列维护 block table（页表）把逻辑块映射到物理块；需要时再分配，最后一块内部碎片小于 1 个 block。
- 多序列可共享同一前缀块（copy-on-write）；论文报告 KV 浪费 <4%，同延迟吞吐 2–4×。
- 对比 naive 做法“按 `max_len` 给每个请求预留连续显存”：本项 `prefix_cache.py` 的 10 个请求 `[5, 40, 17, 70, 33, 9, 52, 128, 12, 24]` 共 390 token，`max_len=128`、`block=16`：naive 预留 1280、浪费 890（69.5%）；paged 分配 30 块 = 480、浪费 90（18.8%），每请求浪费 ≤ 15 token。真实系统的 <4% 更低，因为 block 更小、共享前缀、预分配策略更精细。
- 碎片来源：naive 的**预留浪费**（请求实际长度远小于 max_len）与**内部碎片**（最后一块未用满）；paged 只剩每请求最后一块的内部碎片。

**Continuous batching**（Orca，USENIX OSDI 2022）：

- 传统静态 batching 等一批里最长序列生成完才换下一批，短请求早结束后槽位空转。
- Continuous batching 做迭代级调度：每生成一步就重新决定哪些请求加入 / 退出 batch，新请求可立即加入正在跑的 batch；Orca 报告最高 36.9× 吞吐。
- 作用：增大有效 batch，把 decode 的算术强度从“读一次权重服务 1 token”提高到“服务 B 个 token”，从带宽受限转向接近算力受限；必须配合 paged KV 才能高效管理动态进出请求的显存（前缀共享也依赖 paged 块）。
- 本项目只做概念与碎片模拟，不实现调度器；`bench.py` 的 batch=1 decode 正是 continuous batching 要解决的场景。

## 9. PD 分离

- 同一实例混跑 prefill 和 decode 会互相干扰：长 prompt 的 prefill 抢占算力，拖慢其他请求的 TPOT / ITL；decode 又长期占着 KV 显存。两者瓶颈不同——prefill 偏 compute-bound，decode 偏 memory-bound。
- PD（Prefill-Decode，预填充-解码）分离：prefill 实例只做首 token（优化 TTFT 与吞吐），decode 实例只做逐 token（优化 TPOT），KV cache 通过高速网络（如 RDMA，Remote Direct Memory Access，远程直接内存访问）从 prefill 实例传到 decode 实例。
- DistServe 报告 7.4× 更多请求或 12.6× 更紧 SLO（arXiv:2401.09670）。代价：KV 传输开销、两套资源配比与负载均衡、故障处理更复杂。
- 与本项目的关系：`bench.py` 分别测 prefill 与 decode 的吞吐，就是这两种工作负载差异的微缩演示。

## 10. 常见错误

- **单位混淆**：把字节当 bit；把 `KiB`（1024）写成 `KB`（1000）；fp16 2 字节、fp32 4 字节、int8 1 字节混用。
- **cache 公式**：漏 `2`（K 和 V）或 `L`；用 `n_heads` 而不是 `n_kv_heads`；量化后忘记加 scale 元数据，导致 6-bit 实际约 7 bit、int4 group-16 实际 5 bit。
- **量化**：per-token 与 per-channel 轴反；`scale = 0` 除零；用 `round` 前半步先 clamp 或漏 clamp；把 fp8 当作 int8（两者码空间与动态范围完全不同）。
- **6-bit**：大端小端反；字节内移位顺序反；signed 漏偏移；最后一维不是 4 的倍数硬打包。
- **投机解码**：验证位置错位；拒绝后不重采样；把 bonus token 计入接受数；用 greedy 接受率去推 rejection 加速；把 `tokens/target call` 直接当端到端加速比。
- **bench**：把小模型的 wall-clock 加速倍数当硬件常数；没有 warmup / 只测一次就下结论；没检查有 / 无 cache 输出完全一致。
- **prefix cache**：按字符串而不是 token 匹配；忽略容量与 LRU 淘汰；以为 prefix cache 也能加速 decode。
- **概念**：以为 PagedAttention 减少计算量（它主要省显存、提高 batch 与吞吐）；以为 continuous batching 改变模型输出（只是调度）；以为 PD 分离没有代价。

## 11. 自检

> 以下自检与 [`QUESTIONS.md`](QUESTIONS.md) 的 5 道书面题对应：先关闭 AI 自动补全、闭卷作答并落盘 `workspace/projects/p4_inference_lab/writeup.md`，再对照参考实现与 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 的 0–3 分档自评。

- [ ] 写出 KV cache 公式，算 Llama-3-8B 每 token 128 KiB、8K 上下文 1 GiB。
- [ ] 手算 DeepSeek-V2 MLA 576 元素/token/层 的 16-bit 与 6-bit 字节；手推 4 码 → 3 字节打包 / 解包。
- [ ] 说出 int8 per-token 与 per-channel 的 scale 形状、误差上界 `s/2`、int4 group-16 与 6-bit group-16 的有效位数。
- [ ] 解释 prefill 与 decode 各自瓶颈，写出 TTFT 与 TPOT 定义。
- [ ] 证明 rejection sampling 输出分布等于 `p`；写出接受率 `α = Σ min(p, q)` 和 `tokens/target call = K+1` 上界。
- [ ] 说明 greedy 验证为什么与目标贪心逐 token 一致。
- [ ] 解释 prefix cache 复用节省公式、PagedAttention 碎片来源、continuous batching 与 PD 分离各解决什么。
- [ ] 解释 MLA 吸收做了什么、为什么 RoPE key 需要单独保留（推理实现惯例，细节以官方实现为准）。
- [ ] 拿出一组本机 bench 数字，指出哪些是确定性算术（字节、倍数、logit diff、exact match），哪些依设备而变（tok/s、加速比）。

## 12. 延伸

- KV cache 公式与显存账本：`learning_env/scaffold/month_06_systems/KNOWLEDGE.md`、`memory.py`
- GQA / MQA / MLA 结构与 6-bit 量化：`learning_env/scaffold/month_03_attention_variants/QA.md`（Q9–Q11）
- 论文与事实来源：`learning_env/SOURCES.md`（§1 前沿模型、§3 推理系统）
  - 投机解码：arXiv:2211.17192
  - PagedAttention / vLLM：arXiv:2309.06180
  - RadixAttention / SGLang：arXiv:2312.07104
  - DistServe（PD 分离）：arXiv:2401.09670
  - DeepSeek-V2 MLA：arXiv:2405.04434
  - DeepSeek-V3 FP8：arXiv:2412.19437
  - DeepSeek-V3.2-Exp DSA：技术报告

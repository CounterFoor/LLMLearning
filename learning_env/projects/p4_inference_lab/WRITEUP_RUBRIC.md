# P4 评分细则 · 书面题

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 KV = Key-Value，键值；MHA = Multi-Head Attention，多头注意力；GQA = Grouped-Query Attention，分组查询注意力；MQA = Multi-Query Attention，多查询注意力；TV = Total Variation，总变差；PD = Prefill-Decode，预填充-解码；TTFT = Time To First Token，首 token 延迟；TPOT = Time Per Output Token，每输出 token 时间；E2E = End-to-End，端到端；LRU = Least Recently Used，最近最少使用；COW = Copy-On-Write，写时复制；RDMA = Remote Direct Memory Access，远程直接内存访问；SLO = Service Level Objective，服务等级目标；LLM = Large Language Model，大语言模型；PPL = Perplexity，困惑度；CPU = Central Processing Unit，中央处理器）。对应题目：[`QUESTIONS.md`](QUESTIONS.md)；术语、公式与实测数字以 [`KNOWLEDGE.md`](KNOWLEDGE.md)、`quant.py`、`tiny_gpt.py`、`speculative.py`、`prefix_cache.py`、`bench.py` 为准。
> 学习规则：关闭 AI 自动补全，先闭卷写再看参考实现/答案要点。

## 通用评分档（每题 0–3 分）

| 分数 | 含义 |
| --- | --- |
| 0 | 缺失，或核心公式/结论错误 |
| 1 | 部分正确，但关键推导、公式或数字有明显错误/遗漏 |
| 2 | 结论、主要公式与数字正确，只有少量细节/边界/表述缺口 |
| 3 | 完整推导/解释，公式、数字、代码对应、假设与启示齐全，并说明局限 |

## Q1 · KV cache 量化误差与 6-bit 打包算术

**关键答案要点**
- KV 公式：`bytes = 2·B·T·L·H_kv·d_head·dtype_bytes`（`2` 为 K 和 V；用 `H_kv` 不是 `H`）。`BENCH_CFG`：`L=4, H=4, H_kv=2, d_head=192/4=48`，`T=160, B=1`：
  - MHA `H_kv=4`：`2×1×160×4×4×48×2 = 491,520 B = 480 KiB`；
  - GQA `H_kv=2`：`245,760 B = 240 KiB`；
  - MQA `H_kv=1`：`122,880 B = 120 KiB`；三者 4:2:1（或相对 MHA 1:1/2:1/4）。
- GQA 元素数 `n_elem = 2×1×160×4×2×48 = 122,880`，`n_rows = 2×B×T×L×H_kv = 2×160×4×2 = 2,560`。存储公式（`quant.py`）：`int8 = n_elem·1 + n_scales·scale_bytes`；`int4 = n_elem/2 + (n_elem/g)·scale_bytes`；`6-bit = n_elem·3/4 + (n_elem/g)·scale_bytes`。五项核算：
  - fp32：`122,880×4 = 491,520 B`；fp16：`245,760 B`；
  - int8 per-token fp32 scale（`n_scales=n_rows=2,560`，每个 scale 对应长度 `d_head=48` 的一行）：`122,880 + 2,560×4 = 133,120 B`，相对 fp16 `1.85×`，有效 `1 + 4/48 = 1.083 B/elem`；
  - 6-bit group-16 fp16 scale（`n_scales=122,880/16=7,680`）：`92,160 + 7,680×2 = 107,520 B`，相对 fp16 `2.29×`，有效 `0.75 + 2/16 = 0.875 B/elem`；
  - int4 group-16 fp16 scale：`61,440 + 15,360 = 76,800 B`，相对 fp16 `3.20×`，有效 `0.5 + 2/16 = 0.625 B/elem`。
  - 忽略 scale 会把 6-bit 算成 0.75 B/elem（约 2.67×）而高估收益；int4 同理。
- 6-bit 打包：`codes ∈ [0,63]`（signed 码加 `SIX_BIT_OFFSET=32` 映射到 `[0,63]`；`quantize_6bit` 实际执行 `q = clip(rint(x/s), -32, 31)` 后用 `q+32`，`pack6(signed=True)` 也 `+32`，解包后再 `-32`）；4 码 `a,b,c,d`：`w = a | (b<<6) | (c<<12) | (d<<18)`；3 字节 little-endian `[w & 0xFF, (w>>8) & 0xFF, (w>>16) & 0xFF]`；解包反向 `a = w & 0x3F` 等；最后一维须为 4 的倍数。576 元素 → `576/4×3 = 432 B` 数据；`selfcheck` group-16 fp16 scale：`36×2=72 B`，总 `504 B`。
- 对称量化：`s = max|x|/q_max`，`q = clamp(round(x/s), q_min, q_max)`，`x_hat = q·s`；int8 qmax 127（实际用 `-127..127`），int4 qmax 7，6-bit qmax 31；零/极小行有 floor 防除零；误差上界 `|x_hat - x| ≤ s/2`（需考虑 scale 舍入 dtype 的影响）。
- Key vs Value：`score_i = q·(k_i+δk_i)/√d = score_i + q·δk_i/√d`，误差经指数 softmax 放大（长上下文、大 logit/outlier 通道更敏感）；Value：`o = Σ a_i(v_i+δv_i) = o + Σ a_i δv_i`，近似为 Value 误差的加权平均，通常更温和；outlier 通道会被 per-tensor scale 撑大，需 per-channel/group。bench logit diff：int8 ≈ 0.0004、6-bit ≈ 0.0016（KNOWLEDGE 约 0.002）、int4 ≈ 0.0084，argmax 未变；随机 tiny 模型、单次 next-token 只验证相对敏感度与实现正确性，不代表真实 LLM 的 PPL/下游质量。

**评分**
- 0：KV 公式或量化字节/位打包公式错误，或手算数字大面积错误。
- 1：能写基本公式与部分数字，但漏 scale 元数据、混淆 K/V 误差、位运算/字节序或 576→432 算错。
- 2：公式、五项核算与 6-bit 打包基本正确，但 K/V 传播或 logit 数字局限说明不完整。
- 3：公式、所有数字精确、打包位运算与对齐/偏移完整、K/V 传播与实测边界都讲清。

## Q2 · 投机解码：greedy 等价、拒绝采样分布与期望产出

**关键答案要点**
- greedy 等价证明：每轮开始已确认前缀与目标模型贪心前缀相同（归纳假设）；验证前向输入 `[ctx[-1]] + draft_tokens`，KV cache 只包含 `ctx[:-1]`，一次前向产生 `K+1` 行 logits；逐位置比较 target argmax 与 draft。前 i 个一致则接受；首个不一致位置的 target argmax 正是普通贪心在相同前缀下会选的 token，用它替换结束；全部接受则用最后一行 bonus 的 argmax。因此每轮输出都与目标贪心逐 token 相同，归纳成立。`speculative_greedy_tiny` 与 Markov `noise=0.5` 均验证 exact。
- rejection 证明：草稿 `d~q`，以 `min(1, p(d)/q(d))` 接受；拒绝概率 `Z = Σ_y q(y)(1 - min(1, p(y)/q(y))) = Σ_y max(0, q(y)-p(y)) = Σ_x max(0, p(x)-q(x))`（两侧总质量相等）。对任意 x：
  `P(emit x) = q(x)·min(1, p(x)/q(x)) + Z·max(0, p(x)-q(x))/Z = min(p(x),q(x)) + max(0,p(x)-q(x)) = p(x)`。
  拒绝时必须从残差分布 `norm(max(0,p-q))` 重采样才能补足 `p - min(p,q)`；改用 target argmax/草稿分布会改变分布。若 `p=q` 则 `Z=0` 不会拒绝，代码 fallback 到 p。自回归逐位重复，前缀分布保持为目标分布；greedy 是 `p` 为 one-hot 的特例（`min(1,p/q)` 在 argmax 处接受，否则目标 argmax 替换）。
- 接受率：`α = Σ_x min(p(x),q(x)) = 1 - TV(p,q)`，`TV = 1/2 Σ|p-q| = 1 - Σ min(p,q)`，`p=q` 时 `α=1`。
- 期望产出：设单步独立接受概率 α，K 个草稿。**期望接受的草稿数** `E[acc] = α + α² + ... + α^K = α(1-α^K)/(1-α)`；**期望每轮产出 token 数**（拒绝时多出 1 个替换 token，全接受时多 1 个 bonus）：`E[tokens] = 1 + α + ... + α^K = (1-α^{K+1})/(1-α)`（α=1 时为 `K+1`）。KNOWLEDGE §6.3 的 `(1-α^{K+1})/(1-α)` 正是后者（每轮总产出，含最后/bonus token），不要误称为“接受数”。上界 `tokens/target call ≤ K+1`（K=4 → 5）。
- 端到端：若草稿单 token 成本相对 target 为 c，一轮成本约 `1 + cK`（目标验证前向约一次调用成本），加速比约 `E[tokens]/(1+cK)`；α 低或 c 大可能 <1。`tokens/target call` 忽略草稿成本与验证开销，不能直接当加速比。
- 实测解读：Markov `noise=0.5` α=0.242 → 1.94 tokens/call；`noise=0`（草稿=目标）α=1.000，但 64 token 用 13 次 target call = 4.92（因末尾不足一整轮/截断，理论每轮 5）；rejection 模式解码 α=0.706 → 3.76 tokens/call；周期 tiny GPT 接受率 1.000、4.80 tokens/call（5 vs 24 次 target call），周期序列 + n-gram 草稿过于容易，不能外推到真实 LLM；rejection 分布解析误差 0，8000 样本经验 TV 0.0096 是有限样本/随机性导致（需区分精确公式与采样误差）。

**评分**
- 0：greedy 或 rejection 证明错误/缺失，或混淆接受数、bonus、加速比。
- 1：能说清 greedy 直观正确，但 rejection 代数证明、残差重采样原因或期望公式有明显缺口。
- 2：两个证明与 α/期望公式基本正确，但 tokens/target call 与端到端加速比区分、实测解释或文档公式口径说明有少量缺口。
- 3：greedy 归纳证明与 rejection 代数证明完整、期望公式区分准确、解释成本模型与全部实测数字及局限。

## Q3 · Prefix cache / RadixAttention 的节省与缓存淘汰

**关键答案要点**
- 逐请求账本（`demo_prompts`）：a=system16+tool8+user1(6) 新算 30；b 共享 system+tool 24、复用 24、新算 6；b2=b+4 复用 30、新算 4；c=system16+user4(5) 复用 16、新算 5；c2=c+3 复用 21、新算 3；d=system16+tool8+user2(6)+2 复用 b 的前缀 30、新算 2。合计 171/121/50，`savings=121/171=70.76%≈70.8%`，unique cache tokens=50（每个新 token 只插入一次）。
- 连续前缀：trie 从第一个 token 开始走，遇到不匹配/缺失即停；中间一个 token 改动导致后面所有 token 失效，所以 system 放最前、变化放最后共享最长。`PrefixCache.match` 返回最长已缓存前缀长度，`insert` 返回新增节点数。
- RadixAttention：把 token 序列压缩成 radix tree 节点、节点对应 KV 块；LRU 淘汰最近最少使用的叶/块，引用计数避免并发仍被引用的块被淘汰，写时复制支持共享前缀；真实系统报告最高 5×（v1）/6.4× 吞吐提升。本 demo 的 `PrefixCache` 只是 token 级 dict trie，没有容量/淘汰/并发。
- 淘汰实验设计要点：给 cache 设容量（如最多 `C` 个 token/块），按请求顺序查询并插入，记录每请求 reused/computed、命中率、节省率、淘汰块数/淘汰 token；空间不足时按 LRU 淘汰最久未访问的叶路径（但常驻共享 system 前缀可能因每次命中被刷新而保留，变化多的 user/tool 后缀先被淘汰）；淘汰会降低后续复用、增加 prefill 重算，容量过小可能反复装入→淘汰→重算的抖动；需同时报告吞吐/TTFT 而不只看命中率。
- prefix cache 省 prefill（TTFT/首 token 前算力与时间），不减少 decode 每步耗时（每步仍要读历史 KV），不是语义相似匹配；与 paged KV 结合可让同一物理块被多请求 block table 共享（copy-on-write）。

**评分**
- 0：总计/复用/节省数字算错，或不理解连续前缀匹配。
- 1：能算总数与节省率，但逐请求复用错误，或把 prefix cache 当成加速 decode / 语义缓存。
- 2：核算与 trie/radix 机制基本正确，有淘汰方案，但 LRU/引用计数、抖动或与 paged COW 的联系不完整。
- 3：逐请求账本精确、连续前缀与共享结构解释清楚、给出带指标与预期行为的淘汰设计、区分 prefill/decode 与语义缓存。

## Q4 · PagedAttention 碎片与 naive 连续分配

**关键答案要点**
- 计算：长度和 `5+40+17+70+33+9+52+128+12+24 = 390`。naive：每请求预留 `max_len=128`，总预留 `10×128 = 1,280`，浪费 `1280-390 = 890`（`69.53% ≈ 69.5%`）。paged：每请求 `ceil(length/16)` 块，共 `1+3+2+5+3+1+4+8+1+2 = 30` 块 = `480` token，浪费 `480-390 = 90`（`18.75% ≈ 18.8%`）；每请求最后一块未用满 ≤ 15 token。见 `prefix_cache.py: simulate_paged_allocation`。
- 碎片区分：naive 的“预留浪费”是实际长度远小于 `max_len` 的大块空置，另有内部碎片；paged 按需分配，没有预留浪费，只剩每序列最后一块内部碎片（上界 `block_size-1`）。`block_size` 越小内部碎片越小，但页表条目/元数据/小块访存与 kernel 效率越差；block 越大则相反。
- PagedAttention：逻辑块经 per-sequence block table 映射到非连续物理块，按需分配；相同前缀可共享物理块，修改时 copy-on-write；使 KV 显存按实际 token 使用，支持更大 batch、动态请求与 continuous batching。vLLM 报告真实 KV 浪费 <4%、同延迟吞吐 2–4×，因为 block 更小、前缀共享、分配策略更精细；本 demo 18.8% 是 16-token block、无共享的理想化内部碎片。
- 概念：PagedAttention 主要省显存/管理碎片，不减少 attention FLOPs；吞吐提升来自可并发更大 batch（continuous batching 把 decode 从单 token 读数变成多 token 复用权重）。continuous batching（Orca 36.9×）做迭代级调度，动态进出 batch 必须依赖 paged KV 避免连续大块重分配。

**评分**
- 0：390/1280/890/30 块/480/90 等核心数字或公式错误，或把 paged 说成减少计算量。
- 1：能算部分数字，但混淆预留浪费与内部碎片，或不懂 block table/按需分配。
- 2：所有数字、两类碎片与 block table 基本正确，但 block_size 取舍、vLLM <4% 原因或 continuous batching 联系不完整。
- 3：数字全对、两类碎片与 COW 共享清楚、block_size 取舍与真实系统差异解释完整、明确不省 FLOPs 且联系 continuous batching。

## Q5 · Prefill/Decode 瓶颈、Roofline 与 PD 分离

**关键答案要点**
- 算术强度与 roofline：`AI = FLOPs / 访存字节`，硬件 roofline 性能上限 `min(峰值算力, 带宽×AI)`，拐点为 `峰值算力/带宽`。prefill 一次并行处理 `T_p` 个 prompt token，权重读一次服务很多 token、矩阵较大，AI 高 → compute-bound；decode 每步只生成 1 个 token，需读全部权重与历史 KV，有效 FLOPs 低而访存大，AI 低 → memory-bandwidth-bound。KV cache 使 decode 每步不必重算历史 K/V/attention，只需对新 token 算 Q/K/V 并读历史 KV；总计算从重复整段前缀降为逐步增量。
- TTFT（Time To First Token，首 token 延迟）通常≈prefill 时间（+排队/首步）；`TPOT = (E2E - TTFT)/(output_len - 1)`（Time Per Output Token，每输出 token 延迟，含 decode 各步；注意 output_len=1 时 TPOT 未定义，应说明边界）。
- 本机 bench：prefill ≈9.9k–22.1k tok/s，decode+KV ≈136–371 tok/s，无 cache ≈48–164 tok/s，cache 加速约 2.2–2.8×；prefill 高一个数量级因并行大矩阵 + compute-bound，decode 受权重/KV 带宽与小 batch 限制。tiny CPU 模型不能达到理论显存节省的倍率，原因是 Python/框架与 kernel launch 开销、小矩阵效率、单 batch 低占用；tok/s 和加速比依设备/负载波动，不应当成硬件常数；cache 字节、exact match（有/无 cache 输出一致）是确定性校验。
- PD 分离：同实例混合时长 prompt prefill 抢占算力/造成气泡，拖慢其他 decode 请求 TPOT；decode 又长期占用 KV 显存。PD 分离让 prefill 实例专注首 token（优化 TTFT 与吞吐），decode 实例专注逐 token（优化 TPOT），KV 通过高速网络（RDMA 等）从 prefill 传到 decode；DistServe 报告 7.4× 更多请求或 12.6× 更紧 SLO。代价：KV 传输开销（带宽/延迟/安全）、两套实例比例与负载均衡、故障恢复与调度复杂度；收益依赖网络与请求分布。
- continuous batching 通过迭代级调度增大 decode batch、提高权重复用/算术强度；PD 分离解决 prefill/decode 资源竞争与各自瓶颈不同。两者可叠加，但不是同一问题。本 bench 是 batch=1 微缩演示，不能把结论量化外推到真实 LLM 集群。

**评分**
- 0：把 prefill/decode 瓶颈说反，或 TTFT/TPOT、PD 分离核心概念错误。
- 1：知道 prefill 并行/decode 逐 token，但 roofline/算术强度解释、KV cache 省什么或 PD 分离代价有明显缺口。
- 2：瓶颈、roofline、TTFT/TPOT 与 PD 分离基本正确，但实测数字解读/确定性 vs 设备依赖区分或代价列全程度有缺口。
- 3：roofline 推导与两种瓶颈清楚、TTFT/TPOT 定义含边界、解释 KV cache 与实测局限、PD 分离动机/机制/收益/代价齐全并区分与 continuous batching。

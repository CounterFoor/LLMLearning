# P4 书面题 · 推理加速推导与解释

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 KV = Key-Value，键值；MHA = Multi-Head Attention，多头注意力；GQA = Grouped-Query Attention，分组查询注意力；MQA = Multi-Query Attention，多查询注意力；TV = Total Variation，总变差；PD = Prefill-Decode，预填充-解码；TTFT = Time To First Token，首 token 延迟；TPOT = Time Per Output Token，每输出 token 时间；E2E = End-to-End，端到端；LLM = Large Language Model，大语言模型；SLO = Service Level Objective，服务等级目标）。
> 配套材料：[`TASK.md`](TASK.md) · [`README.md`](README.md) · [`KNOWLEDGE.md`](KNOWLEDGE.md) · 评分细则 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)。
> 学习规则：关闭 AI 自动补全，先闭卷写再看参考实现/答案要点。建议把答案落盘到 `workspace/projects/p4_inference_lab/writeup.md`，每题注明假设与启示，写完后按 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 自评 0–3 分。

## 使用说明

- 共 5 题，均为推导/解释题，不要求跑新实验；可以引用本项目文档已记录的数字与代码行为。
- 每题包含「背景」「交付要求」「提示」。提示只指向 [`KNOWLEDGE.md`](KNOWLEDGE.md) 的对应小节与关键函数，不给出答案。
- 先关闭 AI 自动补全并闭卷作答，再回看 `quant.py` / `tiny_gpt.py` / `speculative.py` / `prefix_cache.py` / `bench.py` 与评分细则对照。

## Q1 · KV cache 量化误差与 6-bit 打包算术

**背景**：`bench.py` 的 `BENCH_CFG` 为 `L=4, H=4, H_kv=2, d_head=48`，`PROMPT_LEN=128`、`NEW_TOKENS=32`（故 `T=160`）、`B=1`。`quant.py` 实现对称 int8、group int4 与 6-bit 量化；`sixbit_storage_bytes` 计入 scale 元数据。文档记录 GQA cache（122,880 个元素）存储：fp32 491,520 B、fp16 245,760 B、int8 per-token fp32 scale 133,120 B（相对 fp16 1.85x）、6-bit group-16 fp16 scale 107,520 B（2.29x）、int4 group-16 fp16 scale 76,800 B（3.20x）；随机 tiny 模型单次 next-token logits 的 max|Δlogit| 在 int8 约 0.0004、6-bit 约 0.0016、int4 约 0.0084，argmax 均保持不变。`selfcheck.py` 另有 576 个元素 → 432 字节打包、group-16 fp16 scale 总 504 B 的检查。

**交付要求**：
1. 写出通用 KV cache 字节公式 `2·B·T·L·H_kv·d_head·bytes`，并对 `T=160`、`B=1`、fp16 手算 MHA（`H_kv=4`）、GQA（`H_kv=2`）、MQA（`H_kv=1`）的 cache 字节数，验证 4:2:1 关系。
2. 写出量化存储字节公式（含 scale 元数据）与有效 bytes/elem；对 122,880 个元素逐项核算上表中的 fp32/fp16/int8/6-bit group-16/int4 group-16 五项大小与相对 fp16 的倍数，并解释为什么 scale 元数据不能忽略。
3. 手推 6-bit 打包与解包的位运算（4 个码 `a,b,c,d` 如何变成 3 字节、字节序与移位、signed 偏移、4 的倍数对齐要求），并核算 576 元素和 `selfcheck` 的 576 元素 group-16 fp16 scale 总字节。
4. 写出对称量化的 `scale`、量化/反量化公式与误差上界 `|x_hat - x| ≤ s/2`；分别解释 Key 量化误差与 Value 量化误差如何进入 attention 输出（哪条路径更敏感、为什么），并结合 logit diff 数字讨论“小模型随机权重 logit 不变”能说明什么、不能说明什么。

**提示**：见 [`KNOWLEDGE.md`](KNOWLEDGE.md) §2–§5 与 §10；对照 `quant.py` 的 `quantize_int8`、`quantize_int4_group`、`quantize_6bit`、`pack6`、`unpack6`、`sixbit_storage_bytes`，`tiny_gpt.py` 的 `kv_cache_bytes_formula` 与 `bench.py` 的 `quantized_cache_bytes`、`quantized_cache_logit_diff`。

## Q2 · 投机解码：greedy 等价、拒绝采样分布与期望产出

**背景**：`speculative.py` 同时实现 greedy 验证（comparison / 第一个不一致处用 target argmax 替换）和 rejection sampling 验证（按 `min(1, p/q)` 接受，拒绝时从 `norm(max(0, p-q))` 重采样），并支持 Markov 链与周期序列 tiny GPT 两种草稿。每轮草稿生成 `K=4` 个 token，目标模型一次验证前向给出 `K+1` 个位置（全接受时最后一个位置是 bonus）。文档记录：Markov `noise=0.5` greedy 仍 exact、接受率 `α=0.242`、1.94 tokens/target call；`noise=0`（同分布草稿）greedy exact、`α=1.000`、64 token 用 13 次 target call（4.92 tokens/call）；rejection 分布检验解析误差 0、经验 TV 约 0.0096（8000 样本），rejection 模式解码 `α=0.706`、3.76 tokens/call；周期 tiny GPT 接受率 1.000、4.80 tokens/call（5 vs 24 次 target call）。

**交付要求**：
1. 证明 greedy 验证与目标模型普通贪心解码逐 token 完全相同（用归纳法说明验证前向的输入、KV cache 位置以及第一个不一致处和 bonus 的处理）。
2. 证明 rejection sampling 单步输出分布等于目标分布 `p`（写出拒绝概率 `Z`、接受项与残差重采样项的代数化简）；说明为什么拒绝后必须从 `norm(max(0, p-q))` 重采样而不能直接用 target argmax 或草稿分布；说明 greedy 是 `p` 为 one-hot 时的特例。
3. 推导单步接受率 `α = Σ min(p, q) = 1 - TV(p, q)`；在每轮接受概率独立近似为 `α`、最多接受 K 个的模型下，分别推导“期望接受的草稿 token 数”与“期望每轮产出 token 数（含替换/bonus）”，给出 `K+1` 上界；并写出计入草稿成本 `c` 的端到端加速比近似式，说明为什么 `tokens/target call` 不能直接当加速比。
4. 用文档中的 Markov、rejection 与周期 tiny GPT 数字逐一解释 `α` 与 tokens/call 的关系（例如噪声 0 时为何接近 5 但略低于 5、周期任务接受率 1.0 为什么不能外推到真实 LLM），指出 `tokens/target call` 上界与目标调用次数统计口径。

**提示**：见 [`KNOWLEDGE.md`](KNOWLEDGE.md) §6 与 §10；对照 `speculative.py` 的 `verify_greedy_round`、`verify_rejection_round`、`rejection_one_step_distribution`、`speculative_decode_markov`、`speculative_greedy_tiny`。

## Q3 · Prefix cache / RadixAttention 的节省与缓存淘汰

**背景**：`prefix_cache.py` 用 token 级 trie（前缀树）实现最长连续前缀复用；`demo_prompts()` 构造 6 个共享 system/tool 前缀的请求，总长度 171，文档记录复用 121、新算 50、节省 `121/171 = 70.8%`，各请求复用 token 数为 `[0, 24, 30, 16, 21, 30]`。真实系统 SGLang RadixAttention 用压缩 radix tree + LRU（Least Recently Used，最近最少使用）淘汰 + 引用计数支持并发共享。

**交付要求**：
1. 根据 `demo_prompts()` 的 6 个请求长度（30, 30, 34, 21, 24, 32）与共享前缀结构，逐请求写出 `prompt_len`、`reused`、`computed`，并核算总数 171、复用 121、新算 50、节省 70.8% 与 unique cache token 数；解释为什么“总新算 token = 唯一被插入 trie 的 token 数”。
2. 说明前缀必须从第一个 token 起连续匹配的含义（中间改一个 token 后续全部失效），解释该 demo 的共享结构如何决定各请求的复用长度，以及为什么把 system prompt 放最前、变化内容放最后收益最大。
3. 说明 trie 与 RadixAttention 的关系（压缩 radix tree 节点指向 KV 块），以及 LRU 淘汰、引用计数分别解决什么问题；设计一个带容量上限的淘汰实验：写出会记录哪些量（命中/未命中、复用 token 数、淘汰块数、节省率）、哪些请求的共享前缀最可能先被淘汰、节省率大致如何变化，以及为什么容量过小可能引发重复 prefill 的抖动。
4. 明确 prefix cache 省的是哪一阶段的开销（prefill/TTFT），说明它为什么不改变 decode 每步成本、也不是语义缓存，并指出与 PagedAttention 块共享/写时复制的联系。

**提示**：见 [`KNOWLEDGE.md`](KNOWLEDGE.md) §7、§8 与 §10；对照 `prefix_cache.py` 的 `PrefixCache`、`simulate_prefix_reuse`、`demo_prompts` 与 `selfcheck.py` 的 `test_prefix_cache_savings`。

## Q4 · PagedAttention 碎片与 naive 连续分配

**背景**：`prefix_cache.py` 的 `simulate_paged_allocation` 模拟 10 个请求长度 `[5, 40, 17, 70, 33, 9, 52, 128, 12, 24]`（合计 390 token），`max_len=128`、`block_size=16`。naive 方案按 `max_len` 为每个请求预留连续显存；PagedAttention 按 block 页表按需分配。文档记录 naive 预留 1280 token、浪费 890（69.5%）；paged 分配 30 块 = 480 token、浪费 90（18.8%），每请求最后一块浪费 ≤ 15 token。

**交付要求**：
1. 核算总 token 数 390、naive 的 1280/890/69.5% 与 paged 的 30 块/480/90/18.8%，写出各自公式（含 `ceil_div(length, block_size)` 与 `max_len` 预留）并解释每个浪费数字的来源。
2. 区分“预留浪费（reservation fragmentation）”与“内部碎片（internal fragmentation）”，说明为什么 PagedAttention 只剩最后一块内部碎片、naive 两种浪费都有；解释 block table 如何把逻辑块映射到物理块、按需分配与 copy-on-write 共享前缀如何工作。
3. 分析 `block_size` 的取舍（碎片上界、页表/元数据开销、访存与计算效率），解释为什么真实 vLLM 报告浪费 <4%，而本 demo 是 18.8%（提示：block 大小、前缀共享、分配策略）。
4. 说明 PagedAttention 主要省的是显存而不是 FLOPs，解释它如何提升可并发 batch/吞吐，以及它与 continuous batching 的关系（为什么动态进出请求需要 paged KV）。

**提示**：见 [`KNOWLEDGE.md`](KNOWLEDGE.md) §8 与 §10；对照 `prefix_cache.py` 的 `simulate_paged_allocation`、`DEMO_LENGTHS` 与 `selfcheck.py` 的 `test_paged_allocator`。

## Q5 · Prefill/Decode 瓶颈、Roofline 与 PD 分离

**背景**：`bench.py` 分别测 prefill（`PROMPT_LEN=128`）与 decode（`NEW_TOKENS=32`）吞吐，并对比使用/不使用 KV cache；文档记录本机 prefill 约 9.9k–22.1k tok/s，decode+KV 约 136–371 tok/s，无 cache 约 48–164 tok/s，文档给出的 cache 加速约 2.2–2.8x；`selfcheck` 验证有/无 cache 的 greedy 输出完全一致（确定性检查 PASS）。`KNOWLEDGE.md` §1 给出 TTFT 与 TPOT 定义，§9 讨论 PD 分离与 DistServe（7.4x 更多请求或 12.6x 更紧 SLO）及 RDMA（Remote Direct Memory Access，远程直接内存访问）KV 传输。

**交付要求**：
1. 从算术强度（arithmetic intensity，FLOPs/byte）与 roofline 角度解释：为什么 prefill 通常 compute-bound、decode 通常 memory-bandwidth-bound；写出 `TTFT` 与 `TPOT = (E2E - TTFT)/(output_len - 1)` 的含义；说明 KV cache 在 decode 中省掉了哪些计算、为什么每步只需处理新 token 但仍要读取历史 KV。
2. 解释本机 bench 为什么 prefill 比 decode 快一个数量级以上，并说明“小模型 + cache 加速 2.2–2.8x 远小于理论显存节省”的原因（框架开销、launch 开销、小矩阵/单 batch 等）；区分哪些数字是确定性算术（cache 字节、exact match、FLOPs）与哪些依赖设备/环境（tok/s、加速比）。
3. 解释 PD 分离的动机（同实例混跑时 prefill 拖慢其他请求 TPOT、decode 长期占 KV 显存）、prefill 实例与 decode 实例的分工及 KV cache 如何经高速网络（如 RDMA）传输；用 DistServe 的 7.4x/12.6x SLO 收益说明它优化了什么指标，并至少列出三个代价（KV 传输、资源配比/负载均衡、故障处理复杂度）。
4. 区分 continuous batching 增大 decode 有效 batch 与 PD 分离解决资源干扰的不同作用；指出本项目的 bench 只是微缩演示，哪些结论不能直接从小模型外推到生产大模型。

**提示**：见 [`KNOWLEDGE.md`](KNOWLEDGE.md) §1、§8、§9 与 §11；对照 `bench.py` 的 `time_prefill`、`time_generate`、`run_bench` 与 `tiny_gpt.py` 的 `generate_greedy`。

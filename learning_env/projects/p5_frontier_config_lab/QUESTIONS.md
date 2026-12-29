# P5 书面题 · 前沿配置估算与微型消融

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MoE = Mixture of Experts，混合专家；KV = Key-Value，键值；MHA = Multi-Head Attention，多头注意力；GQA = Grouped-Query Attention，分组查询注意力；MQA = Multi-Query Attention，多查询注意力；MLA = Multi-head Latent Attention，多头潜在注意力；RoPE = Rotary Position Embedding，旋转位置编码；NoPE = No Positional Encoding，无位置编码；iRoPE = interleaved Rotary Position Embedding，交错旋转位置编码；QK-Norm = Query-Key Normalization，查询-键归一化；FLOPs = Floating Point Operations，浮点运算次数；EP = Expert Parallelism，专家并行；MLP = Multi-Layer Perceptron，多层感知机；SwiGLU = Swish-Gated Linear Unit，Swish 门控线性单元；RNG = Random Number Generator，随机数生成器）。
> 配套材料：[`TASK.md`](TASK.md) · [`README.md`](README.md) · [`KNOWLEDGE.md`](KNOWLEDGE.md) · 评分细则 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)。
> 学习规则：关闭 AI 自动补全，先闭卷写再看参考实现/答案要点。建议把答案落盘到 `workspace/projects/p5_frontier_config_lab/writeup.md`，每题注明假设与启示，写完后按 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 自评 0–3 分。

## 使用说明

- 共 5 题，均为推导/解释题，不要求跑新实验；可以引用本项目文档已记录的数字与代码行为。
- 每题包含「背景」「交付要求」「提示」。提示只指向 [`KNOWLEDGE.md`](KNOWLEDGE.md) 的对应小节与关键函数，不给出答案。
- 先关闭 AI 自动补全并闭卷作答，再回看 `estimate.py` / `configs.py` / `micro_gpt.py` / `micro_ablation.py` 与评分细则对照。

## Q1 · dense 与 MoE 的 total / active 参数公式

**背景**：`configs.py` 区分 `fields`（有出处的字段）与 `approx_fields`（教学近似字段）；`estimate.py` 的 `derive_params` 用统一公式估算总参数与激活参数；Mixtral 8x7B 的 `fields` 只核实了 `n_experts=8, top_k=2` 和官方总/激活参数 46.7B / 12.9B，其余 `L=32, d=4096, H=32, H_kv=8, d_head=128, d_ff=14336, V=32000, untied` 在 `approx_fields`。文档记录命中结果：Mixtral 总参数 46.70B（误差 0.003%）、激活 12.88B（相对 12.90B 误差 0.166%）；Llama-3-8B 8.03B（相对 8.00B 误差 0.375%），且 MLA 模型（如 DeepSeek-V2）跳过 `derive_params`。

**交付要求**：
1. 写出 dense 与 MoE 的参数量公式：embedding/LM head（`tie_weights` 两种情形）、每层 attention（Q、K、V、O，含 GQA/MQA 用 `H_kv`）、SwiGLU MLP（三个矩阵）、MoE 的 total 与 active 专家项（含 shared expert 是否计入）。写出 `total` 与 `active` 的完整定义。
2. 用公式手算 Mixtral 的 embedding、每层 attention、单专家大小、全部 routed experts、`total` 与 `active`，核对 46.70B / 12.88B，并解释 active 参数为什么仍包含全部 attention 与 embedding（以及“8x7B ≈ 13B”的来源）。
3. 解释 Llama-3-8B 估算 8.03B 与官方 8.00B 的 0.375% 偏差可能来自哪里（`approx_fields`、vocab/tie/层数、官方四舍五入）；说明 DeepSeek-V2 为什么跳过 `derive_params`、MLA 模型参数估算还缺什么。
4. 解释 `total` 与 `active` 分别约束什么（权重显存 vs 训练/推理 FLOPs）、shared expert 如何计入、为什么 MoE 的 active 占比可远低于 1，以及 `uses_approx` / `*` 标记的含义。

**提示**：见 [`KNOWLEDGE.md`](KNOWLEDGE.md) §1–§2 与 §9；对照 `estimate.py` 的 `derive_params`、`is_moe`、`merged_fields` 与 `configs.py` 中 Mixtral、Llama-3-8B、DeepSeek-V2 条目。

## Q2 · KV cache、6ND 与 attention FLOPs

**背景**：`estimate.py` 提供 `kv_cache_bytes_per_token`、`training_flops`、`attention_train_flops_per_token`；`ANCHORS` 中有 Llama-3-8B KV cache 128 KiB/token 的仓库锚点。文档记录：Llama-3-8B fp16 KV 128 KiB/token（8K 上下文 1 GiB）；DeepSeek-V2 MLA 每 token 每层 576 个元素（512 latent + 64 RoPE，核实字段），按教学近似 60 层算 67.50 KiB/token；`6ND` 示例 0.1B×20B = 1.2e19 FLOPs；DeepSeek-V3 激活 37B 对应 222 GF/token、总参数 671B 对应 4026 GF/token；Llama-3-8B 的 attention 训练项在 S=4096 时 6.44 GF/token（占 `6N+attn` 的 11.8%），S=131072 时 206.2 GF/token（约 81%）。

**交付要求**：
1. 写出 GQA/MHA/MQA 与 MLA 的 KV cache 每 token 字节公式；手算 Llama-3-8B（`L=32, H_kv=8, d_head=128, fp16`）的 128 KiB/token 与 8K 上下文的 1 GiB；手算 DeepSeek-V2 的 576 元素/层、67.50 KiB/token，并与同规模 128 头 MHA（128×128）比较，核对约 56.9x 的压缩比。
2. 写出 `6ND` 的来源（forward 2ND + backward 4ND）与 0.1B×20B 的 1.2e19 计算；说明 MoE 为什么用 active 参数、若误用 671B 会高估多少倍（核对 18.1x），以及 dense 模型 active/total 的关系。
3. 写出训练 attention 项 `12·L·d·S` 的适用前提及其与 `6ND` 的分工（6N 已覆盖哪些投影、attention 项补的是哪部分）；手算 Llama-3-8B 在 S=4096 与 S=131072 的每 token attention FLOPs 及占比 `attn/(6N+attn)`，解释长上下文下为什么 attention 项会主导。
4. 区分哪些量有 SOURCES 核实（如 576 元素）、哪些来自 `approx_fields`（层数/头数/维度）并会在输出中带 `*`；说明 `--dtype-bytes 1`（fp8 KV）对每 token cache 的影响，以及“93.3% 减少”的官方口径与 56.9x 教学估算口径的区别。

**提示**：见 [`KNOWLEDGE.md`](KNOWLEDGE.md) §3–§4 与 §9；对照 `estimate.py` 的 `kv_cache_bytes_per_token`、`kv_cache_elements_per_layer`、`training_flops`、`attention_train_flops_per_token`、`kv_cache_stats`。

## Q3 · MoE all-to-all 下界与 `expert_touch%`

**背景**：`estimate.py` 的 `moe_stats(entry, dtype_bytes=2)` 计算每 token 触达的专家比例与每 token 每层 all-to-all 下界；文档记录 DeepSeek-V3 的 `expert_touch% = 3.52%`、all-to-all 下界 `224 KiB/token/layer`，GLM-4.5 为 `160 KiB`，Mixtral 为 `32 KiB`；这些派生依赖 `approx_fields` 中的 `d_model` 时会被标记为 `all2all_uses_approx`。

**交付要求**：
1. 写出 `expert_touch% = (top_k + n_shared) / n_experts` 与 all-to-all 下界 `2·top_k·d_model·dtype_bytes`（每 token、每 MoE 层）的公式，解释因子 2 的含义（dispatch 与 combine 双向）。
2. 用公式手算 DeepSeek-V3（`top_k=8, shared=1, n_experts=256, d_model=7168*, fp16`）的 3.52% 与 224 KiB/token/layer；再任选 Mixtral（top-2、8 专家、d=4096、无 shared）或 GLM-4.5（d=5120*）手算核对 32 KiB / 160 KiB。
3. 说明该下界忽略了什么（路由偏斜与最热专家、协议/头开销、拓扑与互联带宽、本地专家比例、共享专家是否跨节点、层数与 token 数未乘）以及为什么 shared expert 不按 `top_k` 计入路由通信；说明 `dtype_bytes` 改变对通信量的影响。
4. 区分 `expert_touch%` 与“激活参数占比”（如 DeepSeek-V3 的 37/671=5.51%）：两者定义、分母与用途不同；说明为什么不能把专家触达比例直接当成 6ND 里的 active 参数占比，以及细粒度专家的 `d_ff` 如何影响实际总参数。

**提示**：见 [`KNOWLEDGE.md`](KNOWLEDGE.md) §2、§5 与 §10；对照 `estimate.py` 的 `moe_stats`、`configs.py` 的 DeepSeek-V3 / Mixtral / GLM-4.5 字段与 P3 `analysis.py` 的 `all_to_all_bytes`。

## Q4 · QK-Norm、iRoPE、GQA 与滑动窗口的取舍

**背景**：`micro_gpt.py` 的 `MicroConfig` 默认是 4 层、4 头、2 个 KV 头（GQA）、`d=64`、`head_dim=16`、全 RoPE、无 QK-Norm、全注意力；`micro_ablation.py` 的 smoke 对照（seed=0，180 步，16×64 batch，lr=0.005）记录：baseline train/eval 0.495/0.496、188,992 参数、512 B/token；`qk_norm` 0.520/0.518（Δtrain +0.025，189,120 参数）；`irope` 0.503/0.502（+0.008）；`mha` 0.489/0.491（−0.007，205,376 参数，cache ×2.00）；`sliding` 2.777/2.772（+2.281，随机基线 `ln(16)=2.773`）。文档还记录 4 层、窗口 3 的有效感受野（receptive field，RF）为 `1+4×(3−1)=9 < 12`（`code_len`）。

**交付要求**：
1. 对 QK-Norm、iRoPE、GQA/MHA/MQA、sliding window 四个开关，分别说明：解决什么问题、在 `micro_gpt.py` 里改了什么代码/掩码/层标志、额外参数或 cache 代价、对可训练性/质量/长上下文能力的影响与风险。
2. 核算 QK-Norm 的 +128 参数、MHA/MQA 相对 GQA 的参数与 cache 变化（公式 `2·d·(H_kv·d_head)·L` 与 `2·L·H_kv·d_head·dtype_bytes`），并解释 `mha` 的 loss 接近 baseline 但推理代价更高的含义。
3. 推导 `L` 层、窗口 `w` 的有效感受野 `1+L(w−1)`，解释 `sliding` 在 `code_len=12` 下为何 loss 落在随机基线附近，并引用自检中的扰动位置（pos54 Δ=0、pos55 2.0e-4、全注意力 pos54 7.8e-3）说明。
4. 结合 smoke 数字与判定 margin=0.15 讨论这些结果能支持什么结论、不能支持什么结论；指出本项目 iRoPE 只是层间 3:1 交错、没有 Llama 4 的 chunked attention，并联系至少两个真实模型（如 Llama 3 GQA、Qwen3 QK-Norm、Llama 4 iRoPE 等）说明取舍。

**提示**：见 [`KNOWLEDGE.md`](KNOWLEDGE.md) §6–§8 与 §9；对照 `micro_gpt.py` 的 `QKNorm`、`CausalSelfAttention`、`build_attn_mask`、`rope_layer_flags`、`kv_cache_bytes_per_token`，以及 `micro_ablation.py` 的 `ARMS`、`judge`。

## Q5 · 受控消融设计与官方数字命中的边界

**背景**：`micro_ablation.py` 用统一 `BASE_CFG` 和固定 token 预算比较多个 arm：smoke 为 5 arms × 180 步（`steps×batch_size×seq_len = 180×16×64 = 184,320` train tokens/arm），full 为 7 arms × 240 步；每 arm 先写 `expect` 与 `prediction`，运行后由 `judge` 按 margin=0.15 判 `基本吻合/偏乐观/偏悲观/方向错误`；训练与评估使用独立 RNG 流。`estimate.py` 的 `compute_hits` 用 `PARAM_TOL=0.05`、`CACHE_ELEM_TOL=1e-6`、`ANCHOR_TOL=0.01` 对照 `configs.py` 的官方字段，默认命中 7/7：DeepSeek-V2 MLA 576（0.000%）、Llama-3-8B 8.03B（0.375%）、70B 70.55B（0.789%）、405B 405.85B（0.210%）、Mixtral 总 46.70B（0.003%）、Mixtral 激活 12.88B（0.166%）、Llama-3-8B KV 128 KiB（0.000%）。

**交付要求**：
1. 设计一个受控消融（可选题：`sliding_window=6`、改变 `code_len`/`alphabet`、或新增一个结构开关）：写出假设、baseline 与实验 arm 配置、必须固定的控制变量（seed、数据与顺序、token 预算、优化器与学习率调度、验证流）、预注册预测与判定规则、要记录的指标，以及什么结果会推翻你的预测。
2. 说明本项目如何保证公平对照：每个 arm 的初始化 seed、`TinyCorpus` 训练数据与顺序、独立验证流（`seed + 100_003`）、`steps×batch_size×seq_len` token 预算、baseline 自动插入、train loss 取最后 10 步均值；并说明为什么“优化不足”会伪装成架构劣势（引用 lr=0.003/120 步时 qk_norm 1.665 vs lr=0.005/180 步 0.520 的例子）。
3. 逐项分析 7/7 命中证明了什么、没有证明什么：哪些命中用核实字段、哪些依赖 `approx_fields`（`uses_approx` / `*`）、三个容差各是多少、5% 参数容差可能吸收哪些近似误差；为什么 576 命中更接近定义一致性检查；“7/7”能否说明未命中/留「—」的模型公式错误或模型性能更好？
4. 给出至少两条加强结论可信度的改进方案（如多 seed 重复、换 `code_len`/`alphabet`/层数、核对官方 config 的 tie/vocab/层数、报告逐项误差与数据来源），并说明单 seed、margin=0.15、字符级 copy 任务的适用边界。

**提示**：见 [`KNOWLEDGE.md`](KNOWLEDGE.md) §1、§8–§9 与 §10；对照 `micro_ablation.py` 的 `ARMS`、`judge`、`train_arm`、`run_ablation`，`micro_gpt.py` 的 `TinyCorpus`、`get_eval_batches`，以及 `estimate.py` 的 `compute_hits`、`PARAM_TOL`、`CACHE_ELEM_TOL`、`ANCHOR_TOL`。

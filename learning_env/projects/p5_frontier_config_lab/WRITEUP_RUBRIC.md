# P5 评分细则 · 书面题

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MoE = Mixture of Experts，混合专家；KV = Key-Value，键值；MHA = Multi-Head Attention，多头注意力；GQA = Grouped-Query Attention，分组查询注意力；MQA = Multi-Query Attention，多查询注意力；MLA = Multi-head Latent Attention，多头潜在注意力；RoPE = Rotary Position Embedding，旋转位置编码；NoPE = No Positional Encoding，无位置编码；iRoPE = interleaved Rotary Position Embedding，交错旋转位置编码；QK-Norm = Query-Key Normalization，查询-键归一化；FLOPs = Floating Point Operations，浮点运算次数；EP = Expert Parallelism，专家并行；MLP = Multi-Layer Perceptron，多层感知机；SwiGLU = Swish-Gated Linear Unit，Swish 门控线性单元；RMSNorm = Root Mean Square Layer Normalization，均方根层归一化；RNG = Random Number Generator，随机数生成器；AdamW = Adam with decoupled Weight decay，解耦权重衰减的 Adam）。对应题目：[`QUESTIONS.md`](QUESTIONS.md)；术语、公式与实测数字以 [`KNOWLEDGE.md`](KNOWLEDGE.md)、`estimate.py`、`configs.py`、`micro_gpt.py`、`micro_ablation.py` 为准。
> 学习规则：关闭 AI 自动补全，先闭卷写再看参考实现/答案要点。

## 通用评分档（每题 0–3 分）

| 分数 | 含义 |
| --- | --- |
| 0 | 缺失，或核心公式/结论错误 |
| 1 | 部分正确，但关键推导、公式或数字有明显错误/遗漏 |
| 2 | 结论、主要公式与数字正确，只有少量细节/边界/表述缺口 |
| 3 | 完整推导/解释，公式、数字、代码对应、假设与启示齐全，并说明局限 |

## Q1 · dense 与 MoE 的 total / active 参数公式

**关键答案要点**
- 公式（`estimate.py: derive_params`；SwiGLU 三个矩阵，无 bias/LayerNorm 计入估算）：
  - embedding/LM head：tied 为 `V·d`，untied 为 `2·V·d`；
  - 每层 attention：`d·(H·d_h) + 2·d·(H_kv·d_h) + (H·d_h)·d`（Q、K/V、O；GQA/MQA 的 K/V 用 `H_kv`，`H_kv=H` 退化为 MHA）；
  - dense MLP（SwiGLU）：`3·d·d_ff`（gate/up/down）；
  - MoE 每层：`total = (n_experts + n_shared)·3·d·d_ff`，`active = (top_k + n_shared)·3·d·d_ff`；
  - 全模型 `total = embed + L·(attn + mlp_total)`；`active = embed + L·(attn + mlp_active)`。shared 同时计入 total 与 active；attention 与 embedding 始终是 active；MLA 模型（含 `mla_latent_dim`）的 `derive_params` 返回 None（不估算参数）。
- Mixtral 8x7B 手算（`L=32, d=4096, H=32, H_kv=8, d_head=128, d_ff=14336, V=32000, untied`，`n_experts=8, top_k=2`）：
  - embedding `2×32000×4096 = 262,144,000`（262.14M）；
  - 每层 attention `4096×4096 + 2×4096×1024 + 4096×4096 = 41,943,040`（41.94M），32 层 `1.342B`；
  - 单专家 `3×4096×14336 = 176,160,768`（176.16M）；8 专家/层 ×32 层 = `45.097B`；每层激活 2 专家 ×32 层 = `11.274B`；
  - total = `0.262 + 1.342 + 45.097 = 46.701B` vs 46.7B（误差 0.003%）；active = `0.262 + 1.342 + 11.274 = 12.879B` vs 12.9B（误差 0.166%）。
  - 注意 active 仍含全部 attention 与 embedding，只跳过未选中的 routed experts；所以 “8x7B ≈ 13B” 指 active ≈12.9B，不是 8×7B 也不是只算被选专家。
- Llama-3-8B：embed `2×128256×4096 ≈ 1.051B` + 32 层 `(41.943M + 176.161M) ≈ 6.979B` → total ≈ `8.03B`，相对 8.00B 误差 0.375%；偏差来自 `approx_fields`（层数/维度/vocab 128256/untied）与官方四舍五入。DeepSeek-V2 为 MLA 结构、路由/共享字段不全或公式不覆盖 MLA 参数结构，`derive_params` 跳过。
- total 约束权重显存/加载；active 约束每 token 训练/推理 FLOPs（`6·N_active·D` 口径）；MoE active/total 可远低于 1（DeepSeek-V3 37/671=5.5%，Mixtral 12.88/46.70=27.6%）。`uses_approx` True 表示用到了 `approx_fields`，输出带 `*`，不能当官方精确配置引用。

**评分**
- 0：参数公式（漏 SwiGLU 第三矩阵、漏 embedding/LM head、GQA 用错 `H_kv`、active 含未选专家等）或 Mixtral 数字错误。
- 1：公式部分正确，但 total/active 定义混淆、shared 未计入或 Mixtral 分项算错。
- 2：公式与 Mixtral/Llama 数字基本正确，但 MLA 跳过原因、approx 标记或 total/active 用途说明不完整。
- 3：公式完整、Mixtral 分项精确、解释 active 含 attention/embedding、偏差来源与 MLA 跳过原因，并区分 total/active 用途与近似标记。

## Q2 · KV cache、6ND 与 attention FLOPs

**关键答案要点**
- KV cache（`kv_cache_bytes_per_token`）：GQA/MHA/MQA 每 token 每层 `2·H_kv·d_h` 个元素，字节 `2·H_kv·d_h·L·dtype_bytes`；MLA 每 token 每层 `(mla_latent_dim + mla_rope_dim)` 个元素（`512+64=576`），字节 `576·L·dtype_bytes`。
- Llama-3-8B：`2×8×128×2×32 = 131,072 B = 128 KiB/token`（fp16）；8K 上下文 `128 KiB×8192 = 1 GiB`；128K 上下文单序列 `16 GiB`。
- DeepSeek-V2：576 元素/token/layer 是核实字段；按近似 `L=60`、fp16：`576×60×2 = 69,120 B = 67.50 KiB/token`（带 `*`）。同规模 128 头 MHA（128×128）：`2×128×128×60×2 = 3,932,160 B = 3840 KiB/token`；`3840/67.5 = 56.9×`（MLA 小 56.9 倍）。官方“相对 DeepSeek 67B 减少 93.3%”是核实说法（含 6-bit KV 量化，arXiv:2405.04434），基线不同，不能与 56.9× 混为一谈。
- `6ND`（`training_flops`）：forward `2ND` + backward `4ND` = `6ND`；`0.1B × 20B`: `6×1e8×2e10 = 1.2e19` FLOPs。MoE 必须用 active `N`：DeepSeek-V3 `6×37B = 222 GF/token`；误用 total 671B 得 `4026 GF/token`，高估 `671/37 ≈ 18.1×`。dense 模型 active=total。
- attention 训练项（`attention_train_flops_per_token`）：`12·L·d·S`，补的是 attention 中 QKᵀ/AV 随 `S²` 增长的额外训练 FLOPs；`6N` 已覆盖 Q/K/V/O 投影。Llama-3-8B（`L=32, d=4096`）：
  - `S=4096`: `12×32×4096×4096 = 6.442 GF/token`；`6N=6×8B=48 GF/token`；占比 `6.44/(48+6.44)=11.8%`；
  - `S=131072`: `6.44×32 = 206.2 GF/token`；占比 `206.2/(48+206.2)=81.1%`（约 81%）。占比分母是 `6N + attn`；长上下文 attention 项线性随 S 增长并主导。
- 来源标记：576 元素是核实字段；层数 60/32、`d_model`/`head_dim`/`H` 等多为 `approx_fields`，派生值带 `*`；`--dtype-bytes 1`（fp8 KV）使每 token cache 减半（128→64 KiB，67.5→33.75 KiB）；Llama-3-8B 128 KiB 另有仓库锚点来源但依赖近似层数/头维。

**评分**
- 0：KV 公式、6ND 或 attention 项公式错误，或关键数字算错。
- 1：能写基本公式，但混淆 MLA 与 GQA 公式、MoE 用 total 算 6N、或 attention 占比算错。
- 2：公式与数字基本正确，但 56.9x 与 93.3% 口径、`*` 近似标记或 FP8 影响说明有缺口。
- 3：公式与全部数字精确、区分 6N 与 attention 项分工、解释 MoE active 与长上下文主导、来源与口径清楚。

## Q3 · MoE all-to-all 下界与 `expert_touch%`

**关键答案要点**
- 公式（`estimate.py: moe_stats`）：`expert_touch% = (top_k + n_shared) / n_experts`；all-to-all 下界 = `2·top_k·d_model·dtype_bytes` 字节 / token / MoE 层（因子 2 = dispatch 送专家 + combine 送回；default `dtype_bytes=2`）。仅当有 `n_experts`/`top_k` 时计算；`shared` 默认 0；`d_model` 若来自 `approx_fields`，`all2all_uses_approx=True`。
- DeepSeek-V3：`(8+1)/256 = 9/256 = 3.516% ≈ 3.52%`；`2×8×7168×2 = 229,376 B = 224 KiB/token/layer`（`d_model=7168*` 近似）。Mixtral：`2/8 = 25%`；`2×2×4096×2 = 32,768 B = 32 KiB/token/layer`。GLM-4.5：`(8+1)/160 = 5.625%`；`2×8×5120×2 = 163,840 B = 160 KiB/token/layer`（`d_model=5120*` 近似）。Qwen3-Next：`(10+1)/512 = 2.15%`；gpt-oss-120b：`4/128 = 3.125% ≈ 3.12%`。
- 假设与局限：每 token 每层、理想下界；假定每个 token 的 top-k 路由把完整 hidden 向量跨 rank 发送并按 top-k 线性计费；忽略路由偏斜/最热专家、协议与头开销、互联拓扑与带宽（NVLink/InfiniBand）、本地专家比例、层数与 token 数（需另乘）、shared expert 通常复制/本地或随 TP 处理而不按 top-k 路由；真实系统还有 EP 组大小、容量因子、通信融合等。`dtype_bytes` 加倍/减半线性改变通信量。
- `expert_touch%` 只描述 routed expert 池的结构稀疏度（每 token 触及的专家比例）；active 参数占比 = active/total（如 DeepSeek-V3 `37/671 = 5.51%`），不是同一个量：active 还包括全部 attention、embedding 与 shared，且实际专家参数量还取决于每个专家 `d_ff`（细粒度 routed 专家的 `d_ff` 常小于稠密 MLP）。不能把 3.52% 当成 6ND 的 active 占比；也不能用 `n_experts × dense_ff` 估算细粒度 MoE 总参数。

**评分**
- 0：公式（漏因子 2、含 shared 算通信、单位错）或 DeepSeek-V3 数字错误。
- 1：能写公式，但把 `expert_touch%` 与 active 占比混淆，或漏掉大部分假设/局限。
- 2：公式与数字基本正确，能区分两个比例，但局限（偏斜/拓扑/共享/细粒度 d_ff）列得不全。
- 3：公式与数字精确、解释因子 2 与近似标记、列全假设与局限、清楚区分 expert_touch、active 占比与实际问题规模。

## Q4 · QK-Norm、iRoPE、GQA 与滑动窗口的取舍

**关键答案要点**
- QK-Norm：问题——attention 的 Q/K 数值/范数增大导致点积大、softmax 饱和、训练不稳定；机制——`QKNorm(head_dim)` 对 Q/K 最后一维逐头做 RMSNorm（带可学习权重，按 head_dim 共享权重），在 RoPE 之前应用；代价——每层 2×head_dim 参数（4 层 +128，188,992→189,120），额外归一化小开销；smoke `qk_norm` 0.520/0.518，Δtrain +0.025，在 margin 0.15 内判基本吻合；自检验证输入放大 100 倍后 per-head RMS 饱和到 1 量级，q/k norm 梯度存在且有限，参数量 189,120；真实 Qwen3 等采用。
- iRoPE：问题——长上下文位置外推/全局信息；机制——Llama 4 思路为 3 层 chunked RoPE（chunk 8192）+ 1 层 NoPE 全注意力；本项目只实现层间 3:1 交错 `rope_layer_flags(L,"irope")=[(i+1)%4 != 0]`（4 层 `[True,True,True,False]`，NoPE 层 `use_rope=False`），没有 chunked attention 或与滑动窗口组合；参数/cache 不变；smoke 0.503/0.502，Δtrain +0.008 基本吻合；不能宣称复现 Llama 4 完整 iRoPE。
- GQA/MHA/MQA：GQA 让多个 query 头共享一组 K/V（代码 `n_kv_heads` + `repeat_interleave(n_head//n_kv_heads)`），MQA 只有 1 个 KV 头，MHA 每头独立 K/V；代价主在 K/V 投影参数 `2·d·(H_kv·d_h)·L` 与 KV cache `2·L·H_kv·d_h·dtype_bytes`：MQA/GQA/MHA 参数 180,800 / 188,992 / 205,376，cache 256 / 512 / 1,024 B/token；收益是显存/带宽节省，风险是表达力/质量下降。smoke `mha` 0.489/0.491（Δtrain −0.007）基本吻合且 cache ×2.00 命中；full `mqa` 0.485（+0.000）cache ×0.50 命中（单 seed 不能证明等价）。真实 Llama 3 用 GQA（8 KV 头）。
- sliding window：问题——全注意力随长度二次增长，限制每层可见历史；机制——`build_attn_mask` 在因果上三角外再屏蔽 `j < i-w+1`，保留 `j ∈ [i-w+1, i]`；收益是注意力计算/KV 访问减少；代价是有效感受野受限：`RF = 1 + L·(w−1)`（每层向过去扩展 `w−1`），`L=4,w=3` 得 `RF=9 < code_len=12`，末位看不到要在 12 步前复制的 token；随机基线 `ln(16)=2.773`，实测 2.777/2.772 与之一致；自检扰动 pos54 Δ=0、pos55 Δ=2.0e-4、全注意力 pos54 Δ=7.8e-3。真实 gpt-oss 交替滑窗/全注意力等。
- 结论边界：单 seed、180 步、4 层 64 维字符级 copy 任务、margin 0.15；`基本吻合` 只表示 `|Δ|≤margin`，不是等价证明；参数与 cache 倍数属于精确算术，loss 数值依任务/seed；iRoPE 仅层间交错，不能外推。

**评分**
- 0：至少两个开关的机制/代价说错（如把 QK-Norm 用在输出、认为 MHA 更省 cache、感受野公式错）。
- 1：能描述开关作用，但参数/cache/感受野计算明显错误，或把 `基本吻合` 当架构等价。
- 2：四个开关的机制、数字与取舍基本正确，但某处细节（RoPE 前/后、iRoPE 仅层间、局限）有缺口。
- 3：机制、代码位置、参数/cache/RF 数字全对、解释 smoke 每行与随机基线/扰动实验、明确单 seed 与 iRoPE 简化边界并联系真实模型。

## Q5 · 受控消融设计与官方数字命中的边界

**关键答案要点**
- 公平对照（`micro_ablation.py`）：同一 `BASE_CFG`；每个 arm `torch.manual_seed(args.seed)` 重置初始化；`TinyCorpus(seed=args.seed)` 固定训练数据与 batch 顺序；验证用独立 `TinyCorpus(seed+100_003)` 生成固定 eval batches（`get_eval_batches`）；token 预算固定 `steps×batch_size×seq_len`（smoke 180×16×64=184,320/arm；full 240×16×64=245,760/arm）；同 AdamW（lr=0.005，betas=(0.9,0.95)，wd=0.01）与 warmup+cosine 调度；baseline 自动包含；非 baseline arm 相对 baseline 只改一个开关（叠加项 `irope_qk_norm` 是交互项）；train loss 取最后 `min(10,steps)` 步均值，eval loss 取 eval batches 均值；预注册 `expect`（baseline/similar/higher）+`prediction`，运行前写在 `ARMS`，避免事后解释。
- 判定（`judge`）：`Δ = arm_train_loss − baseline_train_loss`，margin=0.15；`similar`：`|Δ|≤0.15` 基本吻合、`Δ>0.15` 偏乐观、`Δ<−0.15` 偏悲观；`higher`：`Δ≥0.15` 基本吻合、`0<Δ<0.15` 偏乐观、`Δ≤0` 方向错误；`baseline` 显示基线。cache 预测单独校验（`mha` ×2.00、`mqa` ×0.50，1% 容差）。
- 设计题评分核心：假设明确、单变量、固定 seed/数据顺序/token/优化器/eval 流、预注册预测与判定规则、记录 train/eval loss、params、cache、verdict、给出可证伪条件；识别混杂：优化不足（lr 0.003/120 步 qk_norm 1.665 vs lr 0.005/180 步 0.520）、单 seed 噪声、任务/长度特殊（sliding 窗口与 code_len 关系）、margin 掩盖小差异。可加强：多 seed、换 code_len/alphabet/层数、更多 baseline 收敛检查。
- 官方命中 7/7（`compute_hits`）：DeepSeek-V2 MLA `512+64=576`（0.000%，核实的 latent/rope 字段，`CACHE_ELEM_TOL=1e-6` 精确定义匹配）；Llama-3-8B total 8.03 vs 8.00B（0.375%）；Llama-3-70B 70.55 vs 70B（0.789%）；Llama-3-405B 405.85 vs 405B（0.210%）；Mixtral total 46.70 vs 46.70B（0.003%）；Mixtral active 12.88 vs 12.90B（0.166%）；Llama-3-8B KV 128.00 vs 128.00 KiB/token（0.000%，`ANCHOR_TOL=0.01`）。容差：`PARAM_TOL=0.05`（5%）、`CACHE_ELEM_TOL=1e-6`、`ANCHOR_TOL=0.01`（1%）。
- 命中证明了什么：实现了参数/cache 公式与单位、把公式做成了可核对的算术闭环；能抓住漏项（漏 SwiGLU 第三矩阵、漏 embedding/LM head、GQA 用错 `H_kv`、MoE active 漏 shared）这类大错；7/7 中 1 项（576）是核实字段的定义检查，其余 6 项依赖 `approx_fields`（输出带 `*` / `uses_approx=True`）：
  - **不证明** `approx_fields`（层数/头数/维度/vocab/tie）是官方真实配置；5% 容差会吸收近似与官方四舍五入的差异（Llama/70B/405B 0.2%–0.8% 误差即来自此口径）；
  - **不证明** 模型架构质量、训练/推理加速、长上下文效果或缩放规律；命中只校验计数公式；
  - **不证明** 所有模型公式正确：SOURCES 没给数字的条目显示「—」，说明缺少可对账的真值，不是通过验证；MLA 576 是定义性一致而非经验验证；
  - 不能把 7/7 当“所有配置字段都官方核实”或“未命中的模型公式错/性能差”的证据。
  - 加强：核对官方 config（vocab/tie/层数）后区分精确/近似命中、报告每项相对误差与来源、对更多有出处的模型验证、多 seed 与多任务验证消融结论，不把单 seed `|Δ|≤0.15` 说成等价。

**评分**
- 0：设计缺少控制变量/预注册，或把 7/7 命中解释为证明官方配置与架构性能。
- 1：能说出固定 seed/数据/预算，但设计不完整或对命中证明边界（approx/容差/「—」/定义性）认识明显不足。
- 2：能给出基本受控设计、判定规则与命中 7 项列表，但至少缺一个关键边界（approx、容差吸收、未命中模型、单 seed、优化不足）。
- 3：设计完整可证伪（控制变量/预注册/判定/指标/混杂），命中 7 项、容差与来源标记准确，清楚区分“证明算术一致”与“不证明官方配置/性能”，并给出有意义的加强方案。

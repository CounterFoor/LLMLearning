# P5 知识详解 · 前沿开源模型 config 对照与微型消融

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 GQA = Grouped-Query Attention，分组查询注意力；MLA = Multi-head Latent Attention，多头潜在注意力；MoE = Mixture of Experts，混合专家；KV = Key-Value，键-值）。
> 对应任务卡：[`TASK.md`](TASK.md)
> 本项目代码与命令：[`README.md`](README.md)
> 书面练习：[`QUESTIONS.md`](QUESTIONS.md) · 评分细则：[`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)（学习规则：关闭 AI 自动补全，先闭卷写再看参考实现/答案要点）。
> 事实来源：[`../../SOURCES.md`](../../SOURCES.md)（核查日期 2026-12-06）；标「教学近似」的字段不是官方数字。
> 本文讲解本项目涉及的**知识**，不是任务清单；分关、门禁与交付物见任务卡。

## 0. 知识地图

| # | 知识点 | 对应代码 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | config 字段：每个字段管什么 | `configs.py` 的 `fields` / `approx_fields` | 看到 `n_kv_heads`、`d_ff`、`top_k` 能说出它影响参数、cache 还是 FLOPs |
| 2 | 总参数 vs 激活参数 | `estimate.py` 的 `derive_params` | 能手算 dense 与 MoE 的 total/active，解释 shared expert |
| 3 | KV cache：GQA/MHA/MQA 与 MLA | `estimate.py` 的 `kv_cache_bytes_per_token` | 能手算 128 KiB/token 与 576 元素/token/layer |
| 4 | FLOPs/token 与 6ND | `training_flops`、`attention_train_flops_per_token` | 能算 0.1B×20B=1.2e19，解释 MoE 为何用激活参数、长上下文为何 attention 项占主导 |
| 5 | MoE 负载与 all-to-all | `moe_stats` | 能算 `expert_touch%` 与 `2·top_k·d·bytes` 下界 |
| 6 | MLA / iRoPE / QK-Norm / DSA / Gated DeltaNet 混合 | `micro_gpt.py` 四个开关 + `configs.py` 备注 | 能说出每个结构解决什么问题、代价是什么 |
| 7 | 微型消融与感受野 | `MicroGPT`、`TinyCorpus`、`micro_ablation.py` | 能解释 sliding window 为什么学不会 copy-the-code |
| 8 | 缩放实验设计 | `micro_ablation.py` 的公平对照与判定 | 能设计控制变量、固定 token 预算、固定 seed 的对照并判定 |
| 9 | 实测数字与解读 | `selfcheck.py`、`estimate.py`、`micro_ablation.py` | 能复述 7/7 命中与 smoke 表并解释每行 |

## 1. 模型 config 字段：每个字段管什么

一份开源模型的 `config.json` 通常只有几十行，但它决定了三件事：**有多少参数（要存多少显存、训练每 token 多少 FLOPs）**、**推理时 KV cache 多大**、**哪些计算是稀疏的**。

| 字段（configs.py 命名） | 含义 | 主要影响 |
| --- | --- | --- |
| `n_layers`（`L`） | Transformer block 层数 | 参数、KV cache、FLOPs 全部线性增长 |
| `d_model`（`d`） | 残差流宽度 | embedding、attention 投影、MLP、6N 全部按 $d$ 或 $d^2$ 增长 |
| `n_heads`（`H`） | query 头数 | $Q$/$O$ 投影、attention 分数矩阵形状 |
| `n_kv_heads`（`H_kv`） | K/V 头数（MHA 时等于 $H$，MQA 时等于 1） | K/V 投影参数与 KV cache 按 $H_{kv}$ 缩放 |
| `head_dim`（`d_head`） | 每头维度，通常 $H\cdot d_{head}=d$ | attention 缩放 $\sqrt{d_{head}}$、RoPE、cache |
| `d_ff` / `ffn_hidden` | SwiGLU MLP 的隐藏维 | 每层 MLP 参数 $3\cdot d\cdot d_{ff}$ |
| `vocab_size`（`V`） | 词表大小 | embedding 与 LM head 参数（tied 时 $V\cdot d$，untied 时 $2V\cdot d$） |
| `tie_weights` | 输入 embedding 与输出 LM head 是否共享 | 省掉 $V\cdot d$ 参数 |
| `n_experts` | 路由专家数（MoE） | 总参数按专家数增长，激活参数按 `top_k` 增长 |
| `top_k` | 每个 token 激活的路由专家数 | 激活参数、all-to-all 通信量、`expert_touch%` |
| `n_shared_experts` | 所有 token 都会经过的共享专家数 | 同时计入总参数与激活参数 |

**本项目如何区分「核实」与「估算」**：`configs.py` 每条记录拆成两层——

- `fields`：只放 `SOURCES.md` 能给出处的字段（例如 DeepSeek-V2 的 236B/21B、`mla_latent_dim=512`、`mla_rope_dim=64`、`mla_cache_elements=576`；Llama 3 的 `n_heads=32/64/128`、`n_kv_heads=8`、`rope_theta=500000`）。
- `approx_fields`：SOURCES 没逐项列出、但公开 config 常见的字段（层数/`head_dim`/`d_model`/`ffn_hidden`/`vocab_size` 等）。用到它们的派生数字在 `estimate.py` 里标 `*`，并在 `note` 里写明「教学近似，以官方 config 为准」。
- SOURCES 连总数都没给的模型（DeepSeek-V3.2-Exp / V3.2、Qwen3 MoE 的参数量）在表里显示「—」，**不猜**。
- `confidence` 三档：`verified`（SOURCES 明确列出，含论文/报告）、`official`（官方 blog/model card，SOURCES 收录）、`version_sensitive`（DeepSeek-V4，版本更新快，引用前回查）。

**例子**：DeepSeek-V2 的 `mla_cache_elements=576` 是核实事实（arXiv:2405.04434 说 512 latent + 64 解耦 RoPE）；而「60 层、128 头、`d_model` 5120」来自 `month_03_attention_variants` 沿用的教学算术（SOURCES §5），只用来说明「如果按 128 头 MHA 要 3840 KiB/token，MLA 只要 67.5 KiB/token」的量级差，不能写成官方 config。

## 2. 总参数与激活参数

### 为什么需要

稠密（dense）模型每个 token 都经过全部参数，`active = total`；MoE 模型有 `n_experts` 个专家，每个 token 只路由到 `top_k` 个（外加 `n_shared_experts` 个共享专家），所以**总参数**决定显存容量，**激活参数**决定每 token 的计算量（6N）。

### 公式（SwiGLU、无 bias，本项目 `derive_params` 口径）

**每层 attention**（$Q$ 投影 + $K,V$ 投影 + $O$ 投影）：

$$
P_{\text{attn}} = d\,(H d_{head}) + 2\,d\,(H_{kv} d_{head}) + (H d_{head})\,d
$$

**每层稠密 MLP**（SwiGLU，Swish-Gated Linear Unit，Swish 门控线性单元：$W_1, W_3$ 升维 + $W_2$ 降维）：

$$
P_{\text{mlp}} = 3\,d\,d_{ff}
$$

**每层 MoE MLP**（只把 MLP 换成专家池；attention 仍是稠密共享的）：

$$
P_{\text{moe,total}} = (n_{\text{experts}} + n_{\text{shared}})\cdot 3\,d\,d_{ff},\qquad
P_{\text{moe,active}} = (\text{top\_k} + n_{\text{shared}})\cdot 3\,d\,d_{ff}
$$

**embedding + LM head**（每模型一次，不乘层数）：

$$
P_{\text{embed}} = \begin{cases} V\cdot d & \text{tied（共享权重）}\\ 2\,V\cdot d & \text{untied（需要两份矩阵）}\end{cases}
$$

**合计**：

$$
P_{\text{total}} = P_{\text{embed}} + L\,(P_{\text{attn}} + P_{\text{moe,total}}),\qquad
P_{\text{active}} = P_{\text{embed}} + L\,(P_{\text{attn}} + P_{\text{moe,active}})
$$

### 两个手算例子

**Mixtral 8x7B**（`approx_fields`：`L=32, d=4096, H=32, H_kv=8, d_head=128, d_ff=14336, V=32000, untied`；核实：`n_experts=8, top_k=2`，46.7B/12.9B）：

| 项 | 公式 | 数值 |
| --- | --- | --- |
| 每层 attention | $4096\cdot4096 + 2\cdot4096\cdot1024 + 4096\cdot4096$ | 41.94M |
| 每个 expert | $3\cdot4096\cdot14336$ | 176.16M |
| 8 个 expert | $8\times176.16$M | 1409.29M |
| embedding（untied） | $2\cdot32000\cdot4096$ | 262.14M |
| **total** | $262.14\text{M} + 32\times(41.94+1409.29)\text{M}$ | **46.70B**（官方 46.7B，误差 0.003%） |
| **active** | $262.14\text{M} + 32\times(41.94+2\times176.16)\text{M}$ | **12.88B**（官方 12.9B，误差 0.166%） |

注意 active 的 12.88B 仍然包含全部 attention（41.94M×32）和全部 embedding——MoE 省的是**每层没被选中的 expert**，不是 attention。所以「8x7B 约等于 13B」正是 `active ≈ 12.9B` 的来源。

**Llama 3 8B**（`approx_fields`：`L=32, d=4096, H=32, H_kv=8, d_head=128, d_ff=14336, V=128256, untied`）：

- 每层 attention 41.94M + MLP 176.16M = 218.10M；×32 = 6.979B；
- embedding + LM head $2\cdot128256\cdot4096 = 1.051$B；合计 **8.03B**（官方 8B，误差 0.375%）。
- 误差来自官方「8B」是四舍五入后的整数；`estimate.py` 的容差是 5%，专门给这种粗标签留空间。

**DeepSeek-V3**（核实：`total=671B, active=37B, 256 routed + 1 shared, top-8`）：激活比例 $37/671 \approx 5.5\%$；`expert_touch% = (8+1)/256 = 3.52%`。它的 MLA 参数公式（低秩投影）不在 `derive_params` 的教学公式里，所以 `estimate.py` 不对 MLA 模型做参数命中，只做 KV cache 与 6N。

### 常见错误

- 用 `total` 算 MoE 的训练 FLOPs（DeepSeek-V3 会高估 $671/37\approx 18.1\times$）。
- 忘记 embedding/LM head：小模型（如本项目 `micro_gpt`）里 embed 可占一半以上参数；大词表 untied 时 `2·V·d` 往往上十亿。
- SwiGLU 只算 2 个矩阵（漏了 $W_3$），或把 `d_ff` 当成 `4d`（现代模型多取约 $\tfrac{8}{3}d$ 再对齐 8 的倍数）。
- shared expert 只算进 total、漏算进 active（shared 是每个 token 都走的）。

## 3. KV cache：GQA / MHA / MQA 与 MLA

### 为什么需要

自回归生成时，已生成 token 的 K/V 可以缓存起来，每步只算新 token 的 Q/K/V，把每步复杂度从 $O(T^2)$ 降到 $O(T)$；代价是显存：cache 随 `batch × 序列长度 × 层数 × KV 头数 × head_dim × dtype 字节数` 线性增长，长上下文和高并发下会成为主要瓶颈。

### GQA / MHA / MQA 公式

每 token、所有层的 KV cache 字节数：

$$
\text{KV bytes/token} = 2 \cdot L \cdot H_{kv} \cdot d_{head} \cdot b
$$

- $b$ 是每元素字节数：FP16/BF16 为 2，FP8 KV cache 为 1（per-token 减半，SOURCES §3）。
- 系数 2 是 K 和 V 各一份；$H_{kv}$ 是 **KV 头数**，不是 query 头数。
- MHA：$H_{kv}=H$；MQA：$H_{kv}=1$；GQA：$1<H_{kv}<H$，把 query 头分成 $H/H_{kv}$ 组共享一组 K/V。

| 模型（`estimate.py` 输出） | 配置 | KV 元素/token/layer | FP16 KV KiB/token |
| --- | --- | --- | --- |
| Llama-3-8B | 32 层、8 KV 头、`d_head=128` | $2\times8\times128=2048$ | **128.00**（锚点，精确命中） |
| Llama-3-70B | 80 层、8 KV 头 | 2048 | 320.00 |
| Llama-3-405B | 126 层、8 KV 头 | 2048 | 504.00 |
| GLM-4.5 | 92 层、8 KV 头 | 2048 | 368.00 |
| Mixtral 8x7B | 32 层、8 KV 头 | 2048 | 128.00 |
| DeepSeek-V2（MLA） | 60 层、512+64 | **576** | **67.50** |

（Llama 3 / GLM / Mixtral / DeepSeek-V2 的层数属于 `approx_fields`，所以这些派生 KiB 数在 `estimate.py` 里带 `*`；Llama-3-8B 的 128 KiB/token 本身有 month_03 的锚点来源。）

量级感：Llama-3-8B 在 128K 上下文下单条序列的 KV cache $= 128\,\text{KiB}\times131072 = 16\,\text{GiB}$——这还只是 batch=1。把 8 个 KV 头砍到 1（MQA）或者把 K/V 压成 latent（MLA）省的就是这笔显存。

### MLA 公式（DeepSeek-V2）

MLA 不缓存每个头的完整 K/V，而是缓存一个低秩 latent 向量 $c_{KV}$（$d_c=512$）加一份解耦的 RoPE 键（$d_{rope}=64$），推理时再通过吸收进权重矩阵的投影恢复出各头的 K/V。因此每 token 每层的 cache 元素数是：

$$
\text{MLA elements/token/layer} = d_c + d_{rope} = 512 + 64 = 576
$$

对比同规模 128 头 MHA（`approx_fields` 的 128 头 × 128 `d_head`）：每 token 每层 $2\times128\times128 = 32768$ 元素，MLA 小 **56.9×**（3840 KiB/token 对 67.5 KiB/token，按 60 层教学近似）。SOURCES 给出的核实说法是：DeepSeek-V2 的 KV cache 相对 DeepSeek 67B 减少 **93.3%**（arXiv:2405.04434）；576 元素/token/layer 本身也是核实事实。

### 常见错误

- GQA cache 忘了乘 2（只算了 K 或只算了 V）。
- 用 `n_heads` 代替 `n_kv_heads`（Llama-3-8B 会算成 512 KiB/token，差 4 倍）。
- MLA 仍用 $2\cdot H\cdot d_{head}$：MLA 的 cache 是 `d_c + d_rope`，不是头数乘头维。
- 把权重 dtype 当 KV cache dtype：FP8 KV cache 每元素 1 B，`estimate.py --dtype-bytes 1` 可以直接看差异。
- 对混合/线性注意力模型（MiniMax-01、Qwen3-Next、Jamba、Mamba-2）套统一 KV 公式：线性层/SSM 用固定大小状态，不随序列增长；本表对它们留「—」。

## 4. FLOPs/token、6ND 与 attention 项

### 训练 FLOPs：6ND

对参数量 $N$、训练 token 数 $D$ 的稠密模型，前向约 $2ND$（每个参数一次乘加 = 2 FLOPs），反向约 $4ND$（对激活和权重各一次），合计：

$$
\text{FLOPs}_{\text{train}} \approx 6\,N\,D
$$

- **MoE 的 $N$ 必须用激活参数**（例如 DeepSeek-V3 用 37B，得到 $6\times37\text{B}=222$ GFLOPs/token；用 671B 会得到 4.026 TFLOPs/token，高估 18.1×）。
- 例：$N=0.1\text{B}$、$D=20\text{B tokens}$ → $6\times10^8\times2\times10^{10}=1.2\times10^{19}$ FLOPs。按 SOURCES §4 的推导（H100 dense BF16 989 TFLOPS、MFU（Model FLOPs Utilization，模型算力利用率）30–40%）约 8–11 H100 GPU-hours/run。
- Chinchilla 参考约 20.2 tokens/param（70B/1.4T，SOURCES §3）；但 Llama 3 8B 用了 15T tokens（约 1,875/param）——实际配方远高于 Chinchilla，`6ND` 只用来估算力预算，不用来当最优配比。

### 长上下文的 attention 额外项

`6N` 已经包含了 Q/K/V/O 投影的 FLOPs；注意力矩阵 $QK^T$ 与 $AV$ 的 $O(S^2)$ 项另算。每 token 的训练 attention 项（month_06 一阶公式，dense 全注意力）：

$$
\text{attn FLOPs/token} = 12\cdot L\cdot d\cdot S
$$

（$S$ 为序列长度。前向每 token 每层：$QK^T$ 与 $AV$ 各约 $2\cdot S\cdot d$ FLOPs，合计 $4\cdot L\cdot d\cdot S$；训练前向+反向约 ×3 得 $12\cdot L\cdot d\cdot S$，与 `month_06_systems/flops.py` 的约定一致。）

| 模型 | 6N GF/tok | attn GF/tok @4K | attn 占比 @4K | 说明 |
| --- | --- | --- | --- | --- |
| Llama-3-8B | 48.00 | 6.44 | 11.8% | 4K 时 attention 约占一成 |
| Llama-3-70B | 420.00 | 32.21 | 7.1% | 宽度大，6N 增长快于 attn |
| Llama-3-405B | 2430.00 | 101.47 | 4.0% | 同上 |
| DeepSeek-V2（MLA，6N 按 21B 激活） | 126.00 | 15.10* | 10.7% | MoE 激活小，attn 项相对更大 |
| DeepSeek-V3 | 222.00 | 21.49* | 8.8% | 同上 |
| Mixtral 8x7B | 77.40 | 6.44* | 7.7% | |

长上下文会翻转这个比例：Llama-3-8B 在 $S=131072$ 时 `attn/token` $=12\times32\times4096\times131072 \approx 206.2$ GF/tok，而 `6N` 只有 48 GF/tok——**attention 项占 81%**。这就是为什么长上下文时代大家都在做稀疏注意力（DSA 选 top-k=2048，把 $O(L^2)$ 变成 $O(L\cdot k)$）或线性注意力/SSM 混合。

### 常见错误

- 把 `6N` 和 attention 项相加时忘了 `attn% = attn/(6N+attn)`（分母要含 attention 项）。
- MoE 用总参数算 6N。
- 拿 6N 去算 decode 推理：decode 每 token 约 $2N$（单 token 前向），训练才是 $6ND$。
- 把不同精度下的 FLOPs 口径混用（这里都是「乘加=2 FLOPs」的密度口径，不含稀疏硬件加速）。

## 5. MoE 负载：expert_touch% 与 all-to-all 下界

### 公式与代码

- **专家触达率**（本项目教学指标，不是官方指标）：
  $$
  \text{expert\_touch\%} = \frac{\text{top\_k} + n_{\text{shared}}}{n_{\text{experts}}}
  $$
  它只反映专家池的稀疏度（每个 token 会「摸到」百分之几的路由专家），不含 attention 与 embedding 的激活比例。DeepSeek-V3：$(8+1)/256=3.52\%$；Qwen3-Next：$(10+1)/512=2.15\%$；Mixtral：$2/8=25.00\%$；gpt-oss-120b：$4/128=3.12\%$。
- **all-to-all 下界**（一个 MoE 层每 token，dispatch 发到专家 + combine 收回）：
  $$
  \text{bytes/token/layer} = 2\cdot \text{top\_k}\cdot d_{\text{model}}\cdot b
  $$
  DeepSeek-V3：$2\times8\times7168\times2 = 224$ KiB/token/layer（`d_model` 是教学近似，标 `*`）；GLM-4.5：160 KiB；Mixtral：32 KiB。这是**忽略路由不均衡、协议开销、节点间带宽与本地专家比例**的下界，完整分析见 `learning_env/scaffold/month_05_moe/comm_cost.py` 与 SOURCES §3 的 DeepEP / DeepSeek-V3 EP=64 事实。

### 直观理解

MoE 的卖点是「**总参数大（容量大）、激活参数小（算得少）**」：DeepSeek-V3 671B 总参只花 37B 的算力，但每层要把 token 发到不同设备上的专家再收回来——省了 FLOPs，换来显存容量与通信压力；所以 `top_k` 越大算力越贵、通信越多，`n_shared_experts` 让所有 token 都能用一份公共知识、减轻路由不均。

### 常见错误

- 把 `expert_touch%` 当成「激活参数比例」（后者是 `active/total`，如 DeepSeek-V3 5.5%）。
- 把 all-to-all 当成单向：dispatch 与 combine 都要算。
- 用 `n_experts` 算 expert hidden 大小；细粒度专家（DeepSeekMoE 的 routed experts）每个 expert 的 `d_ff` 往往比稠密 MLP 小，总参要按实际 `d_ff` 算。

## 6. 核心架构思想：MLA / iRoPE / QK-Norm / DSA / Gated DeltaNet 混合

### 6.1 MLA（Multi-head Latent Attention，多头潜在注意力）

- **问题**：MHA 的 KV cache 随 $H\cdot d_{head}$ 增长，长上下文+高并发推理放不下。
- **做法**（DeepSeek-V2，arXiv:2405.04434）：把 K/V 联合压到一个低秩 latent 向量 $c_{KV}$（512 维），另留 64 维做解耦 RoPE 键一起缓存；总 cache 只有 $512+64=576$ 元素/token/layer。推理时把上投影吸收进 $W_Q$、$W_O$，不需要显式展开完整 K/V。
- **代价**：投影结构比标准 MHA 复杂，训练/推理框架都要专门实现；小模型上未必划算。
- **数字**：SOURCES 核实「KV cache 相对 DeepSeek 67B 减少 93.3%」；本表按教学近似算出比同规模 MHA 小 56.9×（67.5 vs 3840 KiB/token）。

### 6.2 RoPE、NoPE 与 iRoPE

- **RoPE**（Rotary Position Embedding，旋转位置编码）：对 Q/K 的通道对做旋转，使点积只依赖相对偏移（arXiv:2104.09864）。Llama 3 用 $\theta=500{,}000$，3.1 扩到 128K（SOURCES §2）。
- **NoPE**（No Positional Encoding，无位置编码）层：不往 Q/K 注入位置；靠因果掩码本身仍能「数出」相对位置，且不被训练长度限制。
- **iRoPE**（interleaved Rotary Position Embedding，交错旋转位置编码）：Llama 4 的做法是 **3 层 chunked RoPE（chunk 8192）+ 1 层 NoPE 全注意力**（SOURCES §2，HF blog 2025-04-05）。直觉：局部用 RoPE 的精确相对位置，周期性用 NoPE 全注意力把信息跨 chunk 传出去。
- **本项目建模到哪一步**：`micro_gpt.py` 的 `rope_mode="irope"` 只实现 3:1 的**层间交错**（4 层模型为 `[True, True, True, False]`），RoPE 层仍作用在完整序列上——没有 chunked attention，也没有滑动窗口组合。smoke 结果 `irope` 0.503 对 baseline 0.495（Δ+0.008，基本吻合）：在小模型 + 短序列 copy 任务上，去掉最后一层 RoPE 不改变可学到的信息（前面 3 层仍带相对位置）。

### 6.3 QK-Norm（Query-Key Normalization，查询-键归一化）

- **问题**：attention logits $q\cdot k/\sqrt{d_{head}}$ 随训练增长可能爆炸，softmax 饱和、梯度不稳。SOURCES §2（arXiv:2302.05442）：22B ViT 中出现 attention logits 超过 50,000、约 8B 时训练发散，对 Q/K 做 LayerNorm 后稳定；Gemma 2 用 soft-cap（attention logits 上限 50、最终 logits 上限 30），Gemma 3 改用 QK-Norm；Qwen3 全系 QK-Norm；GLM-4.5 用 GQA 96/8 + QK-Norm。
- **做法**：在点积前对每个头的 Q、K 做归一化（本项目用带可学习权重的逐头 RMSNorm，RMSNorm = Root Mean Square Layer Normalization，均方根层归一化；放在 RoPE 之前）。
- **代价**：每头多两个小的可学习缩放向量（本项目 4 层只多 $4\times2\times16=128$ 个参数）；几乎不改变模型容量，只约束尺度。
- **smoke 结果**：`qk_norm` 0.520 对 baseline 0.495（Δ+0.025，基本吻合）；自检验证把输入放大 100 倍后逐头 RMS 仍 ≈ 1，且梯度有限。

### 6.4 DSA（DeepSeek Sparse Attention，DeepSeek 稀疏注意力）

- **问题**：标准全注意力训练/推理每 token 都要算对全部历史位置的分数，$O(L^2)$ 在长上下文下不可承受。
- **做法**（DeepSeek-V3.2-Exp 技术报告，SOURCES §1）：先用一个轻量 **lightning indexer** 给每个历史 KV token 打分，只选 **top-k = 2048** 个做真正的注意力，复杂度 $O(L^2)\to O(L\cdot k)$；训练分两段：1,000 步 dense warmup + 15,000 步稀疏训练（约 943.7B tokens）。DeepSeek-V3.2 架构与 V3.2-Exp 相同，DSA 是相对 V3.1-Terminus 的唯一架构变化（arXiv:2512.02556）。
- **直觉**：绝大多数历史 token 对当前预测无用，把 $O(L)$ 的全历史注意力压成常数 $k=2048$，上下文越长省得越多；代价是多了一个 indexer 网络与稀疏 kernel。
- **DeepSeek-V4**（版本敏感）：SOURCES 记录公开 docs 显示「滑窗 + CSA + HCA 交错、mHC 多残差流、1M 上下文」，V4-Pro 1.6T/49B、V4-Flash 284B/13B；CSA/HCA/mHC 的公开材料未给出全称，引用前回查 model card。

### 6.5 Gated DeltaNet 混合与线性注意力路线

- **问题**：同样为了打破 $O(L^2)$ 与线性增长的 KV cache，另一条路线是把多数层换成**线性注意力 / 状态空间模型**（SSM，State Space Model，状态空间模型）：每层只维护一个固定大小的状态（不随序列长度增长），每 token 计算量恒定；少数层保留标准 softmax 注意力负责精确的内容检索。
- **Qwen3-Next-80B-A3B**（SOURCES §2，官方 blog 2025-09）：**3:1 Gated DeltaNet / Gated Attention 混合**，48 层；512 experts（10 routed + 1 shared）；262K 原生、YaRN 到 1M；MTP（Multi-Token Prediction，多 token 预测）。DeltaNet 属线性注意力/状态空间类架构（GLOSSARY）。
- **MiniMax-01**（arXiv:2501.08313）：456B/45.9B，32 experts top-2，**7/8 层 lightning linear attention + 1/8 层 softmax**，1M 训练 / 4M 推理。
- **Mamba-2**（arXiv:2405.21060）：SSM 与结构化 masked attention 的对偶，比 Mamba-1 快 2–8×；**Jamba**（arXiv:2403.19887）：1 层 Transformer + 7 层 Mamba 交错，52B/12B，16 experts top-2，256K；**Nemotron-H**（arXiv:2504.03624）：约 92% 层换 Mamba-2、保留约 8% attention，最高 3× 推理加速。
- **代价**：线性层/SSM 的「记忆」是固定容量，精确复制/检索类任务通常需要少量 softmax attention 层兜底；混合比例（3:1、7:1、1:7）本身就是要做消融的超参。

## 7. 微型消融：TinyCorpus 与有效感受野

### 语料：copy the code（离线、确定性、无下载）

`TinyCorpus` 生成规则：先抽 `code_len=12` 个码字（取值 `0..15`，字母表大小 16），之后循环重复，使序列满足

$$
x[t] = x[t - K]\quad (t \ge K=12)
$$

因此从第 $K-1$ 个位置起，预测下一个 token 需要**精确复制 12 步之前的 token**（`y[:, K-1:] == x[:, :T-K+1]`，自检已验证）。为什么用重复循环而不是纯随机序列？因为码字会在序列里反复出现，纯内容匹配有歧义，模型必须结合**相对位置**（RoPE 的强项）与足够长的**感受野**才能稳定定位「12 步之前的那一个」。随机猜的交叉熵基线是 $\ln 16 = 2.773$。

### 有效感受野：为什么 sliding window = 3 必败

窗口 $w$ 的因果滑窗注意力：位置 $i$ 只能看 $j\in[i-w+1, i]$（含自己，共 $w$ 个）。每过一层，可见范围向过去扩展 $w-1$ 个位置，所以 $L$ 层的有效感受野是：

$$
\text{RF} = 1 + L\cdot(w-1)
$$

4 层、$w=3$：$\text{RF}=1+4\times2=9 < 12$。最后一个位置只能看到前 9 个位置，永远看不到它要复制的第 12 个位置之前的信息——即使无限训练也只能接近随机基线 $\ln 16$。实测 `sliding` 的 train/eval loss 是 **2.777 / 2.772**，几乎正好等于 2.773，与理论一致；而全注意力 baseline 是 0.495 / 0.496。自检里进一步做了因果掩码的「扰动实验」：对滑窗模型改位置 54 的 token，最后一位 logits 完全不变（Δ=0）；改位置 55（感受野边缘）才变化（Δ=2.0e-4）；全注意力改位置 54 会变化（Δ=7.8e-3）。

### 四个开关的模型改动

- `n_kv_heads`：`c_attn` 输出 $d + 2\cdot H_{kv}\cdot d_{head}$；K/V 用 `repeat_interleave(n_head // n_kv_heads)` 广播到各 query 组。`micro_gpt` 默认 `n_head=4, n_kv_heads=2`（GQA）；`mha` 设 4、`mqa` 设 1。cache 字节 512 / 1024 / 256 B/tok（fp16）。
- `qk_norm`：`QKNorm(head_dim)` 对 Q/K 最后一维逐头 RMSNorm（带可学习权重）后进 RoPE。
- `rope_mode="irope"`：`rope_layer_flags(L, "irope") = [(i+1)%4 != 0]`，4 层为 `[True, True, True, False]`；NoPE 层的 `CausalSelfAttention.use_rope=False`。
- `sliding_window=w`：`build_attn_mask` 在因果上三角之外，再把 $j<i-w+1$ 的严格下三角屏蔽。

### 默认微型 GPT 的参数量（自检锚点 188,992）

`MicroConfig()`：`vocab=64, L=4, H=4, H_kv=2, d=64, block=64`，`head_dim=16`，SwiGLU 隐藏维 $\lfloor 8\cdot64/3\rfloor=170$ 向上对齐到 8 的倍数 176：

| 项 | 公式 | 参数 |
| --- | --- | --- |
| token embedding（tied） | $64\times64$ | 4,096 |
| 每层 LN | $2\times64$ | 128 |
| 每层 attention | $64\cdot(64+2\cdot32)+64\cdot64$ | 12,288 |
| 每层 MLP（SwiGLU） | $3\times64\times176$ | 33,792 |
| 每层合计 | | 46,208 |
| 4 层 + embed + final LN | $4\times46{,}208+4{,}096+64$ | **188,992** |

对比 `n_kv_heads` 变体：MQA 180,800、GQA 188,992、MHA 205,376（差在 K/V 投影：$2\cdot d\cdot (H_{kv} d_{head})\times L$）。

## 8. 缩放实验设计：控制变量、固定 token 预算、seed

### 为什么小模型消融也算数

大规模预训练消融（SOURCES §4）动辄数百到数万 GPU-hours：0.1B/20B tokens 约 $1.2\times10^{19}$ FLOPs，H100 30–40% MFU 约 8–11 GPUh/run；DCLM 的 400M/8.2B tokens 锚点约 26 H100-hours/run。本项目的 19 万参数模型在 CPU 上 1 分钟跑 5 个 arm，只用来建立**实验设计**与**机制直觉**的闭环，不能替代规模实验的结论。

### 控制变量清单（`micro_ablation.py` 已强制）

| 变量 | 做法 | 为什么 |
| --- | --- | --- |
| 初始化 seed | 每 arm `torch.manual_seed(seed)`，默认 0 | 初始权重分布一致 |
| 数据顺序 | 每 arm 新建 `TinyCorpus(seed=seed)`，按相同顺序取 batch | 消除数据差异 |
| token 预算 | 同 `steps × batch_size × seq_len`（smoke：$180\times16\times64=184{,}320$ tokens） | 比较「同等计算量下谁更好」而不是「谁跑得久」 |
| 优化器与调度 | 同为 AdamW（$\beta=(0.9,0.95)$、wd 0.01）、warmup + cosine、梯度裁剪 1.0、同 lr 0.005 | 差异归因给结构开关 |
| 验证集 | 独立 RNG 流 `TinyCorpus(seed + 100_003)` 生成的固定 eval batches，评估不扰动训练顺序 | 防止验证集泄漏进训练流、保证各 arm 同一把尺子 |
| 单变量 | 每个非 baseline arm 相对 `baseline` 只改一个开关（`irope_qk_norm` 是故意叠加的交互项，不在 smoke 默认里） | 可归因 |
| 预注册预测 | 每个 arm 先写 `expect`（`baseline`/`similar`/`higher`）与一句话 `prediction`，运行后按固定规则判 `基本吻合/偏乐观/偏悲观/方向错误` | 防止事后讲故事 |
| 判定 margin | 默认 0.15；$|\Delta|\le$ margin 只说「基本吻合」，不宣称等价 | 单 seed 小模型的噪声不可忽略 |

### 判定规则

相对 baseline 的 train loss 差 $\Delta = \text{loss}_{\text{arm}} - \text{loss}_{\text{baseline}}$（取最后 10 步均值）：

- `expect="similar"`：$|\Delta|\le 0.15$ → 基本吻合；$\Delta>0.15$ → 偏乐观；$\Delta<-0.15$ → 偏悲观。
- `expect="higher"`：$\Delta\ge 0.15$ → 基本吻合；$0<\Delta<0.15$ → 偏乐观；$\Delta\le 0$ → 方向错误。
- `baseline` 自身不判定（显示「基线」）。
- cache 类预测单独校验：`mha` 预期 cache 是 GQA 的 ×2.00，实测 1024/512 = ×2.00 命中；`mqa` 预期 ×0.50。

### 想要更强结论时怎么做

1. 多 seed 重复（`--seed 0/1/2`），报告均值与极差；若两个 arm 的差落在 seed 波动内，不说谁更好。
2. 换语料参数（`--code-len`、`--alphabet`、`--seq-len`）验证结论不依赖某个特定设置。
3. 更大步数/更小 lr 排除「没训够」：本机实测 lr 0.003、120 步时 `qk_norm` 还停在 1.665（看似偏乐观），把 lr 调到 0.005、步数到 180 后变为 0.520（基本吻合）——**优化不足会伪装成架构劣势**。
4. 记录每个结论的边界：本消融只覆盖字符级 copy 任务、4 层 64 维、fp32 CPU；不能直接外推到 100B 级预训练。

## 9. 本机实测数字与解读（Windows CPU，Python 3.13.17，torch 2.15.0+cpu）

### `python estimate.py` 命中表：官方数字命中 7/7

| 模型 | 指标 | 派生值 | 官方值 | 误差 | 数据来源 |
| --- | --- | --- | --- | --- | --- |
| deepseek-v2 | MLA 元素/token/layer | 576.00 | 576.00 | 0.000% | SOURCES 核实（512+64） |
| llama-3-8b | 总参数 | 8.03B | 8.00B | 0.375% | 教学近似字段 |
| llama-3-70b | 总参数 | 70.55B | 70.00B | 0.789% | 教学近似字段 |
| llama-3-405b | 总参数 | 405.85B | 405.00B | 0.210% | 教学近似字段 |
| mixtral-8x7b | 总参数 | 46.70B | 46.70B | 0.003% | 教学近似字段 |
| mixtral-8x7b | 激活参数 | 12.88B | 12.90B | 0.166% | 教学近似字段 |
| llama-3-8b | KV cache | 128.00 KiB | 128.00 KiB | 0.000% | 锚点（month_03）：教学近似字段 |

（Llama 3 三个规模的计算值略高于官方四舍五入值，因为 `vocab=128256` untied 的 embedding + LM head 占 1.05B，且官方「8B/70B/405B」是取整后的标签。）

关键派生数字：KV KiB/token @FP16——DeepSeek-V2 67.50\*、DeepSeek-V3 68.62\*、Llama-3-8B 128.00\*、Llama-3-70B 320.00\*、Llama-3-405B 504.00\*、Kimi K2 68.62\*、GLM-4.5 368.00\*、Mixtral 128.00\*；6N GF/token——DeepSeek-V2 126、DeepSeek-V3 222、Llama-3-8B 48、70B 420、405B 2430、Qwen3-Next 18、Kimi K2 192、GLM-4.5 192、MiniMax-01 275.4、Mixtral 77.4、Jamba 72。

### `python micro_ablation.py --preset smoke`（seed=0，180 步，batch 16，seq 64，lr 0.005，5 arms，约 62 s CPU）

| arm | 改动 | train_loss | eval_loss | Δ train | params | cache B/tok | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 无（GQA 4q/2kv, all-RoPE, 无 QK-Norm, 全注意力） | 0.495 | 0.496 | 0.000 | 188,992 | 512 | 基线 |
| qk_norm | `qk_norm=True` | 0.520 | 0.518 | +0.025 | 189,120 | 512 | 基本吻合 |
| irope | `rope_mode="irope"`（层 4 为 NoPE） | 0.503 | 0.502 | +0.008 | 188,992 | 512 | 基本吻合 |
| mha | `n_kv_heads=4` | 0.489 | 0.491 | −0.007 | 205,376 | 1,024 | 基本吻合；cache ×2.00 命中 |
| sliding | `sliding_window=3` | 2.777 | 2.772 | +2.281 | 188,992 | 512 | 基本吻合（Δ≥0.15） |

解读：随机基线 $\ln 16=2.773$。baseline 学回了 copy-the-code（0.495 远低于 2.773 但未到 0，说明 180 步只是部分学会）；`qk_norm`、`irope`、`mha` 与 baseline 差距都在 margin 0.15 内——**「约束尺度/换位置编码/loss 不变」符合预测，但单 seed 不能证明完全等价**；`mha` 的代价不在 loss 而在 cache 翻倍（1,024 vs 512 B/tok，对应真实模型里 MHA 的推理显存劣势）；`sliding` 到随机基线，与感受野计算 $1+4\cdot2=9<12$ 完全一致。

## 10. 常见错误清单

- 把 `approx_fields` 当官方数字引用；SOURCES 没给的字段不留「—」反而硬凑。
- 用 total 参数算 MoE 的 6N；或者算 active 时漏掉 shared expert / 把 attention 也当成稀疏。
- 参数公式漏掉 embedding/LM head、漏 SwiGLU 第三个矩阵、`tie_weights` 方向搞反。
- GQA cache 忘了 ×2 或用 `n_heads` 代替 `n_kv_heads`；MLA 用 `2·H·d_head` 而不是 `d_c+d_rope`。
- KV cache dtype 与权重 dtype 混淆；FP8 KV cache 忘了每元素 1 B。
- 只把 attention 的 $O(S^2)$ 项放在「训练总 FLOPs」之外忘了加上；或者忘了长上下文下它占比会超过 6N。
- 拿不同词表/不同语料的 loss 比较；本项目消融的 baseline 是 $\ln(16)=2.773$，只能同 corpus 内比。
- 消融不公平：arm 之间换 seed、换数据顺序、换步数/批大小，或验证集每次重抽。
- 单 seed 的 0.01 级差异当结论；没有多 seed 重复就说「A 优于 B」。
- `sliding_window` 保留范围算错（应为 $j\in[i-w+1,i]$，$w=3$ 含自己共 3 个）；感受野误算成 $L\cdot w$。
- 把 iRoPE 当成完整 Llama 4 iRoPE（本项目没有 chunked attention，chunk 8192 未建模）。
- 优化不足误判为架构劣势（lr/steps 不够时 `qk_norm` 会显得明显更差；先确认 baseline 已充分学会）。
- MPS 上用 float64、CUDA-only API 或 `torch.compile`。

## 11. 自检

> 以下自检与 [`QUESTIONS.md`](QUESTIONS.md) 的 5 道书面题对应：先关闭 AI 自动补全、闭卷作答并落盘 `workspace/projects/p5_frontier_config_lab/writeup.md`，再对照参考实现与 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 的 0–3 分档自评。

- [ ] 写出任意一个 config 的字段表：`n_layers / n_heads / n_kv_heads / head_dim / d_ff / vocab / tie_weights / n_experts / top_k / n_shared_experts` 各影响参数、cache 还是 FLOPs。
- [ ] 闭卷写出 `P_attn`、`P_mlp`、`P_moe_total`、`P_moe_active`、`P_embed`，并手算 Mixtral 46.70B / 12.88B。
- [ ] 写出 GQA/MHA/MQA 与 MLA 的 KV cache 公式，手算 Llama-3-8B 128 KiB/token、DeepSeek-V2 576 元素/token/layer（67.5 KiB/token）。
- [ ] 写出 6ND 与 attention 项 `12·L·d·S`，算出 0.1B×20B=1.2e19；说明 DeepSeek-V3 为什么用 37B 而不是 671B。
- [ ] 写出 `expert_touch%` 与 all-to-all 下界公式，算 DeepSeek-V3 的 3.52% 与 224 KiB/token/layer；说出它的假设与局限。
- [ ] 用三句话分别说清 MLA、iRoPE、QK-Norm、DSA、Gated DeltaNet 混合解决什么问题、代价是什么。
- [ ] 计算 4 层、窗口 3 的滑动窗感受野（9），并解释为什么 copy-the-code（`code_len=12`）学不会、loss 落在随机基线 2.773。
- [ ] 说出本项目消融的 5 个控制变量（seed、数据顺序、token 预算、优化器/调度、验证集 RNG 流）与判定规则。
- [ ] 跑通 `selfcheck.py`（16/16）、`estimate.py`（7/7）、`micro_ablation.py --preset smoke`，并解释 smoke 表中每一行。
- [ ] 写 1 页「前沿架构选型」笔记，明确区分 SOURCES 核实数字、教学近似与版本敏感字段。

## 12. 延伸

- Month 03：注意力变体、RoPE、KV cache、MLA 见 [`../../scaffold/month_03_attention_variants/KNOWLEDGE.md`](../../scaffold/month_03_attention_variants/KNOWLEDGE.md)（或同目录 `README.md`）。
- Month 05：MoE 通信代价见 [`../../scaffold/month_05_moe/comm_cost.py`](../../scaffold/month_05_moe/comm_cost.py)。
- Month 06：显存与 FLOPs 估算见 [`../../scaffold/month_06_systems/README.md`](../../scaffold/month_06_systems/README.md)。
- Month 08：预训练骨架（RMSNorm + SwiGLU + RoPE + GQA）见 [`../../scaffold/month_08_pretrain_ablation/README.md`](../../scaffold/month_08_pretrain_ablation/README.md)。
- 兄弟项目：P1 [`../p1_attention_variants_gpt/`](../p1_attention_variants_gpt/)、P3 [`../p3_tiny_moe/`](../p3_tiny_moe/)。
- 事实与来源：[`../../SOURCES.md`](../../SOURCES.md) §1–§5。

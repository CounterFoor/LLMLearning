# P3 知识详解 · 微型 MoE-GPT：路由、共享专家、aux-loss-free

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MoE = Mixture of Experts，混合专家；FFN = Feed-Forward Network，前馈网络；aux = auxiliary，辅助；EP = Expert Parallelism，专家并行）。
> 对应任务卡：[`TASK.md`](TASK.md) · 配套代码与命令：[`README.md`](README.md)
> 书面练习：[`QUESTIONS.md`](QUESTIONS.md) · 评分细则：[`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)（学习规则：关闭 AI 自动补全，先闭卷写再看参考实现/答案要点）。
> 本文讲解本项目涉及的**知识**，不是任务清单；实现步骤与门禁见任务卡。
> 与 Month 05 脚手架的关系：[`../../scaffold/month_05_moe/KNOWLEDGE.md`](../../scaffold/month_05_moe/KNOWLEDGE.md) 用纯 NumPy 讲机制；本文讲同一套机制在可训练 tiny MoE 语言模型里的落地与差异（第 10 节逐项对照）。

## 0. 知识地图

| # | 知识点 | 对应代码 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | MoE FFN：把 FFN（Feed-Forward Network，前馈网络）换成 E 个专家 | `model.py: MoEFFN` | 能写出形状链与单专家参数量 |
| 2 | top-k gate 与归一化 | `model.py: route_topk` | 能说清 selection 与 gate 权重是两步，bias 不污染 gate |
| 3 | 总参数 vs 激活参数 | `model.py: parameter_report` | 能算 smoke 的 202,560 / 137,024（67.6%） |
| 4 | aux load-balance loss（Switch `f_i` / `P_i`） | `MoEFFN.forward` | 能写公式、知道均匀 ≈ 1.0、`f_i` 用 top-1 |
| 5 | aux-loss-free bias | `aux_loss_free_bias_update` | 能解释 selection-only、方向、buffer、无梯度 |
| 6 | 细粒度专家 + shared expert | `MoEFFN.shared`、`--shared` | 能说出 DeepSeekMoE 动机与参数增量 |
| 7 | 专家利用率 / 熵 / 不均衡因子 | `usage_metrics` | 能诊断“是否坍缩”并设计阈值与干预 |
| 8 | EP（Expert Parallelism，专家并行）all-to-all 估算 | `analysis.py` | 能手算 dispatch+combine 字节与时间 |
| 9 | 训练对照：`none` vs `aux` vs `bias` | `train.py` | 能解释实测差异与权衡 |

## 1. MoE FFN：从 dense FFN 到稀疏专家

**Dense FFN**（P3 的 `DenseFFN`，GPT 风格、无 bias）：

$$
\operatorname{FFN}(x) = W_2\,\operatorname{GELU}(W_1 x),\qquad
W_1\in\mathbb{R}^{d_{\text{ff}}\times d_{\text{model}}},\;
W_2\in\mathbb{R}^{d_{\text{model}}\times d_{\text{ff}}}
$$

单个 FFN 的参数量是 `2 * d_model * d_ff`。MoE（Mixture of Experts，混合专家）把 Block 里这**一个** FFN 换成“一个 router + E 个 routed experts（每个都是更小的 FFN）+ 可选 shared experts”：

$$
\begin{aligned}
h &= \operatorname{LN}_2(x)\in\mathbb{R}^{N\times C}\quad (N=B\cdot T)\\
z &= h W_g \in\mathbb{R}^{N\times E},\qquad p=\operatorname{softmax}(z)\\
\text{idx} &= \operatorname{topk}(p + b,\; k),\qquad
g_j = \frac{p_{\text{idx}_j}}{\sum_{j'=1}^{k} p_{\text{idx}_{j'}}}\\
y &= \sum_{j=1}^{k} g_j\, \operatorname{Expert}_{\text{idx}_j}(h) + \sum_{s=1}^{S}\operatorname{Shared}_s(h)\\
x' &= x + y
\end{aligned}
$$

形状链（smoke：`B=16, T=48, C=64, E=4, k=2, shared=1`）：

| 张量 | 形状 | 说明 |
| --- | --- | --- |
| `x` | `(16, 48, 64)` | Block 输入 |
| `flat` | `(768, 64)` | 合并 batch 与序列维，N=768 token |
| `router_logits = gate(flat)` | `(768, 4)` | `gate` 是 `nn.Linear(64, 4, bias=False)` |
| `probs` | `(768, 4)` | 对全部 E 个专家 softmax |
| `indices` | `(768, 2)` | `topk(probs + routing_bias, k=2)`，每行 2 个不同专家 |
| `gates` | `(768, 2)` | 从 `probs` gather 选中项，再按行归一化（每行和 = 1） |
| 每专家输入 `flat[token_ids]` | `(m_e, 64)` | `Σ_e m_e = N·k = 1536` |
| 输出 `out` | `(16, 48, 64)` | 加权 `index_add` 回原位置，再加 shared expert 输出 |

**实现要点（见 `MoEFFN.forward`）**：

- 只把每个 token 送去它选中的 k 个专家（`torch.where(idx == e)` + `index_add`），而不是把所有 token 送入所有专家再乘 mask——稀疏激活是 MoE 省 FLOPs（Floating Point Operations，浮点运算次数）的来源。真实系统用 grouped GEMM / 融合 kernel 做同一件事；tiny 模型在 Python 里按专家循环，清晰优先。
- 没有 capacity factor 与 token drop：P3 不限制每专家 token 数，也没有“超容量 token 被丢弃”。capacity factor 属于 Month 05 的机制内容，可在练习里自行加。
- smoke 每层 FFN 参数：单专家 `2 × 64 × 128 = 16,384`；4 个 routed experts 共 `65,536`；shared expert `16,384`；router `64 × 4 = 256`。两层合计 `2 × (65,536 + 16,384 + 256) = 164,352`。

## 2. top-k gate 与归一化

**两种常见约定**（都合法，但必须全链路一致）：

1. 对全部 E 个专家 softmax，取 top-k 后用选中项的概率重新归一化（P3、Month 05 `moe.py` 都用这种）；
2. 先选 top-k logits，再只在 k 个 logits 上做 softmax。

两者在 k=1 时都退化为 gate 权重 = 1.0；k>1 时数值不同，不要拿 A 实现的数值对账 B 实现。

**P3 的 two-step 语义（`route_topk`）**：

```python
selection = probs if bias is None else probs + bias   # 只决定“选谁”
_, indices = torch.topk(selection, k=top_k, dim=-1, largest=True, sorted=True)
gates = torch.gather(probs, dim=-1, index=indices)    # 混权取自未加 bias 的 probs
gates = gates / gates.sum(dim=-1, keepdim=True).clamp_min(1e-9)
```

例子（`selfcheck.py` 的 `test_top_k_gate_and_selection`）：`probs = [0.5, 0.3, 0.15, 0.05]`，`bias = [0, 0, 0, 0.6]`，`top_k=2`：

- `probs + bias = [0.5, 0.3, 0.15, 0.65]` → 选中专家 `3` 与 `0`（`indices = [3, 0]`）；
- gate 权重来自 `probs`：`[p_3, p_0] = [0.05, 0.5]`，归一化后 `[0.05/0.55, 0.5/0.55] = [0.0909, 0.9091]`。

**为什么 gate 必须重归一化**：不归一化时输出尺度随 k（及选中概率之和）变化，换 `top_k` 或训练中 probs 整体变尖锐都会改变残差支路幅度，是任务卡点名的常见 bug。**为什么 bias 不进 gate**：bias 只用来纠偏“谁被选中”；如果加进 softmax 的 logits，它会同时改变 gate 权重、进而改变模型输出本身，不再是纯粹的负载均衡控制器。这一点和 Month 05 玩具版不同（第 10 节）。

**常见错误**：`top_k > n_experts` 或 `top_k < 1`（`route_topk` / `MoEGPTConfig.validate` 抛 `ValueError`）；把 `bias` 加在 `probs` 上之后又拿加过的值当 gate；误以为 `topk` 返回的 `indices` 顺序是专家编号（它是按分数降序的槽位，`gates[n, slot]` 对应 `indices[n, slot]`）。

## 3. 总参数 vs 激活参数

**定义**（`parameter_report`）：

$$
N_{\text{total}} = \text{所有参数（含全部 routed experts）}
$$

$$
N_{\text{active}} = N_{\text{total}} - \sum_{\text{MoE 层}} (E - k)\cdot N_{\text{expert}}
$$

即每个 token 每层只经过 top-k 个 routed experts；shared expert、router、attention、embedding、LayerNorm 都是每个 token 都经过（active）。当 `tie_weights=True` 时 `lm_head.weight` 就是 `tok_emb.weight`，`named_parameters()` 去重后只计一次。

**smoke 实测拆解**（`n_layer=2, n_head=4, n_embd=64, block_size=48, d_ff=128, E=4, k=2, shared=1, vocab=27`）：

| 组成 | 公式 | 参数 |
| --- | --- | --- |
| embedding（`tok_emb` + `pos_emb`，`lm_head` 绑定） | `27×64 + 48×64` | 4,800 |
| attention（每层 `qkv` 3 个 + `proj` 1 个 `64×64`） | `2 × 4 × 64 × 64` | 32,768 |
| LayerNorm（每 block 2 个 + `ln_f`，各 weight+bias） | `5 × 2 × 64` | 640 |
| router（每层 `64×4`） | `2 × 256` | 512 |
| routed experts 总数 | `2 × 4 × 16,384` | 131,072 |
| 其中 active（top-2） | `2 × 2 × 16,384` | 65,536 |
| shared expert（每层 1 个） | `2 × 1 × 16,384` | 32,768 |
| **total** | 上列求和 | **202,560** |
| **active** | `202,560 - 2×2×16,384` | **137,024（67.6%）** |

`mac` 预设（`n_layer=4, n_embd=128, block_size=96, d_ff=256, E=8, k=2, shared=1, vocab=27`）：单专家 `2×128×256 = 65,536`；`total = 2,643,584`，`active = 1,070,720`（40.5%），即 `4 × 3 × 65,536` 个 routed expert 参数里有 `4 × 2 × 65,536` 被算作 active。

**为什么区分两者**：

- **显存/存储按 total 算**：所有权重、梯度、AdamW（Adam with decoupled Weight decay，解耦权重衰减的 Adam）两个动量都在设备上；
- **FLOPs 按 active 算**：一阶估算 `FLOPs ≈ 6 · N_active · N_tokens`（系数 6 = forward 2ND + backward 4ND；未含注意力长上下文项）；
- **激活占比 = active / total**：`analysis.py` 用 `SOURCES.md` 的总/激活直接相除，得到 DeepSeek-V3 5.51%（18.1×）、Kimi K2 3.20%（31.2×）、GLM-4.5 9.01%（11.1×）、Mixtral 8x7B 27.62%（3.6×）等。

**和 dense 对照**（`--compare-dense`）：要让 dense FFN 的激活参数量与 MoE 的“top-k routed + shared”对齐，取 `dense_d_ff = d_ff × (top_k + shared_experts)`。smoke：`128 × (2 + 1) = 384`，dense `total = active = 136,512`，val CE 0.7500（5.74 s）；MoE `total = 202,560 / active = 137,024`，val CE 0.6873（12.02 s）。MoE 多出来的是“没被激活的 routed experts”（65,536 个 inactive 参数）——这正是用显存换 specialization 的账。

**常见错误**：把 `lm_head` 重复计数；忘记 router/shared 计入 active；把 `d_ff` 当成整个 MoE 层的 FFN 宽度（它是**单个专家**的宽度）；拿总参数算 FLOPs 或拿激活参数估显存。

## 4. aux load-balance loss（Switch `f_i` / `P_i`）

**为什么需要**：路由是“富者愈富”的反馈系统。某专家早期略受偏好 → 拿到更多 token → 梯度更新更多 → 更容易被选中，最终少数专家过载、其余闲置（专家坍缩）。并行时最热专家成为 straggler，并让固定容量的通信/显存预算失衡。

**Switch Transformer 式 aux loss**（`MoEFFN.forward`）：

$$
f_i = \frac{1}{N}\sum_{t=1}^{N}\mathbf{1}\!\left[\text{token }t\text{ 的 top-1 专家}=i\right],
\qquad
P_i = \frac{1}{N}\sum_{t=1}^{N} p_i(t)
$$

$$
L_{\text{aux}} = E\sum_{i=1}^{E} f_i P_i,
\qquad
L = L_{\text{CE}} + \alpha\,L_{\text{aux}}
$$

- **均匀时 = 1.0**：`f_i = P_i = 1/E` → `E · E · (1/E)(1/E) = 1`；单个热专家把值推向 `E`（`selfcheck.py` 用均匀 router 验证 `≈ 1.0`，用偏斜 router 验证 `> 1.5`）。
- **`f_i` 用 top-1 assignment**：这是 Switch 的定义，也是 Month 05 `aux_load_balance_loss` 的定义（Month 05 门禁专门点名“aux loss 用 top-k 全部 assignment 算 `f_i`，定义不一致”是失败模式）。`f_i` 是硬计数（不直接可导），`P_i` 是平均路由概率（可导）；乘积的梯度经 `P_i` 压低过载专家的概率。
- **多层怎么合**：P3 每个 MoE 层各算一个 `L_aux`，`TinyMoEGPT.forward` 取**各 MoE 层平均**作为 `stats["aux_loss"]`，`loss = CE + aux_coef * mean_aux`（均匀 ≈ 1.0）。smoke 默认 `aux_coef = 0.10`（**仅 `--balance aux` 时非 0**；Code 里 `--balance none/bias` 强制 `aux_loss_coef = 0`，不计 aux 梯度）。
- **实测**：`--balance aux` 时 step 0 `ce=3.3348, aux=1.014, total=3.4362`（`3.3348 + 0.10×1.014`）；300 步后 `mean aux loss = 1.0047`，imbalance 1.079x（none 为 1.181x），但 val CE 0.7364 高于 none 的 0.6981。
- **代价（gradient conflict）**：`α L_aux` 与 `L_CE` 共享 router 的梯度。当语言建模希望偏向某些专家、而 aux 项要求均匀时，两者互相拉扯——P3 实测里 aux 确实更均衡但 val CE 略差（单 seed、300 步的观察，不是普遍定律）。aux-loss-free 就是为了去掉这种拉扯。

**实现注意**：`MoEFFN.forward` 里 `f_hard` 与 `counts` 用 CPU `bincount` 计算（MPS 兼容），再 `.to(p_mean.device)` 参与 `aux_loss` 的可导计算；`counts` 是整数诊断量，`f_hard` 由 `top1 = idx[:, 0]` 算出（不是全部 top-k）。

## 5. aux-loss-free bias（selection-only）

**核心思想**（arXiv:2408.15664；DeepSeek-V3 采用）：不加损失项，而是给每个专家一个**非梯度**的偏置 `b_i`，加到路由分数上；每次参数更新后按该步专家负载做符号更新，使“分流”由反馈环完成，而不是由损失梯度完成。

**P3 的精确语义**（`route_topk` + `MoEFFN.update_routing_bias`）：

$$
\text{selection} = p + b,\qquad
\text{idx} = \operatorname{topk}(\text{selection}, k),\qquad
g_j = \frac{p_{\text{idx}_j}}{\sum_{j'} p_{\text{idx}_{j'}}}
$$

$$
b_i \leftarrow
\begin{cases}
b_i - \gamma, & c_i > \bar{c}\quad(\text{过载})\\
b_i + \gamma, & c_i < \bar{c}\quad(\text{欠载})\\
b_i, & c_i = \bar{c}
\end{cases}
\qquad \bar{c} = \frac{1}{E}\sum_j c_j
$$

- **方向**：`b` 加在 selection 分数上，想**减少**某专家被选中的次数，就得**降低**它的 `b`。所以过载专家 `b -= γ`；欠载专家 `b += γ`。方向反了会形成正反馈（热者更热），迅速坍缩。
- **只影响选择，不影响混权**：`gates` 取自未加 `b` 的 `probs`。因此 `b` 改变“哪些专家工作”，不直接改变“专家输出的加权比例”。
- **buffer，不是参数**：`self.register_buffer("routing_bias", torch.zeros(n_experts))`；不在 `named_parameters()` 里、`requires_grad=False`、不进优化器；更新在 `@torch.no_grad()` 的 `update_routing_bias` 里，且 `train.py` 在 `optimizer.step()` **之后**用本步 `stats["counts"]` 调用 `model.update_routing_bias`。
- **每步每层独立**：`counts` 是每层 `(N,k)` 索引的 `bincount`（和 = `N·k`），各 MoE 层各自维护自己的 `routing_bias`。无衰减、无裁剪；`gamma` 默认 0.01。300 步 smoke-bias 的最终 bias（两层）为 `[[0.1, 0.1, 0.05, -0.01], [0.1, 0.05, 0.12, 0.01]]`（都是 γ=0.01 的整数倍：outcome 反映累计过载/欠载次数差）。
- **和论文的关系（诚实标注简化）**：DeepSeek-V3 / arXiv:2408.15664 在路由亲和度分数（如 sigmoid 亲和度）上加 bias 做选择；P3 为与 Month 05 `moe.py` 的 softmax 概率口径一致，用 `probs + b` 做 selection，且不实现论文里完整的 sigmoid affinity/序列级实现。它保留了“bias 只进选择、不进混权；过载降、欠载升；无梯度”这三个关键机制。
- **selfcheck 里的隔离验证**（`test_bias_balances_skewed_router`）：把 4 个专家的 gate 权重行设成 `[0.05, 0.04, -0.05, -0.04]`（正均值输入下专家 0/1 一开始赢下全部 top-2），初始 imbalance 约 2.0x；只跑 600 次 `update_routing_bias(counts, gamma=0.002)`（不训练任何权重），imbalance 降到约 1.06x、norm entropy 上升。这个玩具把“反馈控制”从语言建模学习里隔离出来。
- **和 aux loss 对比**：aux loss 通过**梯度**改 router 权重（`P_i` 路径），与主任务抢梯度；aux-loss-free 通过**非梯度反馈**改选择分数，主损失保持纯粹。列一张表：

| 维度 | `--balance aux` | `--balance bias` |
| --- | --- | --- |
| 作用位置 | router 概率 `P_i`（经 loss 梯度） | 选择分数 `probs + b`（非梯度） |
| 是否改 loss | 是：`CE + α·mean(L_aux)` | 否：`loss = CE` |
| 是否改 gate 权重 | 间接会（router 参数收到额外梯度） | 不直接；`gates` 仍来自未加 bias 的 `probs` |
| 状态 | 无额外状态 | 每专家 `routing_bias` buffer |
| 超参 | `--aux_coef`（默认 0.10） | `--gamma`（默认 0.01） |
| 实测（smoke 300 步） | imbalance 1.079x，val CE 0.7364 | imbalance 1.008x，val CE 0.6873 |

## 6. 细粒度专家 + shared expert

**DeepSeekMoE**（arXiv:2401.06066，见 `SOURCES.md`）：细粒度专家（把每个专家切小、增加专家总数 E，使专家更专门化）+ shared expert（每个 token 都经过、不参与路由，用来吸收通用知识、减少 routed experts 之间的冗余）；16B 模型约 40% 算力匹配 LLaMA2 7B。

**P3 对应**：

- `--n_experts E` 控制专家数，`--d_ff`（预设里固定）是**单专家**宽度；细粒度 = 在同样 active FFN 宽度下用更多、更窄的专家。
- `--shared 1`（默认）给每层加 1 个 `DenseFFN`，对全部 token 直接相加，不经过 router、不参与 all-to-all（EP 里通常每 rank 放一份或本地计算）。`--shared 0` 可关闭。
- 参数量：shared expert 同时增加 total 与 active。`selfcheck.py` 的 `test_shared_expert_adds_params` 验证 smoke 形状下加 1 个 shared 恰好增加 `n_layer × 2 × n_embd × d_ff = 2 × 16,384 = 32,768`。
- 权衡：shared expert 用固定的 active FLOPs 买“通用处理能力”，降低 routed experts 学通用模式的压力；代价是每 token 都要算它。routed top-k 决定条件计算量；shared 决定常数项。

**前沿配置（均出自 `SOURCES.md`）**：DeepSeek-V3 256 routed + 1 shared、top-8；Kimi K2 384 routed + 1 shared、top-8；GLM-4.5 160 experts、top-8+1；Qwen3-Next-80B-A3B 512 experts（10 routed + 1 shared）；Llama 4 Scout/Maverick 是 top-1 MoE + shared expert；Qwen3 MoE 是 128 experts、top-8、**无 shared**；Mixtral 8x7B 是 8 experts、top-2、无 shared；Switch Transformer 是 2,048 experts、top-1、无 shared。

## 7. 专家利用率、熵、不均衡因子（诊断）

`usage_metrics(counts)` 把每专家的 assignment 计数 `c = [c_0, ..., c_{E-1}]` 变成四个指标：

$$
u_i = \frac{c_i}{\sum_j c_j},\qquad
H = -\sum_{i=1}^{E} u_i \ln u_i\ \text{(nats)},\qquad
H_{\text{norm}} = \frac{H}{\ln E}\in[0,1],\qquad
\text{imbalance} = \frac{\max_i c_i}{\bar{c}},\ \bar{c}=\frac{1}{E}\sum_i c_i
$$

- **counts 口径**：`train.py` 把每步每个 MoE 层的 `bincount(idx)` 累加进 `cum_counts`；总和 `= steps × batch_size × block_size × top_k × MoE 层数`。smoke（300 步）为 `300×16×48×2×2 = 921,600`。
- **utilization**：和为 1；均匀 = `1/E`（E=4 时 0.25）。
- **entropy**：均匀时最大 `ln E`（E=4 时 `ln 4 = 1.3863` nats）；坍缩到单专家时为 0。`norm_entropy` 消掉 E 的影响，方便跨配置比较。
- **imbalance factor**：与 Month 05 `comm_cost.imbalance_factor` 同定义；`1.0` 为完全均匀，`2.0` 表示最热专家拿到平均值的 2 倍。经验阈值（教学启发式，不是官方标准）：`≤ 1.05` 健康、`1.1–1.3` 轻度偏斜、`≥ 1.5` 有明显坍缩风险；同时看 `norm_entropy`（< 0.95 要警惕），并**按层**看而不只看全局平均。

**smoke 实测（seed=0，300 步，E=4，k=2）**：

| 指标 | `none` | `bias`（γ=0.01） | `aux`（α=0.10） |
| --- | --- | --- | --- |
| counts | `[194169, 243835, 211512, 272084]` | `[228746, 232169, 229704, 230981]` | `[221900, 212927, 248522, 238251]` |
| utilization | `[0.211, 0.265, 0.230, 0.295]` | `[0.248, 0.252, 0.249, 0.251]` | `[0.241, 0.231, 0.270, 0.259]` |
| entropy（nats） | 1.378 | 1.386 | 1.384 |
| norm entropy | 0.994 | 1.000 | 0.999 |
| imbalance | 1.181x | 1.008x | 1.079x |
| val CE（3.339 起） | 0.6981 | 0.6873 | 0.7364 |
| wall（训练循环） | 13.68 s | 11.99 s | 13.82 s |

读法：none 下专家 3 拿到 29.5%、专家 0 只有 21.1%（轻度偏斜，300 步还不够形成严重坍缩）；bias 把 imbalance 压到 1.008x、norm entropy 1.000，val CE 还略好；aux 也降到 1.079x，但 val CE 最高（0.7364）。单 seed、300 步、小模型，差异不大——要在 Mac 预设或 `--steps 500` / 多 seed 上复核再下结论。

**诊断与干预流程**（面试可答）：先看每层 counts/utilization/entropy/imbalance 是否随训练恶化（不是只看最终一步）；再区分原因——初始化/路由权重偏斜、学习率过大、专家容量不足、并行负载不均；最后选干预——aux loss、aux-loss-free bias、router z-loss（Mixtral 使用）、capacity factor/token drop、调 `gamma`/`aux_coef`、分组路由/sequence-wise balance loss。P3 里 `--balance none/aux/bias` 就是最小对照实验。

## 8. EP all-to-all 估算

**为什么有通信**：EP（Expert Parallelism，专家并行）把 E 个专家分到不同 rank（GPU（Graphics Processing Unit，图形处理器））。token 在“家乡 rank”上算 router，然后：

1. **dispatch**：把 token 隐状态发给它选中的 top-k 专家所在 rank；
2. 专家计算；
3. **combine**：把专家输出送回原 rank 加权求和。

**每 MoE 层、每次前向的理想字节/时间**（`analysis.py`，与 Month 05 `comm_cost.py` 同公式）：

$$
\text{dispatch} = N_{\text{tokens}} \cdot \text{top\_k} \cdot d_{\text{model}} \cdot \text{dtype\_bytes}
$$

$$
\text{all-to-all} = 2 \times \text{dispatch}\quad(\text{dispatch}+\text{combine})
$$

$$
t_{\text{ms}} = \frac{\text{bytes} \times 8}{\text{bw\_gbps} \times 10^{9}} \times 1000
$$

**手算例（教学假设 tokens=8192、hidden=4096、fp16=2 B、bw=400 Gbps）**：

- DeepSeek-V3 top-8：`dispatch = 8192 × 8 × 4096 × 2 = 536,870,912 B = 512 MiB`；`dispatch+combine = 1 GiB = 1,073,741,824 B`；`t = 1,073,741,824 × 8 / (400×10⁹) × 1000 = 21.4748 ms`。
- 不同 top-k（同假设，`analysis.py` 输出）：top-1 → 64 / 128 MiB、2.68 ms；top-2 → 128 / 256 MiB、5.37 ms；top-4 → 256 / 512 MiB、10.74 ms；top-8 → 512 / 1024 MiB、21.47 ms；top-10 → 640 / 1280 MiB、26.84 ms。
- 带宽敏感性（top-8，1 GiB）：100 Gbps → 85.90 ms；400 Gbps → 21.47 ms；900 Gbps → 9.54 ms。
- 平均每专家 token 数 `avg tok/expert = tokens × top_k / routed_experts`（均匀路由下）：DeepSeek-V3 `8192×8/256 = 256`；Qwen3 `512`；Kimi K2 `170.7`；GLM-4.5 `409.6`；Mixtral `2048`；Switch `4`；gpt-oss-120b `256`、gpt-oss-20b `1024`。偏斜路由会让最热专家远高于平均值。

**口径与边界**：

- 只算**最坏情况**下全量 token 都跨 rank：实际 world_size 个 rank 时平均只有 `top_k / world_size` 的专家在本地（`analysis.py` 另存了 `avg_active_routed_fraction = top_k / routed_experts`），且真实 all-to-all 还受延迟、拥塞、协议开销、拓扑（NVLink vs IB）影响；这是数量级直觉，不是集群预测。
- **只算 dispatch 不算 combine** 会把通信量少算一半（Month 05 点名的常见错误）。
- shared expert 不参与路由 all-to-all（它每个 token 都算，通常本地/复制）。
- `tokens=8192、hidden=4096、fp16、400 Gbps` 是**教学假设**，不是任何模型的官方配置。DeepSeek-V3 实际训练用 EP=64、自定义 all-to-all、IB ~50 GB/s、NVLink ~160 GB/s、每 token 最多发 4 节点（`SOURCES.md` §1/§3）——那是真实系统口径，两个口径不要混着引用。

## 9. 前沿配置表怎么读（`analysis.py` → `SOURCES.md`）

`analysis.py` 把 `SOURCES.md` 里的 MoE 模型整理成 11 行，三张表：配置表、激活占比、all-to-all 估算。

| 模型 | 总/激活（B） | Experts（routed+shared） | top-k | 均衡 | 来源 |
| --- | --- | --- | --- | --- | --- |
| DeepSeek-V3 | 671 / 37 | 256+1 | 8 | aux-loss-free | arXiv:2412.19437（aux-loss-free 见 arXiv:2408.15664；EP=64） |
| Qwen3-MoE | `?` / `?` | 128+0 | 8 | `—` | arXiv:2505.09388 |
| Qwen3-Next-80B-A3B | 80 / 3（模型名） | 512+1（10 routed + 1 shared） | 10 | `—` | qwenlm.github.io（2025-09） |
| Kimi K2 | 1000 / 32 | 384+1 | 8 | `—` | arXiv:2507.20534 |
| GLM-4.5 | 355 / 32 | 160+1 | 8 | loss-free balancing | arXiv:2508.06471 |
| Mixtral 8x7B | 46.7 / 12.9 | 8+0 | 2 | aux loss + router z-loss | arXiv:2401.04088 |
| Switch Transformer | 1.6 / `?` | 2048+0 | 1 | aux loss | arXiv:2101.03961 |
| Llama 4 Scout | 109 / 17 | `?`+1 | 1 | `—` | HF blog（2025-04-05） |
| Llama 4 Maverick | 400 / 17 | `?`+1 | 1 | `—` | HF blog（2025-04-05） |
| gpt-oss-120b | 120（模型名）/ `?` | 128+`?` | 4 | `—` | OpenAI gpt-oss card（2025-08-05） |
| gpt-oss-20b | 20（模型名）/ `?` | 32+`?` | 4 | `—` | OpenAI gpt-oss card（2025-08-05） |

- `?` = `SOURCES.md` 未给出，**不凭记忆补数字**；`—` = `SOURCES.md` 未注明均衡方法。
- 激活占比只由总/激活直接相除：DeepSeek-V3 5.51%（18.1×）、Qwen3-Next-80B-A3B* 3.75%（26.7×）、Kimi K2 3.20%（31.2×）、GLM-4.5 9.01%（11.1×）、Mixtral 8x7B 27.62%（3.6×）、Llama 4 Scout 15.60%（6.4×）、Maverick 4.25%（23.5×）；`*` 总/激活取自模型名。
- 设计轴：专家数 8（Mixtral）→ 2,048（Switch）；top-k 1（Switch、Llama 4）→ 2（Mixtral）→ 4（gpt-oss）→ 8（DeepSeek-V3 / Qwen3 / Kimi / GLM）→ 10（Qwen3-Next）；shared expert 有无各半；均衡策略从 aux loss（Switch、Mixtral）走到 aux-loss-free / loss-free balancing（DeepSeek-V3、GLM-4.5）。这正是 P3 用 `--shared 0/1`、`--top_k`、`--n_experts`、`--balance` 复现的设计空间。

## 10. 与 Month 05 `moe.py` 的语义对照

| 方面 | Month 05 `moe.py`（NumPy 玩具） | P3 `model.py`（可训练 tiny LM） |
| --- | --- | --- |
| 路由 | 对全部 E 个专家 softmax，取 top-k 后重归一化 | 相同（`route_topk`） |
| bias 位置 | `top_k_gating` 把 `bias` 加到 **logits 再做 softmax** | **selection-only**：`probs + bias` 只用于 top-k 选择，gate 权重取未加 bias 的 `probs`（与 arXiv:2408.15664 一致） |
| aux loss | `E * Σ f_i P_i`，`f_i` 用 top-1，`P_i` 为平均 probs | 相同公式；`f_i` 用 top-1；多层取平均；只有 `--balance aux` 时以 `aux_coef` 加进 loss |
| bias 更新 | 过载 `-= gamma`、欠载 `+= gamma`（函数 docstring 语义） | 相同方向；在 `optimizer.step()` 之后用本步 counts 更新；buffer、无梯度 |
| 专家结构 | ReLU MLP（带 bias） | GELU `nn.Linear(bias=False)`（GPT 风格），可 0/1 个 shared expert |
| 参数量 | 不涉及训练 | `parameter_report` 统计 total / active / 分项 |
| 目标 | 机制演示：单层前向 + 诊断 | 完整 decoder-only 字符级语言模型训练 + 诊断 + 里程碑 |

**为什么 P3 改 selection-only**：论文的 load-adjusted bias 就是只参与选择；Month 05 toy 为了单文件演示把 bias 加进 logits（会同时改变 `probs` 与 gate 权重）。P3 的 `model.py` 顶部注释和 `selfcheck.py` 都把这当成显式差异来测（`test_top_k_gate_and_selection` 用 `bias=0.6` 验证专家 3 被选中但 gate 仍来自 `probs`）。

## 11. 常见错误清单

- top-k gate 不归一化，输出尺度随 k 漂移；或先加 bias 再 softmax（bias 污染 gate 权重）。
- bias 更新方向反了（过载专家应该降 bias）；把 `routing_bias` 写成 `nn.Parameter` 交给优化器。
- aux loss 的 `f_i` 用 top-k 全部 assignment 算，却和 top-1 定义对账；或把多层 aux 求和却按“均匀 ≈ 1.0”核对（P3 是各 MoE 层平均）。
- `nn.Linear.weight` 形状是 `(out_features, in_features)`：`gate.weight` 行 = 专家、列 = 输入维；测试里写 `gate.weight[:, 0]` 改的是输入列，会让所有专家 logits 一样（`selfcheck.py` 踩过这个坑）。
- 参数量：`tie_weights=True` 时 `lm_head` 不重复计；shared expert 与 router 都算 active；`d_ff` 是单专家宽度。
- 只看最终一步 imbalance 或只看 loss 不看 counts；单 seed 300 步的差异当普遍结论。
- 用总参数算 FLOPs、用激活参数估显存。
- 只算 dispatch 不算 combine；把教学假设当官方配置；对 `SOURCES.md` 未给字段凭记忆补数字。
- MPS（Metal Performance Shaders，Apple 的 GPU 计算后端）上直接 `torch.bincount`：P3 把 `counts` / `f_hard` 的 bincount 放到 CPU 再搬回，避免不支持的算子。
- 把 tiny 字符级 val CE 与子词/大模型 loss 直接比较。

## 12. 自检

> 以下自检与 [`QUESTIONS.md`](QUESTIONS.md) 的 5 道书面题对应：先关闭 AI 自动补全、闭卷作答并落盘 `workspace/projects/p3_tiny_moe/writeup.md`，再对照参考实现与 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 的 0–3 分档自评。

- [ ] 写出 top-k 路由公式（含 selection-only bias）与 smoke 每层形状；解释 `indices = [3, 0]` 时 gate 为什么是 `[0.0909, 0.9091]`。
- [ ] 手算 smoke `total = 202,560 / active = 137,024`（67.6%），说清哪些参数算 active。
- [ ] 写出 Switch aux loss 的 `f_i`、`P_i` 与均匀值 1.0；说明为什么 `f_i` 用 top-1，以及 aux 项如何与 CE 抢梯度。
- [ ] 写出 aux-loss-free bias 更新公式；说明方向、buffer、为什么无梯度、和 aux loss 的差异。
- [ ] 说出 shared expert 的作用与 smoke 下增加多少参数（32,768）。
- [ ] 给定 counts 算 utilization、entropy、norm entropy、imbalance；说出一套诊断阈值与干预手段。
- [ ] 给定 tokens / top-k / hidden / dtype / bandwidth 手算 dispatch+combine 字节与时间（如 DeepSeek-V3 top-8 在 8192 / 4096 / fp16 / 400 Gbps → 1 GiB、21.47 ms）。
- [ ] 说出至少 3 个前沿 MoE 的专家配置与均衡策略差异，并指出哪些字段在 `SOURCES.md` 里没有（应写 `?`）。

## 13. 延伸

- Month 05 脚手架知识手册：[`../../scaffold/month_05_moe/KNOWLEDGE.md`](../../scaffold/month_05_moe/KNOWLEDGE.md)（NumPy 机制、capacity factor / token drop、路由设计取舍）。
- Month 06 分布式训练与显存：[`../../monthly_tasks/month_06_systems.md`](../../monthly_tasks/month_06_systems.md)（EP 只是并行维度之一；显存/通信预算）。
- Month 17 DeepSeek 深挖：[`../../monthly_tasks/month_17_deepseek_deepdive.md`](../../monthly_tasks/month_17_deepseek_deepdive.md)（DeepSeekMoE、aux-loss-free、MLA、MTP）。
- 前沿事实来源：[`../../SOURCES.md`](../../SOURCES.md)；前沿配置与 all-to-all 复现脚本：[`analysis.py`](analysis.py)。

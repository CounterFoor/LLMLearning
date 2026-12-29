# P3 评分细则 · 书面题

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MoE = Mixture of Experts，混合专家；FFN = Feed-Forward Network，前馈网络；aux = auxiliary，辅助；CE = Cross-Entropy，交叉熵；EP = Expert Parallelism，专家并行；FLOPs = Floating Point Operations，浮点运算次数）。对应题目：[`QUESTIONS.md`](QUESTIONS.md)；术语、公式与实测数字以 [`KNOWLEDGE.md`](KNOWLEDGE.md)、`model.py`、`train.py`、`analysis.py` 为准。
> 学习规则：关闭 AI 自动补全，先闭卷写再看参考实现/答案要点。

## 通用评分档（每题 0–3 分）

| 分数 | 含义 |
| --- | --- |
| 0 | 缺失，或核心公式/结论错误 |
| 1 | 部分正确，但关键推导、公式或数字有明显错误/遗漏 |
| 2 | 结论、主要公式与数字正确，只有少量细节/边界/表述缺口 |
| 3 | 完整推导/解释，公式、数字、代码对应、假设与启示齐全，并说明局限 |

## Q1 · top-k 路由、gate 归一化与 selection-only bias

**关键答案要点**
- 形状链（smoke：`B=16, T=48, C=64, E=4, k=2`）：`x (B,T,C) -> flat (N,C)=(768,64) -> router_logits=(N,E)=(768,4) -> probs (768,4) 对全部 E 个专家 softmax -> selection=probs+bias -> indices (768,2)（按 selection 分数降序排列的专家编号）-> gates (768,2) 从 probs gather 后在选中 k 个上按行归一化（每行和=1）-> 每专家 token 数之和 N·k=1536 -> out (B,T,C)`。见 `model.py: MoEFFN.forward`、`route_topk`。
- 公式：`p = softmax(h W_g)`，`idx = topk(p + b, k)`，`g_j = p_{idx_j} / Σ_{j'=1..k} p_{idx_{j'}}`；`routing_bias` 默认全零。
- 数值例：`probs+bias = [0.5, 0.3, 0.15, 0.65]`，`indices = [3, 0]`；gates 取自未加 bias 的 `probs`：`[p_3, p_0] = [0.05, 0.5]`，归一化后 `[0.0909, 0.9091]`。说明 bias 改变了“谁被选中”，但不改变 gate 权重来源。
- 重归一化理由：不归一化时 gate 权重之和随 k 或选中概率和变化，输出尺度漂移，换 `top_k` 或训练中 probs 变尖锐都会改变残差支路幅度。
- bias 只在 selection：若在 softmax 前把 bias 加到 logits，会同时污染 `probs` 与 gate 权重，bias 不再是纯负载均衡控制器；这是 P3 与 Month 05 玩具版（bias 加在 softmax 之前）的显式差异（KNOWLEDGE §10）。
- 校验边界：`top_k` 必须在 `[1, n_experts]`，`MoEGPTConfig.validate` 与 `route_topk` 会抛 `ValueError`；`k=1` 时两种 gate 归一化约定都退化为权重 1。

**评分**
- 0：形状链或路由公式错误（例如让 bias 进入 gate、漏 softmax/重归一化），例子算错。
- 1：能写基本 softmax+top-k，但混淆 selection 与 gate 权重来源，或漏重归一化，或例子 indices/gates 算错。
- 2：公式、形状与例子基本正确，但漏掉一个“为什么”（尺度或 bias 语义）或未指出失效情形。
- 3：完整公式与形状链、例子精确、两个“为什么”都讲清，并提到 Month 05 差异与边界校验。

## Q2 · aux loss 与 aux-loss-free bias 更新

**关键答案要点**
- `f_i = (1/N) Σ_t 1[token t 的 top-1 专家 = i]`，由 `idx[:, 0]`（不是全部 top-k）经 `bincount` 除以 `N` 得到，是硬计数、不直接可导；`P_i = (1/N) Σ_t p_i(t)` 为平均 router 概率，可导。`L_aux = E Σ_i f_i P_i`；均匀时 `f_i=P_i=1/E`，`Σ_i f_i P_i = E·(1/E^2)=1/E`，乘 `E` 得 `1.0`，偏斜时 >1.0（`selfcheck.py` 偏斜 router 验证 >1.5）。
- `L = CE + α · mean_各 MoE 层(L_aux)`；`TinyMoEGPT.forward` 对各 MoE 层取平均；只有 `--balance aux` 时 `aux_loss_coef=0.10` 非零，`none`/`bias` 强制为 0。梯度只经 `P_i` 回传 router 参数，压低被过度分配专家的概率，与 CE 的语言建模梯度共享 router 参数、存在 gradient conflict。
- bias 更新：`c_i > c̄ -> b_i -= γ`，`c_i < c̄ -> b_i += γ`，`c_i = c̄` 不变，`c̄ = mean(c)`；默认 `γ=0.01`；每层独立，在 `optimizer.step()` 之后用本步 `counts` 调用 `model.update_routing_bias`（`train.py`）。方向理由：bias 加到 selection 分数上，降低过载专家的 bias 才能减少其后续被选中次数；方向反了会正反馈坍缩。300 步 smoke 最终 bias 例：`[[0.1, 0.1, 0.05, -0.01], [0.1, 0.05, 0.12, 0.01]]`（均为 γ 的整数倍）。
- “不进入梯度”三方面：`self.register_buffer("routing_bias", zeros(E))` 不在 `named_parameters()`、`requires_grad=False`、不进优化器；`@torch.no_grad()` 的 `aux_loss_free_bias_update` / `MoEFFN.update_routing_bias` 直接改值；bias 只出现在 `topk` 的 selection 输入，而 `gates` 从无 bias 的 `probs` 取。它是由计数驱动的反馈控制器，不是 loss 项。
- 对照表：`aux` 经梯度作用于 router 概率 `P_i`、改 loss、间接影响 gate 权重、无额外状态、超参 `--aux_coef`；`bias` 非梯度作用于 selection `probs+b`、不改 loss、不改变 gate 权重来源、每专家 buffer、超参 `--gamma`。smoke 300 步：none 1.181x / CE 0.6981；aux 1.079x / 0.7364；bias 1.008x / 0.6873。aux 更均衡但 val CE 略高，与 gradient conflict 直觉一致；但单 seed、300 步、4 专家差异有限，不能外推成“aux 一定比 bias 差”。
- L3 阈值备注（`milestones.py`）：同签名 `none` vs `bias` 要求 `bias.imbalance ≤ 1.05x`、`≤ 0.90 × none.imbalance`、`bias.val_ce ≤ none.val_ce + 0.25`。

**评分**
- 0：公式、方向或“bias 是否进梯度”核心结论错误。
- 1：能写出 aux 或 bias 其一的基本形式，但 `f_i` top-1、方向、buffer/无梯度机制或对照表有明显错误。
- 2：公式、更新方向、buffer/no-grad 与对照表基本正确，但漏 gradient conflict 机理或未解释实测权衡/局限。
- 3：完整覆盖公式、梯度路径、更新时机与方向、无梯度机制、Month 05 差异、对照表、实测数字及单 seed 局限。

## Q3 · shared expert 与细粒度专家的参数账和权衡

**关键答案要点**
- 单专家 `2·d_model·d_ff = 2×64×128 = 16,384`（`DenseFFN` 两个无 bias 线性层）。smoke 分项：embedding（tied）`27×64 + 48×64 = 4,800`；attention `2×4×64×64 = 32,768`；LayerNorm `5×2×64 = 640`；router `2×64×4 = 512`；routed experts total `2×4×16,384 = 131,072`，其中 active `2×2×16,384 = 65,536`；shared `2×1×16,384 = 32,768`；**total = 202,560**，**active = 202,560 − 2×2×16,384 = 137,024（67.6%）**。见 `model.py: parameter_report`。
- shared expert 对每个 token 都计算、不经过路由，所以同时计入 total 与 active；`--shared 0` 相对默认减少 `n_layer × 2 × n_embd × d_ff = 2×16,384 = 32,768`（`selfcheck.py: test_shared_expert_adds_params`）。router 与 shared 都算 active；`d_ff` 是单个专家宽度；`tie_weights=True` 时 `lm_head` 不重复计数。
- 细粒度：在相同 active FFN 宽度下用更多、更窄的专家（增大 `--n_experts`、减小单个 `d_ff`）；dense 对照取 `dense_d_ff = d_ff × (top_k + shared) = 128×3 = 384`，得 `total=active=136,512`（dense val CE 0.7500；MoE val CE 0.6873，文档 wall 5.74 s vs 12.02 s）。MoE total 比 dense 多 66,048 = 65,536 个未激活 routed 参数 + 512 个 router 参数（active 仅多 512 个 router；文档强调的主要项是 65,536 个 inactive routed 参数）。
- 权衡：shared expert 用固定 active FLOPs/参数买通用处理能力、吸收通用知识、降低 routed experts 冗余，且不参与路由 all-to-all；代价是每 token 都计算、增大 active。细粒度专家用总参数显存/容量换条件计算与专门化，但路由更碎、all-to-all 与负载均衡/容量压力更大，top-k 激活占比更低。DeepSeekMoE（arXiv:2401.06066）16B 约 40% 算力匹配 LLaMA2 7B。
- 未在 P3 实现、只能讨论的：capacity factor/token drop、多卡 EP all-to-all、router z-loss / sequence-wise balance loss、FP8/BF16、MTP 等；P3 只有 top-k + 可选 shared 的最小骨架。存储/显存按 total 算，训练 FLOPs 一阶按 active 算（`≈6·N_active·N_tokens`），dense 的 active=total。

**评分**
- 0：参数量公式或 total/active 拆解错误，或漏算 shared/router/embedding。
- 1：能算单专家与 total，但 active 定义、shared 增量或 dense 对照的某一项明显错误。
- 2：参数量与拆解基本正确，能说 shared 与细粒度的主要动机，但缺少代价/局限或 dense 差异口径不精确。
- 3：分项与数字精确、说明 shared 同时进 total/active、dense 对照口径与差额来源清楚、权衡与未实现项齐全。

## Q4 · 专家利用率、熵与不均衡因子的诊断设计

**关键答案要点**
- 定义（`usage_metrics`）：`u_i = c_i / Σ_j c_j`（和为 1）；`H = -Σ_i u_i ln u_i`（nats，均匀最大 `ln E`，E=4 为 1.3863）；`H_norm = H / ln E ∈ [0,1]`；`imbalance = max_i c_i / c̄`，`c̄ = (Σ c_i)/E`（等价于 `E·max_i u_i`，1.0 为均匀）。
- 计数口径：`train.py` 把每步每 MoE 层 `bincount(idx)` 累加到 `cum_counts`；smoke 300 步总数 `300×16×48×2×2 = 921,600`（与 counts 和一致）。none counts `[194169, 243835, 211512, 272084]`：utilization `[0.211, 0.265, 0.230, 0.295]`，imbalance `272084/230400 ≈ 1.181x`，entropy `≈ 1.378 nats`，norm entropy `≈ 0.994`。
- 指标边界：utilization 直观、和为 1，但脱离 E 不便于跨配置比较；entropy 衡量整体多样性且对置换不敏感，但不能说明是哪个专家过载，且轻度过载时仍可能很高；norm entropy 消除 E 影响便于横向比较；imbalance 只看最热专家、忽略第二热/尾部与具体分布形状；全局累计计数会掩盖某一层偏斜或训练后期才出现的坍缩，只看最终一步又会忽略动态过程。需按层看并跟踪随训练变化。
- 诊断流程与阈值（教学启发式，不是官方标准）：按层、按时间看 counts/utilization/entropy/norm entropy/imbalance，先判断是否持续恶化；教学阈值如 imbalance ≤1.05 健康、1.1–1.3 轻度偏斜、≥1.5 明显坍缩风险，norm entropy <0.95 警惕。结合 loss 与 counts 一起看（专家坍缩时 loss 也可能正常）。
- 干预：aux loss（改梯度）、aux-loss-free bias（非梯度反馈）、router z-loss（如 Mixtral）、capacity factor/token drop、调 `gamma`/`aux_coef`、sequence-wise balance loss、分组路由等；`--balance none/aux/bias` 是最小对照。
- 为什么只看 loss 不够：偏斜不一定立刻抬高 loss；只看最终一步会遗漏过程；`selfcheck.py: test_bias_balances_skewed_router` 用偏斜路由玩具（imbalance 约 2.0x）只跑 600 次 bias 更新（γ=0.002）就降到约 1.06x，隔离验证反馈控制；300 步 `none` 最热 29.5% vs 最冷 21.1% 只是轻度偏斜，单 seed 不能外推。

**评分**
- 0：指标公式/单位错误，或 counts 总和/数值核算错误。
- 1：写出公式但不能核算给定 counts，或诊断只停留在“看 loss/imbalance”，缺少指标局限与干预。
- 2：公式、核算与主要诊断正确，缺至少一个维度（按层/按时间/指标盲区/阈值/干预）。
- 3：公式与数字精确、四指标盲区讲清、给出一套按层按时间诊断流程+阈值+至少 3 种干预，并说明单 seed 与玩具实验的边界。

## Q5 · EP all-to-all 字节与理想时间估算

**关键答案要点**
- 公式（`analysis.py`，与 Month 05 `comm_cost.py` 同口径）：`dispatch = tokens × top_k × hidden × dtype_bytes`；`all_to_all = 2 × dispatch`（dispatch + combine）；`t_ms = bytes × 8 / (bw_gbps × 1e9) × 1000`。`bytes` 为字节，`×8` 转 bit，`1 Gbps = 1e9 bit/s`，`×1000` 转 ms。
- top-8 手算：`8192×8×4096×2 = 536,870,912 B = 512 MiB`；双倍 `1,073,741,824 B = 1 GiB`；`1,073,741,824×8/(400×1e9)×1000 = 21.4748 ms`。top-2：dispatch `134,217,728 B = 128 MiB`，总 256 MiB，`400 Gbps` 下 `5.37 ms`（或 100 Gbps 下 `21.47 ms`）；top-4：256/512 MiB、10.74 ms；top-1：64/128 MiB、2.68 ms；top-10：640/1280 MiB、26.84 ms。带宽敏感性（1 GiB）：100/400/900 Gbps → 85.90/21.47/9.54 ms。
- combine 必须计入：专家输出要送回 token 原 rank 加权求和，只算 dispatch 会少算一半。下界/最坏情况：假设每层全量 token 都跨 rank，忽略延迟、拥塞、协议开销、拓扑（NVLink vs InfiniBand）与路由偏斜；shared expert 对所有 token 本地/复制计算，不参与路由 all-to-all。公式只算单层单次前向，实际训练/推理还要乘层数、micro-batch、TP/EP 策略等。
- `avg tok/expert = tokens × top_k / routed_experts`（均匀路由平均负载）：DeepSeek-V3 `8192×8/256 = 256`；偏斜路由下最热专家可远超平均值，使 all-to-all 负载不均与 straggler 问题更严重。
- 口径纪律：`tokens=8192、hidden=4096、fp16=2 B、400 Gbps` 是教学假设，不是任何模型官方配置；`SOURCES.md` 未给字段写 `?` 不补数字；DeepSeek-V3 真实训练为 EP=64、自定义 all-to-all、IB ~50 GB/s、NVLink ~160 GB/s、每 token 最多发 4 节点，属于真实系统口径，不能和本表教学假设混用。`analysis.py` 的 10 项检查（含 top-2 128 MiB、top-8 1 GiB @400 Gbps）与 L4 10/10 PASS 对应。

**评分**
- 0：字节/时间公式、单位或 top-8 手算结果错误。
- 1：公式方向对但漏 combine、单位换算出错，或只能套公式不会解释边界。
- 2：公式、top-8/第二组手算与 combine 正确，但边界/假设或教学口径区分不完整。
- 3：公式推导与单位清楚、两组手算精确、列全假设与忽略因素、区分教学假设与真实 EP=64 口径，并讨论偏斜影响。

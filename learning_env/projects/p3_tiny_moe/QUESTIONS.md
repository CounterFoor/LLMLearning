# P3 书面题 · 微型 MoE-GPT 推导与解释

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MoE = Mixture of Experts，混合专家；FFN = Feed-Forward Network，前馈网络；aux = auxiliary，辅助；EP = Expert Parallelism，专家并行；FLOPs = Floating Point Operations，浮点运算次数；CE = Cross-Entropy，交叉熵）。
> 配套材料：[`TASK.md`](TASK.md) · [`README.md`](README.md) · [`KNOWLEDGE.md`](KNOWLEDGE.md) · 评分细则 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)。
> 学习规则：关闭 AI 自动补全，先闭卷写再看参考实现/答案要点。建议把答案落盘到 `workspace/projects/p3_tiny_moe/writeup.md`，每题注明假设与启示，写完后按 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 自评 0–3 分。

## 使用说明

- 共 5 题，均为推导/解释题，不要求跑新实验；可以引用本项目文档已记录的数字与代码行为。
- 每题包含「背景」「交付要求」「提示」。提示只指向 [`KNOWLEDGE.md`](KNOWLEDGE.md) 的对应小节与关键函数，不给出答案。
- 先关闭 AI 自动补全并闭卷作答，再回看 `model.py` / `train.py` / `analysis.py` 与评分细则对照；不要先打开参考实现或答案要点。

## Q1 · top-k 路由、gate 归一化与 selection-only bias

**背景**：P3 的 `MoEFFN`（Mixture of Experts，混合专家 FFN（Feed-Forward Network，前馈网络）层）把 `x` 从 `(B, T, C)` 展平成 token 矩阵，经 `gate` 得到 router 概率，再做 top-k 选择与加权求和。smoke 配置为 `B=16, T=48, C=64, n_experts=4, top_k=2, shared_experts=1`。`route_topk(probs, bias, top_k)` 先用 `probs + bias` 选专家，再从**未加 bias 的** `probs` 取 gate 权重并重归一化。

**交付要求**：
1. 写出从 `x` 到 `MoEFFN` 输出的完整形状链（含 flatten 后的 `N`、`router_logits`、`probs`、`indices`、`gates` 与所有专家的 token 数之和）以及路由公式。
2. 对 `probs = [0.5, 0.3, 0.15, 0.05]`、`bias = [0, 0, 0, 0.6]`、`top_k = 2`，逐步算出 `selection`、`indices` 与归一化后的 `gates`，并解释这个例子说明了什么。
3. 说明为什么 gate 权重必须在选中的 k 个专家上重归一化，以及为什么 bias 只进入选择而不进入 gate；如果误把 bias 加在 softmax 之前，或漏掉重归一化，分别会发生什么。

**提示**：见 [`KNOWLEDGE.md`](KNOWLEDGE.md) §1–§2 与 §10；对照 `model.py` 的 `route_topk`、`MoEFFN.forward` 与 `selfcheck.py` 的 `test_top_k_gate_and_selection`。

## Q2 · aux loss 与 aux-loss-free bias 更新

**背景**：P3 同时实现三种均衡模式 `--balance none|aux|bias`。`aux`（auxiliary，辅助）使用 Switch 风格的辅助损失 `L_aux = E * Σ_i f_i P_i`（`f_i` 取 top-1 assignment、`P_i` 为平均 router 概率，`TinyMoEGPT.forward` 对各 MoE 层取平均）；`bias` 使用非梯度的每专家偏置更新。文档记录 smoke 300 步：`none` imbalance 1.181x、val CE（Cross-Entropy，交叉熵）0.6981；`aux`（`aux_coef=0.10`）imbalance 1.079x、val CE 0.7364；`bias`（`gamma=0.01`）imbalance 1.008x、val CE 0.6873。

**交付要求**：
1. 写出 `f_i`、`P_i`、`L_aux` 的定义，验证均匀路由时 `L_aux = 1.0`；解释 `f_i` 为什么用 top-1（而不是全部 top-k assignment），以及 `L_aux` 的梯度经哪条路径影响 router、为什么说它和语言建模目标抢梯度。
2. 写出 aux-loss-free 的 bias 更新公式（过载/欠载方向）、更新时机与默认 `gamma`；说明为什么过载要降 bias 而不是升 bias。
3. 解释 bias 为什么“不进入梯度”：从 `routing_bias` 的注册方式、`requires_grad`、`@torch.no_grad()` 更新、以及它只出现在 selection 而不出现在 gate 权重三方面说明；并说明 P3 的 selection-only 语义与 Month 05 玩具版“bias 在 softmax 之前”的差异。
4. 用一段对照表比较 `aux` 与 `bias` 的作用位置、是否改 loss、是否改 gate 权重、额外状态与超参，并结合上面三组 smoke 数字讨论“更均衡”与“val CE”之间的权衡（注明单 seed、300 步的局限）。

**提示**：见 [`KNOWLEDGE.md`](KNOWLEDGE.md) §4–§5、§7 与 §10；对照 `model.py` 的 `MoEFFN.forward`、`aux_loss_free_bias_update`、`MoEFFN.update_routing_bias`、`TinyMoEGPT.forward` 与 `train.py` 的更新顺序。

## Q3 · shared expert 与细粒度专家的参数账和权衡

**背景**：`MoEFFN` 的 `d_ff` 是**单个专家**的 FFN 宽度。smoke 配置 `n_layer=2, n_embd=64, d_ff=128, n_experts=4, top_k=2, shared_experts=1`，文档记录 `total=202,560 / active=137,024`（67.6%）；`--compare-dense` 的 dense 对照（`d_ff=384`）为 `total=active=136,512`、val CE 0.7500，而 MoE val CE 0.6873。`--shared 0/1` 可开关共享专家。

**交付要求**：
1. 推导 smoke 的单专家参数量，并逐项拆出 embedding、attention、LayerNorm、router、routed experts（total 与 active 两部分）与 shared expert，核对 total 与 active 数值及 active 占比。
2. 说明 shared expert 增加参数时同时进入 total 和 active 的原因，并算出 smoke 下加 1 个 shared expert 的增量（`--shared 0` 相对 `--shared 1` 的差值）。
3. 解释 DeepSeekMoE 式“细粒度专家 + shared expert”的动机（条件计算/专门化、通用知识、冗余、显存与 FLOPs 的区别）；说明为什么 dense 对照要取 `dense_d_ff = d_ff * (top_k + shared_experts) = 384`，并比较 dense 与 MoE 的 total/active 与 val CE，指出多出来的参数量属于哪一类。
4. 至少说出两个“用 shared expert 或细粒度专家”的代价/风险（如固定 active FLOPs、路由与通信复杂度、总参数显存、容量与负载不均），并注明哪些是 P3 代码没有实现、只停留在讨论层面的内容。

**提示**：见 [`KNOWLEDGE.md`](KNOWLEDGE.md) §1、§3、§6 与 §8；对照 `model.py` 的 `DenseFFN`、`MoEFFN`、`parameter_report` 与 `train.py` 的 `--compare-dense`。

## Q4 · 专家利用率、熵与不均衡因子的诊断设计

**背景**：`usage_metrics(counts)` 把每专家累计 assignment 计数变成 utilization、entropy、norm_entropy 与 imbalance。smoke 默认 300 步、batch 16、block 48、top_k=2、2 个 MoE 层；`none` 的 counts 为 `[194169, 243835, 211512, 272084]`，文档记录其 imbalance 1.181x、entropy 1.378 nats、norm entropy 0.994。

**交付要求**：
1. 写出 `u_i`、`H`、`H_norm`、`imbalance` 的定义与单位；核对 `counts` 总和为什么是 `steps × batch_size × block_size × top_k × MoE 层数 = 921,600`，并用给定 counts 计算（或估算并核对）`u_i`、imbalance 与 entropy。
2. 分别说明四个指标各自能发现什么、漏掉什么（例如熵高是否一定没有过载专家、imbalance 只依赖最大值是否忽略尾部、全局累计是否会掩盖某一层或后期坍缩）。
3. 设计一套可执行的诊断流程：训练中/训练后看哪些量（按层、按时间、累计 vs 单步），给出至少 3 个教学阈值（如 imbalance ≤ 1.05 健康、1.1–1.3 轻度偏斜、≥ 1.5 有坍缩风险，norm entropy < 0.95 警惕），并对应至少 3 种干预手段（aux loss、aux-loss-free bias、router z-loss、capacity factor/token drop、调超参、sequence-wise balance 等）。
4. 说明为什么“只看最终 loss”不够，以及单 seed 300 步的 `none` 基线为什么只能叫轻度偏斜；可引用 `selfcheck.py` 的偏斜路由器玩具（约 2.0x 降到 1.06x）说明反馈控制与语言建模学习的区别。

**提示**：见 [`KNOWLEDGE.md`](KNOWLEDGE.md) §7 与 §11；对照 `model.py` 的 `usage_metrics`、`train.py` 的 `cum_counts` 统计与 `selfcheck.py` 的 `test_bias_balances_skewed_router`。

## Q5 · EP all-to-all 字节与理想时间估算

**背景**：`analysis.py` 按教学假设 `tokens=8192`、`hidden=4096`、`fp16=2 B`、带宽 `400 Gbps` 估算 EP（Expert Parallelism，专家并行）每个 MoE 层的 all-to-all 通信；文档记录 top-8 时 dispatch 512 MiB、dispatch+combine 1024 MiB、理想时间 21.47 ms，top-2 为 128/256 MiB、5.37 ms，top-4 为 256/512 MiB、10.74 ms，top-1 为 64/128 MiB、2.68 ms。

**交付要求**：
1. 写出 dispatch 字节、dispatch+combine 总字节与理想传输时间（ms）的公式，说明每一步的单位（Gbps 与字节、`8 bit/byte`、`×1000`）。
2. 以 top-8 为例完整手算 512 MiB、1 GiB 与 21.47 ms；再任选 top-2（或 top-4）与带宽 100/900 Gbps 之一，手算并核对文档数字。
3. 解释为什么 combine 必须计入、为什么这是“下界/最坏情况”估算，以及公式忽略了哪些真实因素（延迟、拥塞、拓扑、路由偏斜、本地专家比例、协议开销）；说明 shared expert 为什么不参与路由 all-to-all。
4. 说明 `avg tok/expert = tokens × top_k / routed_experts` 的含义（DeepSeek-V3 为 8192×8/256=256），并解释为什么偏斜路由会让最热专家远超平均值；指出哪些数字是教学假设、哪些是 `SOURCES.md` 核实事实，不要混用 DeepSeek-V3 真实 EP=64 的系统口径。

**提示**：见 [`KNOWLEDGE.md`](KNOWLEDGE.md) §8–§9；对照 `analysis.py` 的 `dispatch_bytes`、`all_to_all_bytes`、`transfer_time_ms`、`a2a_rows`。

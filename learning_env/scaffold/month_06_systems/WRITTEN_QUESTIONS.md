# Month 06 纸上题 · 分布式训练与显存估算（CS336 A2 风格）

> 对应任务卡：[`../../monthly_tasks/month_06_systems.md`](../../monthly_tasks/month_06_systems.md)
> 评分标准与参考数字：[`WRITTEN_RUBRIC.md`](WRITTEN_RUBRIC.md)
> 本月代码：[`README.md`](README.md)、[`KNOWLEDGE.md`](KNOWLEDGE.md)
> 来源：改编自 Stanford CS336 Spring 2026 Assignment 2: Systems 的 off-GPU 分析题
> （激活重算、混合精度、DDP 通信、优化器状态切分、FSDP、TP、2D 并行、alternate ring all-reduce、
> 内存 profiling）。全部改写为纸面估算题：不需要 GPU（Graphics Processing Unit，图形处理器），
> 不需要联网，也不依赖真实集群。

## 使用说明

- 目标：在不跑 GPU 的前提下，手算训练显存、通信量、FLOPs（Floating Point Operations，浮点运算次数）
  与 MFU（Model FLOPs Utilization，模型浮点运算利用率），并写出推导与假设。
- 建议闭卷 90–120 分钟完成；先写公式与假设，再代数，最后给数字与单位。做完对照
  [`WRITTEN_RUBRIC.md`](WRITTEN_RUBRIC.md) 自评（每题 0–3 分），≤1 分的题回到
  [`KNOWLEDGE.md`](KNOWLEDGE.md) 对应小节重学。
- 约定（除非题目另有说明）：
  - 单位：1 GB = 10^9 B，1 GiB = 2^30 B，1 MB = 10^6 B，1 MiB = 2^20 B。
    带宽 β 用 GB/s（= 10^9 B/s），算力 C 用 FLOP/s。
  - BF16（Brain Floating Point 16，16 位脑浮点）和 FP16（16-bit Floating Point，16 位浮点）
    每元素 2 B；FP32（32-bit Floating Point，32 位浮点）每元素 4 B。
  - 混合精度 Adam 的训练状态按 `memory.py` 的口径：
    BF16 参数 2 + BF16 梯度 2 + FP32 master 4 + Adam 一阶矩 m 4 + 二阶矩 v 4 = 16 B/param。
  - 通信时间用一阶模型 `time = bytes / β`（忽略固定延迟，除非题目给了 α）；
    ring all-reduce 每 rank 通信量 `2·(N-1)/N·S`（N 个 rank，每个 rank 原始张量 S 字节）。
  - 所有数字都是一阶估算；参考数字以 `WRITTEN_RUBRIC.md` 与 `memory.py`、`flops.py`、
    `planner.py` 为准。
- 核对方式：做完全部题目后，可运行 `WRITTEN_RUBRIC.md` 末尾的“校验片段”，它会复算本题的
  参考数字；本月原有自检仍是 `python selfcheck.py`（11/11 PASS）。

---

## Q1 激活重算：分段最优与递归嵌套

给定一个由 L 个相同 block 串行堆叠的 Transformer：B=1，T=2048，d=4096，L=32，
BF16（每元素 2 B）。令
`R = 34·B·T·d·bytes` 为一个 block 不做 checkpoint 时保存给反向的残差（residuals）字节数，
`C = 2·B·T·d·bytes` 为只保存该 block 输入（checkpoint）时的字节数。
忽略 checkpoint 簿记开销；峰值按“同一时刻存活的激活”计。

1. 计算 R 与 C（bytes、MB、GiB）。不做激活重算时全部激活是多少 GiB？若对每个 block
   单独做 checkpoint（反向逐 block 重算），峰值激活是多少 GiB？
2. 单层分段策略：把 L 个 block 分成每段 k 个，只保留每段输入的 checkpoint（每段 1 个 C），
   反向进入该段时重算段内残差（峰值时该段最多 k 个 R 存活）。写出峰值
   `M(k) = ceil(L/k)·C + k·R`，并说明 ceil 的来源。令 k 连续，由 `dM/dk = 0` 求
   `k* = sqrt(L·C/R)`；对 L=32 在整数 k 上枚举，给出最优 k 与峰值，并对比 k=1、2 及连续下界
   `2·sqrt(L·C·R)`。
3. 对 L=128（其余不变）重复第 2 问：求 k*、最优整数 k 与峰值，并与“不重算”“每块重算”对比。
   用一句话说明峰值随 L 的渐近阶（Θ(√L)）。
4. 递归嵌套 checkpoint（binary nesting）：把 L 个 block 从中间分成两半，每半递归调用同样的
   策略，直到单 block 为基例。记 T(L) 为处理 L 个 block 的总 block 前向次数（含原始前向与
   全部重算），满足 `T(1)=1`，`T(L) = L/2 + 2·T(L/2)`。求 T(32)、T(L) 的封闭形式，以及峰值
   估计 `R + C·log2(L)`（GiB）；说明它与第 2 问的 Θ(√L) 在内存与计算上如何取舍。
5. 计算量核算：设一次不重算的前向为 F，反向约 2F，完整一步为 3F。分别给出“每块 checkpoint”
   与“递归嵌套 checkpoint（L=32）”的 block 前向次数相对原始前向的倍数，以及整步计算量相对
   3F 的倍率。

## Q2 混合精度：累加、master weight 与 autocast 数据类型

背景：在 1.0 附近，FP32、FP16、BF16 相邻可表示数的间距（ULP，Unit in the Last Place，末位单位）
分别是 2^-23、2^-10、2^-7。

1. 顺序累加 1000 次 0.01，分别写出结果（可用 torch CPU 验证）：
   (i) 累加器 float32、加数 float32；(ii) 累加器 float16、加数 float16（每次加法结果舍入到
   float16）；(iii) 累加器 float32、加数 float16（0.01 先转 float16 再转 float32 后相加）。
   解释 (ii) 为什么明显偏离 10（给出 float16 在 4–8、8–16 区间的间距，以及 0.01 如何被舍入），
   (iii) 的系统偏差来自哪里（先算 float16(0.01) 的绝对误差再乘 1000）。
2. 计算 1.0 附近 BF16、FP16、FP32 的 ULP 与半个 ULP。学习率 lr=3e-4、权重量级 |w|≈1 时：
   计算 lr 与 FP16 半个 ULP 的比值，解释纯 FP16 master weight 的更新为什么会“卡住”；
   为什么需要 FP32 master weights；为什么 BF16 master weights 也不够（给出比值）。
3. 在 CUDA（Compute Unified Device Architecture，NVIDIA 统一计算设备架构）上对 ToyModel
   （`fc1: Linear(in, 10, bias=False) -> ReLU -> LayerNorm(10) -> fc2: Linear(10, out, bias=False)`，
   LayerNorm 即 Layer Normalization，层归一化）使用
   `torch.autocast(device_type="cuda", dtype=torch.float16)`，参数以 FP32 初始化。分别写出：
   autocast 区域内模型参数的 dtype、fc1 输出、LayerNorm 输出、logits、loss、参数梯度。
   解释 LayerNorm 为什么被 autocast 强制为 FP32（mean/variance 归约与累计精度、FP16 溢出）；
   换成 BF16 后动态范围问题是否消失，为什么仍建议 FP32 累加。
4. 写出混合精度 Adam 的每参数显存账本（BF16 参数、BF16 梯度、FP32 master、m、v），合计多少
   B/param？纯 FP32 Adam（参数、梯度、m、v 全 FP32、无 master copy）是多少 B/param？
   说明混合精度主要省算力/带宽还是省训练状态显存。
5. 为什么矩阵乘用 Tensor Core（张量核心）做 FP16/BF16 乘法时必须用 FP32 累加（accumulate）？
   与第 1 问的 1000 次累加有什么联系？FP16 训练为什么还需要 loss scaling（损失缩放）？

## Q3 DDP：逐张量 all-reduce、扁平化与通信重叠

给定 7B 模型（P = 7×10^9 参数），用 BF16 混合精度做 DDP（Distributed Data Parallel，
分布式数据并行）：梯度按 BF16 通信（每元素 2 B），世界大小 N=8，每卡出口带宽 β=50 GB/s，
每次集合通信固定延迟 α=10 μs。假设模型有 226 个参数张量（32 层 × 7 个矩阵 + embedding 与
lm_head，忽略 norm 权重）。训练配置 B=1、T=2048（tokens=2048），单卡峰值 400 TFLOPS
（Tera Floating Point Operations per Second，每秒万亿次浮点运算），可达到的 MFU 上限 0.4；
模型层数 L=32、d=4096，attention 项用 `flops.py` 的 `12·L·d·tokens·T`。

1. 全模型一份 BF16 梯度的字节数 S 是多少（GB、GiB）？ring all-reduce 每 rank 通信量
   `2(N-1)/N·S` 是多少 GB？β=50 GB/s 时通信时间多少秒？
2. naive DDP 对 226 个张量逐个 all-reduce：总固定延迟约 `(226-1)·α` 是多少 ms？扁平化（flat，
   把所有梯度拼成一个大张量做一次 all-reduce）后固定延迟变成多少？总字节数是否变化？解释
   “带宽项不变、延迟项被摊薄”。
3. 用 `flops.py` 计算每步 FLOPs（model、attention、total）以及 8 卡、峰值 400 TFLOPS、
   MFU 0.4 的理想步时间；按前向 1/3、反向 2/3 拆分。若通信完全串行在计算之后（不重叠），
   步时间与 MFU 各是多少？
4. 若 β=300 GB/s（节点内 NVLink，NVIDIA Link，NVIDIA 高速 GPU 互联量级），分别估算
   flat（串行）与“通信与反向重叠”（步时间 = 前向 + max(反向, 通信)）的步时间与 MFU。
   按反向占 2/3 步时间计，要完全隐藏梯度 all-reduce，带宽至少需要多大？
5. 解释“按反向完成顺序分桶 + 异步 all-reduce（async_op=True 或后向 hook）”为什么能重叠，
   而单次 flat all-reduce 天然只能等反向结束；在 Nsight Systems 时间线里，两者区别是什么
   （提示：NCCL，NVIDIA Collective Communications Library，NVIDIA 集合通信库 kernel 与计算
   kernel 是否并发）？

## Q4 优化器状态切分：显存账本与通信量

沿用 7B 模型与 BF16 混合精度 Adam（16 B/param，来自 `memory.py` 的
`training_state_breakdown`）。世界大小 W=8，每个 rank 的数据并行度即 W；S 表示一份 BF16
梯度/参数的字节数（Q3 的 14×10^9 B）。

1. 用 `memory.py` 的 `zero_state_per_gpu` 或手算，给出每卡模型状态（参数 + 梯度 + 优化器）：
   DDP（stage 0）、ZeRO-1（Zero Redundancy Optimizer，零冗余优化器，stage 1）、ZeRO-2、ZeRO-3
   各多少 GB 与 GiB；并给出参数、梯度、优化器三部分各占多少。
2. 每步每 rank 通信量（以 `(N-1)/N·S` 为单位，再换算成 GB）：
   (i) DDP 梯度 all-reduce：`2(N-1)/N·S`；
   (ii) CS336 简化 sharded optimizer：完整梯度先 all-reduce（`2(N-1)/N·S`），每个 rank 只更新
   1/W 的参数，再 broadcast/all-gather 更新后的参数（`(N-1)/N·S`），合计多少？
   (iii) ZeRO-1 融合实现：reduce-scatter 梯度 + all-gather 更新后的参数，合计多少？
   (iv) ZeRO-2 与 ZeRO-1 的通信量相同还是更多？为什么？
   (v) ZeRO-3/FSDP（Fully Sharded Data Parallel，全分片数据并行）：前向 all-gather 参数、
   反向 all-gather 参数 + reduce-scatter 梯度，合计多少？
3. 对比 (ii) 与 (iii)：两者每卡显存是否相同？为什么通信量相差 1.5 倍？CS336 实现
   “先对完整梯度 all-reduce、再丢弃非本 rank 部分”相比 reduce-scatter 多做了什么？
4. 延迟分配（lazy allocation）与三个快照时刻：在 (i) 初始化后、(ii) 第一次 optimizer.step()
   之前（反向已算出梯度）、(iii) 第一次 optimizer.step() 之后，每卡分别存在哪些张量？Adam
   的 m 与 v 何时才真正分配？为什么峰值通常出现在 (iii)？sharded optimizer 在 (iii) 相对
   DDP 省了哪一部分、省多少 GB（用 Q4.1 的数字）？

## Q5 FSDP：FFN 一层的通信量与计算受限条件

采用 CS336 A2 的简化设定：只分析一个 FFN（Feed-Forward Network，前馈网络）块，权重 W1、W2、
W3 的形状分别为 (d, FF)、(FF, d)、(d, FF)，共 `3·d·FF` 个参数；d=2560、FF=10240、FP16
（b=2 B/元素）；每设备出口带宽 β=50 GB/s、算力 C=10^14 FLOP/s；batch×seq = B·T = 8192
（例如 B=4、T=2048）；FSDP 度为 W。假设通信能被计算完全重叠，计算受限（compute-bound）
条件是“通信时间 ≤ 计算时间”。

1. 该 FFN 的参数量与 FP16 权重字节数（MB、MiB）？W=8 时每卡持有多少？
2. 每卡每步前向/反向 FLOPs：前向 `6·(B·T/W)·d·FF`，反向 `12·(B·T/W)·d·FF`；W=8 时各多少
   FLOPs、按 C 折算多少 ms？
3. 前向 FSDP 对 3 个权重各做一次 ring all-gather：每 rank 通信量 `(W-1)/W·3·d·FF·b` 字节。
   W=8 时多少 MB、多少 ms？反向要再次 all-gather 权重并对 3 个梯度做 reduce-scatter：通信量
   是前向的多少倍、时间多少 ms？
4. 推导前向与反向的计算受限条件，证明两者都化为 `FSDP <= 1 + 2·B·T·β/(b·C)`（b=2 即
   `1 + B·T·β/C`）。代入 B·T=8192 求上界；W=8 时通信/计算时间比是多少、是否通信受限？
   B=1、T=2048 时上界变成多少？
5. 显存：这一层在普通 DDP 下每卡状态（16 B/param）多少 GiB？FSDP W=8 下每卡状态多少 GiB、
   前向 all-gather 后的权重 buffer 多少 GiB？说明 FSDP 省显存的代价（第 3 问的通信）以及
   prefetch（预取下一层 all-gather）如何减少等待。

## Q6 张量并行（TP）：MLP 的前向/反向通信与上界

沿用 Q5 的 FFN 设定（d=2560，FF=10240，B·T=8192，b=2 B/元素，β=50 GB/s，C=10^14 FLOP/s）。
TP（Tensor Parallelism，张量并行）度为 t：W1、W3 按输出维列并行（column parallel，每 rank 持
FF/t 列），W2 按输入维行并行（row parallel，每 rank 持 FF/t 行）；输入 x 在 TP 组内复制。
这里 MLP（Multi-Layer Perceptron，多层感知机）指这个门控 FFN。

1. 写出前向的公式：`h1 = x·W1`、`h3 = x·W3`、`h = SiLU(h1) ⊙ h3`、`y_partial = h·W2`、
   `y = all-reduce({y_partial})`（每个 rank 一份）。说明为什么前向只需 1 次 all-reduce、不需要
   在列并行权重后做 all-gather；反向需要的那 1 次 all-reduce 是哪个张量（形状是什么）。
2. 每卡前向/反向 FLOPs：`6·B·T·d·FF/t` 与 `12·B·T·d·FF/t`；被 all-reduce 的张量大小
   `B·T·d·b` 字节（等于多少 MB？）。
3. 前向通信时间 `2(t-1)/t·B·T·d·b/β`，反向相同。推导前向与反向的计算受限条件：
   `t <= 1 + 3·FF·β/(b·C)` 与 `t <= 1 + 6·FF·β/(b·C)`，并代入数字求两个上界。
4. t=8 时：all-reduce 通信量（MB）与时间（ms）？前向计算时间与通信时间之比、反向呢？
   分别判断前向、反向是否通信受限。
5. 若把同一套分析套到 attention（QKV 投影列并行、输出投影 WO 行并行），每个 Transformer
   block 前向有 2 次、反向有 2 次同样大小（`B·T·d·b` 字节）的 all-reduce。t=8 时每层每卡每步
   4 次 all-reduce 共多少 MB、多少 ms？由此说明为什么 TP 通常限制在节点内（NVLink）且 t
   不宜过大。

## Q7 2D 并行：FSDP × TP

沿用 Q5/Q6 的 FFN 设定（d=2560，FF=10240，b=2，C=10^14，β=50 GB/s，B·T=8192）。
设备排成 FSDP × TP 二维网格：x = FSDP 度，y = TP 度，总设备数 W = x·y。设备 (i, j) 持有权重
分片 W1: (d/x, FF/y)、W2: (FF/y, d/x)、W3: (d/x, FF/y)；输入按 batch 切成 (B/x, T, d)。
前向先沿 FSDP 轴 all-gather 权重（每 rank `(x-1)/x·3·d·FF·b/y` 字节，时间除以 β），再计算并
沿 TP 轴 all-reduce（每 rank `2(y-1)/y·(B·T/x)·d·b` 字节）。

1. 每设备前向 FLOPs 为 `6·(B·T/x)·d·FF/y`。写出前向通信总时间的表达式（两轴不可重叠时的和）。
2. 两轴通信可重叠时：前向通信时间 = max(FSDP 项, TP 项)。分别推导 FSDP 与 TP 的计算受限
   条件，证明最优时 `x <= 1 + 2·B·T·β/(b·C) = 5.096`、`y <= 1 + 3·FF·β/(b·C) = 8.68`，
   因此 `W = x·y <= (1+4.096)(1+7.68) ≈ 44.23`，并指出最优切分 (x, y)。
3. 两轴通信不可重叠（共享网络）时：通信时间相加 ≤ 计算时间，化简为
   `(x-1)/(2·B·T) + (y-1)/(3·FF) <= β/(C·b)`。令 A=2·B·T、D=3·FF、r=β/(C·b)，在 x、y 为
   连续正实数下最大化 W = x·y，推导
   `x* = [A(1+D·r)+D]/(2D)`、`y* = [A(1+D·r)+D]/(2A)` 与
   `W* = [A(1+D·r)+D]^2/(4·A·D)`（代入数字：x*≈2.815、y*≈5.278、W*≈14.85）。
   再算边界 x=1（y=8.68，W=8.68）与 x=2（y≈6.805，W≈13.61）；整数时最大可行 W 是多少？
4. 用一句话解释：为什么第 3 问的最优解是内点，而不是“把所有设备都给更便宜的那一轴”；
   可重叠与不可重叠对可扩展设备数的影响有多大（44.2 vs 14.9）？

## Q8 另一种 ring all-reduce

标准 all-reduce 写成 ring reduce-scatter + ring all-gather，每 rank 通信量
`2(N-1)/N·S` 字节。CS336 A2 给出另一种算法（S 为一份完整张量字节数，N 个 rank，β 为每 rank
出口带宽，下标按 mod N）：
对 t = 1, ..., N-1，每个 rank i：

- 若 t=1，初始化 y^(i) = x^(i)（x^(i) 是 rank i 的初始张量）；
- 发送 x^((i-t+1) mod N) 给 rank (i+1) mod N；
- 从 rank (i-1) mod N 接收 x^((i-t) mod N)；
- 更新 y^(i) += x^((i-t) mod N)。

1. 对 N=4，列出每个 rank 在 t=1、2、3 后 y 中包含哪些原始张量（用集合 {x0, x1, ...} 表示），
   验证结束时每个 rank 都得到全部 4 个张量之和。
2. 每一步每个 rank 发送的是一个完整 S 字节张量（不是 1/N 分块）。该算法需要多少时间
   （用 N、S、β 表示）？与标准 ring all-reduce 的 `2(N-1)/N·S/β` 之比是多少？
3. 取 N=8、S=14×10^9 B、β=50 GB/s：两种算法各多少秒？
4. 该算法在通信量上相当于把同一份数据沿环传 N-1 次。指出它为什么“正确但不实用”
   （N 很大时时间随 N 线性增长，而标准 ring 趋于常数 `2S/β`），以及它说明了什么
   （集合通信的算法空间；带宽与延迟的权衡）。

## Q9 MFU 与显存：xl 模型的训练步账本

xl 配置（CS336 A2 Table 1，GPT-2 风格，无 bias）：vocab=10000，d=2560，FF=10240，L=32，
heads=32（MHA，Multi-Head Attention，多头注意力），B=4，T=2048；混合精度 Adam（16 B/param）。
每个 Transformer block 的线性层参数 = attention 的 4·d²（Wq、Wk、Wv、Wo）+ MLP 的 3·d·FF；
另有 token embedding 与 lm_head 各 vocab·d（不共享），忽略 RMSNorm 权重与 bias。
假设 2 张 GPU，每卡峰值 1000 TFLOPS，β=50 GB/s。

1. 计算每层参数、总参数 P，以及全模型训练状态字节数与 GiB。用 `flops.py` 的
   `training_flops(P, tokens=B·T, L, d, T)` 求每步 model、attention、total FLOPs 与
   attention 占比。
2. 若实测一步 0.60 s，MFU 是多少？2 卡、峰值 1000 TFLOPS、MFU 0.4 时的理想步时间是多少？
   再分别算 0.50 s 与 2.0 s 时的 MFU。
3. 用 `memory.py` 的 `activation_bytes` 算激活（不重算与每块 checkpoint 两种）；
   用 `zero_state_per_gpu(..., world_size=2)` 算 stage 0/1/2/3 的每卡状态（GiB）。
   在 80 GiB 卡、普通 DDP 下，“状态 + 激活”峰值各多少 GiB？哪种配置会 OOM
   （Out Of Memory，显存不足）？
4. residual stream（残差流）激活张量（形状 B×T×d）在 FP32 下多少 MiB？BF16 下呢？
   按 `R = 34·B·T·d·bytes` 估算单个 block 保存给反向的残差是多少 GiB？与 handout 实测
   3651.31 MiB/block 相比相差多少，为什么（提示：未融合的 attention 是否物化 T×T 矩阵）？
5. 比较“BF16 混合精度 Adam”与“纯 FP32 Adam（参数、梯度、m、v 全 FP32、无 master copy）”：
   每参数各多少字节？混合精度是否显著降低训练状态显存？结合第 2 问的 MFU，说明混合精度真正
   省的是什么。

## Q10 诊断题：2 卡 xl，0.60 s/step，MFU 15.3%

场景：在 2 张 80 GiB 卡上训练 Q9 的 xl 模型（B=4，T=2048，β=50 GB/s，每卡峰值
1000 TFLOPS）。观测日志：

- 配置 A（普通 DDP，无激活重算）：启动即 OOM；
- 配置 B（普通 DDP + 每个 block 激活重算）：能跑，实测 0.60 s/step，MFU=15.3%；
- 参考：同配置理想 MFU=0.4 的步时间是 0.23 s。

1. 复核日志：计算 total FLOPs（Q9.1 的值）、配置 B 的 MFU，以及“状态 + 激活”峰值
   （Q9.3）确认配置 B 能放进 80 GiB。
2. 把 0.60 s 与理想 0.23 s 的差距拆解：设 DDP 梯度 all-reduce 完全串行（不重叠），每 rank
   体积 `2(N-1)/N·S`（S=2P B）在 N=2、β=50 GB/s 下是多少 GB、多少秒？激活重算（每块重算一次
   前向，整步从 3F 变成 4F）把理想步时间放大多少倍、变成多少秒？加上 DDP 通信后是多少秒？
   还剩多少秒无法解释？
3. 给出 3 个可证伪的瓶颈假设（至少覆盖：通信未重叠/带宽不足；激活重算与 attention 实现
   如未用 FlashAttention 或未融合 softmax；kernel 启动/Python 开销或显存压力下的 allocator
   行为）。每个假设写 1 个能在 2 卡上做的验证实验与预期信号（如分段计时 fwd/bwd/optimizer、
   Nsight Systems 中 NCCL kernel 与计算 kernel 的重叠比例、关掉重算的时间差、B 减半看时间
   是否线性等）。
4. 比较两种修复：(i) DDP + 激活重算（已有）；(ii) FSDP（ZeRO-3）不重算。用 Q9.3 的 stage 3
   每卡状态 + 不重算激活 42.5 GiB 判断能否放进 80 GiB（考虑 10–20% headroom 时结论如何）。
   FSDP 在 N=2 时每 rank 通信量 `3(N-1)/N·S` 是多少 GB、多少秒（β=50 GB/s）？相对 DDP
   的 all-reduce 通信量（`2(N-1)/N·S`）增加多少？
5. 写一段 3–5 句的诊断结论：哪些数字是复算确定的，哪些是推测的（需要实验验证），下一步
   先做哪个实验、预期看到什么。

---

## 交卷前自查

- [ ] 每题都写了假设、公式、数值、单位（GB 还是 GiB）。
- [ ] Q1 区分了 R 与 C，并检查了 k* 附近的整数。
- [ ] Q2 的累加结果用 torch CPU 复现过，ULP 用 2 的幂表示。
- [ ] Q3/Q4/Q5/Q6/Q7 的通信量都注明是“每 rank”还是“全模型”。
- [ ] Q7 写出了可重叠与不可重叠两种结论，并解释了差别。
- [ ] Q9/Q10 的复算数字与 `memory.py`、`flops.py` 输出一致。
- [ ] 对照 [`WRITTEN_RUBRIC.md`](WRITTEN_RUBRIC.md) 自评，记录 ≤1 分的题并回到
      [`KNOWLEDGE.md`](KNOWLEDGE.md) 复习。

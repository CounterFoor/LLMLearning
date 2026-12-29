# Month 06 纸上题评分标准（WRITTEN_RUBRIC）

> 对应题目：[`WRITTEN_QUESTIONS.md`](WRITTEN_QUESTIONS.md)
> 对应任务卡：[`../../monthly_tasks/month_06_systems.md`](../../monthly_tasks/month_06_systems.md)
> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)。
> 参考数字来自 `memory.py`、`flops.py`、`planner.py` 的约定；文末“校验片段”可复跑全部断言。

## 评分方法

每题 0–3 分，共 10 题，满分 30 分。

| 分 | 标准 |
| --- | --- |
| 0 | 未作答，或核心公式/思路错误（如漏掉 optimizer state、认为 ZeRO-1 切参数、通信量算成全模型而非每 rank 且无法自圆其说） |
| 1 | 只答对某一小问或写出部分公式；关键假设、单位缺失；数量级错误 |
| 2 | 方法正确、主要公式正确；有小的算术/单位/别名错误（少系数 2、GB/GiB 混用、ceil 处理错） |
| 3 | 公式、数字、单位、解释全对，并写明假设与适用边界（重叠条件、一阶近似、R/C 的定义） |

参考通过线：总分 ≥24/30 且无 0 分题（对应任务卡第 4 周“2h 估算 + 瓶颈假设测验”）。
≤1 分的题回到 [`KNOWLEDGE.md`](KNOWLEDGE.md) 对应小节重学后重做。

常用约定：1 GB = 10^9 B，1 GiB = 2^30 B，1 MB = 10^6 B，1 MiB = 2^20 B；
BF16（Brain Floating Point 16，16 位脑浮点）/FP16（16-bit Floating Point，16 位浮点）= 2 B，
FP32（32-bit Floating Point，32 位浮点）= 4 B；混合精度 Adam = 16 B/param。

---

## Q1 激活重算：分段最优与递归嵌套

对应代码：`memory.activation_bytes`（factor 34 / 2）、`bytes_to_gib`。

关键公式：

- `R = 34·B·T·d·b`，`C = 2·B·T·d·b`，`R/C = 17`。
- 不重算峰值 `L·R`；每块 checkpoint `L·C + R`；分段 `M(k) = ceil(L/k)·C + k·R`。
- `k* = sqrt(L·C/R)`；连续下界 `2·sqrt(L·C·R)`。
- 递归 `T(1)=1`，`T(L)=L/2+2·T(L/2)`，`T(L)=L·(1 + ½·log2 L)`；峰值 `≈ R + C·log2 L`。

参考数字（B=1，T=2048，d=4096，L=32，b=2）：

| 量 | 参考值 |
| --- | --- |
| R | 570,425,344 B = 570.425 MB = 544 MiB = 0.53125 GiB |
| C | 33,554,432 B = 33.554 MB = 32 MiB = 0.03125 GiB |
| 不重算 L·R | 17.0 GiB（18.25 GB） |
| 每块 checkpoint L·C+R | 1.53125 GiB（1.0 GiB checkpoint + 1 个 block 残差） |
| L=32 k* | 1.372 → 整数最优 k=1，M(1)=1.53125 GiB；k=2：1.5625 GiB；k=3：1.9375 GiB；k=4：2.375 GiB |
| L=32 连续下界 | 2·sqrt(L·C·R) = 1.4577 GiB |
| L=128 k* | 2.744 → 整数最优 k=3：ceil(43 段) 43C+3R = 2.9375 GiB；k=2：3.0625；k=4：3.125 |
| L=128 对比 | 不重算 68 GiB；每块 checkpoint 128C+R = 4.53125 GiB |
| 递归 T(32) | 112 = 3.5L；`T(L)=L(1+½log2 L)` |
| 递归峰值 | R + 5C = 0.6875 GiB（若再算 1 个活跃 checkpoint buffer 为 0.71875 GiB） |
| 前向次数 | 不重算 L（=F）；每块 2L（=2F）；递归 3.5L（=3.5F） |
| 整步计算量（F+B=3F 基准） | 每块：2F+2F=4F（4/3≈1.33×）；递归：3.5F+2F=5.5F（≈1.83×） |

常见扣分：把 R 当 C（差 17 倍）；忘记 ceil 导致 k=1 的结论算错；认为 k* 与 L 无关；
声称递归在计算上免费；把“每块 checkpoint”与“分段 k=1”当成两件事（它们相同）。

## Q2 混合精度：累加、master weight 与 autocast 数据类型

对应代码：`memory.training_state_breakdown`（16 B/param 约定）。参考值用 torch CPU 复算。

1. 1000 次累加 0.01（torch CPU，顺序循环）：

   | 情形 | 结果 |
   | --- | --- |
   | (i) float32 累加 + float32 加数 | 10.000133514404297 |
   | (ii) float16 累加 + float16 加数 | 9.953125 |
   | (iii) float32 累加 + float16 加数 | 10.00213623046875 |

   - `float16(0.01) = 0.01000213623046875`（绝对误差 +2.136e-6，相对 +2.14e-4），
     ×1000 = +2.136e-3，这是 (iii) 的系统偏差来源（以及对 fp32 的 0.01 舍入误差）。
   - (ii)：累加值变大后 float16 间距增大：在 [4,8) 间距 2^-8 = 0.00390625，在 [8,16)
     间距 2^-7 = 0.0078125；0.01 被舍入成间距的整数倍（例如 8 以上每次实际约 +0.0078125），
     累加变慢并停在 9.953125（实测轨迹 100→0.98828125，500→5.07421875，900→9.171875）。
2. 1.0 附近间距与更新：

   | 格式 | 间距 ULP | 半个 ULP | lr=3e-4 / 间距 |
   | --- | --- | --- | --- |
   | BF16 | 2^-7 = 7.8125e-3 | 3.90625e-3 | 0.0384 |
   | FP16 | 2^-10 = 9.765625e-4 | 4.8828125e-4 | 0.3072 |
   | FP32 | 2^-23 = 1.1920929e-7 | 5.9604645e-8 | ≈2517 |

   lr=3e-4 < FP16 半个 ULP（3e-4/4.8828e-4 = 0.614 < 1）：|w|∈[1,2) 时 `w ± 3e-4` 舍入回 w，
   更新卡住；BF16 master 更差（相对精度 2^-8≈0.39%）；FP32 master 的更新约 2517 个 ULP，
   能正确累积小更新。这就是 FP32 master weights 的必要性。
3. CUDA `torch.autocast(device_type="cuda", dtype=torch.float16)`（CS336 讲义的语义）：

   | 对象 | dtype |
   | --- | --- |
   | autocast 区域内模型参数 | FP32 |
   | fc1 输出 | FP16 |
   | LayerNorm 输出 | FP32 |
   | logits（fc2 输出） | FP16 |
   | loss（cross-entropy） | FP32 |
   | 参数梯度 | FP32 |

   LayerNorm 的 mean/variance 是跨特征维归约、平方和可能超 FP16 上限（65504），
   PyTorch 的 CUDA autocast 把 layer_norm/softmax/loss 等列入“强制 FP32”清单，保证累加精度。
   BF16 与 FP32 指数位相同（8 位指数，动态范围 ~3.4e38），溢出/下溢问题基本消失；但 7 位
   尾数仍粗，归约/累加仍建议 FP32（PyTorch 的 autocast 对 BF16 也把 layer_norm 保留在 FP32）。
   注：本仓库验证机为 CPU-only 的 torch 2.15.0+cpu，CPU autocast 实测 LayerNorm 输出为 FP16；
   本题按 CUDA autocast 文档与 CS336 讲义语义作答，CPU 上不要拿它当 CUDA 行为。
4. 混合精度 Adam：2+2+4+4+4 = 16 B/param；纯 FP32 Adam（无 master）4+4+4+4 = 16 B/param。
   相同！混合精度不省训练状态字节；它省的是算力时间（Tensor Core FP16/BF16 峰值远高于 FP32，
   讲义 B200 数字 2500 vs 80 TFLOPS）与带宽（2 B 元素），从而在同样时间内处理更多 token，
   或允许更大 batch；optimizer 更新仍在 FP32。
5. Tensor Core 的 FP16/BF16 矩阵乘用 FP32 累加（accumulate），否则内积/累加会像 (ii) 那样
   因低精度间距丢小项甚至溢出；loss scaling：FP16 的梯度常小于最小正规数而下溢成 0，把 loss
   乘大常数 S 使梯度进入 FP16 可表示范围，反向后再除以 S 再裁剪/更新；动态 loss scaling 遇到
   inf/NaN 会跳过该步并调小 S。

常见扣分：只写“FP16 精度低”不给间距/比值；把 (iii) 的结果当成精确 10；忘记参数仍是 FP32；
说 BF16 需要 loss scaling（它通常不需要，范围同 FP32）；说混合精度省一半 optimizer 显存。

## Q3 DDP：逐张量 all-reduce、扁平化与通信重叠

对应代码：`flops.training_flops`、`training_time_seconds`、`mfu_from_time`。

1. `S = 2·P = 14e9 B = 14 GB = 13.0385 GiB`；ring 每 rank 通信量
   `2·(N-1)/N·S = 2·7/8·14e9 = 24.5e9 B = 24.5 GB = 22.8174 GiB`；β=50 GB/s → 0.49 s。
2. naive 固定延迟 `(226-1)·10 μs = 2.25 ms`；flat 为 `10 μs = 0.01 ms`。总通信字节数
   不变（都是 `2(N-1)/N·S`），只是把 226 次启动/同步延迟摊成 1 次；带宽项不变。
3. FLOPs：model `6·7e9·2048 = 8.6016e13`；attention `12·32·4096·2048·2048 = 6.59707e12`；
   total `9.26131e13`（attention 占 7.12%）。
   理想步时间 `9.26131e13 / (8·400e12·0.4) = 0.072354 s`；前向 `0.024118 s`，反向
   `0.048236 s`。串行步时间 `0.072354 + 0.49 = 0.562354 s` → MFU = `0.05147`（5.15%）；
   （若只把通信时间当步时间则是 5.9%，要写明假设）。
4. β=300 GB/s：通信 `24.5/300 = 0.081667 s`；flat 步时间 `0.154021 s` → MFU `0.1879`；
   重叠步时间 `0.024118 + max(0.048236, 0.081667) = 0.105785 s` → MFU `0.2736`。
   完全隐藏通信的带宽阈值 `β ≥ 24.5e9 / 0.048236 = 507.9 GB/s`。
5. 反向按层逆序完成梯度，每个 bucket 完成后立刻 async all-reduce，可与后续层反向计算并发；
   flat 要等全部梯度就绪才能发起，无法重叠。Nsight Systems 中重叠版可见 NCCL（NVIDIA
   Collective Communications Library，NVIDIA 集合通信库）kernel 与 backward GEMM kernel 交错/
   并发；flat 版是一整段计算结束后一个大的 NCCL 块。

常见扣分：把 `2(N-1)/N·S` 写成 `2S` 或 `(N-1)/N·2S` 之外的形式；漏掉 attention FLOPs 或算错
系数 12；重叠检查时用了整步时间而不是反向时间；认为 flat 减少了字节数。

## Q4 优化器状态切分：显存账本与通信量

对应代码：`memory.zero_state_per_gpu`、`training_state_breakdown`。

1. 每卡状态（7B，W=8，16 B/param）：

   | 配置 | 参数 GB | 梯度 GB | 优化器 GB | 合计 GB | 合计 GiB |
   | --- | --- | --- | --- | --- | --- |
   | DDP（stage 0） | 14 | 14 | 84 | 112 | 104.308 |
   | ZeRO-1 | 14 | 14 | 10.5 | 38.5 | 35.856 |
   | ZeRO-2 | 14 | 1.75 | 10.5 | 26.25 | 24.447 |
   | ZeRO-3 | 1.75 | 1.75 | 10.5 | 14 | 13.039 |

2. 通信量（单位 `(N-1)/N·S = 0.875×14 = 12.25 GB`）：
   (i) DDP `2` 单位 = 24.5 GB；
   (ii) CS336 sharded optimizer `3` 单位 = 36.75 GB（完整梯度 all-reduce + 更新参数 all-gather）；
   (iii) ZeRO-1 融合 `2` 单位 = 24.5 GB（reduce-scatter 梯度 + all-gather 参数）；
   (iv) ZeRO-2 同为 `2` 单位 = 24.5 GB（与 ZeRO-1 相比只额外把梯度显存分片，通信项相同）；
   (v) ZeRO-3/FSDP `3` 单位 = 36.75 GB（前向 AG 参数 + 反向 AG 参数 + reduce-scatter 梯度）。
3. 显存相同（参数 14 + 梯度 14 + 优化器 10.5 = 38.5 GB）；通信 36.75 vs 24.5 = 1.5 倍。
   CS336 实现先 all-reduce 出完整平均梯度（2 单位），每个 rank 只保留 1/W 做更新，其余丢弃；
   ZeRO-1 用 reduce-scatter 在通信过程中直接得到自己分片的归约结果（1 单位），无需物化完整梯度。
4. 初始化后：参数（+ 可能的 FP32 master）；第一次 step 之前：参数 + 完整梯度，Adam 的 m、v
   尚未分配（lazy allocation，首次 step 才建）；第一次 step 之后：m、v 也已分配。
   峰值通常在 step 之后（优化器状态出现）。DDP 优化器 84 GB（12 B/param）；sharded 优化器
   10.5 GB（1/W），省 73.5 GB。若实现把 master 放在优化器里，同样按 1/W 切分。

常见扣分：把 ZeRO-2 通信写成比 ZeRO-1 多；认为 CS336 sharded optimizer 与 ZeRO-1 显存不同；
说 Adam 状态在模型初始化时就分配；把 GB 与 GiB 混用。

## Q5 FSDP：FFN 一层的通信量与计算受限条件

对应公式（CS336 A2 §8.3；本仓库无 FSDP 模拟器函数，数字由校验片段复算）。

1. 参数 `3·d·FF = 78,643,200`；字节 `×2 = 157,286,400 B = 157.2864 MB = 150 MiB`；
   W=8 每卡分片 `9,830,400` 参数 = 19.6608 MB（18.75 MiB）。
2. 每卡前向 `6·(8192/8)·2560·10240 = 161,061,273,600 FLOPs` → `1.610613 ms`；
   反向 `322,122,547,200 FLOPs` → `3.221225 ms`（C=1e14 FLOP/s）。
3. 前向 all-gather 每 rank `7/8·157.2864 MB = 137.6256 MB`（131.25 MiB）→ `2.752512 ms`；
   反向 = 再次 AG 权重 + reduce-scatter 3 个梯度 = 2× 前向 = `275.2512 MB` → `5.505024 ms`。
4. 前向条件：`(W-1)/W·3dFF·b/β ≤ 6·(BT/W)·d·FF/C` → `W-1 ≤ 2·BT·β/(b·C)`；
   b=2 时 `W ≤ 1 + BT·β/C = 1 + 4.096 = 5.096`（BT=8192）。反向同理（2× 通信、2× 计算），
   同一个上界。W=8 时 `(W-1)/4.096 = 1.709 > 1`（前向与反向都是通信受限）；
   B=1、T=2048（BT=2048）时上界 `1 + 1.024 = 2.024`。
5. DDP 每卡该层状态 `16×78,643,200 = 1,258,291,200 B = 1.171875 GiB`；FSDP W=8 为
   `0.146484375 GiB`；前向 gather buffer（1 个 BF16 全权重）`157,286,400 B = 0.146484375 GiB`。
   代价是每层前向/反向的 all-gather 与 reduce-scatter；prefetch 在当前层计算时提前发起下一层
   all-gather（需要额外 buffer），把通信藏进计算；反向的顺序相反（后层先），需要重新 AG 权重。

常见扣分：反向通信只算 1 次（漏掉 AG 或 RS）；上界里漏掉 b=2 导致差 2 倍；把每卡 shard 当成
全量权重；算出 W=8 通信受限却仍说“可以扩展”。

## Q6 张量并行（TP）：MLP 的前向/反向通信与上界

对应公式（CS336 A2 §8.4，单 FFN 层设定）。

1. 前向：`h1 = x·W1`、`h3 = x·W3`（列并行，输出按 FF/t 切分）、`h = SiLU(h1) ⊙ h3`、
   `y_partial = h·W2`（行并行，输入 FF/t，输出部分和）、`y = all-reduce({y_partial})`。
   不需要 all-gather：列并行输出直接是 W2 行并行需要的输入切片；若要 gather 会把 FF 维激活
   物化回每卡全量，既费带宽又破坏切分。反向 all-reduce 的是对输入的梯度 `dx`（形状 B×T×d），
   因为每个 rank 只算出自己那一份部分和（`dx_i = dy·W2_i·W1_i^T`）。
2. 每卡前向 `6·BT·d·FF/t`、反向 `12·BT·d·FF/t`；all-reduce 张量 `B·T·d·b`
   `= 8192·2560·2 = 41,943,040 B = 41.94304 MB`。
3. 前向条件 `2(t-1)/t·BTd·b/β ≤ 6·BT·d·FF/(t·C)` → `t-1 ≤ 3·FF·β/(b·C) = 7.68` →
   `t ≤ 8.68`；反向 `t-1 ≤ 6·FF·β/(b·C) = 15.36` → `t ≤ 16.36`。
4. t=8：通信量 `2·7/8·41.94304 = 73.40032 MB` → `1.468006 ms`；前向计算 `1.610613 ms`，
   比值 `0.9115`（前向接近但未通信受限）；反向计算 `3.221225 ms`，比值 `0.4557`（反向计算受限）。
5. attention 每层另有 2 次前向 AR + 2 次反向 AR：每层每卡共 `4×73.40032 = 293.60128 MB`
   → `5.872026 ms`。TP 的通信体积随 t 增大趋近常数 `2·S`（不是 1/t），t 越大通信/计算比越大，
   因此 TP 通常放在高带宽节点内（NVLink）且 t 不宜过大（常见 ≤8）。

常见扣分：把 all-reduce 写成 `(t-1)/t`；前向写 2 次 AR（把 FFN 与 attention 混在一起答）；
上界漏掉 b=2；忘记反向也是 1 次 AR 且张量同尺寸。

## Q7 2D 并行：FSDP × TP

数值前提：`r = β/(C·b) = 2.5e-4`，`A = 2·BT = 16384`，`D = 3·FF = 30720`，
`A·r = 4.096`，`D·r = 7.68`。

1. 每设备前向 FLOPs `6·(BT/x)·d·FF/y`；不可重叠时前向通信时间
   `(x-1)/x·3dFF·b/(y·β) + 2(y-1)/y·(BT/x)·d·b/β`。
2. 可重叠（取 max）：两个条件互相独立：
   FSDP：`(x-1)/x·3dFF·b/(y·β) ≤ 6·(BT/x)·d·FF/(y·C)` → `x ≤ 1 + 2·BT·β/(b·C) = 5.096`；
   TP：`2(y-1)/y·(BT/x)·d·b/β ≤ 6·(BT/x)·d·FF/(y·C)` → `y ≤ 1 + 3·FF·β/(b·C) = 8.68`；
   故 `W = x·y ≤ 5.096 × 8.68 = 44.233`（最优 x=5.096，y=8.68）。
3. 不可重叠：`(x-1)/(2·BT) + (y-1)/(3·FF) ≤ β/(C·b)`，即
   `(x-1)/A + (y-1)/D ≤ r`。设 `u = x-1`、`v = y-1`，`v = D(r - u/A)`，
   最大化 `(1+u)(1+v)` 得 `u* = (A + A·D·r - D)/(2D)`、`v* = (D + A·D·r - A)/(2A)`，
   即 `x* = [A(1+D·r)+D]/(2D) = 2.81467`、`y* = [A(1+D·r)+D]/(2A) = 5.2775`、
   `W* = [A(1+D·r)+D]^2/(4·A·D) = 14.8544`。
   边界：x=1→y=8.68，W=8.68；x=2→y=6.805，W=13.61；x=3→y=4.93，W=14.79；x=4→y=3.055，
   W=12.22。整数可行最大 W=12（(x,y)=(2,6)、(3,4)、(4,3) 均满足约束；(3,5) 略超）。
4. 内点最优是因为两轴的“设备增益/通信代价”边际收益递减，均衡分配优于全给一轴；
   可重叠允许 44.2 台设备，不可重叠只有 14.85（约 3 倍差距）。

常见扣分：把可重叠上界写成两项相加（或写 1+4.096+7.68 这类混合式，注意 44.23 是乘积）；
非重叠约束漏掉 `/x` 的 batch 切分；不检查边界直接给内点；整数与连续解混淆。

## Q8 另一种 ring all-reduce

1. 对 N=4（rank i 的集合）：
   t=1：`{x_i, x_{i-1}}`；t=2：`{x_i, x_{i-1}, x_{i-2}}`；t=3：`{x_0, x_1, x_2, x_3}`
   （rank 0：t=1 {x0,x3}，t=2 {x0,x3,x2}，t=3 全集；其余轮换）。
2. 每步发送完整 S 字节张量，共 N-1 步 → `(N-1)·S/β`；与标准 ring
   `2(N-1)/N·S/β` 之比为 `N/2`。
3. N=8、S=14e9 B、β=50 GB/s：标准 `0.49 s`；alternate `7×14e9/50e9 = 1.96 s`，比值 4。
4. 每 rank 发送 `(N-1)·S` 字节（标准 ring 是 `2(N-1)/N·S`，N 大时约 2S）；N→∞ 时时间随 N
   线性增长，标准 ring 趋于常数 `2S/β`。说明集合通信存在算法空间（以带宽最优的 reduce-scatter
   + all-gather 为优；该算法正确但带宽浪费 N/2 倍），也提醒“正确性”与“可扩展性”是两件事。

常见扣分：以为每步发 1/N 分块；把比值写成 N；忘记 t=1 的初始化是 `x^(i)`。

## Q9 MFU 与显存：xl 模型的训练步账本

对应代码：`flops.training_flops`、`training_time_seconds`、`mfu_from_time`、
`memory.activation_bytes`、`memory.zero_state_per_gpu`、`memory.kv_cache_bytes`；
可用 `planner.estimate_config` 交叉检查（注意其默认把 KV cache 计入）。

1. 每层 `4·d² + 3·d·FF = 26,214,400 + 78,643,200 = 104,857,600` 参数；总参数
   `P = 32×104,857,600 + 2×10000×2560 = 3,355,443,200 + 51,200,000 = 3,406,643,200`
   （3.4066B）。状态 `16P = 54,506,291,200 B = 54.506 GB = 50.763 GiB`。
   FLOPs：model `167,443,326,566,400`（1.67443e14）；attention `16,492,674,416,640`
   （1.64927e13）；total `183,936,000,983,040`（1.83936e14）；attention 占 8.97%。
2. MFU(0.60 s) = `1.83936e14/(2·1e15·0.60) = 0.15328`（15.33%）；
   MFU(0.50 s) = 0.18394；MFU(2.0 s) = 0.045984；
   理想 MFU 0.4 步时间 `= 0.22992 s`。
3. 激活：不重算 `45,634,027,520 B = 42.5 GiB`；每块 checkpoint（factor 2）
   `2,684,354,560 B = 2.5 GiB`。每卡状态（world_size=2）：stage 0 = 50.763 GiB；
   stage 1 = 31.727；stage 2 = 28.554；stage 3 = 25.381 GiB。
   普通 DDP（stage 0）峰值：不重算 `50.763 + 42.5 = 93.263 GiB > 80 GiB` → OOM；
   每块 checkpoint `50.763 + 2.5 = 53.263 GiB < 80 GiB` → 能跑。
   （若用 `planner.estimate_config`，还会加 2.5 GiB KV cache → 95.763 / 55.763 GiB；
   训练本身不算 KV cache，面试时说明是否计入。）
4. residual stream（B×T×d）：FP32 `4·2048·2560·4 = 83,886,080 B = 80 MiB`；BF16 40 MiB。
   单 block 残差 `34·4·2048·2560·2 = 1,426,063,360 B = 1.328125 GiB = 1360 MiB`；
   handout 实测 3651.31 MiB/block，是估算的 2.69 倍：实测未融合 attention 还保存了 T×T
   的 score/probability 张量（每层 O(B·heads·T²)），34× 是融合/优化实现的 Megatron 经验系数。
5. 混合精度 Adam 16 B/param；纯 FP32 Adam（p 4+g 4+m 4+v 4）也是 16 B/param，训练状态显存
   相同；混合精度真正省的是计算（Tensor Core FP16/BF16 峰值≈2500 TFLOPS vs FP32≈80 TFLOPS，
   讲义 B200 数字）与元素带宽（2 B vs 4 B），让 MFU/吞吐上升。

常见扣分：忘记 embedding 与 lm_head 两份；把 attention FLOPs 算成 `4LdT²` 之类错误系数；
把 80 GiB 与 GB 混用；以为混合精度省训练状态显存；把 KV cache 混进训练峰值却不说明。

## Q10 诊断题：2 卡 xl，0.60 s/step，MFU 15.3%

1. total FLOPs = `1.83936e14`；MFU(0.60 s) = 15.33%；DDP+每块 checkpoint 峰值 53.263 GiB
   < 80 GiB（与日志一致）。配置 A 的 93.263 GiB > 80 GiB → OOM。
2. `S = 2P = 6.8132864 GB`；N=2 时 DDP 每 rank 体积 `2·(2-1)/2·S = S = 6.8132864 GB`，
   β=50 GB/s → `0.136266 s`。每块 checkpoint 把整步从 3F 变 4F → 理想 0.22992 s 变为
   `0.22992×4/3 = 0.30656 s`；再加 DDP 通信 0.136266 s = `0.442826 s`；
   还剩 `0.60 − 0.443 ≈ 0.157 s`（约 26%）无法由这两项解释。
   （另一种等价拆法：0.22992 + 0.136266 + 0.025547（=+1/9 步的重算开销）= 0.3917 s，
   剩余 ≈0.208 s；两种拆法都要求写明假设，均可接受。）
3. 合格答案需给 3 个假设（每个配实验与可观测信号）：

   | 假设 | 验证实验 | 预期信号 |
   | --- | --- | --- |
   | DDP 通信未重叠/有效带宽低于 50 GB/s | Nsight Systems 看 NCCL kernel 与 backward kernel 是否重叠；改成按 bucket 异步 all-reduce；单卡跑一步去掉通信 | 重叠后 ~0.31 s；单卡 ~0.31 s 左右 |
   | 激活重算 + attention 未融合/未用 FlashAttention | 分段计时 fwd/bwd；微基准对比 naive attention 与 FlashAttention；若显存允许，对比不重算 | 重算贡献 ~+0.08 s；naive attention 时间/FLOPs 远高于 1/C |
   | kernel 启动/Python/optimizer 开销或 allocator 压力 | 用 CUDA event 分别计 fwd/bwd/optimizer；试 fused/foreach AdamW；内存快照看 reserved/峰值 | optimizer 占比高、时间线大量小 kernel 间隙或 allocator 重试 |

   其他合理假设（如 MHA 的 softmax/残差 HBM 带宽受限、梯度 bucket 太小导致 NCCL 启动延迟）
   同样给分；必须有可证伪实验与预期信号，而不是泛泛而谈。
4. FSDP（stage 3，N=2）状态 25.381 GiB + 不重算激活 42.5 GiB = 67.881 GiB < 80 GiB，
   名义上能放下，但只剩 12.1 GiB（15%）余量，考虑 allocator 碎片/临时 buffer 时要留 headroom，
   属于偏紧；FSDP 每 rank 通信量 `3·(2-1)/2·S = 10.2199 GB` → `0.204399 s`
   （DDP 是 6.8133 GB / 0.136266 s 的 1.5 倍）。
5. 结论要点：复算确定的是 FLOPs、MFU、显存峰值、DDP 通信下界与重算倍率；推测的是剩余
   0.16–0.21 s 的去向。下一步先做能区分度最高的实验（如分段计时 + 单卡对照，或 Nsight
   重叠检查），并写下预期：若单卡（去掉通信）时间仍 ~0.45 s，则通信不是主因，重点转向
   attention/kernel 效率；若单卡 ~0.30 s，则通信与重叠是主因。

常见扣分：只列假设不做算术拆解；把 0.136 s 当成全部差距；忘记 checkpoint 的 4/3 倍率；
FSDP 显存算成“stage 3 状态 + 2.5 GiB”（那只是查表，没回答不重算的情况）。

---

## 校验片段

在 `learning_env/scaffold/month_06_systems/` 目录下运行以下片段（例如 `python - <<'PY'`
粘贴后回车），它会用 `memory.py`、`flops.py` 复算上文全部参考数字；全部断言通过会打印
`WRITTEN_RUBRIC reference numbers: all assertions passed`。

```python
# 在 learning_env/scaffold/month_06_systems/ 目录下运行（只用标准库 + memory.py/flops.py）
import math
from memory import activation_bytes, bytes_to_gib, zero_state_per_gpu
from flops import training_flops, training_time_seconds, mfu_from_time

# ---- Q1 激活重算 ----
B, T, d, L = 1, 2048, 4096, 32
R = activation_bytes(B, T, d, L, 2, False) / L          # 0.53125 GiB
C = activation_bytes(B, T, d, L, 2, True) / L           # 0.03125 GiB
assert abs(bytes_to_gib(R) - 0.53125) < 1e-12
assert abs(bytes_to_gib(C) - 0.03125) < 1e-12
peak = lambda n, k: math.ceil(n / k) * C + k * R
assert abs(bytes_to_gib(peak(32, 1)) - 1.53125) < 1e-12
assert abs(bytes_to_gib(peak(32, 2)) - 1.5625) < 1e-12
assert min(range(1, 33), key=lambda k: peak(32, k)) == 1
assert abs(bytes_to_gib(peak(128, 3)) - 2.9375) < 1e-12
assert min(range(1, 129), key=lambda k: peak(128, k)) == 3
Trec = lambda n: 1 if n == 1 else n // 2 + 2 * Trec(n // 2)
assert Trec(32) == 112
assert abs(bytes_to_gib(R + 5 * C) - 0.6875) < 1e-12

# ---- Q3 DDP ----
P7 = 7e9; N = 8; S = 2 * P7
vol = 2 * (N - 1) / N * S                    # 24.5e9 B
assert abs(vol / 1e9 - 24.5) < 1e-9 and abs(vol / 50e9 - 0.49) < 1e-12
f = training_flops(P7, tokens=2048, n_layers=32, hidden=4096, seq_len=2048)
assert abs(f["model_flops"] - 8.6016e13) < 1e8
assert abs(f["attention_flops"] - 6.597069766656e12) < 1e6
t_ideal = training_time_seconds(f["total_flops"], 8, 400e12, 0.4)
assert abs(t_ideal - 0.072354) < 1e-5
assert abs(mfu_from_time(f["total_flops"], 8, 400e12, t_ideal + vol / 50e9) - 0.05147) < 1e-4
bw = 300e9; tc = vol / bw
t_flat = t_ideal + tc
t_ovl = t_ideal / 3 + max(2 * t_ideal / 3, tc)
assert abs(mfu_from_time(f["total_flops"], 8, 400e12, t_flat) - 0.1879) < 1e-3
assert abs(mfu_from_time(f["total_flops"], 8, 400e12, t_ovl) - 0.2736) < 1e-3

# ---- Q4 优化器状态切分 ----
gb = [zero_state_per_gpu(P7, st, 8)["total"] / 1e9 for st in range(4)]
for got, want in zip(gb, [112.0, 38.5, 26.25, 14.0]):
    assert abs(got - want) < 1e-6, (got, want)
assert abs(bytes_to_gib(112e9) - 104.308) < 1e-2
assert abs(3 * (7 / 8) * S / 1e9 - 36.75) < 1e-9

# ---- Q5/Q6/Q7 FSDP / TP / 2D（简化 FFN 设定）----
BT, dd, FF, bb, beta, Cc = 8192, 2560, 10240, 2, 50e9, 1e14
wbytes = 3 * dd * FF * bb
assert abs(wbytes / 1e6 - 157.2864) < 1e-9
ag = (8 - 1) / 8 * wbytes
assert abs(ag / 1e6 - 137.6256) < 1e-9
fwd = 6 * (BT / 8) * dd * FF
assert abs(fwd / Cc * 1e3 - 1.610612736) < 1e-9
assert abs((ag / beta) / (fwd / Cc) - 1.709) < 1e-3
assert abs(1 + 2 * BT * beta / (bb * Cc) - 5.096) < 1e-9
sact = BT * dd * bb
assert abs(sact / 1e6 - 41.94304) < 1e-9
assert abs(1 + 3 * FF * beta / (bb * Cc) - 8.68) < 1e-9
assert abs(1 + 6 * FF * beta / (bb * Cc) - 16.36) < 1e-9
ar8 = 2 * (8 - 1) / 8 * sact
assert abs(ar8 / 1e6 - 73.40032) < 1e-9
r = beta / (Cc * bb); A = 2 * BT; D = 3 * FF
assert abs((1 + A * r) * (1 + D * r) - 44.23328) < 1e-6
wstar = (A * (1 + D * r) + D) ** 2 / (4 * A * D)
assert abs(wstar - 14.8544) < 1e-3

# ---- Q8 alternate ring ----
assert abs((8 - 1) * 14e9 / 50e9 - 1.96) < 1e-12
assert abs(((8 - 1) * 14e9) / (2 * (8 - 1) / 8 * 14e9) - 4.0) < 1e-12

# ---- Q9/Q10 xl ----
Pxl = 32 * (4 * 2560 ** 2 + 3 * 2560 * 10240) + 2 * 10000 * 2560
assert Pxl == 3406643200
fx = training_flops(Pxl, tokens=4 * 2048, n_layers=32, hidden=2560, seq_len=2048)
assert abs(fx["total_flops"] - 1.8393600098304e14) < 1e7
assert abs(mfu_from_time(fx["total_flops"], 2, 1000e12, 0.60) - 0.15328) < 1e-5
assert abs(training_time_seconds(fx["total_flops"], 2, 1000e12, 0.4) - 0.22992) < 1e-6
act = activation_bytes(4, 2048, 2560, 32, 2, False)
assert abs(bytes_to_gib(act) - 42.5) < 1e-9
assert abs(bytes_to_gib(16 * Pxl) - 50.7629) < 1e-3
assert bytes_to_gib(16 * Pxl + act) > 80
assert abs(bytes_to_gib(16 * Pxl + activation_bytes(4, 2048, 2560, 32, 2, True)) - 53.2629) < 1e-3
Sxl = 2 * Pxl
assert abs(2 * (2 - 1) / 2 * Sxl / 50e9 - 0.136266) < 1e-5
assert abs(3 * (2 - 1) / 2 * Sxl / 50e9 - 0.204399) < 1e-5
print("WRITTEN_RUBRIC reference numbers: all assertions passed")
```

## 与现有脚手架的关系

- `selfcheck.py`（11 项）检查 `memory.py`、`flops.py`、`planner.py` 的算术实现；本文件是同一套
  约定的纸面推导与评分标准，不改变任何现有代码或自检行为。
- `planner.estimate_config` / `enumerate_plans` 可用于交叉核对 Q9 的 xl 显存与并行方案
  （注意 `estimate_config` 会把 KV cache 算进每卡显存）。
- 题目风格参考 Stanford CS336 Spring 2026 Assignment 2: Systems；具体数值以本仓库约定
  （BF16/FP16=2 B、16 B/param、1 GB=10^9 B、1 GiB=2^30 B）为准。

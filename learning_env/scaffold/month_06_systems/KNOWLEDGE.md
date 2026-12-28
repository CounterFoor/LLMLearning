# Month 06 知识详解 · 分布式训练与显存

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_06_systems.md`](../../monthly_tasks/month_06_systems.md)
> 本月代码：[`README.md`](README.md)、[`QA.md`](QA.md)（有提问时创建）
> 本文讲解本月任务涉及的**知识**，不是任务清单；实现步骤与门禁见任务卡。

## 0. 知识地图

| # | 知识点 | 对应代码 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | 训练显存账本 | `memory.py` | 7B/70B 手算误差 ≤25% |
| 2 | ZeRO-1/2/3 与 FSDP | `simulations/zero_fsdp.py` | 能说清每卡 shard 了什么 |
| 3 | DP / TP / PP / EP | `planner.py` | 能选组合并解释通信 |
| 4 | ring allreduce 通信量 | `simulations/ring_allreduce.py` | 能手算每 rank 字节 |
| 5 | PP bubble 与 1F1B | `simulations/pipeline_1f1b.py` | 能用公式算 bubble |
| 6 | FLOPs / MFU / 吞吐 | `flops.py` | 能算训练时间 |
| 7 | 激活重算与 FlashAttention | 任务卡第 3 周 | 能解释省显存不省计算 |

## 1. 训练显存账本

训练显存由五部分组成：

$$
M_{\text{total}}=M_{\text{param}}+M_{\text{grad}}+M_{\text{optim}}+M_{\text{act}}+M_{\text{tmp}}
$$

混合精度 + Adam 的经典账本（bf16/fp16 参数与梯度，fp32 master + m + v）：

$$
\begin{aligned}
\text{fp16 params} &= 2P\\
\text{fp16 grads} &= 2P\\
\text{fp32 master} &= 4P\\
\text{Adam }m &= 4P\\
\text{Adam }v &= 4P\\
\text{total} &= 16P\ \text{bytes/param}
\end{aligned}
$$

7B：`16 × 7e9 ≈ 112 GB`（十进制 GB）。70B：约 1.12 TB。

- 这就是“7B 全量训练要 112 GB”的来源；漏掉优化器状态会低估 3 倍以上。
- **GB vs GiB**：`112 GB ≈ 104.3 GiB`；论文/日志单位要看清。
- 激活取决于 `B、T、d、层数`，attention 还有 `T²` 项；KV（Key-Value，键值）cache 只在推理/长上下文训练时计入。

## 2. ZeRO-1/2/3 与 FSDP

ZeRO（Zero Redundancy Optimizer，零冗余优化器） 把训练状态切到多卡上，N = 数据并行度：

| 阶段 | 切分内容 | 每卡显存（7B, N=8, 一阶） |
| --- | --- | --- |
| 基线 | 不切 | ~112 GB |
| ZeRO-1 | 优化器状态 | 14+14 + 84/8 ≈ 38.5 GB |
| ZeRO-2 | + 梯度 | 14 + (84+14)/8 ≈ 26.3 GB |
| ZeRO-3 | + 参数 | 112/8 = 14 GB |

- ZeRO-1/2 仍然**每卡持有完整参数**；ZeRO-3 才切参数，前向/反向时按需 all-gather。
- FSDP（Fully Sharded Data Parallel，全分片数据并行） 是 PyTorch 的 ZeRO-3 式实现：参数分片、按层 all-gather、用完即释放。
- 切得越多，通信越多：ZeRO-3 每层都要 all-gather 参数、reduce-scatter 梯度。
- 常见误解：ZeRO-1 不省参数和梯度；ZeRO-2 不省参数。

## 3. DP / TP / PP / EP

| 并行 | 切什么 | 典型通信 | 适用 |
| --- | --- | --- | --- |
| DP（Data Parallelism，数据并行） | batch | 梯度 all-reduce | 模型能单卡放下 |
| TP（Tensor Parallelism，张量并行） | 层内权重矩阵 | 激活 all-reduce | 单层太大、节点内高带宽 |
| PP（Pipeline Parallelism，流水线并行） | 按层切 stage | 激活点对点传输 | 超深模型、跨节点 |
| EP（Expert Parallelism，专家并行） | MoE（Mixture of Experts，混合专家）专家 | all-to-all | 稀疏 MoE |

组合原则：

- TP 放节点内（NVLink，NVIDIA Link，NVIDIA 高速 GPU 互联；GPU = Graphics Processing Unit，图形处理器），PP/DP 放节点间；
- TP 太大时通信成瓶颈；PP 有 bubble；DP 受单卡显存限制；
- 实际大模型常见 `TP × PP × DP × EP` 组合，按拓扑和模型结构选。

## 4. Ring allreduce 通信量

N 个 rank、每个 rank 数据 S 字节，ring allreduce 的总通信量：

$$
\text{bytes per rank}\approx2\cdot\frac{N-1}{N}\cdot S
$$

- 两阶段：reduce-scatter + all-gather，各 `(N-1)/N * S`；
- 理想时间 `t = 2*(N-1)/N * S / bandwidth`；
- N 很大时趋近 `2S`，与 N 基本无关——这是 ring 的扩展性优势。

## 5. PP bubble 与 1F1B

把模型切成 P 个 stage，microbatch 数 M。1F1B（one-forward-one-backward）的 bubble 比例：

$$
\text{bubble\_fraction}=\frac{P-1}{M+P-1}
$$

- P 越大、M 越小，bubble 越严重；
- 增大 M 能填满流水线，但显存也增加；
- 任务卡点名的错误：用 `1/P` 当 bubble 比例。
- GPipe 是先全 forward 再全 backward，bubble 类似但显存更高；1F1B 交错执行，显存更低。

## 6. FLOPs、MFU 与吞吐

训练一个参数 N、token 数 D 的模型：

```text
FLOPs ≈ 6 N D
```

- forward：`2ND`；backward：`4ND`；
- 训练时间 `≈ 6ND / (GPU 数 × 单卡峰值 × MFU)`；
- **MFU**（Model FLOPs Utilization，模型浮点运算利用率）= 实际达到的 FLOPs（Floating Point Operations，浮点运算次数）/ 峰值 FLOPs，大模型训练常见 30%–50%。

注意：

- 用 FP8（8-bit Floating Point，8 位浮点）/稀疏峰值去算 BF16（Brain Floating Point 16，16 位脑浮点） dense 吞吐会高估；
- MoE（Mixture of Experts，混合专家） 的 `N` 要用**激活参数**；
- 通信、bubble、kernel 启动都会拉低实际吞吐。

## 7. 激活重算与 FlashAttention

- **激活重算（gradient checkpointing）**：不保存所有中间激活，反向时重算。显存从 O(层数) 降到 O(√层数) 或 O(1) 每段，代价是约多 1/3 前向计算。
- **FlashAttention**：分块计算、online softmax，不物化 `T×T` 矩阵，显存从 `O(T²)` 降到 `O(T)`；**FLOPs 基本不变**（甚至因重算略增），省的是 HBM（High Bandwidth Memory，高带宽显存） 读写。任务卡要求能解释“省显存不省 FLOPs”。

## 8. 常见错误清单

- 把 112 GB 写成 112 GiB（相差约 7%）。
- 漏算 optimizer state，低估 3 倍。
- 用稀疏/FP8 峰值算 dense BF16 吞吐。
- PP bubble 用 `1/PP` 而不是 `(PP-1)/(PP+M-1)`。
- 认为 ZeRO-1/2 会切参数。
- 用总参数算 MoE 的 FLOPs。
- 只算理论 cache/显存，忽略 allocator 碎片和临时 buffer。

## 9. 自检

- [ ] 手算 7B 混合精度 Adam 的 16P 账本，并换算成 GiB。
- [ ] 说出 ZeRO-1/2/3 各切了什么、每卡剩下什么。
- [ ] 给定 N、S、带宽，算 ring allreduce 每 rank 字节与时间。
- [ ] 给定 P、M，算 1F1B bubble 比例。
- [ ] 用 `6ND` 估算训练 FLOPs 与时间，并解释 MFU。
- [ ] 解释激活重算与 FlashAttention 各自的省显存机制。
- [ ] 设计一次 OOM（Out Of Memory，显存不足） 复现与解决记录。

## 10. 前沿模型连接

- **DeepSeek-V3 训练系统**（arXiv:2412.19437；来源 [`../../SOURCES.md`](../../SOURCES.md) §1/§3）：PP=16、EP=64（跨 8 节点）、ZeRO-1、无 TP；自定义 all-to-all，IB（InfiniBand，无限带宽网络）~50 GB/s、NVLink（NVIDIA Link，NVIDIA 高速 GPU 互联）~160 GB/s，每 token 最多发 4 节点；DualPipe（Dual Pipeline，双向流水线）bubble (PP/2−1)(F&B+B−3W)，参数内存 2×、激活 buffer PP+1；FP8 E4M3（Exponent 4, Mantissa 3）GEMM，激活按 1×128 tile、权重按 128×128 block scaling，每 128 元素提升到 CUDA（Compute Unified Device Architecture，统一计算设备架构）core 累加，相对 BF16 loss 误差 <0.25%。
- **DeepEP**（DeepSeek Expert Parallelism，DeepSeek 专家并行通信库；github.com/deepseek-ai/DeepEP）：2025-02-25 开源，支持 all-to-all dispatch/combine、NVLink/RDMA（Remote Direct Memory Access，远程直接内存访问）、FP8；V2 扩展到 EP2048。
- **推理系统**（`../../SOURCES.md` §3）：vLLM PagedAttention 固定 block + 页表，碎片 <4%，同延迟 2–4× 吞吐（arXiv:2309.06180）；continuous batching 迭代级调度，Orca 报告 36.9× 吞吐（USENIX OSDI 2022）；SGLang RadixAttention 用 radix tree 复用前缀 KV、LRU（Least Recently Used，最近最少使用）/引用计数，最高 5×（v1）/6.4×（NeurIPS）（arXiv:2312.07104）；投机解码由 draft 提议 K token、目标模型并行验证 + 拒绝采样，分布不变，T5-XXL 2–3×（arXiv:2211.17192）；PD（Prefill-Decode，预填充-解码）分离 DistServe 报告 7.4× 更多请求或 12.6× 更紧 SLO（Service Level Objective，服务级别目标）（arXiv:2401.09670）；服务指标 TTFT（Time To First Token，首 token 延迟）、TPOT（Time Per Output Token，每输出 token 耗时）、ITL（Inter-Token Latency，token 间延迟）、throughput、goodput（vLLM benchmark docs）；FP8 KV cache 减半 per-token KV，INT4 权重（GPTQ（GPT Quantization，GPT 量化）/AWQ（Activation-aware Weight Quantization，激活感知权重量化））主要加速带宽受限的 decode。
- **MLA（Multi-head Latent Attention，多头潜在注意力）推理惯例**：把 `W_UK` 吸收进 `W_Q`（利用结合律直接以 latent 计算部分 logits，避免显式上投影）；这是推理实现惯例，细节以官方实现为准。
- **动手**：P4（[`../../projects/p4_inference_lab/TASK.md`](../../projects/p4_inference_lab/TASK.md)）推理实验室；在 Mac 48GB 的 MPS（Metal Performance Shaders，Apple 的 GPU 计算后端）上测小模型吞吐/显存（tiny 配置可跑），多卡 FSDP/更大 GPU 实验仍租卡。

## 11. 延伸

- MoE 的 EP 与 all-to-all 见 Month 05 的 [`KNOWLEDGE.md`](../month_05_moe/KNOWLEDGE.md)。
- FlashAttention 的 tiling/online softmax 细节见 Month 07 的 [`KNOWLEDGE.md`](../month_07_synthesis/KNOWLEDGE.md)。

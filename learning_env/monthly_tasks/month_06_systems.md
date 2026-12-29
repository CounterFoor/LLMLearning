# 第 06 月 · 分布式训练与显存

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 06 月（共 18 月） |
| 阶段 | Phase 1 · 架构内化 |
| 能力重心 | 系统估算 + 工程 |
| 前置 | 第 05 月 + P3（小项目，[p3_tiny_moe](../projects/p3_tiny_moe/TASK.md)）：MoE 与稀疏模型 |
| 本月主线 | 显存账本 → DP（Data Parallelism，数据并行）/ZeRO（Zero Redundancy Optimizer，零冗余优化器）/FSDP（Fully Sharded Data Parallel，全分片数据并行） → TP（Tensor Parallelism，张量并行）/PP（Pipeline Parallelism，流水线并行）/EP（Expert Parallelism，专家并行） → FLOPs（Floating Point Operations，浮点运算次数）/MFU（Model FLOPs Utilization，模型浮点运算利用率）/吞吐 |
| 下月 | P4（小项目，[p4_inference_lab](../projects/p4_inference_lab/TASK.md)）→ 第 07 月：综合压力与项目提案 |

## 2. 本月能力目标

- 能手算 7B/70B 的参数、梯度、优化器状态、激活、KV（Key-Value，键值）cache。
- 能选择 DP（Data Parallelism，数据并行）/ZeRO（Zero Redundancy Optimizer，零冗余优化器）/FSDP（Fully Sharded Data Parallel，全分片数据并行）/TP（Tensor Parallelism，张量并行）/PP（Pipeline Parallelism，流水线并行）/EP（Expert Parallelism，专家并行） 组合，并解释通信代价。
- 能跑一次真实 FSDP（或单卡 checkpointing/offload）训练，故意制造 OOM（Out Of Memory，显存不足） 并解决。
- 能根据吞吐曲线列出 3 个瓶颈假设与验证方法。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 读 ZeRO / Megatron / FSDP；读 DeepSeek-V3 训练系统（PP=16、EP=64、ZeRO-1、无 TP） | 跑 `memory.py`/`planner.py` | 复算 7B/70B 显存表 | 写显存公式卡 |
| 2 | 读 1F1B / GPipe / 通信原语；对照 DualPipe、DeepEP（DeepSeek Expert Parallelism，DeepSeek 专家并行通信库）与 FP8 E4M3（Exponent 4, Mantissa 3）的 1×128/128×128 scaling | 跑 `simulations/` 四个模拟 | 记录 bubble/通信/分片 | 写并行选型表 |
| 3 | 读 FlashAttention/激活重算；读推理系统（PagedAttention / continuous batching / RadixAttention / 投机解码 / PD（Prefill-Decode，预填充-解码）分离） | 真跑 FSDP 或 checkpointing；制造 OOM | 记录吞吐/显存；在 P4 推理实验室与 Mac 48GB（Apple Silicon，MPS 后端）上测小模型吞吐/显存 | 写 OOM 排障记录 |
| 4 | 复习 | 修实现/测试 | 复核瓶颈 | 2h 纸上题 + 瓶颈假设测验 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_06/`）

1. 7B/70B 显存手算表（参数/梯度/优化器/激活/KV）。
2. 并行方案对比表：DDP（Distributed Data Parallel，分布式数据并行）/ZeRO-1/2/3/TP/PP 组合。
3. 一次 OOM 复现与解决记录（配置、现象、修复、吞吐）。
4. 吞吐曲线的 3 个瓶颈假设 + 验证方法。
5. 2h 测验答卷（含 `WRITTEN_QUESTIONS.md` 10 题手算与对照 `WRITTEN_RUBRIC.md` 的自评分）。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_06_systems/`
- 文件：`memory.py`、`flops.py`、`planner.py`、`demo.py`、`selfcheck.py`、`simulations/`、`WRITTEN_QUESTIONS.md`、`WRITTEN_RUBRIC.md`
- 命令：

```bash
python learning_env/scaffold/month_06_systems/selfcheck.py
python learning_env/scaffold/month_06_systems/demo.py
python learning_env/scaffold/month_06_systems/simulations/ring_allreduce.py
python learning_env/scaffold/month_06_systems/simulations/pipeline_1f1b.py
python learning_env/scaffold/month_06_systems/simulations/zero_fsdp.py
```

- 真实 FSDP/OOM lab 需要 torch + GPU（Graphics Processing Unit，图形处理器）或 CPU（Central Processing Unit，中央处理器） offload；记录命令与结果。
- 环境：本脚手架估算器与模拟为纯 NumPy，Mac 48GB 可直接跑；真实 FSDP/OOM lab 可在 Mac 48GB 的 MPS（Metal Performance Shaders，Apple 的 GPU 计算后端）上先跑 tiny/单卡 torch 显存与吞吐测试，多卡 FSDP/更大实验仍租卡。

### 纸上题（CS336 A2 风格）

不用 GPU，纸笔 + 计算器即可（参考 Stanford CS336 Spring 2026 Assignment 2: Systems 的
off-GPU 分析题；缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)）：

- 题目：[`../scaffold/month_06_systems/WRITTEN_QUESTIONS.md`](../scaffold/month_06_systems/WRITTEN_QUESTIONS.md)
  —— 10 题：激活重算分段/递归、混合精度累加与 master weight、DDP（Distributed Data Parallel，分布式数据并行）通信与重叠、
  优化器状态切分（ZeRO 各阶段与 CS336 sharded optimizer 通信量）、FSDP（Fully Sharded Data Parallel，全分片数据并行）、
  TP（Tensor Parallelism，张量并行）、2D FSDP×TP、alternate ring all-reduce、xl 模型 MFU/显存账本、0.60 s/step 诊断。
- 评分与参考数字：[`../scaffold/month_06_systems/WRITTEN_RUBRIC.md`](../scaffold/month_06_systems/WRITTEN_RUBRIC.md)
  —— 每题 0–3 分（共 30 分），含关键公式、参考数字、常见扣分点与可复跑校验片段。
- 用法：第 4 周先闭卷作答 2h，再逐题自评；≤1 分的题回 [`../scaffold/month_06_systems/KNOWLEDGE.md`](../scaffold/month_06_systems/KNOWLEDGE.md)
  第 8 节复习后重做。校验片段在 `month_06_systems/` 目录下运行，用 `memory.py`/`flops.py` 复算全部参考数字，
  期望输出 `WRITTEN_RUBRIC reference numbers: all assertions passed`。

## 6. 门禁（通过才进入下月新主题）

- [ ] 给定参数量/精度/并行策略，显存估算误差 ≤25%。
- [ ] 能指出 7B 在 8 卡上 ZeRO-1/2/3 的每卡 state，解释差异。
- [ ] 至少一次真实 OOM 复现与解决，有吞吐前后对比。
- [ ] `selfcheck.py` 11/11 PASS。
- [ ] `WRITTEN_QUESTIONS.md` 10 题自评 ≥24/30 且无 0 分题（按 `WRITTEN_RUBRIC.md` 的 0–3 分标准）。
- [ ] （可选）解释 DeepSeek-V3 为何选 PP=16 / EP=64 / ZeRO-1 / 无 TP，并各举一个推理加速技巧的收益来源。

## 7. 常见失败模式

- 把 112 GB 写成 112 GiB。
- 漏算 optimizer state，低估 3 倍。
- 用稀疏/FP8（8-bit Floating Point，8 位浮点）峰值算 dense BF16（Brain Floating Point 16，16 位脑浮点） 吞吐。
- PP bubble 用 1/PP 而不是 (PP-1)/(PP+M-1)。

## 8. 前沿模型连接

- **DeepSeek-V3 训练系统**（arXiv:2412.19437）：PP=16、EP=64（跨 8 节点）、ZeRO-1、无 TP；自定义 all-to-all，IB（InfiniBand，无限带宽网络）~50 GB/s、NVLink（NVIDIA Link，NVIDIA 高速 GPU 互联）~160 GB/s，每 token 最多发 4 节点；DualPipe bubble `(PP/2−1)(F&B+B−3W)`，参数内存 2×、激活 buffer `PP+1`；FP8 E4M3 GEMM，激活按 1×128 tile、权重按 128×128 block scaling，每 128 元素提升到 CUDA（Compute Unified Device Architecture，统一计算设备架构）core 累加，相对 BF16 loss 误差 <0.25%。
- **DeepEP**（github.com/deepseek-ai/DeepEP）：2025-02-25 开源的 EP 通信库，支持 all-to-all dispatch/combine、NVLink/RDMA（Remote Direct Memory Access，远程直接内存访问）、FP8；V2 扩展到 EP2048。
- **推理系统**（来源 `../SOURCES.md` §3）：vLLM PagedAttention 固定 block + 页表，碎片 <4%，同延迟 2–4× 吞吐（arXiv:2309.06180）；continuous batching 迭代级调度，Orca 报告 36.9× 吞吐（USENIX OSDI 2022）；SGLang RadixAttention 用 radix tree 复用前缀 KV、LRU/引用计数，最高 5×（v1）/6.4×（NeurIPS）（arXiv:2312.07104）；投机解码由 draft 提议 K token、目标模型并行验证 + 拒绝采样，分布不变，T5-XXL 2–3×（arXiv:2211.17192）；PD 分离 DistServe 报告 7.4× 更多请求或 12.6× 更紧 SLO（Service Level Objective，服务级别目标）（arXiv:2401.09670）；服务指标 TTFT（Time To First Token，首 token 延迟）、TPOT（Time Per Output Token，每输出 token 耗时）、ITL（Inter-Token Latency，token 间延迟）、throughput、goodput（vLLM benchmark docs）；FP8 KV cache 减半 per-token KV，INT4 权重（GPTQ（GPT Quantization，GPT 量化）/AWQ（Activation-aware Weight Quantization，激活感知权重量化））主要加速带宽受限的 decode。
- **MLA（Multi-head Latent Attention，多头潜在注意力）推理惯例**：把 `W_UK` 吸收进 `W_Q`（利用结合律直接以 latent 计算部分 logits，避免显式上投影）；这是推理实现惯例，细节以官方实现为准。
- **实验钩子**：P4（[`../projects/p4_inference_lab/TASK.md`](../projects/p4_inference_lab/TASK.md)）推理实验室；在 Mac 48GB（MPS）上测小模型吞吐/显存（tiny 配置可跑），多卡 FSDP/更大 GPU 实验仍租卡。

## 9. 与前后的关系

- 前置：第 05 月 + P3（小项目，[p3_tiny_moe](../projects/p3_tiny_moe/TASK.md)）：MoE（Mixture of Experts，混合专家） 与稀疏模型
- 后续：P4（小项目，[p4_inference_lab](../projects/p4_inference_lab/TASK.md)）→ 第 07 月：综合压力与项目提案
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。

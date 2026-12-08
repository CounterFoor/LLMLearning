# 第 06 月 · 分布式训练与显存

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 06 月（共 18 月） |
| 阶段 | Phase 1 · 架构内化 |
| 能力重心 | 系统估算 + 工程 |
| 前置 | 第 05 月：MoE 与稀疏模型 |
| 本月主线 | 显存账本 → DP（Data Parallelism，数据并行）/ZeRO（Zero Redundancy Optimizer，零冗余优化器）/FSDP（Fully Sharded Data Parallel，全分片数据并行） → TP（Tensor Parallelism，张量并行）/PP（Pipeline Parallelism，流水线并行）/EP（Expert Parallelism，专家并行） → FLOPs（Floating Point Operations，浮点运算次数）/MFU（Model FLOPs Utilization，模型浮点运算利用率）/吞吐 |
| 下月 | 第 07 月：综合压力与项目提案 |

## 2. 本月能力目标

- 能手算 7B/70B 的参数、梯度、优化器状态、激活、KV（Key-Value，键值）cache。
- 能选择 DP（Data Parallelism，数据并行）/ZeRO（Zero Redundancy Optimizer，零冗余优化器）/FSDP（Fully Sharded Data Parallel，全分片数据并行）/TP（Tensor Parallelism，张量并行）/PP（Pipeline Parallelism，流水线并行）/EP（Expert Parallelism，专家并行） 组合，并解释通信代价。
- 能跑一次真实 FSDP（或单卡 checkpointing/offload）训练，故意制造 OOM（Out Of Memory，显存不足） 并解决。
- 能根据吞吐曲线列出 3 个瓶颈假设与验证方法。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 读 ZeRO / Megatron / FSDP | 跑 `memory.py`/`planner.py` | 复算 7B/70B 显存表 | 写显存公式卡 |
| 2 | 读 1F1B / GPipe / 通信原语 | 跑 `simulations/` 四个模拟 | 记录 bubble/通信/分片 | 写并行选型表 |
| 3 | 读 FlashAttention/激活重算 | 真跑 FSDP 或 checkpointing；制造 OOM | 记录吞吐/显存 | 写 OOM 排障记录 |
| 4 | 复习 | 修实现/测试 | 复核瓶颈 | 2h 估算 + 瓶颈假设测验 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_06/`）

1. 7B/70B 显存手算表（参数/梯度/优化器/激活/KV）。
2. 并行方案对比表：DDP（Distributed Data Parallel，分布式数据并行）/ZeRO-1/2/3/TP/PP 组合。
3. 一次 OOM 复现与解决记录（配置、现象、修复、吞吐）。
4. 吞吐曲线的 3 个瓶颈假设 + 验证方法。
5. 2h 测验答卷。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_06_systems/`
- 文件：`memory.py`、`flops.py`、`planner.py`、`demo.py`、`selfcheck.py`、`simulations/`
- 命令：

```bash
python learning_env/scaffold/month_06_systems/selfcheck.py
python learning_env/scaffold/month_06_systems/demo.py
python learning_env/scaffold/month_06_systems/simulations/ring_allreduce.py
python learning_env/scaffold/month_06_systems/simulations/pipeline_1f1b.py
python learning_env/scaffold/month_06_systems/simulations/zero_fsdp.py
```

- 真实 FSDP/OOM lab 需要 torch + GPU（Graphics Processing Unit，图形处理器）或 CPU（Central Processing Unit，中央处理器） offload；记录命令与结果。

## 6. 门禁（通过才进入下月新主题）

- [ ] 给定参数量/精度/并行策略，显存估算误差 ≤25%。
- [ ] 能指出 7B 在 8 卡上 ZeRO-1/2/3 的每卡 state，解释差异。
- [ ] 至少一次真实 OOM 复现与解决，有吞吐前后对比。
- [ ] `selfcheck.py` 11/11 PASS。

## 7. 常见失败模式

- 把 112 GB 写成 112 GiB。
- 漏算 optimizer state，低估 3 倍。
- 用稀疏/FP8（8-bit Floating Point，8 位浮点）峰值算 dense BF16（Brain Floating Point 16，16 位脑浮点） 吞吐。
- PP bubble 用 1/PP 而不是 (PP-1)/(PP+M-1)。

## 8. 与前后的关系

- 前置：第 05 月：MoE（Mixture of Experts，混合专家） 与稀疏模型
- 后续：第 07 月：综合压力与项目提案
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。

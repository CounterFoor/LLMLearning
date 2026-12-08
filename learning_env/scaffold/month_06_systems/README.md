# Month 06 脚手架 · 显存、FLOPs 与并行方案估算

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 本月知识详解见 [`KNOWLEDGE.md`](KNOWLEDGE.md)：显存账本、ZeRO/FSDP、DP/TP/PP/EP、ring allreduce、PP bubble、FLOPs/MFU、激活重算。

> 对应任务卡：`../../monthly_tasks/month_06_systems.md`。完整计算器 + 练习，不是 TODO 桩。
> 所有公式都是一阶估算；面试里先给假设，再给数字。

## 文件

| 文件 | 作用 |
| --- | --- |
| `memory.py` | 参数/梯度/Adam 状态、激活、KV cache、ZeRO-1/2/3 每卡显存 |
| `flops.py` | 6ND、attention S² 项、GPU-hours、MFU、Chinchilla token 规则 |
| `planner.py` | 枚举 TP/PP/DP 组合，估算每卡显存与 pipeline bubble |
| `demo.py` | 7B 显存表、70B/64 卡方案表、0.1B-7B 的 FLOPs/GPU-hours |
| `selfcheck.py` | 10 项算术自检 |

## 快速验证

```bash
python selfcheck.py   # 期望：All checks PASS
python demo.py
```

## 核心公式

### 1. 训练状态（混合精度 Adam）

```text
BF16 params 2 B + BF16 grads 2 B + FP32 master 4 B + Adam m 4 B + Adam v 4 B
= 16 B/param
```

7B：`16 * 7e9 = 112e9 B = 104.3 GiB`（注意 GiB 与 GB 的换算）。

ZeRO（world size = W）：

```text
DDP:    params + grads + optimizer
ZeRO-1: params + grads + optimizer/W
ZeRO-2: params + (grads + optimizer)/W
ZeRO-3: (params + grads + optimizer)/W
```

### 2. 激活值

常用一阶估算（Megatron 线）：

```text
无 checkpointing: 34 * batch * seq * hidden * n_layers * dtype_bytes
有 checkpointing:  2 * batch * seq * hidden * n_layers * dtype_bytes
```

这是量级估算；真实值随 attention 实现、sequence parallel、融合 kernel 变化。

### 3. KV cache

```text
2 * batch * seq * n_layers * n_kv_heads * head_dim * dtype_bytes
```

### 4. FLOPs

```text
训练：6 * N * D        （forward 2ND + backward 4ND）
推理：2 * N * D
attention 额外项：12 * n_layers * hidden * tokens * seq_len
GPU-hours = FLOPs / (peak_flops_per_gpu * MFU * 3600)
```

### 5. Pipeline bubble

```text
bubble = (PP - 1) / (PP + microbatches - 1)
```

PP=8、M=8 时 bubble=46.67%；1F1B 与 GPipe 的渐近 bubble 相同，1F1B 的收益
主要在峰值激活内存（见 `month_06_systems/simulations/pipeline_1f1b.py`）。

## 练习

1. 先手算再跑：7B 模型在 8 卡上 ZeRO-3 + checkpointing 的每卡显存；与
   `demo.py` 的 `14.29 GiB` 对照。
2. 把 sequence 从 2K 翻到 8K、batch 从 1 翻到 4，分别估算激活和 KV cache
   的变化倍数；哪些项是线性、哪些是平方？
3. 70B 模型在 64×80G 上，为什么 `TP=8, PP=1, DP=8` 比 `TP=1, PP=1, DP=64`
   更省激活但 state 相同？TP 和 ZeRO-3 分别在切什么？
4. 0.1B 模型、20B tokens，峰值 400 TFLOPS/GPU、MFU 0.4：估算 GPU-hours，
   并给出 200-500 GPUh 预算下能做几组消融。再用 H100 实际口径（989 TFLOPS
   dense BF16、MFU 30–40%）重算一遍：约 8–11 GPUh/run，而不是 29。
5. 面试题：FP16→FP8 时，权重、激活、KV cache、通信量、FLOPs 各自怎么变？
   哪些是真实加速，哪些只是省显存？

## 常见错误

- 把 112 GB 写成 112 GiB：`112e9 / 2^30 = 104.3 GiB`。
- 漏掉 optimizer state：只算 params+grads 会低估 3 倍。
- 把 attention 的 S² 项当成线性：长序列下它会主导。
- 用 vendor 的稀疏/FP8 峰值算 dense BF16 的吞吐。
- PP 的 bubble 用 `1/PP`：正确分母是 `PP + M - 1`。

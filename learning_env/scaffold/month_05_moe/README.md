# Month 05 脚手架 · MoE 路由、负载均衡与 all-to-all 估算

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 本月知识详解见 [`KNOWLEDGE.md`](KNOWLEDGE.md)：总/激活参数、top-k 路由、aux loss、aux-loss-free、EP 通信、主流 MoE 差异。

> 对应任务卡：`../../monthly_tasks/month_05_moe.md`。完整参考实现 + 可视化 demo，不是 TODO 桩。

> 动手强化见 P3（小项目）：[`../../projects/p3_tiny_moe/TASK.md`](../../projects/p3_tiny_moe/TASK.md)（tiny MoE 对比 aux 与 aux-loss-free bias，衔接 Month 05 → Month 06）。

## 文件

| 文件 | 作用 |
| --- | --- |
| `moe.py` | top-k 路由、专家利用率、Switch 式 aux loss、aux-loss-free bias 更新、小 MoE 层 |
| `comm_cost.py` | dispatch/combine 字节数、传输时间、EP 摘要 |
| `demo.py` | 路由统计、偏斜路由的 bias 自平衡、100/400/900 Gbps 的 all-to-all 时间 |
| `selfcheck.py` | 7 项自检 |

## 快速验证

```bash
python selfcheck.py   # 期望：All checks PASS
python demo.py        # 期望：偏斜 1.95x -> 均衡 1.02x；256 MiB @ 100Gbps = 21.47ms
```

> 环境：本月脚本为 NumPy，Mac 48GB 可直接跑；P3 的 tiny MoE 可在 MPS（Metal Performance Shaders，Apple 的 GPU 计算后端）上跑，较大 MoE/多卡 EP 实验仍租卡。

## 机制

### 1. 路由

每个 token 的 router logits 是 `x @ W_gate`（DeepSeek-V3 用 sigmoid affinity，
这里简化为 softmax），取 top-k 后把 k 个 gate 重新归一化。`n_kv_heads` 的
类比：专家数 E、每 token 激活 k 个，计算量约是稠密层的 `k/E`，但通信和负载
均衡是新的系统问题。

DeepSeekMoE 的两个设计点是**细粒度专家**（把专家切得更小、激活更多个，
组合更灵活）和**共享专家**（始终激活，捕捉通用知识，减少 routed experts 的
冗余）。DeepSeek-V3 的公开配置是 **256 个 routed experts + 1 个 shared
expert、每 token top-8**，训练时 **EP=64**（跨 8 个节点）。具体版本以论文/
config 为准。

### 2. 辅助损失（aux loss）

Switch Transformer 式：

$$
\text{aux}=E\sum_i f_i p_i
$$

其中 $f_i$ 是 top-1 路由到专家 $i$ 的 token 比例，$p_i$ 是 router 给专家 $i$ 的平均概率。

均匀路由时 `aux = 1.0`；全部涌向一个专家时趋于 `E`。它是加在语言模型 loss
上的正则项，会和主目标竞争梯度。

### 3. aux-loss-free 负载均衡

DeepSeek-V3 的做法：给每个专家一个只用于**路由选择**的 bias `b_i`，
`score_i = affinity_i + b_i`，不进入 gate 值、也不进 loss。每一步结束后：

专家过载（$\text{count}>\operatorname{mean}$）：$b_i\leftarrow b_i-\gamma$；
专家欠载（$\text{count}<\operatorname{mean}$）：$b_i\leftarrow b_i+\gamma$。

方向别搞反：bias 是加到路由分数上的，降低过载专家的 bias 才能让它少被选中。
`demo.py` 从 `[5,3,0,0]` 的偏斜 bias 出发，400 步后计数从 `[500,436,48,40]`
变为约 `[254,258,260,252]`。

### 4. all-to-all

EP 下 token 要发往持有目标专家的 rank；forward 的 dispatch 和 combine 各一次：

$$
\text{bytes}=2\cdot N_{\text{tokens}}\cdot\text{top\_k}\cdot d_{\text{model}}\cdot\text{dtype\_bytes}
$$

8192 tokens、hidden=4096、top-2、fp16：`2 * 8192 * 2 * 4096 * 2 = 256 MiB`。
100 Gbps 理想传输 21.47 ms；真实值受拥塞、路由偏斜和 NCCL 协议影响。

## 练习

1. 手算：E=64、top-6、hidden=7168、tokens=32768、fp16 的 dispatch+combine
   字节数和 400 Gbps 下的理想时间。
2. 给 `MoELayer` 加 capacity factor 和 token dropping，观察 dropped token
   比例随 capacity 的变化。
3. 把 softmax gating 改成 sigmoid affinity（DeepSeek-V3 风格），比较路由
   分布和 aux loss。
4. 加 shared expert（始终激活）并解释它和 routed experts 的分工。
5. 面试题：为什么 MoE 的“参数量”和“激活参数量”要分开报？EP 的通信量由
   什么决定？负载不均衡如何诊断（专家计数、token drop rate、all-to-all 时间）？

## 常见错误

- 把 top-k 的 gate 不归一化就直接加权：输出尺度会随 k 变化。
- aux loss 用 top-k 全部 assignment 算 f_i，而不是 top-1：定义要一致。
- bias 更新方向反了：过载专家应该降 bias。
- 只算 dispatch 不算 combine，通信量少一半。
- 用“总参数量”估算 MoE 的 FLOPs：应按激活参数量（shared + top-k routed）。

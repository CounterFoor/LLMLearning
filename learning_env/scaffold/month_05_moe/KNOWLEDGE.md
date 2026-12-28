# Month 05 知识详解 · MoE 与稀疏模型

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_05_moe.md`](../../monthly_tasks/month_05_moe.md)
> 本月代码：[`README.md`](README.md)、[`QA.md`](QA.md)（有提问时创建）
> 本文讲解本月任务涉及的**知识**，不是任务清单；实现步骤与门禁见任务卡。

## 0. 知识地图

| # | 知识点 | 对应代码 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | 总参数 vs 激活参数、FLOPs | `moe.py` | 能算给定配置的激活 FLOPs |
| 2 | top-k 路由与 gate 归一化 | `moe.py` | 能解释 k 对输出的影响 |
| 3 | aux（auxiliary，辅助）loss 与负载均衡 | `moe.py` | 能写出 f_i、P_i 的定义 |
| 4 | aux-loss-free bias | `moe.py` | 能解释梯度与路由的分离 |
| 5 | capacity factor 与 token drop | `moe.py` | 能画 drop 比例 vs capacity |
| 6 | EP（Expert Parallelism，专家并行）all-to-all 通信估算 | `comm_cost.py` | 能手算字节与理想时间 |
| 7 | DeepSeekMoE/Mixtral/Qwen3-MoE 差异 | 任务卡第 1 周 | 能说出设计取舍 |

## 1. 总参数 vs 激活参数

MoE（Mixture of Experts，混合专家） 把 FFN（Feed-Forward Network，前馈网络） 换成 E 个专家，每个 token 只激活其中 top-k 个：

$$
N_{\text{total}}\approx N_{\text{dense}}+E\cdot N_{\text{expert}},\qquad
N_{\text{active}}\approx N_{\text{dense}}+k\cdot N_{\text{expert}}
$$

例：Mixtral 8×7B 总参数约 46.7B，但每 token 只激活约 12.9B。**显存按总参数算，FLOPs（Floating Point Operations，浮点运算次数） 按激活参数算**，这是 MoE 最容易被问混的一点。

训练 FLOPs 的一阶估算：

$$
\text{FLOPs}\approx6\cdot N_{\text{active}}\cdot N_{\text{tokens}}
$$

系数 6 来自 forward 2ND + backward 4ND。

## 2. top-k 路由

$$
\begin{aligned}
\text{logits} &= XW_g &&(B\cdot T,E)\\
\text{topk\_idx} &= \operatorname{topk}(\text{logits})\\
\text{weights} &= \operatorname{softmax}\left(\text{logits}[\text{topk\_idx}]\right)\\
\text{output} &= \sum_{i\in\text{topk}}\text{weights}_i\cdot\operatorname{Expert}_i(X)
\end{aligned}
$$

要点：

- **归一化范围**：对选中 k 个专家做 softmax（或先全量 softmax 再取 top-k 后重归一化），不同实现约定不同，必须一致。
- `top_k=1`（Switch）最省算力，`top_k=2` 更稳；k 越大，激活参数越多，负载越均衡但越贵。
- **不归一化**会让输出尺度随 k 变化，是常见 bug。

## 3. aux loss 与负载均衡

如果路由总挑少数专家，会出现“专家坍缩”：少数专家过载，其余闲置，并行时负载不均。

Switch Transformer 的 aux loss：

$$
f_i=\frac{1}{T}\sum_{t=1}^{T}\mathbf{1}[\text{token }t\text{ selects }i],
\qquad
P_i=\frac{1}{T}\sum_{t=1}^{T}\text{gate\_prob}_i(t)
$$
$$
L_{\text{aux}}=\alpha E\sum_{i=1}^{E}f_iP_i
$$

- `f_i` 与 `P_i` 的乘积鼓励两者都均匀；
- 必须明确 `f_i` 用的是 **top-k 全部 assignment** 还是仅 top-1，定义不一致会导致数值对不上；
- 常见改进：expert-choice 路由、sequence-wise balance loss。

## 4. aux-loss-free bias

DeepSeek-V3 的做法：给每个专家一个**不参与梯度**的偏置 `b_i`，加到路由 logits 上：

$$
\text{logits}'_i=\text{logits}_i+b_i
$$

- 每个训练步根据专家负载更新：过载专家 `b_i -= γ`，欠载专家 `b_i += γ`；
- 更新方向**不能反**：过载要降低被选中的概率；
- 因为 `b_i` 不走反向传播，不会干扰主任务梯度，避免 aux loss 与语言建模目标的冲突。

理解重点：aux loss 通过**梯度**影响路由；aux-loss-free 通过**非梯度的反馈控制**影响路由。

## 5. capacity factor 与 token drop

为限制每个专家处理的 token 数：

$$
\text{capacity}=\left\lceil\text{capacity\_factor}\cdot
\frac{N_{\text{tokens per batch}}}{E}\right\rceil
$$

超过 capacity 的 token 被丢弃（或走残差直通）。`capacity_factor` 越小越省显存/通信，但 drop 越多、质量下降。任务卡要求画 **dropped token 比例 vs capacity** 曲线，理解拐点。

## 6. Expert Parallelism 与 all-to-all

MoE 的专家可以分到不同 GPU（Graphics Processing Unit，图形处理器），即 EP（Expert Parallelism，专家并行）。每个 token 需要：

1. **dispatch**：把 token 发给它选中的专家所在 rank；
2. 专家计算；
3. **combine**：把结果收回原 rank。

理想通信量（每层，单向）：

$$
\text{bytes}\approx N_{\text{tokens}}\cdot\text{top\_k}\cdot d_{\text{model}}\cdot\text{dtype\_bytes}
$$

- 一个完整前向包含 dispatch + combine，约 `2×` 上式；
- 每 rank 只发往其余 `EP-1` 个 rank，链路带宽按实际拓扑计算；
- 理想传输时间 `t = bytes / bandwidth`；实际还要加延迟、拥塞、kernel 启动开销。

**只算 dispatch 不算 combine** 是任务卡点名的常见错误。

## 7. 主流 MoE 设计差异

| 模型 | 路由/专家 | 特点 |
| --- | --- | --- |
| Switch Transformer | top-1 | 最早的大规模稀疏 MoE，简单但均衡压力大 |
| Mixtral 8×7B | 8 专家、top-2 | 每层独立路由，工程成熟 |
| DeepSeekMoE | 细粒度专家 + 共享专家 | 专家更细、共享专家吸收通用知识；V3 用 aux-loss-free |
| Qwen3-MoE | 大专家数 + top-k | 以官方 config 为准，强调激活参数效率 |

设计取舍始终是三角：**质量（专家数/粒度）、成本（激活参数/通信）、均衡难度（路由策略）**。

## 8. 常见错误清单

- top-k gate 不归一化，输出尺度随 k 变化。
- aux loss 的 `f_i` 用 top-k 全部 assignment，却与只用 top-1 的定义比较。
- bias 更新方向反了（过载专家应该降 bias）。
- 只算 dispatch 不算 combine，通信量少一半。
- 用总参数算 FLOPs，或反过来用激活参数估显存。
- 忽略 token drop，把理论吞吐当实际吞吐。

## 9. 自检

- [ ] 给定 E、top-k、单专家参数量，分别算总参数、激活参数、训练 FLOPs。
- [ ] 写出 aux loss 的 `f_i`、`P_i`，说明为什么乘积能促进均衡。
- [ ] 解释 aux-loss-free 的 bias 为什么不走梯度、更新方向是什么。
- [ ] 给定 tokens/top-k/d_model/dtype/EP，算 all-to-all 字节与理想时间。
- [ ] 设计一个专家负载不均衡的诊断方案（指标、阈值、干预）。
- [ ] 说出 DeepSeekMoE 与 Mixtral 的两个关键差异。

## 10. 前沿模型连接

- **来源**：以下事实见 [`../../SOURCES.md`](../../SOURCES.md) §1–§2。
- **DeepSeekMoE**：细粒度专家 + shared expert；16B 模型用约 40% 算力匹配 LLaMA2 7B（arXiv:2401.06066）。
- **aux-loss-free**：给路由分数加 load-adjusted bias、不用 aux loss；验证到 3B/200B tokens，DeepSeek-V3 采用（arXiv:2408.15664）。
- **主流配置**：DeepSeek-V3 256 routed + 1 shared、top-8，671B/37B（arXiv:2412.19437）；Qwen3 MoE 128 experts、top-8、无 shared（arXiv:2505.09388）；Kimi K2 384 routed + 1 shared、top-8，1T/32B（arXiv:2507.20534）；GLM-4.5 160 experts、top-8+1，loss-free balancing + 1 层 MTP（Multi-Token Prediction，多 token 预测）（arXiv:2508.06471）；Llama 4 top-1 MoE + shared（Hugging Face blog llama4-release）；gpt-oss 128/32 experts、top-4（OpenAI gpt-oss model card）；Mixtral 8x7B 8 experts top-2（arXiv:2401.04088）；Switch Transformer top-1 + aux（arXiv:2101.03961）。
- **动手**：P3（[`../../projects/p3_tiny_moe/TASK.md`](../../projects/p3_tiny_moe/TASK.md)）跑 tiny MoE，对比 aux loss 与 aux-loss-free bias 的专家利用率/均衡曲线；tiny 配置可在 Mac 48GB MPS 上跑，较大 MoE/多卡 EP 仍租卡。

## 11. 延伸

- 显存与并行（EP 只是其中一维）见 Month 06 的 [`KNOWLEDGE.md`](../month_06_systems/KNOWLEDGE.md)。
- DeepSeekMoE 的设计追问见 Month 17 的 [`KNOWLEDGE.md`](../month_17_deepseek_deepdive/KNOWLEDGE.md)。

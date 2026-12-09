# Month 17 知识详解 · DeepSeek 设计选择三层追问

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_17_deepseek_deepdive.md`](../../monthly_tasks/month_17_deepseek_deepdive.md)
> 本月代码：[`README.md`](README.md)、[`QA.md`](QA.md)（有提问时创建）
> 本文讲解本月任务涉及的**知识**，不是任务清单；执行步骤与门禁见任务卡。

## 0. 知识地图

| # | 设计点 | 一句话 | 三层要求 |
| --- | --- | --- | --- |
| 1 | MLA | 低秩 KV（Key-Value，键值）压缩 + 解耦 RoPE（Rotary Position Embedding，旋转位置编码） | 是什么 → 为什么 → 为什么不是 MHA/GQA/MQA |
| 2 | DeepSeekMoE | 细粒度专家 + 共享专家 + aux-loss-free | 为什么不是稠密/Mixtral |
| 3 | MTP | 多 token 预测 | 为什么不是单 token |
| 4 | FP8 | 混合精度训练 | 为什么不是纯 BF16 |
| 5 | DualPipe | 双向流水并行 | 为什么不是 1F1B |
| 6 | GRPO | 组相对策略优化 | 为什么不是 PPO |

## 1. MLA

**是什么**：MLA（Multi-head Latent Attention，多头潜在注意力）把 K/V 压到共享低秩 latent `c_kv`，再上投影出每头 K/V；位置 key `K_R` 从 hidden state 单独投影并经 RoPE（Rotary Position Embedding，旋转位置编码），不经过压缩。

$$
\begin{aligned}
c_{\text{kv}} &= XW_{\text{DKV}}\\
K_C &= c_{\text{kv}}W_{\text{UK}}\\
V_C &= c_{\text{kv}}W_{\text{UV}}\\
K_R &= \operatorname{RoPE}\left(XW_{\text{KR}}\right)\\
\text{cache} &= (d_c+d_{\text{rope}})\cdot n_{\text{layers}}\cdot\text{dtype\_bytes}
\end{aligned}
$$

缓存 $c_{\text{kv}}$ 与 $K_R$。

**为什么**：decode 受 KV cache 带宽限制；压缩后每 token 每层只存 576 个元素（512 + 64），官方报告相对 67B 减少 93.3%。

**为什么不是替代方案**：

- 不是 MHA（Multi-Head Attention，多头注意力）：cache 太大；
- 不是 GQA（Grouped-Query Attention，分组查询注意力）/MQA（Multi-Query Attention，多查询注意力）：它们靠减少 KV 头数省 cache，表达能力损失更直接；MLA（Multi-head Latent Attention，多头潜在注意力） 用低秩 latent 保留每头上投影能力；
- 不是“去掉 Q”：Q 仍在，只是也做低秩投影。

## 2. DeepSeekMoE

**是什么**：DeepSeekMoE（DeepSeek Mixture of Experts，DeepSeek 混合专家）的专家切得更细（fine-grained），并设共享专家（shared experts）吸收通用知识；V3 用 aux（auxiliary，辅助）loss-free 负载均衡。

**为什么**：细粒度提高专家专业化；共享专家减少冗余；aux-loss-free 避免均衡损失与语言建模目标的梯度冲突。

**为什么不是替代方案**：

- 不是稠密模型：激活参数少，训练/推理更省；
- 不是 Mixtral 式少量大专家：DeepSeekMoE 的专家更多更细，路由组合空间更大，但通信/调度更复杂。

## 3. MTP（Multi-Token Prediction）

**是什么**：MTP（Multi-Token Prediction，多 token 预测）训练时让模型一次预测未来多个 token（用顺序预测模块保持因果链），而不只预测下一个。

**为什么**：更密集的训练信号，迫使模型规划更远的表示；推理时可辅助投机解码（speculative decoding）。

**为什么不是单 token**：单 token 目标信号稀疏；MTP（Multi-Token Prediction，多 token 预测） 提供额外监督，但增加训练计算/显存，且不是所有任务都受益。

## 4. FP8 混合精度训练

**是什么**：大部分矩阵乘用 FP8（8-bit Floating Point，8 位浮点）格式（E4M3：4 位指数 + 3 位尾数；E5M2：5 位指数 + 2 位尾数），关键累加/归一化保持高精度；配合分块缩放（per-block scaling）控制动态范围。

**为什么**：FP8 降低显存与带宽，提升吞吐；DeepSeek-V3 报告了大规模 FP8 训练的稳定性方案。

**为什么不是纯 BF16（Brain Floating Point 16，16 位脑浮点）**：BF16 更稳但更贵；FP8 需要精细的缩放与回退策略，数值风险更高。

## 5. DualPipe

**是什么**：DualPipe（Dual Pipeline，双向流水线）是双向流水并行，前向/反向与 all-to-all 通信重叠，减少流水 bubble。

**为什么**：MoE（Mixture of Experts，混合专家） 的 all-to-all 通信很重；DualPipe 让计算与通信重叠，提升 GPU（Graphics Processing Unit，图形处理器） 利用率。

**为什么不是 1F1B（one forward, one backward，一前一后调度）**：1F1B 的 bubble 比例为 `(P-1)/(M+P-1)`，且不专门处理 all-to-all 重叠；DualPipe 针对跨节点 MoE 通信做了调度优化，但实现更复杂。

## 6. GRPO

**是什么**：GRPO（Group Relative Policy Optimization，组相对策略优化）对同一 prompt 采样一组回答，用组内相对奖励作为 advantage，不需要 critic。

**为什么**：省掉 value model，降低显存与工程复杂度；组内标准化提供 baseline。

**为什么不是 PPO（Proximal Policy Optimization，近端策略优化）**：PPO 需要 critic 和更复杂的 advantage 估计；GRPO（Group Relative Policy Optimization，组相对策略优化） 更轻，但组采样成本随 group size 增长，且方差估计依赖组大小。

## 7. 项目追问链

项目回答统一用：

```text
问题 → 假设 → 证据 → 替代解释 → 边界 → 下一步
```

每个回答留一个可追问点；被问住时承认不确定，并给出验证方法，不编数字。

## 8. 常见错误清单

- 背标准答案，遇到追问就崩。
- 编造论文数字/版本。
- 只讲成功，不讲失败和边界。
- 不录音，无法发现表达问题。
- 把 MLA 说成“去掉 Q”或“极端 MQA”。
- 把 MTP 说成推理加速的唯一手段。

## 9. 自检

- [ ] 对 6 个设计点各写“是什么/为什么/为什么不是替代”三层。
- [ ] 手算 MLA 的 576 元素与 93.3% 的来源。
- [ ] 解释 DeepSeekMoE 的细粒度 + 共享专家 + aux-loss-free。
- [ ] 说明 MTP 的训练收益与推理用途。
- [ ] 解释 FP8 的缩放策略与数值风险。
- [ ] 说明 DualPipe 相对 1F1B 的优化点。
- [ ] 用“问题—假设—证据—替代—边界—下一步”回答一个项目追问。

## 10. 延伸

- MLA 与注意力变体见 Month 03 的 [`KNOWLEDGE.md`](../month_03_attention_variants/KNOWLEDGE.md)。
- MoE 基础见 Month 05 的 [`KNOWLEDGE.md`](../month_05_moe/KNOWLEDGE.md)。
- GRPO 推导见 Month 04 的 [`KNOWLEDGE.md`](../month_04_post_training/KNOWLEDGE.md)。
- 系统与并行见 Month 06 的 [`KNOWLEDGE.md`](../month_06_systems/KNOWLEDGE.md)。

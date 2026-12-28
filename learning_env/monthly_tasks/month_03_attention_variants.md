# 第 03 月 · 注意力变体与 KV cache

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 03 月（共 18 月） |
| 阶段 | Phase 1 · 架构内化 |
| 能力重心 | 机制理解 + 系统估算 |
| 前置 | 第 02 月 + P0（小项目，[p0_nanogpt_bridge](../projects/p0_nanogpt_bridge/TASK.md)）：MHA forward/backward 与对齐测试 |
| 本月主线 | MQA / GQA / MLA / RoPE：用 cache 与质量 trade-off 解释选型 |
| 下月 | P1（小项目，[p1_attention_variants_gpt](../projects/p1_attention_variants_gpt/TASK.md)）→ 第 04 月：后训练与强化学习 |

## 2. 本月能力目标

- 能从零推导 MHA（Multi-Head Attention，多头注意力） / MQA（Multi-Query Attention，多查询注意力） / GQA（Grouped-Query Attention，分组查询注意力） 的 KV（Key-Value，键值）cache 公式，并算给定配置的每 token 显存。
- 能实现 GQA/MQA（`n_kv_heads` 参数化），解释 `n_heads / n_kv_heads` 的比例关系。
- 能解释 MLA（Multi-head Latent Attention，多头潜在注意力） 的低秩压缩、解耦 RoPE（Rotary Position Embedding，旋转位置编码） key，以及它为什么不是“更极端的 MQA”。
- 能对 RoPE / PI（Position Interpolation，位置插值） / NTK（Neural Tangent Kernel，神经正切核） / YaRN（Yet another RoPE extensioN，另一种 RoPE 扩展方法） 的长上下文外推说出适用条件与失效边界。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 读 DeepSeek-V2 §2.1、GQA 论文；画投影维度图；对照 GLM-4.5（GQA 96/8 + QK-Norm（Query-Key Normalization，查询-键归一化））与 Qwen3（全系 QK-Norm） | 跑通 `variants.py`，手推 cache 公式 | 先预测 Llama-3-8B 8K cache，再跑 demo 对照 | 写 1 页 cache 公式卡 |
| 2 | 读 RoPE / YaRN；理解相对位置性质；对照 Llama 4 iRoPE（interleaved Rotary Position Embedding，交错旋转位置编码）、gpt-oss（滑窗与全注意力交替 + attention sinks + YaRN×32） | 实现带 cache 的逐 token 解码或 MLA forward | 验证逐 token 与全序列输出一致 | 写 MLA vs GQA/MQA trade-off 卡 |
| 3 | 读稀疏/滑窗/线性注意力的代表工作；对照 NSA（Native Sparse Attention，原生稀疏注意力）、DeepSeek-V3.2-Exp DSA（DeepSeek Sparse Attention，DeepSeek 稀疏注意力，top-k=2048）、Qwen3-Next、MiniMax-01 | 做 seq len 2K/8K/32K 的 cache/吞吐 sweep | 记录 cache 与吞吐曲线；写 1 页前沿 attention 选型对比（见 §8） | 写选型表：什么场景选什么 |
| 4 | 复习本月公式卡 | 修一个实现/测试 | 复核 sweep 结果 | 2h 闭卷测验 + 复盘 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_03/`）

1. KV cache 公式卡（标准 / GQA / MLA + 一个手算例子）。
2. GQA/MQA 实现或等价代码改动 + 自检输出；MLA forward（`mla_lab.py`）跑通。
3. seq len sweep 表（至少 3 个长度）与解释。
4. DeepSeek-V2 / GQA / RoPE 阅读笔记（每篇 5–10 条）。
5. 2h 闭卷测验答卷与错题本。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_03_attention_variants/`
- 文件：`variants.py`（MHA/MQA/GQA + RoPE + cache）、`selfcheck.py`、`demo.py`、`README.md`
- 命令：

```bash
python learning_env/scaffold/month_03_attention_variants/selfcheck.py
python learning_env/scaffold/month_03_attention_variants/demo.py
python learning_env/scaffold/month_03_attention_variants/mla_lab.py --check
```

- 进阶练习：实现 MLA forward（down/up projection + 解耦 RoPE）或 cached decoding；
  不要求在脚手架里留 TODO，自己新建文件即可。
- 环境：`variants.py`/`demo.py`/`selfcheck.py` 为 NumPy，Mac 48GB 可直接跑；P1 的 tiny 配置可在 Apple Silicon 的 MPS（Metal Performance Shaders，Apple 的 GPU 计算后端）上跑，较大模型/真实 GPU 实验仍租卡。

## 6. 门禁（通过才进入下月新主题）

- [ ] 白板推导 MLA cache/token = (d_c + d_rope) × n_layers × bytes，并解释每一项。
- [ ] 给定 GQA 配置（如 32 Q / 8 KV / 128 head_dim / 32 层 / fp16）手算 cache，误差 0。
- [ ] 能回答“为什么不是直接 MHA / 更极端的 MQA”，说出质量、cache、实现复杂度三个维度。
- [ ] `selfcheck.py` 7/7 PASS。
- [ ] （可选）写一页前沿 attention 选型对比（§8：QK-Norm / iRoPE / gpt-oss / NSA / DSA / Qwen3-Next / MiniMax-01）。

## 7. 常见失败模式

- 把 `n_heads` 当 `n_kv_heads`：Wk/Wv 输出维度会错。
- RoPE 加到 V 上：只有 Q/K 需要旋转。
- cache 公式漏乘 `n_layers` 或 `dtype_bytes`。
- 只背“MLA 省 93.3%”，说不出 576 个元素和低秩瓶颈。

## 8. 前沿模型连接

- **基线**：GQA 已是现代开源模型默认（Llama 3 8B/70B/405B 均 8 KV heads，arXiv:2407.21783）；前沿模型主要在 GQA/MHA 之上改归一化、位置编码与稀疏/线性结构（来源 `../SOURCES.md` §2）。
- **QK-Norm 稳定**：Qwen3 全系 QK-Norm（arXiv:2505.09388）；GLM-4.5 GQA 96/8 + QK-Norm（arXiv:2508.06471）；Gemma 3 由 Gemma 2 的 soft-cap attention logits 50 / 最终 logits 30 改用 QK-Norm（arXiv:2408.00118 / arXiv:2503.19786）。
- **位置编码混合**：Llama 4 iRoPE = 3 层 chunked RoPE（chunk 8192）+ 1 层 NoPE（No Positional Encoding，无位置编码）全注意力（Hugging Face blog llama4-release，2025-04-05）；gpt-oss 滑窗与全注意力交替 + attention sinks + YaRN（Yet another RoPE extensioN）×32 到 128K（OpenAI gpt-oss model card，2025-08-05）。
- **稀疏 / 线性 / 混合**：NSA 用压缩块 + 选中块 + 滑动窗口 + 学习 gate，27B/3B 激活在 64K 解码最高 11.6× 加速（arXiv:2502.11089）；DeepSeek-V3.2-Exp DSA 用 lightning indexer 选 top-k=2048 KV token，复杂度 O(L²)→O(L·k)（DeepSeek-V3.2-Exp 技术报告；V3.2 架构同，arXiv:2512.02556）；Qwen3-Next-80B-A3B 用 3:1 Gated DeltaNet/Gated Attention 混合、48 层（qwenlm.github.io/blog/qwen3_next）；MiniMax-01 用 7/8 层 lightning linear attention + 1/8 softmax，1M 训练 / 4M 推理（arXiv:2501.08313）。
- **小实验与边界**：第 3 周可在 P1（[`../projects/p1_attention_variants_gpt/TASK.md`](../projects/p1_attention_variants_gpt/TASK.md)）里加滑窗/QK-Norm 小对比，或写一页 variant 选型对比（质量/cache/复杂度/工程成熟度）；更深入的前沿 attention 动手在 P1 与后续月份，本月核心门禁（MLA cache、GQA cache、`selfcheck.py` 7/7）不变。

## 9. 与前后的关系

- 前置：第 02 月 + P0（小项目，[p0_nanogpt_bridge](../projects/p0_nanogpt_bridge/TASK.md)）：MHA forward/backward 与对齐测试
- 后续：P1（小项目，[p1_attention_variants_gpt](../projects/p1_attention_variants_gpt/TASK.md)）→ 第 04 月：后训练与强化学习
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。

## 10. 问答记录

学习本月任务时的问题与解答见 [`../scaffold/month_03_attention_variants/QA.md`](../scaffold/month_03_attention_variants/QA.md)。

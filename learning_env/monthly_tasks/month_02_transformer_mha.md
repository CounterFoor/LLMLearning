# 第 02 月 · Transformer 与多头注意力

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 02 月（共 18 月） |
| 阶段 | Phase 1 · 架构内化 |
| 能力重心 | 机制理解 + 系统估算 + 限时推导 |
| 前置 | 第 01 月：反向传播、梯度检查、训练循环 |
| 本月主线 | 手写 MHA forward/backward → 对齐测试 → 方差/Pre-LN（Pre-Layer Normalization，前置层归一化）/Post-LN（Post-Layer Normalization，后置层归一化）/显存推导 → 2h 闭卷 |
| 下月 | P0（小项目，[p0_nanogpt_bridge](../projects/p0_nanogpt_bridge/TASK.md)）→ 第 03 月：注意力变体与 KV（Key-Value，键值）cache |

## 2. 本月能力目标

- 不看资料手写多头注意力 forward，并与 `F.scaled_dot_product_attention` / NumPy 参考对齐。
- 手写 MHA（Multi-Head Attention，多头注意力） backward（至少 Q/K/V 投影与输出投影），用中心差分验证，相对误差 <1e-4。
- 推导 `QK^T/√dk` 的方差，解释 pre-LN/post-LN 的梯度差异。
- 给定 config（层数/头数/head_dim/精度）估算显存，误差 ≤20%。
- 能在一个小 batch 上过拟合，证明前向/损失/反向/优化器链路正确。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 读 Attention Is All You Need §3；推 QK^T/√dk 方差；对照 nanoGPT/GPT 的 decoder-only 结构 | 写 MHA forward（QKV/分头/mask/softmax/输出投影） | 与 NumPy 参考/ torch 对齐 | 写 1 页 MHA 公式卡 |
| 2 | 推 backward：softmax、分头、投影的链式法则 | 写 MHA backward；加梯度检查 | 相对误差 <1e-4；单 batch 过拟合 | 写 backward 推导卡 |
| 3 | 读 Pre-LN/Post-LN；读 KV cache 基础；读 RMSNorm（Root Mean Square Layer Normalization，均方根层归一化）/SwiGLU（Swish-Gated Linear Unit，Swish 门控线性单元）/QK-Norm（Query-Key Normalization，查询-键归一化） | 加一个 MHA 变体（GQA/MQA 或 causal mask 开关） | 三类消融：位置/因果/头子集；QK-Norm 开关对比 attention logits 方差 | 写消融假设与结论 |
| 4 | 复习公式与显存 | 修实现/测试 | 估算 7B/0.1B 的 attention 显存 | 2h 闭卷 + 复盘 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入第 03 月新主题，先用第 03 月前两条补测。

## 4. 交付物（落盘 `workspace/month_02/`）

1. MHA forward/backward 代码（自己写的版本；可基于脚手架改）。
2. 对齐测试输出 + 梯度检查相对误差记录。
3. `QK^T/√dk` 方差推导、Pre/Post-LN 梯度差异说明（各 1 页）。
4. 给定 config 的 attention 显存估算表（至少 2 组）。
5. 三类消融的假设卡 + 结果；2h 闭卷答卷与错题本。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_02_transformer_mha/`
- 文件：
  - `attention_scratch.py`：你的 MHA forward 实现起点（当前仍是 TODO）。
  - `reference_attention.py`：NumPy 正确参考实现。
  - `test_attention_alignment.py`：与 torch / NumPy 参考对齐。
  - `ablation_switches.py`：位置编码/因果掩码/头子集三类消融。
  - `backward_lab.py`：MHA backward + 数值梯度检查（本月新增）。
  - `selfcheck.py`：参考实现/数值梯度/backward lab 自检。

```bash
python learning_env/scaffold/month_02_transformer_mha/test_attention_alignment.py --self-test
python learning_env/scaffold/month_02_transformer_mha/test_attention_alignment.py
python learning_env/scaffold/month_02_transformer_mha/backward_lab.py --check
python learning_env/scaffold/month_02_transformer_mha/selfcheck.py
```

- 环境：本脚手架主体为 NumPy，Mac 48GB 可直接跑；`test_attention_alignment.py` 的 torch 对齐可在 Apple Silicon 的 MPS（Metal Performance Shaders，Apple 的 GPU 计算后端）上跑；P0 的 tiny 配置同样可在 MPS 上跑，较大/真实 GPU 训练仍租卡。

## 6. 门禁（通过才进入第 03 月新主题）

- [ ] MHA forward 与 torch / NumPy 参考对齐（`atol=1e-9` / `1e-3`）。
- [ ] MHA backward 数值梯度相对误差 <1e-4。
- [ ] 给定 config 的显存估算误差 ≤20%。
- [ ] 单 batch 过拟合成功（loss 明显下降）。
- [ ] 2h 闭卷：白板写 MHA forward/backward 核心。
- [ ] （可选）对照 nanoGPT：说出 GPT block 中 Pre-LN/RMSNorm/SwiGLU/QK-Norm 各自替换了什么。

## 7. 常见失败模式

- 分头时把 `(B,T,H,dk)` 当成 `(B,H,T,dk)`，忘记 transpose。
- causal mask 放在 softmax 之后，破坏归一化。
- backward 忘记 softmax 的雅可比（`attn * (dattn - sum(dattn*attn))`）。
- 显存估算漏掉 attention 的 `T²` 项或 KV cache。
- 只跑对齐，不做梯度检查；forward 对不代表 backward 对。

## 8. 前沿模型连接

- **nanoGPT / GPT 架构对应**：GPT 是 decoder-only（仅解码器）架构：token/position embedding → 多层 Pre-LN（Pre-Layer Normalization，前置层归一化）block（LN → causal MHA → residual → LN → MLP（Multi-Layer Perceptron，多层感知机） → residual）→ final LN → lm_head。本月的 MHA forward/backward 是其中核心模块，P0（[`../projects/p0_nanogpt_bridge/TASK.md`](../projects/p0_nanogpt_bridge/TASK.md)）把 MHA 放进完整 GPT 从零实现。
- **现代组件**（来源 `../SOURCES.md` §2）：Pre-LN 稳定训练、减少 warmup（arXiv:2002.04745）；RMSNorm（Root Mean Square Layer Normalization，均方根层归一化）只按均方根归一化，Llama/Qwen/DeepSeek/Gemma/Mistral 采用（arXiv:1910.07467）；SwiGLU（Swish-Gated Linear Unit，Swish 门控线性单元）为 `SiLU(W1x)*W3x` 再 `W2`，同算力下质量更好（arXiv:2002.05202）。
- **QK-Norm（Query-Key Normalization，查询-键归一化）**：arXiv:2302.05442 在 22B ViT（Vision Transformer，视觉 Transformer）中观察到 attention logits 超过 50,000、约 8B 发散，对 Q/K 做 LayerNorm 稳定训练；Gemma 3 改用 QK-Norm（arXiv:2503.19786），Qwen3 全系与 GLM-4.5 也采用（见 Month 03）。
- 更深入的前沿组件动手在 P0 与 Month 03；本月核心门禁（对齐、梯度 `<1e-4`、显存 `≤20%`）不变。

## 9. 与前后的关系

- 前置：第 01 月的链式法则、矩阵形状、梯度检查。
- 后续：P0（小项目，[p0_nanogpt_bridge](../projects/p0_nanogpt_bridge/TASK.md)）→ 第 03 月把 MHA 扩展成 MQA（Multi-Query Attention，多查询注意力）/GQA（Grouped-Query Attention，分组查询注意力）/MLA（Multi-head Latent Attention，多头潜在注意力），并研究 KV cache。
- 贯穿：每次实验前写可证伪预测；每周 2–3h 不产出深度块；产出只落 `workspace/`。

## 10. 问答记录

学习本月任务时的问题与解答见 [`../scaffold/month_02_transformer_mha/QA.md`](../scaffold/month_02_transformer_mha/QA.md)。

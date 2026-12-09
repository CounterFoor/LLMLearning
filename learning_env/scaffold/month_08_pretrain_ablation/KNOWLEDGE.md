# Month 08 知识详解 · 预训练立项与 baseline

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_08_pretrain_baseline.md`](../../monthly_tasks/month_08_pretrain_baseline.md)
> 本月代码：[`README.md`](README.md)、[`QA.md`](QA.md)（有提问时创建）
> 本文讲解本月任务涉及的**知识**，不是任务清单；执行步骤与门禁见任务卡。

## 0. 知识地图

| # | 知识点 | 对应代码 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | 可证伪假设与变量控制 | 立项一页纸 | 假设能被数据否定 |
| 2 | baseline 复现 | `train.py`、`config.py` | 固定 token/seed/eval 可复跑 |
| 3 | GPT 小模型结构 | `model.py` | 能指出每个模块与形状 |
| 4 | eval harness 冻结 | `eval.py` | prompt/解码/指标不变 |
| 5 | token 预算与训练步数 | `train.py` | 能解释为什么按 token 不按 step |
| 6 | 可复现性 | 配置/日志 | 同配置同结果（在噪声内）|

## 1. 可证伪假设与变量控制

一个可执行的课题必须能回答：

```text
如果假设 H 成立，应该观察到什么？
如果观察到 X，说明 H 不成立？
```

- **可证伪**：预测要有方向、量级或排序，而不是“可能有用”。
- **变量 ≤2**：一次只改一个因素，其余固定，否则结果无法归因。
- **竞争假设**：至少写下两个互斥解释，并设计能区分它们的指标。
- **停止条件**：提前写清“什么结果让我停止/转向”，避免无限加实验。

## 2. Baseline 复现

复现 baseline 的意义是**建立可信的参照系**。固定：

- 数据与 token 预算（不是固定 step）；
- seed 与数据顺序；
- 模型配置与初始化；
- eval harness（prompt、解码参数、指标）；
- 日志格式与 checkpoint 间隔。

“baseline 没复现就改模型”是任务卡点名的失败模式：你无法区分“改进有效”和“基线本来就跑错了”。

## 3. GPT 小模型结构

`model.py` 的 tiny GPT（Generative Pre-trained Transformer，生成式预训练 Transformer） 由这些模块组成：

```text
token embedding      (vocab, d_model)
position encoding    RoPE（Rotary Position Embedding，旋转位置编码）或可学习位置表
N × Transformer block
    LN → MHA → residual
    LN → MLP（Multi-Layer Perceptron，多层感知机） → residual
final LN
LM head              (d_model, vocab)
```

- 本脚手架用 Pre-LN（Pre-Layer Normalization，前置层归一化；Month 02 讲过稳定性）；
- LM（Language Model，语言模型） head 常与 token embedding **权重共享**（weight tying）；
- 训练目标是 next-token cross-entropy，只在预测位置计 loss；
- tiny 配置用合成周期任务，只为验证管线，不代表真实语言能力。

## 4. Eval Harness 冻结

评估协议一旦确定，所有 arm 必须用同一套：

- prompt 模板与 few-shot 数量；
- 解码参数（temperature、top-p、max tokens）；
- 指标定义（accuracy、exact match、perplexity）；
- 评估数据与切片。

如果不同 arm 用了不同 prompt 或解码参数，曲线不可比。**冻结 eval 是公平对照的前提**。

## 5. Token 预算 vs 训练步数

不同 batch size、seq len 下，同样的 step 数对应不同 token 数。比较模型时按 **token 预算**对齐：

$$
\text{steps}=\frac{\text{token\_budget}}{\text{batch\_size}\cdot\text{seq\_len}}
$$

按 step 对齐会让“吞吐高但每步 token 少”的配置吃亏或占便宜，无法公平比较。

## 6. 可复现性

- 固定 seed 只能保证**同一硬件/同一算子**下近似复现；GPU（Graphics Processing Unit，图形处理器） 非确定性算子、并行归约顺序都会带来微小差异。
- 记录：代码版本、配置、数据哈希、库版本、硬件。
- 单 seed 结果不足以下结论；Month 10 会讲多 seed 与方差。

## 7. 100 step smoke test

先跑 100 step，检查：

- loss 有限、整体下降；
- 显存/吞吐在预期范围；
- checkpoint 能保存/加载；
- eval 能跑通且指标合理。

smoke test 不是性能结论，只是**管线可用性检查**。

## 8. 常见错误清单

- 课题太大，8 个月做不完。
- baseline 没复现就改模型。
- eval 没固定，结果不可比。
- 没有停止条件，无限加实验。
- 按 step 而不是 token 比较不同配置。
- 只记录最终 loss，不记录曲线/配置/seed。

## 9. 自检

- [ ] 写出一个可证伪假设，并给出“什么结果会否定它”。
- [ ] 说出 baseline 必须固定的五个要素。
- [ ] 画出 tiny GPT 的结构与张量形状。
- [ ] 解释为什么比较模型要按 token 预算对齐。
- [ ] 列出 eval harness 需要冻结的内容。
- [ ] 设计一次 100 step smoke test 的检查清单。

## 10. 延伸

- 数据管线的可复现划分见 Month 09 的 [`KNOWLEDGE.md`](../month_09_data_pipeline/KNOWLEDGE.md)。
- 受控消融与拐点归因见 Month 10 的 [`KNOWLEDGE.md`](../month_10_ablation_round1/KNOWLEDGE.md)。

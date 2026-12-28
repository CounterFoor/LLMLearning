# Month 09 脚手架 · 可复现数据管线

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 本月知识详解见 [`KNOWLEDGE.md`](KNOWLEDGE.md)：tokenizer、配比、去重、内容哈希划分、packing、污染检查、成本估算。
> 前沿模型连接见 [`KNOWLEDGE.md`](KNOWLEDGE.md) 的 `前沿模型连接`（FineWeb 15T + 1.3T FineWeb-Edu、DCLM 400M/8.2B 与本地 toy 管线差异）。

> 对应任务卡：`../../monthly_tasks/month_09_data_pipeline.md`。
> 相关小项目：P5 [`../../projects/p5_frontier_config_lab/TASK.md`](../../projects/p5_frontier_config_lab/TASK.md)（Month 07→08 桥接，配置/估算模板可回看）。
> 完整参考实现 + 练习，不是 TODO 桩。

## 文件

| 文件 | 作用 |
| --- | --- |
| `pipeline.py` | byte tokenizer、去重、内容哈希划分、配比、packing、n-gram 污染检查 |
| `selfcheck.py` | 5 项自检 |
| `artifacts/` | demo 生成的 `train.bin` / `val.bin` / `data_card.json` |

## 命令

```bash
python learning_env/scaffold/month_09_data_pipeline/selfcheck.py
python learning_env/scaffold/month_09_data_pipeline/pipeline.py --demo
```

demo 产出约 4K train tokens / 1.6K val tokens；`data_card.json` 记录来源、
去重数、配比、划分 salt、污染率。

Mac 48GB：管线为纯 Python/NumPy，本机可直接跑；100 step smoke 接 `month_08_pretrain_ablation/train.py`（自动 cuda→mps（Metal Performance Shaders，Apple GPU 加速后端）→cpu）。

## 管线要点

1. **按内容哈希划分**：同一文档永远落在 train 或 val；不要按行随机切。
2. **精确去重**：sha256 去重；真实数据还需要近重复（MinHash/SimHash）。
3. **配比**：按来源权重采样；记录每个来源的有效 token 数，而不是原始行数。
4. **packing**：固定长度切块，尾部 padding；注意 EOS/attention mask。
5. **污染检查**：n-gram 重叠率；发现泄漏就换评测集或剔除。

## 练习

1. 把 `tokenize_bytes` 换成真实 BPE tokenizer（如 `tiktoken`），比较 token 数。
2. 实现近重复检测（5-gram MinHash 或 SimHash），报告去重率。
3. 改 `seq_len`/配比，观察 `train_sequences` 与有效 token 的变化。
4. 把 `artifacts/train.bin` 接到 `month_08_pretrain_ablation/train.py --data ...`。
5. 故意把 eval 文档混入 train，确认 `contamination_rate` 报警。

## 常见错误

- 按行随机划分，同一文档泄漏到两边。
- 只统计去重前 token，误导预算。
- 配比按文档数而不是 token 数。
- 忘记记录 tokenizer 版本/特殊 token。

# Month 17 脚手架 · DeepSeek 设计选择三层追问

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 本月知识详解见 [`KNOWLEDGE.md`](KNOWLEDGE.md)：MLA、DeepSeekMoE、MTP、FP8、DualPipe、GRPO 的“是什么/为什么/为什么不是替代”，以及 DeepSeek-V3 架构 / V3.2 与 DSA / R1 与 RLVR / V4（版本敏感）。

> 对应任务卡：`../../monthly_tasks/month_17_deepseek_deepdive.md`。
> 10 张卡（6 个基础设计点 + 4 张前沿卡），每个三层：是什么 → 为什么 → 为什么不是替代方案。

## 文件

| 文件 | 作用 |
| --- | --- |
| `cards.json` | MLA / DeepSeekMoE / MTP / FP8 / DualPipe / GRPO + DeepSeek-V3 架构 / DeepSeek-V3.2 与 DSA / DeepSeek-R1 与 RLVR / DeepSeek-V4 |
| `quiz.py` | 按层/主题抽题；`--answer` 显示参考答案与来源 |
| `selfcheck.py` | 卡片字段/层数检查 |

## 命令

```bash
python learning_env/scaffold/month_17_deepseek_deepdive/selfcheck.py
python learning_env/scaffold/month_17_deepseek_deepdive/quiz.py --check
python learning_env/scaffold/month_17_deepseek_deepdive/quiz.py --layer 1
python learning_env/scaffold/month_17_deepseek_deepdive/quiz.py --layer 3 --topic MLA --answer
python learning_env/scaffold/month_17_deepseek_deepdive/quiz.py --topic "DeepSeek-V3 架构" --answer
```

## 用法

1. 先只看 layer 1，口述答案；再看 layer 2/3。
2. 对每个设计点，至少说出一个替代方案 + 取舍。
3. 把答案里的数字与 `learning_env/SOURCES.md` 核对；不确定就说“以论文/config 为准”；V4 是版本敏感的公开 config/docs，引用前回查。
4. 录音 45–60min，找卡壳点。

## 常见错误

- 只背“是什么”，答不出“为什么不是替代方案”。
- 编造论文数字/版本。
- 说“因为 DeepSeek 用了”当理由。
- 不录音、不复盘。
- 把 V4 的公开 config/docs 当已核实论文结论，或把 V3/V3.2/V4 的数字混用。

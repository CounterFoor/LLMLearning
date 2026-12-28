# Month 15 脚手架 · Memo 与追问

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 本月知识详解见 [`KNOWLEDGE.md`](KNOWLEDGE.md)：memo 结构、claim—证据表、证据强度、20 个追问、回答结构。
> 前沿 memo 示例、claim—来源表与前沿追问示例见 [`KNOWLEDGE.md`](KNOWLEDGE.md) 的 `前沿模型连接`（V3 / V3.2-DSA / V4 版本敏感；Qwen3-Next、Llama 4 iRoPE、Kimi K2；事实以 `SOURCES.md` 为准）。

> 对应任务卡：`../../monthly_tasks/month_15_memo_interview.md`。
> 模板 + 追问清单；没有训练代码。

## 文件

| 文件 | 作用 |
| --- | --- |
| `memo_builder.py` | 生成 2–3 页 memo 骨架（含 claim—证据表） |
| `questions.md` | 20 个项目追问，按动机/变量/证据/替代解释/边界/下一步分组 |
| `selfcheck.py` | memo 节数 + 20 问检查 |

## 命令

```bash
python learning_env/scaffold/month_15_memo_interview/selfcheck.py
python learning_env/scaffold/month_15_memo_interview/memo_builder.py --demo
python learning_env/scaffold/month_15_memo_interview/memo_builder.py --init \
    --out workspace/month_15/memo.md
```

（产出放 `workspace/month_15/memo.md`。）

## 写作要求

1. 先写 Method/Experiments，再写问题与动机。
2. 每个 claim 有实验编号 + 证据强度（强/中/弱）+ 边界条件；引用前沿事实须能从 `SOURCES.md` 查证并标版本。
3. 必须包含失败实验和替代解释。
4. 用 `questions.md` 做 45–60min mock；每个回答落到“假设—证据—下一步”；前沿追问示例见 `KNOWLEDGE.md` 的 `前沿模型连接`。

## 常见错误

- 只写成功结果。
- claim 没有边界条件。
- 追问回答变成背论文。
- 不录音、不复盘。

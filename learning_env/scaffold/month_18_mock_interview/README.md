# Month 18 脚手架 · 全真模拟与投递

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 本月知识详解见 [`KNOWLEDGE.md`](KNOWLEDGE.md)：4h 模拟流程、五维评分、闭卷推导要点、项目答辩、投递决策。
> 前沿架构/DeepSeek 题组与 Mac 48GB 上下文见 [`rubric.md`](rubric.md) 与 [`KNOWLEDGE.md`](KNOWLEDGE.md) 的 `前沿模型连接`。

> 对应任务卡：`../../monthly_tasks/month_18_mock_interview.md`。
> 评分器 + 评分表；具体题目用 `month_16_interview_drills/questions.json` 和
> 自己的项目 memo。

## 文件

| 文件 | 作用 |
| --- | --- |
| `mock.py` | 4h 流程、五维评分、通过判定 |
| `rubric.md` | 评分表与时间表 |
| `selfcheck.py` | 评分器通过/拒绝路径检查 |

## 命令

```bash
python learning_env/scaffold/month_18_mock_interview/selfcheck.py
python learning_env/scaffold/month_18_mock_interview/mock.py --check
python learning_env/scaffold/month_18_mock_interview/mock.py --plan
python learning_env/scaffold/month_18_mock_interview/mock.py --score 4 4 4 3 3
```

`--score` 按“推导/估算/项目/表达/品味”顺序输入；平均 ≥3.5 且每项 ≥3 才通过。

## 使用建议

1. 先用 `month_16_interview_drills/drill.py` 抽题，按 4h 时间表执行；闭卷段加抽 2–3 道 `frontier` 题（或 Month 17 卡片）。
2. 全程录音/计时；项目答辩用 `month_15_memo_interview` 的 memo，并声明运行环境（Mac 48GB 本地 tiny vs H100 预算按 `SOURCES.md` 锚点）。
3. 复盘时把最弱维度写成可执行计划，而不是“多练”。
4. 未达线不投递；先补最弱维度。

## 常见错误

- mock 太简单/自己放水。
- 不录音、不记录时间。
- 简历写未跑过的实验。
- 没达到分数线就投递。

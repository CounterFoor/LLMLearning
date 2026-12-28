# Month 13 脚手架 · 失败归因日志

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 本月知识详解见 [`KNOWLEDGE.md`](KNOWLEDGE.md)：四类失败原因、低成本验证、否定结果归档、证据 vs 猜测、下一步决策。
> 前沿失败锚点见 [`KNOWLEDGE.md`](KNOWLEDGE.md) 的 `前沿模型连接`（DeepSeek-V3 FP8 精度、V3.2 DSA warmup、DAPO/Dr. GRPO 偏差；3 假设卡可分析 P2/P3 的失败 tiny run；不编造 postmortem）。

> 对应任务卡：`../../monthly_tasks/month_13_failure_attribution.md`。
> 一个轻量 JSONL 日志 + 分类统计；没有训练代码。

## 文件

| 文件 | 作用 |
| --- | --- |
| `failure_log.py` | 记录/列出/汇总失败实验 |
| `selfcheck.py` | 分类/字段/汇总检查 |

## 命令

```bash
python learning_env/scaffold/month_13_failure_attribution/selfcheck.py
python learning_env/scaffold/month_13_failure_attribution/failure_log.py --demo
python learning_env/scaffold/month_13_failure_attribution/failure_log.py --list
```

## 记录字段

> 这是“失败归因”记录，不是预测偏差记录；字段含义与仓库 README“记录约定”一致：
> `observed` 是事实，`category` 是归因分类。

| 字段 | 含义 |
| --- | --- |
| id | 实验编号 |
| hypothesis | 原假设 |
| expected | 预期结果 |
| observed | 实际结果（数字） |
| category | hypothesis / implementation / evaluation / budget |
| evidence | 支持归因的证据 |
| next_step | 下一步验证 |

## 四类原因

- **hypothesis**：假设本身错了（干净否证也是产出）。
- **implementation**：代码/配置没按预期生效。
- **evaluation**：指标不敏感/噪声大/评测集有问题。
- **budget**：训练不足/规模太小，信号不够。

## 常见错误

- 把失败归因于“数据不好”但没有证据。
- 只重跑，不改变任何条件。
- 不敢否定自己的假设。
- 日志只写结果，不写预期。

# Month 14 脚手架 · Scaling 拟合与 10× 外推

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 本月知识详解见 [`KNOWLEDGE.md`](KNOWLEDGE.md)：幂律拟合、Kaplan vs Chinchilla、10× 方案、外推风险、敏感性分析。
> 前沿 scaling 锚点与 Mac 48GB 口径见 [`KNOWLEDGE.md`](KNOWLEDGE.md) 的 `前沿模型连接`（V3 2.664M H800 GPU-hours、Llama 3 405B 16,384 H100 / 38–43% MFU、DCLM 26 H100-hours/run、llm.c、Kimi K2）。

> 对应任务卡：`../../monthly_tasks/month_14_scaling.md`。
> 简单幂律拟合 `L(N) = c + a·N^(-α)`；重点是**假设与风险**，不是精确预测。

## 文件

| 文件 | 作用 |
| --- | --- |
| `fit_scaling.py` | 网格 c + log-log 线性拟合；10× 方案模板 |
| `selfcheck.py` | 恢复 α/c、预测单调、风险检查 |

## 命令

```bash
python learning_env/scaffold/month_14_scaling/selfcheck.py
python learning_env/scaffold/month_14_scaling/fit_scaling.py --demo
```

## 用法

1. 用 3–5 个规模点（0.05B/0.1B/0.2B/0.4B）的 loss 拟合。
2. 报 `c/a/α/rmse`，并说明哪些量固定、哪些按规则缩放。
3. 设计 10× 方案：模型/数据/并行/预算；用 `SOURCES.md` 锚点校准；Mac 48GB 只做 tiny smoke。
4. 列风险：数据瓶颈、超参未缩放、评估污染、架构变化。
5. 明确“趋势不成立时应该看到什么”。

## 常见错误

- 把小子模型曲线无条件外推。
- 忽略数据重复/质量天花板。
- 超参没有随规模调整。
- 只给预测，不给验证点。

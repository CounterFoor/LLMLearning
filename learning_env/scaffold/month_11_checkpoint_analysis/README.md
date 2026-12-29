# Month 11 脚手架 · Checkpoint 能力轨迹分析

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 本月知识详解见 [`KNOWLEDGE.md`](KNOWLEDGE.md)：checkpoint 评估、能力轨迹、替代解释、涌现 vs 指标敏感、评估噪声。
> 前沿模型连接见 [`KNOWLEDGE.md`](KNOWLEDGE.md) 的 `前沿模型连接`（V3 FP8 误差 <0.25%、MTP、DSA dense→稀疏日程作为替代解释）。

> 对应任务卡：`../../monthly_tasks/month_11_checkpoint_analysis.md`。
> 参考实现 + 合成 demo；真实分析接 Month 08/10 保存的 checkpoint 评估 CSV。
> CSV 是 `observed` 的数据源；预测与偏差判定写在 `templates/predictions_log.md`。
> 相关小项目：P5 [`../../projects/p5_frontier_config_lab/TASK.md`](../../projects/p5_frontier_config_lab/TASK.md)（Month 07→08 桥接）。

## 文件

| 文件 | 作用 |
| --- | --- |
| `analyze.py` | 读 CSV、平滑、找拐点、比较 seed 噪声 |
| `selfcheck.py` | 拐点/增长/噪声/CSV 往返检查 |
| `artifacts/checkpoints_demo.csv` | 合成 demo 曲线 |
| `eval_audit.py` | 评测审计工具：固定评测集指纹、切片覆盖/留存、n-gram（n 个连续 token 片段）污染、pass@k（Pass at k，k 次采样中至少一次通过）、grader 一致性、多种子 95% CI（Confidence Interval，置信区间）（`--check` / `--demo`） |
| `EVAL_CHECKLIST.md` | 评测审计清单（CS336 Evaluation 借鉴）：逐项勾选 + 理由 + 诚实边界 |

## 命令

```bash
python learning_env/scaffold/month_11_checkpoint_analysis/selfcheck.py
python learning_env/scaffold/month_11_checkpoint_analysis/analyze.py --demo
python learning_env/scaffold/month_11_checkpoint_analysis/analyze.py \
    --csv artifacts/checkpoints.csv --metric capability
python learning_env/scaffold/month_11_checkpoint_analysis/eval_audit.py --check
python learning_env/scaffold/month_11_checkpoint_analysis/eval_audit.py --demo \
    --out learning_env/scaffold/month_11_checkpoint_analysis/artifacts/eval_audit_demo.json
```

Mac 48GB：`analyze.py` 为纯 NumPy，可本机跑；checkpoint 评估接 `month_08_pretrain_ablation/eval.py`，自动 cuda→mps（Metal Performance Shaders，Apple GPU 加速后端）→cpu。

## 评测审计（CS336 Evaluation 借鉴）

[`eval_audit.py`](eval_audit.py) 把 CS336（Stanford CS336，Spring 2026 lecture 12 / A4）的评测实践
做成可复跑的小工具，配合 [`EVAL_CHECKLIST.md`](EVAL_CHECKLIST.md) 使用。纯 Python/NumPy、确定性、
CPU（Central Processing Unit，中央处理器） 上 <1 s；demo 数据全部为**合成**，只验证审计流程，不是任何真实模型能力的证据。

```bash
cd learning_env/scaffold/month_11_checkpoint_analysis
python eval_audit.py --check    # 12 项确定性自检，期望 All 12 checks PASS
python eval_audit.py --demo --out artifacts/eval_audit_demo.json
```

`--demo`（seed=0）打印一页简报并写 JSON（JavaScript Object Notation，JavaScript 对象表示法；顶层键 `eval_set`、`contamination`、`pass_at_k`、
`grader`、`seed_variance`、`summary`、`meta`；`artifacts/eval_audit_demo.json` 是生成文件，
可删可重建）。实测指标（约 0.35 s）：

| 审计项 | demo 结果 |
| --- | --- |
| 固定评测集 | v1 60 题（5 切片 × 12），指纹 `818deae4fa40...`；重建指纹匹配；v2 指纹 `30ee60c376c0...` |
| 覆盖 / 留存 | 覆盖 100% 声明切片（每切片 12 题）；v1→v2 留存 59/60（98.3%），删 `dialogue-011`、加 `dialogue-012` |
| 污染（n=4 词 n-gram） | 2/60（3.3%），flagged `code-004`、`math-002`，n-gram 命中率 0.0179 |
| pass@k（n=10） | pass@1 0.453、pass@5 0.937、pass@10 1.000；按切片 pass@1：web 0.617、dialogue 0.492、wiki 0.458、code 0.358、math 0.342 |
| grader 一致性 | A vs B agreement 0.933 / kappa 0.865；B 重复 agreement 0.867 / kappa 0.733（<0.9 触发告警） |
| 多种子（n=5） | baseline 0.415 ± 0.010，treatment 0.454 ± 0.002，delta +0.040，95% CI [+0.030, +0.049]，排除 0 |
| 切片 delta（95% CI） | web +0.037*、code +0.052*、math +0.004（CI 含 0）、wiki +0.029*、dialogue +0.015*（* = 排除 0） |
| 告警 | 2 条：污染 2 条；grader B 重复一致率 <0.9 |

清单 [`EVAL_CHECKLIST.md`](EVAL_CHECKLIST.md) 分 9 组（A 固定评测集与版本、B 切片、C 污染、D pass@k、
E grader、F 多种子与 CI、G 报告差异、H holdout 纪律、I 复现），每条附理由与对应函数/JSON 字段；
末尾列明诚实边界（合成数据、词级 n-gram 只看逐字重叠、kappa 不衡量正确性、t 区间依赖近似正态等）。
真实使用时把合成输入换成真实评测题、训练语料、grader 标签与多种子运行，直接 import 其中的函数。

## CSV 格式

```csv
step,capability,loss
0,0.51,3.9
1000,0.63,3.1
...
```

可以为多个能力切片加列（如 `math`, `code`, `long_ctx`），分别分析。

## 你要做的

1. 在 Month 08/10 训练中每 N step 保存 checkpoint，并用固定 harness 评估。
   Month 08 已支持 `--save_every N`，checkpoint 落在 `artifacts/checkpoints/`。
2. 画能力 vs token/step 轨迹；标出相变/饱和/遗忘。
3. 至少检验 2 个替代解释：学习率、数据顺序、评估噪声、checkpoint 选择。
4. 用 `compare_seeds` 判断效应是否大于 seed 噪声。
5. 对照 [`EVAL_CHECKLIST.md`](EVAL_CHECKLIST.md) 检查评测数字本身是否可信：跑
   `eval_audit.py --check`（12/12 PASS）与 `eval_audit.py --demo`，并在真实 eval harness 上接入
   评测集指纹、切片覆盖、污染检查、pass@k、grader 一致性与多种子 CI。

## 常见错误

- 只在最终 checkpoint 评估。
- 不同 checkpoint 用不同 prompt/解码参数。
- 把评估噪声当成“能力相变”。
- 只挑支持自己假设的 checkpoint。
- 报告 delta 不带置信区间；不记录评测集版本/指纹；换了评测题却不说明留存率。

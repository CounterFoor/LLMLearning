# Month 12 脚手架 · 第二轮消融的公平对照

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 本月知识详解见 [`KNOWLEDGE.md`](KNOWLEDGE.md)：第二轮变量选择、公平对照要素、机制假设、预算与停止条件、中期决策。
> 前沿模型连接见 [`KNOWLEDGE.md`](KNOWLEDGE.md) 的 `前沿模型连接`（aux-loss-free vs aux、Kimi K2 的 Muon 以论文为准、WSD/cosine 为阅读方向）。

> 对应任务卡：`../../monthly_tasks/month_12_ablation_round2.md`。
> 本目录是**设计审计器**，不是训练器；训练复用
> `month_10_ablation_round1/run_ablation.py` 与 `month_08_pretrain_ablation/`。
> 相关小项目：P5 [`../../projects/p5_frontier_config_lab/TASK.md`](../../projects/p5_frontier_config_lab/TASK.md)（Month 07→08 桥接；配置/估算模板可回看）。

## 文件

| 文件 | 作用 |
| --- | --- |
| `compare.py` | 审计 arms 是否只改一个因素、token/seed 是否固定；可对比结果 |
| `configs.json` | 第二轮示例（baseline / no weight decay / low lr） |
| `selfcheck.py` | 公平/混淆/缺预算三类检查 |

## 命令

```bash
python learning_env/scaffold/month_12_ablation_round2/selfcheck.py
python learning_env/scaffold/month_12_ablation_round2/compare.py --config configs.json
# 可选：对比第一轮结果
python learning_env/scaffold/month_12_ablation_round2/compare.py \
  --config configs.json \
  --results learning_env/scaffold/month_10_ablation_round1/artifacts/ablation_results.json
```

Mac 48GB：`compare.py` 为纯 Python；tiny arm 训练复用 `month_10` runner + `month_08/train.py`，自动 cuda→mps（Metal Performance Shaders，Apple GPU 加速后端）→cpu；真实第二轮用租用 GPU，固定 token 预算。

## 规则

1. 每个 arm 相对 baseline 只改一个因素（lr、weight_decay、调度、MoE 变量……）。
2. token 预算、seed、数据顺序、eval harness 必须一致。
3. 先写预期机制与判别指标，再看结果。
4. 有预算上限与停止条件；中期检查一次。

## 常见错误

- 同时改优化器和数据配比。
- 对照的 token 预算不同。
- 没有停止条件，跑到预算耗尽。
- 只追求更好看的指标，忽略机制解释。

# Month 10 脚手架 · 第一轮受控消融

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 本月知识详解见 [`KNOWLEDGE.md`](KNOWLEDGE.md)：单变量原则、token 预算对齐、多 seed 方差、指标曲线、拐点归因、假设卡。
> 前沿模型连接见 [`KNOWLEDGE.md`](KNOWLEDGE.md) 的 `前沿模型连接`（aux-loss-free vs aux、MHA/GQA/MLA cache 权衡、FP8 vs BF16 稳定性）。

> 对应任务卡：`../../monthly_tasks/month_10_ablation_round1.md`。
> 这是**编排脚手架**：统一调用 Month 08 的训练器/评估器，保证 token/seed/eval
> 一致；真正要改的是你的数据配比或变量。预测写在
> `templates/predictions_log.md`，`ablation_results.json` 是 `observed` 的数据源。
> 相关小项目：P5 [`../../projects/p5_frontier_config_lab/TASK.md`](../../projects/p5_frontier_config_lab/TASK.md)（Month 07→08 桥接；配置/估算模板可复用于 arm 设计）。

## 文件

| 文件 | 作用 |
| --- | --- |
| `run_ablation.py` | 按配置跑多个 arm，汇总 train tail 与 mean CE |
| `configs.json` | demo 配置（tiny、120 step、3 个学习率 arm） |
| `artifacts/` | 每个 arm 的 checkpoint、日志、`ablation_results.json` |

## 命令

```bash
python learning_env/scaffold/month_10_ablation_round1/run_ablation.py --demo
```

输出示例：3 个 arm 的 `mean_ce` 表；结果写入
`artifacts/ablation_results.json`。

Mac 48GB：`run_ablation.py --demo` 调用 `month_08` tiny 训练器，自动 cuda→mps（Metal Performance Shaders，Apple GPU 加速后端）→cpu，本机可跑；真实 0.1B arm 用租用 GPU。

## 正确用法

1. 复制 `configs.json`，把 `arms` 改成你的 3 组配比/变量；每次只改一个因素。
2. 真实数据：在 `common` 里加 `"data": "path/to/train.bin"`，并设置
   `"eval_data": "path/to/val.bin"`。
3. 固定 `steps`（或改用 `--tokens` 逻辑）与 `seed`；记录 token 预算。
4. 用 `ablation_results.json` 画曲线/写归因；不要只看最终 CE。

## 练习

1. 把 3 个 arm 改成数据配比（0.7/0.3、0.5/0.5、0.3/0.7），保持 token 预算。
2. 每个 arm 跑 3 个 seed，报告均值/范围；判断效应是否大于噪声。
3. 故意改两个因素，观察为什么无法归因。
4. 把结果接到 `month_11_checkpoint_analysis` 做轨迹分析。

## 常见错误

- 固定 step 而不是 token 预算。
- arm 之间 token/seed/eval 不一致。
- 只跑一个 seed 就下结论。
- 只记录最终 loss，没有训练曲线。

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

## 命令

```bash
python learning_env/scaffold/month_11_checkpoint_analysis/selfcheck.py
python learning_env/scaffold/month_11_checkpoint_analysis/analyze.py --demo
python learning_env/scaffold/month_11_checkpoint_analysis/analyze.py \
    --csv artifacts/checkpoints.csv --metric capability
```

Mac 48GB：`analyze.py` 为纯 NumPy，可本机跑；checkpoint 评估接 `month_08_pretrain_ablation/eval.py`，自动 cuda→mps（Metal Performance Shaders，Apple GPU 加速后端）→cpu。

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

## 常见错误

- 只在最终 checkpoint 评估。
- 不同 checkpoint 用不同 prompt/解码参数。
- 把评估噪声当成“能力相变”。
- 只挑支持自己假设的 checkpoint。

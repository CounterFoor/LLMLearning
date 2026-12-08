# 第 08 月 · 预训练立项与 baseline

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 08 月（共 18 月） |
| 阶段 | Phase 2 · 小规模预训练研究 |
| 能力重心 | 问题定义 + 实验设计 |
| 前置 | 第 07 月：综合压力与项目提案 |
| 本月主线 | 选课题 → 复现 baseline → 固定 eval harness → 立项答辩 |
| 下月 | 第 09 月：数据与训练管线 |

## 2. 本月能力目标

- 能把一个宽泛方向收窄成可证伪假设、≤2 个变量、明确预算的课题。
- 能复现一个 0.05B–0.1B 级 baseline，并固定 token 预算/seed/eval。
- 能写清楚“什么结果会让你停止或转向”。
- 能解释 baseline 的每个配置选择，而不是照抄。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 读 2–3 篇候选课题论文 | 跑 `month_08` tiny 配置 | 复现 baseline loss 曲线 | 写立项一页纸 |
| 2 | 设计变量与对照 | 固定 eval harness/日志 | 跑 100 step smoke | 写实验设计单 |
| 3 | 预注册假设与预测 | 搭数据/配置冻结 | 预算与时间估算 | 立项答辩 |
| 4 | 复习 | 修管线 | 复核 baseline | 2h 立项答辩 + 复盘 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_08/`）

1. 立项一页纸：问题、竞争假设、变量 ≤2、预算、停止条件。
2. 可复现 baseline：配置、seed、token 预算、eval harness、日志。
3. 100 step smoke test 记录。
4. 2h 立项答辩记录与修改后的提案。
5. `workspace/month_08/` 下的配置与日志。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_08_pretrain_ablation/`
- 文件：`model.py`、`config.py`、`data.py`、`train.py`、`eval.py`、`selfcheck.py`、`README.md`
- 命令：

```bash
python learning_env/scaffold/month_08_pretrain_ablation/selfcheck.py
python learning_env/scaffold/month_08_pretrain_ablation/train.py --preset tiny --steps 100
python learning_env/scaffold/month_08_pretrain_ablation/eval.py --batches 5
```

- 真实数据用 uint16 `.bin`；tiny 是合成周期任务，只验证管线。

## 6. 门禁（通过才进入下月新主题）

- [ ] 假设可证伪；变量 ≤2；预算 ≤500 GPUh；有停止条件。
- [ ] baseline 在固定 token 预算/seed 下可复跑。
- [ ] eval harness 的 prompt/解码/指标已冻结。
- [ ] `selfcheck.py` 5/5 PASS。

## 7. 常见失败模式

- 课题太大，8 个月做不完。
- baseline 没复现就改模型。
- eval 没固定，结果不可比。
- 没有停止条件，无限加实验。

## 8. 与前后的关系

- 前置：第 07 月：综合压力与项目提案
- 后续：第 09 月：数据与训练管线
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。

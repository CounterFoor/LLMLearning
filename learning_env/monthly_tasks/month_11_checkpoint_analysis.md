# 第 11 月 · Checkpoint 分析

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 11 月（共 18 月） |
| 阶段 | Phase 2 · 小规模预训练研究 |
| 能力重心 | 能力轨迹 + 替代解释 |
| 前置 | 第 10 月：第一轮消融 |
| 本月主线 | 多 checkpoint 评估 → 能力分化轨迹 → 替代解释检验 |
| 下月 | 第 12 月：第二轮消融 |

## 2. 本月能力目标

- 能在训练过程中保存多个 checkpoint，并用固定 eval harness 评估。
- 能画能力随 token 数/训练进度的轨迹，识别相变/饱和/遗忘。
- 能检验至少 2 个替代解释（学习率、数据顺序、评估噪声、checkpoint 选择）。
- 能区分“能力出现”与“评估指标变得敏感”。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 设计 checkpoint 间隔/评估切片 | 加 checkpoint 保存/评估 | 跑首批 checkpoint | 写分析计划 |
| 2 | 画能力轨迹 | 实现评估脚本 | 检查相变/饱和 | 写轨迹报告 |
| 3 | 列替代解释 | 做学习率/数据顺序对照 | 评估噪声/方差 | 写替代解释表 |
| 4 | 复习 | 修分析 | 复核 | 2h 图表答辩 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_11/`）

1. checkpoint 保存/评估脚本与配置。
2. 能力 vs token/step 轨迹图（至少 2 个能力切片）。
3. 替代解释检验表（≥2 个，含结果）。
4. 2h 图表答辩记录。
5. 对“哪个拐点最可信”的一段话结论。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_11_checkpoint_analysis/`
- 文件：`analyze.py`、`README.md`
- 命令：

```bash
python learning_env/scaffold/month_11_checkpoint_analysis/analyze.py --demo
```

- 演示用合成的 checkpoint 曲线；真实分析接 `month_08` 保存的 checkpoint。

## 6. 门禁（通过才进入下月新主题）

- [ ] 至少 2 个替代解释被实际检验（不是口头说说）。
- [ ] 能指出一个拐点并给出证据/反证。
- [ ] 评估 harness 在所有 checkpoint 上一致。
- [ ] 结论包含“在什么条件下不成立”。

## 7. 常见失败模式

- 只在最终 checkpoint 评估。
- 用不同 prompt/解码参数比较不同 checkpoint。
- 把评估噪声当能力相变。
- 只挑支持自己假设的 checkpoint。

## 8. 与前后的关系

- 前置：第 10 月：第一轮消融
- 后续：第 12 月：第二轮消融
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。

# 第 10 月 · 第一轮消融

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 10 月（共 18 月） |
| 阶段 | Phase 2 · 小规模预训练研究 |
| 能力重心 | 受控实验 + 归因 |
| 前置 | 第 09 月：数据与训练管线 |
| 本月主线 | 3 组配比/变量 → 固定 token/seed → loss/梯度日志 → 拐点归因 |
| 下月 | 第 11 月：Checkpoint 分析 |

## 2. 本月能力目标

- 能设计 3 组受控消融（baseline + 2–3 个变量），固定 token 预算与 seed。
- 能记录 loss、梯度范数、吞吐、显存，并画出对比曲线。
- 能解释至少一个拐点，区分数据效应/优化效应/噪声。
- 能写实验前假设卡，事后对照偏差。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 写 3 组实验的假设卡 | 配置 3 个 arm | 预跑 50 step 检查 | 写实验设计单 |
| 2 | 固定 token/seed/eval | 跑 baseline + arm A | 记录 loss/grad norm | 更新预测档案 |
| 3 | 分析曲线 | 跑 arm B（必要时 C） | 找拐点/方差 | 写归因草稿 |
| 4 | 复习 | 修实验 | 复核 | 2h 归因报告 + 复盘 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_10/`）

1. 3 组实验的假设卡（实验前写）。
2. 固定 token/seed 的配置与运行记录。
3. loss/梯度范数/吞吐曲线（至少 3 个 arm）。
4. 拐点归因报告：证据、替代解释、下一步。
5. 2h 归因答辩记录。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_10_ablation_round1/`
- 文件：`run_ablation.py`、`configs.json`、`README.md`
- 命令：

```bash
python learning_env/scaffold/month_10_ablation_round1/run_ablation.py --demo
```

- 真实实验用 `month_08_pretrain_ablation/train.py`；本 runner 提供一个 CPU（Central Processing Unit，中央处理器） 可跑的
  受控消融演示与配置模板。

## 6. 门禁（通过才进入下月新主题）

- [ ] 变量受控（只改一个因素）；token 预算/seed 固定。
- [ ] 能解释至少一个拐点，并排除一个替代解释。
- [ ] 有实验前假设卡 + 事后偏差分类。
- [ ] 产出曲线与配置可复跑。

## 7. 常见失败模式

- 固定 step 而不是 token 预算。
- 一个 seed 就下结论。
- 同时改多个变量，无法归因。
- 只记录最终 loss，没有曲线/梯度。

## 8. 与前后的关系

- 前置：第 09 月：数据与训练管线
- 后续：第 11 月：Checkpoint 分析
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。

# 第 15 月 · Memo 与追问

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 15 月（共 18 月） |
| 阶段 | Phase 2 · 小规模预训练研究 |
| 能力重心 | 证据陈述 + 压力表达 |
| 前置 | 第 14 月：Scaling 外推 |
| 本月主线 | 2–3 页技术 memo → 20 个追问 → 45–60min 模拟追问 |
| 下月 | 第 16 月：限时面试题库 |

## 2. 本月能力目标

- 能把 3 组消融、失败日志、checkpoint 分析收敛成 2–3 页 memo。
- 每个 claim 标注证据强度与边界条件。
- 能列出 20 个可能追问，并用“假设—证据—下一步”回答。
- 能在 45–60 分钟连续追问中保持结构。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 盘证据 | 写 memo 骨架 | 核对数字 | 写 Method/Results |
| 2 | 写机制解释/替代解释 | 补图表 | 检查证据强度 | 完成 memo 初稿 |
| 3 | 列 20 个追问 | 做模拟追问 | 录音复盘 | 修 memo |
| 4 | 复习 | 修表述 | 复核边界 | 45–60min mock + 复盘 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_15/`）

1. 2–3 页技术 memo（问题/方法/结果/机制/失败/边界）。
2. claim—证据表（强度：强/中/弱；边界条件）。
3. 20 个追问清单与回答提纲。
4. 45–60min 模拟追问录音/记录与复盘。
5. 下一阶段补题计划。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_15_memo_interview/`
- 文件：`memo_builder.py`、`questions.md`、`README.md`
- 命令：

```bash
python learning_env/scaffold/month_15_memo_interview/memo_builder.py --demo
```

- 模板复用 `learning_env/templates/research_statement.md` 与
  `claim_evidence_table.md`。

## 6. 门禁（通过才进入下月新主题）

- [ ] memo ≤3 页，含失败实验与边界条件。
- [ ] 每个 claim 有证据强度 + 实验编号。
- [ ] 20 个追问覆盖动机/变量/证据/替代解释/边界。
- [ ] mock 中每个回答落到“假设—证据—下一步”。

## 7. 常见失败模式

- memo 只写成功结果。
- claim 没有边界条件。
- 追问回答变成背论文。
- 录音不复盘。

## 8. 与前后的关系

- 前置：第 14 月：Scaling 外推
- 后续：第 16 月：限时面试题库
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。

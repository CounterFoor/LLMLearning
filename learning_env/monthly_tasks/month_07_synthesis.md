# 第 07 月 · 综合压力与项目提案

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 07 月（共 18 月） |
| 阶段 | Phase 1 · 架构内化 |
| 能力重心 | 综合推导 + 系统估算 + 研究品味 |
| 前置 | 第 06 月：分布式训练与显存 |
| 本月主线 | FlashAttention 原理 → 4h 模拟面 → 阶段二项目提案 |
| 下月 | 第 08 月：预训练立项与 baseline |

## 2. 本月能力目标

- 能解释 FlashAttention 的 IO-aware 分块与 online softmax，区分 FLOPs（Floating Point Operations，浮点运算次数） 与显存 IO。
- 能在 20 分钟内白板写出 MHA（Multi-Head Attention，多头注意力） 核心，并估算 sequence/batch/精度变化下的显存与计算量。
- 能写一个变量 ≤2、预算 ≤500 GPUh、有停止条件的项目提案。
- 能在 4h 模拟面中完成闭卷推导 + 提案答辩 + 复盘。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 读 FlashAttention 1/2/3 | 实现 tiled/online-softmax 注意力 | 对比标准注意力输出与显存 | 写 FlashAttention 卡 |
| 2 | 复习 MHA/显存/并行 | 修一个 attention 小实现 | 单 batch 过拟合/梯度检查 | 写 20 分钟白板稿 |
| 3 | 写项目提案（问题/假设/变量/预算/停止条件） | 搭提案所需最小代码 | 预跑 baseline 可行性 | 提案自评 |
| 4 | 复习 | 修实现 | 4h 模拟面 | 复盘与补题 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_07/`）

1. FlashAttention 原理卡 + 一个可运行的 tiled 实现或对比实验。
2. 20 分钟 MHA 白板稿（可拍照/手写扫描）。
3. 阶段二项目提案（1–2 页）：问题、竞争假设、变量 ≤2、预算 ≤500 GPUh、停止条件。
4. 4h 模拟面记录与评分表。
5. 错题本与下阶段补测计划。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_07_synthesis/`
- 文件：`flash_attention.py`、`selfcheck.py`、`README.md`、`proposal_template.md`
- 命令：

```bash
python learning_env/scaffold/month_07_synthesis/selfcheck.py
python learning_env/scaffold/month_07_synthesis/flash_attention.py --demo
```

- 4h 模拟面流程与评分表见 `learning_env/scaffold/month_16_interview_drills/mock_interview.md`（可提前使用）。

## 6. 门禁（通过才进入下月新主题）

- [ ] 4h 模拟面每项 ≥3/5（推导/估算/项目/表达/品味）。
- [ ] 提案变量 ≤2、预算 ≤500 GPUh、有明确停止条件。
- [ ] 能解释 FlashAttention 为什么减少显存但不减少 FLOPs。
- [ ] `selfcheck.py` 全部 PASS。

## 7. 常见失败模式

- 提案过大，变量 >2，无法在 8 个月内闭环。
- 只写“研究 MoE（Mixture of Experts，混合专家）”，没有竞争假设和停止条件。
- 把 FlashAttention 说成近似算法。
- 模拟面只背答案，不写假设。

## 8. 与前后的关系

- 前置：第 06 月：分布式训练与显存
- 后续：第 08 月：预训练立项与 baseline
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。

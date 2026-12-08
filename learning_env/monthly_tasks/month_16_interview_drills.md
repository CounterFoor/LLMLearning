# 第 16 月 · 限时面试题库

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 16 月（共 18 月） |
| 阶段 | Phase 3 · 面试形态化 |
| 能力重心 | 限时推导 + 系统估算 |
| 前置 | 第 15 月：Memo 与追问 |
| 本月主线 | 限时手写 MHA/DPO/GRPO/MoE/显存 → DeepSeek 设计选择卡 |
| 下月 | 第 17 月：项目追问与 DeepSeek 专项 |

## 2. 本月能力目标

- 能在 20 分钟内白板写出 MHA（Multi-Head Attention，多头注意力） forward/backward 核心。
- 能在 15 分钟内推完 DPO（Direct Preference Optimization，直接偏好优化）、写出 GRPO（Group Relative Policy Optimization，组相对策略优化） 目标。
- 能在 15 分钟内完成 MoE（Mixture of Experts，混合专家） 通信/显存估算。
- 能解释 DeepSeek MLA（Multi-head Latent Attention，多头潜在注意力）/DeepSeekMoE（DeepSeek Mixture of Experts，DeepSeek 混合专家）/MTP（Multi-Token Prediction，多 token 预测）/FP8（8-bit Floating Point，8 位浮点）/DualPipe（Dual Pipeline，双向流水线）/GRPO 的“为什么不是替代方案”。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 复习公式卡 | 限时手写 MHA/backward | 计时记录 | 错题本 |
| 2 | 复习 DPO/GRPO | 限时推导 | 计时记录 | 对比卡 |
| 3 | 复习 MoE/显存 | 限时估算 | 计时记录 | 估算模板 |
| 4 | 复习 DeepSeek 设计 | 做设计选择卡 | 2h 混合闭卷 | 复盘 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_16/`）

1. 限时手写/推导答卷（MHA、DPO/GRPO、MoE、显存）。
2. 用时/正确率记录（目标正确率 ≥80%，时间达标）。
3. DeepSeek 设计选择卡（MLA/MoE/MTP/FP8/DualPipe/GRPO）。
4. 错题本与二刷计划。
5. 2h 混合闭卷记录。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_16_interview_drills/`
- 文件：`questions.json`（45 题）、`drill.py`、`mock_interview.md`、`README.md`
- 命令：

```bash
python learning_env/scaffold/month_16_interview_drills/drill.py --check
python learning_env/scaffold/month_16_interview_drills/drill.py --category systems --n 5
python learning_env/scaffold/month_16_interview_drills/drill.py --category posttrain --n 3 --reveal
```

## 6. 门禁（通过才进入下月新主题）

- [ ] 2h 混合闭卷正确率 ≥80%，时间达标。
- [ ] 20 分钟白板 MHA 核心完整。
- [ ] DPO/GRPO 推导无提示。
- [ ] 能答“为什么不是 MHA/PPO（Proximal Policy Optimization，近端策略优化）/稠密模型”等替代方案问题。

## 7. 常见失败模式

- 只看答案不动笔。
- 不计时，考场写不完。
- 背结论，不解释假设。
- 错题不二刷。

## 8. 与前后的关系

- 前置：第 15 月：Memo 与追问
- 后续：第 17 月：项目追问与 DeepSeek 专项
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。

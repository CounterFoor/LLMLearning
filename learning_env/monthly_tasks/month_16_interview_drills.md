# 第 16 月 · 限时面试题库

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 16 月（共 18 月） |
| 阶段 | Phase 3 · 面试形态化 |
| 能力重心 | 限时推导 + 系统估算 |
| 前置 | 第 15 月：Memo 与追问 |
| 项目轨 | 无新项目；前沿题以 P0–P5 项目轨（如 P1 `p1_attention_variants_gpt`、P4 `p4_inference_lab`）的 tiny 实验为证据锚点 |
| 本月主线 | 限时手写 MHA/DPO/GRPO/MoE/显存 → DeepSeek 设计选择卡 |
| 下月 | 第 17 月：项目追问与 DeepSeek 专项 |

## 2. 本月能力目标

- 能在 20 分钟内白板写出 MHA（Multi-Head Attention，多头注意力） forward/backward 核心。
- 能在 15 分钟内推完 DPO（Direct Preference Optimization，直接偏好优化）、写出 GRPO（Group Relative Policy Optimization，组相对策略优化） 目标。
- 能在 15 分钟内完成 MoE（Mixture of Experts，混合专家） 通信/显存估算。
- 能解释 DeepSeek MLA（Multi-head Latent Attention，多头潜在注意力）/DeepSeekMoE（DeepSeek Mixture of Experts，DeepSeek 混合专家）/MTP（Multi-Token Prediction，多 token 预测）/FP8（8-bit Floating Point，8 位浮点）/DualPipe（Dual Pipeline，双向流水线）/GRPO 的“为什么不是替代方案”。
- 能就前沿开源模型题（GQA（Grouped-Query Attention，分组查询注意力） vs MLA cache、QK-Norm（Query-Key Normalization，查询-键归一化）、iRoPE（interleaved Rotary Position Embedding，交错旋转位置编码）、DSA（DeepSeek Sparse Attention，DeepSeek 稀疏注意力）、aux（auxiliary，辅助）loss-free、FP8 scaling、DualPipe、R1-Zero/RLVR（Reinforcement Learning with Verifiable Rewards，可验证奖励强化学习）、DAPO、Dr. GRPO、PD（Prefill-Decode，预填充-解码）分离、MTP、Qwen3-Next、Kimi K2/GLM-4.5、NSA）给出公式/数字与来源边界（以 `SOURCES.md` 为准）。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 复习公式卡；补 GQA vs MLA cache 算术 | 限时手写 MHA/backward | 计时记录 | 错题本 |
| 2 | 复习 DPO/GRPO；补 R1-Zero/DAPO/Dr. GRPO 口径 | 限时推导 | 计时记录 | 对比卡 |
| 3 | 复习 MoE/显存；补 aux-loss-free、FP8 scaling、DualPipe bubble、PD 分离 | 限时估算 | 计时记录 | 估算模板 |
| 4 | 复习 DeepSeek/前沿架构（DSA、Qwen3-Next、iRoPE、MTP、Kimi K2/GLM-4.5） | 做设计选择卡 | 2h 混合闭卷 | 复盘 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_16/`）

1. 限时手写/推导答卷（MHA、DPO/GRPO、MoE、显存）。
2. 用时/正确率记录（目标正确率 ≥80%，时间达标）。
3. DeepSeek 设计选择卡（MLA/MoE/MTP/FP8/DualPipe/GRPO，以及 DSA、aux-loss-free、QK-Norm、iRoPE 等前沿题）。
4. 错题本与二刷计划。
5. 2h 混合闭卷记录（闭卷含 `frontier` 类别题）。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_16_interview_drills/`
- 文件：`questions.json`（60 题，8 个基础类别 + `frontier` 类别）、`drill.py`、`mock_interview.md`、`README.md`
- 命令：

```bash
python learning_env/scaffold/month_16_interview_drills/drill.py --check
python learning_env/scaffold/month_16_interview_drills/drill.py --category systems --n 5
python learning_env/scaffold/month_16_interview_drills/drill.py --category posttrain --n 3 --reveal
python learning_env/scaffold/month_16_interview_drills/drill.py --category frontier --n 5 --reveal
```

## 6. 门禁（通过才进入下月新主题）

- [ ] 2h 混合闭卷正确率 ≥80%，时间达标。
- [ ] 20 分钟白板 MHA 核心完整。
- [ ] DPO/GRPO 推导无提示。
- [ ] 能答“为什么不是 MHA/PPO（Proximal Policy Optimization，近端策略优化）/稠密模型”等替代方案问题。
- [ ] 能答至少 5 道 `frontier` 类别题，说出公式/数字与 `SOURCES.md` 出处。

## 7. 常见失败模式

- 只看答案不动笔。
- 不计时，考场写不完。
- 背结论，不解释假设。
- 错题不二刷。

## 前沿模型连接

`questions.json` 新增 `frontier` 类别 15 题（q046–q060），全部以 `SOURCES.md` 为事实来源，覆盖：

- **架构/cache**：GQA vs MLA cache 算账（128 KiB vs 36 KiB/token 教学算例）、QK-Norm、iRoPE、DSA top-k=2048 与 O(L²)→O(L·k)、NSA。
- **训练/系统**：aux-loss-free、FP8 scaling（E4M3，1×128/128×128，相对 BF16 loss 误差 <0.25%）、DualPipe bubble、PD 分离（DistServe 7.4× 更多请求或 12.6× 更紧 SLO）、MTP。
- **后训练**：R1-Zero/RLVR、DAPO、Dr. GRPO（长度/难度归一化偏差）。
- **开源模型**：Qwen3-Next 3:1 Gated DeltaNet/Gated Attention 混合、Kimi K2 / GLM-4.5 配置对比。

答题纪律：

- 每个数字都要能回查 `SOURCES.md`；版本敏感项（V3.2 架构同 V3.2-Exp、V4 仅公开 config/docs）要说明边界，不把公开 config/docs 说成已核实论文结论。
- 不背结论：先写公式/假设/边界（如 cache 公式 `2·L·H_kv·d_head·bytes`、MLA 576 元素/token/层），再给数字。
- 项目轨连接：P1 `learning_env/projects/p1_attention_variants_gpt/` 可回引 GQA/MLA/RoPE（Rotary Position Embedding，旋转位置编码）；P4 `learning_env/projects/p4_inference_lab/` 可回引 KV（Key-Value，键值）cache/PagedAttention/投机解码/PD 分离；面试答“我做过什么”时用项目证据，不把论文结果说成自己的实验结果。

## 8. 与前后的关系

- 前置：第 15 月：Memo 与追问
- 后续：第 17 月：项目追问与 DeepSeek 专项
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。
- 项目轨：P0–P5 已在 Month 02—08 插入（`learning_env/projects/`），本月不新增项目；前沿题的实验证据锚点可回引 P1/P4 的 tiny 实验。

# 4h 全真模拟 · 五维评分表

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

通过线：平均 ≥3.5，且每个维度 ≥3。

| 维度 | 1–2 分 | 3 分 | 4–5 分 |
| --- | --- | --- | --- |
| 推导正确性 | 公式记错/形状混乱 | 核心正确，少量提示 | 完整、能解释每步假设 |
| 系统估算 | 数量级错 | 公式对，单位/假设有遗漏 | 数量级对，能指出瓶颈与验证 |
| 项目归因深度 | 只讲结果 | 有假设/证据 | 能讲替代解释、失败与边界 |
| 压力表达 | 卡住沉默/防御 | 结构化回答 | 主动澄清假设、承认不确定 |
| 研究品味 | 追热点/无取舍 | 能说取舍 | 能判断什么问题值得做 |

## 时间表

| 时段 | 内容 |
| --- | --- |
| 0:00–1:30 | 闭卷八股：MHA/backward、DPO/GRPO、MoE 通信、显存估算 + 前沿架构/DeepSeek 专项 2–3 题（10–15 min） |
| 1:30–3:00 | 项目提案/追问答辩 |
| 3:00–4:00 | 复盘与补题 |

## 前沿架构/DeepSeek 题组（闭卷段内 10–15 min）

从 `month_16_interview_drills/questions.json` 的 `frontier` 类别（q046–q060）或
`month_17_deepseek_deepdive/cards.json` 的 10 张卡抽 2–3 题；事实以
`learning_env/SOURCES.md` 为准。候选：

1. GQA vs MLA 的 KV cache 算账（给层数/头数/head_dim/BF16，算每 token cache）。
2. DeepSeek-V3：671B/37B、256 routed + 1 shared top-8、MLA/MTP/FP8、14.8T tokens、
   2048 H800 ≈2.664M GPU-hours、PP16/EP64/ZeRO-1/无 TP、FP8 loss 误差 <0.25%。
3. DeepSeek-V3.2 与 DSA：top-k=2048、O(L²)→O(L·k)、1,000 dense + 15,000 sparse
   warmup ≈943.7B tokens；V3.2 架构同 V3.2-Exp（arXiv:2512.02556）。
4. aux-loss-free、DualPipe bubble、MTP、PD 分离（DistServe 7.4× / 12.6×）。
5. R1-Zero/RLVR（规则正确性 + 格式奖励）、R1 多阶段约 80 万 SFT、DAPO 4 项技巧 /
   去掉 KL、Dr. GRPO 长度/难度偏差。
6. 开源模型对比：Qwen3-Next（3:1 Gated DeltaNet/Gated Attention、512 experts：
   10 routed + 1 shared、262K→1M）、Llama 4 iRoPE、Kimi K2（1T/32B/15.5T）、GLM-4.5。

版本敏感：DeepSeek-V4 的滑窗 + CSA/HCA 交错、mHC 多残差流、1M 上下文（V4-Pro
1.6T/49B、V4-Flash 284B/13B）仅来自公开 config/docs；必须说“引用前回查”，不能当
已核实论文结论或编造数字。

五维评分保持不变：前沿题计入“推导正确性 / 系统估算 / 研究品味”，不新增维度；
`mock.py --check` 与 `mock.py --score 4 4 4 3 3` 保持兼容。

## Mac 48GB 上下文

- 本机 Mac 48GB 统一内存只跑 tiny 与 P0–P5 项目实验（`learning_env/projects/`），
  不是 H100 预算口径。
- 项目答辩先声明硬件/预算，例如：“本地 Mac 48GB tiny 验证管线；H100 预算按
  `SOURCES.md` 锚点估算：0.1B/20B ≈8–11 H100 GPU-hours/run、DCLM 400M/8.2B
  ≈26 H100-hours/run、llm.c GPT-2 124M/10B 8×H100 ≈45min。”
- 不要把 Mac 墙钟时间换算成 H100 GPU-hours，也不要把 48GB 统一内存与
  H100 80GB HBM3 的数字混用。

## 评分记录

```text
date:
interviewer:
推导 __/5  估算 __/5  项目 __/5  表达 __/5  品味 __/5
平均 __  通过：是/否
前沿题（2–3 题，计入推导/估算/品味）：
最弱维度：
下一步：
```

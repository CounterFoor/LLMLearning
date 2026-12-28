# 第 17 月 · 项目追问与 DeepSeek 专项

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 17 月（共 18 月） |
| 阶段 | Phase 3 · 面试形态化 |
| 能力重心 | 项目归因 + 设计选择 |
| 前置 | 第 16 月：限时面试题库 |
| 项目轨 | 无新项目；三层追问卡可回引 P1 `p1_attention_variants_gpt`（GQA/MLA）、P3 `p3_tiny_moe`（MoE 路由）、P4 `p4_inference_lab`（KV cache/推理） |
| 本月主线 | 20 问项目追问链 → 三层追问卡 → 录音复盘 |
| 下月 | 第 18 月：全真模拟与投递 |

## 2. 本月能力目标

- 能把项目讲成“问题—假设—证据—替代解释—边界—下一步”的链条。
- 能对 DeepSeek 的 MLA（Multi-head Latent Attention，多头潜在注意力）/DeepSeekMoE（DeepSeek Mixture of Experts，DeepSeek 混合专家）/MTP（Multi-Token Prediction，多 token 预测）/FP8（8-bit Floating Point，8 位浮点）/DualPipe（Dual Pipeline，双向流水线）/GRPO（Group Relative Policy Optimization，组相对策略优化） 做“是什么→为什么→为什么不是替代”的三层追问。
- 能对新增 4 张前沿卡（DeepSeek-V3 架构、DeepSeek-V3.2 与 DSA（DeepSeek Sparse Attention，DeepSeek 稀疏注意力）、DeepSeek-R1 与 RLVR（Reinforcement Learning with Verifiable Rewards，可验证奖励强化学习）、DeepSeek-V4）做三层追问，并标注版本敏感项（V4 引用前回查）。
- 能在压力追问下承认不确定、澄清假设，而不是编数字。
- 能针对每个回答找出一个薄弱点并补证据。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 整理 20 个项目追问 | 写回答提纲 | 录音自答 | 复盘卡壳点 |
| 2 | 做 DeepSeek 三层追问卡（6 基础 + V3/V3.2-DSA/R1/V4 四张前沿卡） | 查论文/config 核对数字（对照 `SOURCES.md`） | 模拟追问 | 修卡 |
| 3 | 找人 mock/自问自答；补 Qwen3-Next、Llama 4 iRoPE、Kimi K2 对比 | 录 45–60min | 逐题打分 | 补证据 |
| 4 | 复习 | 修回答 | 复核边界（V4 等版本敏感项标注回查） | 2h 压力追问 + 复盘 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_17/`）

1. 20 个项目追问 + 每个的“假设—证据—下一步”提纲。
2. DeepSeek 三层追问卡（10 张：6 个基础设计点 + V3 架构 / V3.2 与 DSA / R1 与 RLVR / V4，见 `cards.json`）。
3. 45–60min 追问录音/记录与逐题评分。
4. 薄弱点清单与补证据计划。
5. 2h 压力追问记录。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_17_deepseek_deepdive/`
- 文件：`cards.json`（10 张卡）、`quiz.py`、`README.md`
- 命令：

```bash
python learning_env/scaffold/month_17_deepseek_deepdive/quiz.py --check
python learning_env/scaffold/month_17_deepseek_deepdive/quiz.py --layer 3
python learning_env/scaffold/month_17_deepseek_deepdive/quiz.py --topic "DeepSeek-V3 架构" --answer
```

## 6. 门禁（通过才进入下月新主题）

- [ ] 每个项目回答都有假设、证据、下一步。
- [ ] 能对 10 个设计点（6 基础 + V3/V3.2 与 DSA/R1 与 RLVR/V4）回答“为什么不是替代方案”，并对 V4 等版本敏感项说明“引用前回查”。
- [ ] 被追问时能承认不确定并给出验证方法。
- [ ] 录音复盘找出 ≥3 个薄弱点并补齐。

## 7. 常见失败模式

- 背标准答案，遇到追问就崩。
- 编造论文数字/版本。
- 只讲成功，不讲失败和边界。
- 不录音，无法发现表达问题。

## 前沿模型连接

`cards.json` 由 6 张扩到 10 张，新增 4 张前沿卡（同一 schema：topic / layer1–3 / answer / source），数字全部来自 `SOURCES.md`：

| 卡 | 核心锚点 | 来源 |
| --- | --- | --- |
| DeepSeek-V3 架构 | 671B / 37B 激活；MLA + DeepSeekMoE（256 routed + 1 shared，top-8）+ MTP + FP8；14.8T tokens；2048 H800；约 2.664M H800 GPU-hours（总计 2.788M）；PP=16、EP=64、ZeRO-1、无 TP；DualPipe；FP8 loss 误差 <0.25% | arXiv:2412.19437 |
| DeepSeek-V3.2 与 DSA | V3.2-Exp lightning indexer top-k=2048，O(L²)→O(L·k)；1,000 dense + 15,000 sparse warmup ≈943.7B tokens；V3.2（2025-12）架构同 V3.2-Exp，DSA 相对 V3.1-Terminus 唯一架构变化 | DeepSeek-V3.2-Exp 技术报告；arXiv:2512.02556 |
| DeepSeek-R1 与 RLVR | R1-Zero 跳过冷启动、规则正确性 + 格式奖励；R1：冷启动 SFT → RL → 拒绝采样约 80 万（约 60 万推理 + 约 20 万非推理，2 epoch）→ SFT → 蒸馏只用 SFT（约 80 万样本）；GRPO 无 critic | arXiv:2501.12948 / arXiv:2402.03300 |
| DeepSeek-V4 | 公开 config/docs：滑窗 + CSA + HCA 交错、mHC 多残差流、1M 上下文；V4-Pro 1.6T/49B、V4-Flash 284B/13B；版本敏感，引用前回查 | Hugging Face Transformers DeepSeekV4 docs / model card |

- 对比追问：Qwen3-Next（3:1 Gated DeltaNet/Gated Attention 混合，48 层，512 experts：10 routed + 1 shared，262K 原生 / YaRN 到 1M）、Llama 4 iRoPE（interleaved Rotary Position Embedding，交错旋转位置编码：3 层 chunked RoPE（Rotary Position Embedding，旋转位置编码）+ 1 层 NoPE（No Positional Encoding，无位置编码）全注意力）、Kimi K2（1T/32B，384 routed + 1 shared top-8，15.5T tokens）用于“为什么不是替代方案”的横向比较（来源见 `SOURCES.md` §2）。
- 纪律：V4 等版本敏感项不要说成“论文已核实”；不编造 DeepSeek 论文数字/版本（如把 V4 的 1M 上下文写到 V3 上）。
- 项目轨：P1 `learning_env/projects/p1_attention_variants_gpt/`、P3 `learning_env/projects/p3_tiny_moe/`、P4 `learning_env/projects/p4_inference_lab/` 的 tiny 实验可回引为“我做过”的证据；不要把论文数字说成自己的实验结果。

## 8. 与前后的关系

- 前置：第 16 月：限时面试题库
- 后续：第 18 月：全真模拟与投递
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。
- 项目轨：P0–P5 已在 Month 02—08 插入（`learning_env/projects/`），本月不新增项目；项目追问的证据可回引 P0–P5 的 tiny 实验与 Month 08—15 消融。

# 第 04 月 · 后训练与强化学习

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 04 月（共 18 月） |
| 阶段 | Phase 1 · 架构内化 |
| 能力重心 | 机制理解 + 推导 |
| 前置 | 第 03 月 + P1（小项目，[p1_attention_variants_gpt](../projects/p1_attention_variants_gpt/TASK.md)）：注意力变体与 KV（Key-Value，键值）cache |
| 本月主线 | SFT（Supervised Fine-Tuning，监督微调） → 偏好优化（DPO）→ 组相对策略优化（GRPO）→ 可验证奖励（RLVR） |
| 下月 | P2（小项目，[p2_post_training_tiny](../projects/p2_post_training_tiny/TASK.md)）→ 第 05 月：MoE 与稀疏模型 |

## 2. 本月能力目标

- 能从 Bradley-Terry + KL（Kullback-Leibler divergence，KL 散度） 约束完整推出 DPO（Direct Preference Optimization，直接偏好优化） loss，并解释 β 的作用。
- 能写出 GRPO（Group Relative Policy Optimization，组相对策略优化） 的组内 advantage 与 policy loss，解释为什么不需要 critic。
- 能比较 PPO（Proximal Policy Optimization，近端策略优化） / DPO / GRPO 的数据、模型、采样成本和主要风险。
- 能说明 RLVR（Reinforcement Learning with Verifiable Rewards，可验证奖励强化学习） 的适用边界，以及 R1 类流程为什么先探索再固化。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 读 DPO 论文，手推四步推导 | 跑 `toy_demo.py`，实现一个 DPO 变体 | 合成偏好对，观察 margin/loss | 写 DPO 推导卡 |
| 2 | 读 GRPO / DeepSeekMath；读 PPO 目标；对照 R1-Zero（规则正确性 + 格式奖励 RL）与 R1 流程（arXiv:2501.12948） | 实现 GRPO 组采样 bandit | 改 group_size=2/4/32，记录收敛步数/方差 | 写 group size vs 方差表 |
| 3 | 读 R1 / RLVR / DAPO（Decoupled Clip and Dynamic sAmpling Policy Optimization，解耦裁剪与动态采样策略优化） / Dr. GRPO；对照 Qwen3 thinking/non-thinking 混合模式（以 Qwen3 官方报告/blog 为准） | 实现 clip-higher 或无偏变体 | 对比变体的 advantage 分布；在 P2 里对比 group size / KL / DAPO 式 clip-higher | 写 PPO/DPO/GRPO 对比卡 |
| 4 | 复习公式 | 修实现/测试 | 复核实验结果 | 2h 闭卷推导 + 复盘 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_04/`）

1. DPO 四步推导（从 BT + KL 到最终 loss），可白板复现。
2. GRPO advantage / policy loss 实现与 bandit 结果。
3. group_size 2/4/32 的收敛步数与方差表。
4. PPO/DPO/GRPO 对比卡（数据、模型、采样、风险）。
5. 2h 闭卷测验答卷与错题本。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_04_post_training/`
- 文件：`losses.py`、`toy_demo.py`、`selfcheck.py`、`README.md`
- 命令：

```bash
python learning_env/scaffold/month_04_post_training/selfcheck.py
python learning_env/scaffold/month_04_post_training/toy_demo.py
```

- 练习：在 `toy_demo.py` 上改 group_size / 学习率 / 奖励函数；把结果写进预测档案。
- 环境：本月脚本为 NumPy，Mac 48GB 可直接跑；P2 的 tiny 配置可在 Apple Silicon 的 MPS（Metal Performance Shaders，Apple 的 GPU 计算后端）上跑，较大模型/真实 GPU 仍租卡。

## 6. 门禁（通过才进入下月新主题）

- [ ] 闭卷 2h：从 Bradley-Terry 推到 DPO loss，无提示。
- [ ] 写出 GRPO 目标，解释组大小如何影响方差与采样成本。
- [ ] 能指出 PPO 的四个模型与 DPO 的两个模型；说出各自的主要风险。
- [ ] `selfcheck.py` 9/9 PASS。
- [ ] （可选）用 5 条要点复述 R1-Zero/R1 流程、DAPO 的 4 项技巧与 Dr. GRPO 的偏差修正。

## 7. 常见失败模式

- DPO 的 reference log-prob 用了当前策略。
- GRPO 忘记加 eps 或单成员组除零。
- 把 `-log p * A` 当成完整 PPO（缺 ratio/clip）。
- 认为 GRPO 不需要采样。

## 8. 前沿模型连接

- **DeepSeek-R1-Zero 与 R1 流程**（arXiv:2501.12948）：R1-Zero 跳过冷启动，直接在 base 上 RL，奖励只用规则正确性 + 格式；R1 为少量冷启动 SFT → 推理 RL → 拒绝采样（约 60 万推理 + 约 20 万非推理，合计约 80 万，2 epoch）→ 再 SFT → 蒸馏（蒸馏只用 SFT，约 80 万样本）。
- **GRPO 与改进**：GRPO 用组内均值/标准差 baseline、无 critic（DeepSeekMath，arXiv:2402.03300）；DAPO 4 项技巧（动态采样、clip-higher、token-level loss、超长奖励塑形）并去掉 KL，Qwen2.5-32B 在 AIME（American Invitational Mathematics Examination，美国数学邀请赛）2024 得 50，约一半 step 超过 R1-Zero-Qwen-32B 的 47（DAPO 论文，2025）；Dr. GRPO 指出组内长度/难度归一化引入优化偏差（倾向变长），给出无偏修正（Dr. GRPO 论文，2025）。
- **Qwen3 thinking/non-thinking 混合模式**：以 Qwen3 官方报告/blog 为准（`../SOURCES.md` 暂未收录具体数字）。
- **实验钩子**：在 P2（[`../projects/p2_post_training_tiny/TASK.md`](../projects/p2_post_training_tiny/TASK.md)）里做 tiny 后训练对比（group size / KL / DAPO 式 clip-higher）；tiny 配置可在 Mac 48GB（MPS）上跑，较大模型仍租卡。

## 9. 与前后的关系

- 前置：第 03 月 + P1（小项目，[p1_attention_variants_gpt](../projects/p1_attention_variants_gpt/TASK.md)）：注意力变体与 KV cache
- 后续：P2（小项目，[p2_post_training_tiny](../projects/p2_post_training_tiny/TASK.md)）→ 第 05 月：MoE（Mixture of Experts，混合专家） 与稀疏模型
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。

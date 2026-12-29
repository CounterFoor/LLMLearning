# P2 · 小模型后训练：SFT → DPO → GRPO/规则奖励（Month 04 练手项目）

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 SFT = Supervised Fine-Tuning，监督微调；DPO = Direct Preference Optimization，直接偏好优化；GRPO = Group Relative Policy Optimization，组相对策略优化；RLVR = Reinforcement Learning with Verifiable Rewards，可验证奖励强化学习）。
> 配套材料：[`README.md`](README.md)（快速开始与命令）、[`KNOWLEDGE.md`](KNOWLEDGE.md)（原理详解）、[`QUESTIONS.md`](QUESTIONS.md)（5 道闭卷书面推导题）、[`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)（评分细则）。
> 闭卷规则：书面题与 `closed_book.py` 代码题都**先闭卷写，再看参考**；推导/实现时**关闭 AI 自动补全**（Copilot / IDE autocomplete / agent 补全），写完后再对照 `losses.py`、`rl_variants.py` 与 `KNOWLEDGE.md` 自评。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 项目 | P2 · 小模型后训练：SFT → DPO → GRPO/规则奖励（mini-project 轨道，必修） |
| 插入位置 | Month 04 之后、Month 05 之前 |
| 建议时长 | 1 周 / 4–5 个 2h 块（约 8–10h） |
| 前置 | Month 04（Bradley-Terry、DPO 推导、PPO clip、GRPO、RLVR）＋ P0（自包含 tiny GPT 的训练循环、采样、logits/log-prob）；PyTorch 自动求导与 AdamW 基础 |
| 下接 | Month 05：MoE（Mixture of Experts，混合专家）与稀疏模型；之后进入下一个 mini-project（P3，见 [`../`](../)） |
| 能力重心 | 把 DPO / GRPO / PPO 公式落成真实可运行的 PyTorch 训练循环：completion-only 对数概率（log-prob）、冻结参考模型、偏好 margin、组采样 + 规则奖励、KL/ratio/clip 与消融实验 |
| 对应 JD 目标/面试考点 | 手推 DPO loss 与梯度；DPO 的 reference log-prob 与 β；GRPO 组内 advantage（无 critic）、KL 惩罚、ratio/clip；RLVR 规则奖励与 reward hacking；DAPO clip-higher 与 Dr. GRPO 归一化偏差；SFT/DPO/GRPO 的数据流与显存/模型数对比 |

## 2. 能力目标

完成本项目后，你应该能：

- **SFT（Supervised Fine-Tuning，监督微调）**：只对 completion（3 个答案 token）计算 next-token 交叉熵（CE，Cross-Entropy），能解释 `logits[:, P-1:, :]` 切片为什么对应答案位置；能预测随机基线 `ln(13) ≈ 2.565` 与随机 exact-match `0.001`，并读懂 `val_ce` / `val_em` 两条曲线。
- **数据与模型**：说清 `add2p1` 任务（`[BOS, a, b, PLUS, c, SEP]` → 3 位答案数字，1000 题按固定 seed 切成 `sft_train 400 / sft_val 100 / pref_train 300 / pref_val 200`，四份互斥）；说清同一个 `TinyLM` 在三个阶段的角色（SFT 策略、DPO 的 policy 与冻结 reference、GRPO 的可采样 policy 与冻结 KL reference）。
- **DPO（Direct Preference Optimization，直接偏好优化）**：从 Bradley-Terry 偏好模型 + KL（Kullback-Leibler divergence，KL 散度）约束推出 `loss = -log σ(β · margin)`；解释 margin、implicit reward `r̂ = β log(π/π_ref)`、β 的双向作用；说明为什么初始化（policy == ref）时 `val_loss = ln 2 ≈ 0.6931`、`val_margin = 0`、`val_pref_acc = 0.500`（并列计 0.5），而 `policy_pref_acc` 已经是 0.950（SFT 模型原始 log-prob 已更偏好正确答案，DPO 要拉大的是相对 reference 的差距）。
- **GRPO（Group Relative Policy Optimization，组相对策略优化）**：对每个 prompt 采样 G 个 completion，用规则奖励 `1.0 × exact_match + 0.1 × format_bonus` 打分，组内减均值、除标准差得到 advantage（无 critic / value model）；解释 old-policy ratio、KL（k3 估计）、clip 各自在实现里的位置；能说明 group size G 在估计方差与采样成本之间的取舍。
- **PPO（Proximal Policy Optimization，近端策略优化）clip**：写出 `ratio`、`min(ratio·A, clip(ratio, 1-ε, 1+ε)·A)` 并解释 clip 为什么在 ratio 越界时截断梯度；能对照 `ppo_clip_loss` 与 `grpo_policy_loss(clip_low, clip_high)` 的统一实现。
- **RLVR（Reinforcement Learning with Verifiable Rewards，可验证奖励强化学习）与边界**：说明规则奖励为什么客观、便宜、适合有 verifier 的任务，以及它的风险面——reward hacking、只看训练 reward、长度/难度偏差（Dr. GRPO）、KL 约束过弱导致的策略漂移。
- **前沿改装**：能独立完成至少一组单变量消融（`--group_size 2`、`--beta 0.1`、`--adv_norm mean`、`--clip_variant clip_higher`），先写预测再跑，记录 reward gain / val exact-match / KL 的偏差并给出解释；能把这些开关对应到 R1-Zero/R1 流程、DAPO、Dr. GRPO 与 Qwen3 thinking/non-thinking 混合模式（事实以 [`../../SOURCES.md`](../../SOURCES.md) 为准，不编造数字）。
- **RL 变体与闭卷推导**：能在 `add2p1` 上实现并对比 Dr. GRPO（去 std、常数归一化）、RFT（只保留正确 rollout 的监督目标）、MaxRL（除以组均值按难度重加权）、off-policy token-level 重要性采样 + clip 与 GSPO（长度归一化序列级比率 + clip）；能闭卷推导 Q1–Q5（策略梯度方差与 baseline、组均值/std 归一化、Dr. GRPO 长度/std 偏差、RFT vs GRPO、token IS / GSPO / MaxRL），并能从零实现固定接口的 DPO/GRPO 损失（不用 `torch.nn` / `torch.optim`）。
- **诊断**：能定位本项目的典型 bug——prompt token 混入 log-prob、reference 未冻结或误用当前策略、chosen/rejected 写反、GRPO 忘记减均值/除零、old log-prob 在更新后重算、ratio/advantage 广播错误、KL 项符号写反、数据 split 泄漏。

## 3. 分关安排

| 关 | 目标 | 动手 | 先预测后运行 | 验收 |
| --- | --- | --- | --- | --- |
| 第 1 关 · 跑通 SFT 小任务 | 建立参照系：看懂文件分工，跑通自检与 SFT，认识 `add2p1` 任务与 completion-only 损失 | 读 `data.py`、`tiny_lm.py`、`losses.py`、`train.py`；运行 `selfcheck.py` 与 `train.py --stage sft`；打开 `artifacts/sft_result.json` 与日志对照 | 先写下：随机基线 val CE ≈ `ln(13) = 2.565`；初始化 val exact-match 应接近 `1/1000 = 0.001`；400 步后 val exact-match 会落在哪个区间（0.3 / 0.7 / 0.95）？再运行对照 | `selfcheck.py` 13/13 PASS、退出码 0（L1）；默认 smoke SFT `val_em ≥ 0.70`（实测 0.000 → 0.850，val CE 2.564 → 0.164，L2） |
| 第 2 关 · 亲手实现 DPO 并看 margin/偏好准确率上升 | 把 Month 04 的 DPO 推导变成自己的代码，理解 margin、reference 冻结与两类偏好准确率 | 在 `workspace/projects/p2_post_training_tiny/` 新建 `losses_my.py`：自己写 `dpo_margin` / `implicit_reward` / `dpo_loss`（含零 margin = ln 2 与解析梯度检查），再对照 `losses.py`；运行 `train.py --stage dpo` | 先预测：step 0 的 val_loss = 0.6931、val_margin = 0、val_pref_acc = 0.500、policy_pref_acc ≈ 0.95；200 步后 margin > 1 且偏好准确率接近 1.0；val_loss 与 margin 是否满足 `loss ≈ softplus(-β·margin)`？ | 自己的实现通过等价/梯度检查；默认 DPO `val_pref_acc ≥ 0.80` 且 `val_margin ≥ 1.00`（实测 0.500 → 1.000，margin 0.00 → 9.31，policy_pref_acc 0.950 → 1.000，L3） |
| 第 3 关 · GRPO 组采样 + 可验证奖励看到 reward 上升 | 把组采样、规则奖励、组内 advantage、ratio/KL/clip 接成真实 GRPO 循环 | 读 `data.verifiable_reward`、`losses.grpo_advantages` / `grpo_policy_loss` / `kl_penalty_k3` 与 `train.run_grpo`；运行 `train.py --stage grpo`；在 `losses_my.py` 里补 `grpo_advantages`、`grpo_policy_loss`、`ppo_clip_loss` 并用 selfcheck 思路对照 | 先预测：初始 sampled reward ≈ 0.81（0.785 exact + 0.1 format）；200 步后 reward 会上升多少？val exact-match 能否从 0.785 升到 0.85 以上？KL 曲线会不会单调？ | 默认 GRPO `val exact-match ≥ 0.85` 且 `reward_gain ≥ 0.05`（实测 reward 0.809 → 0.979，gain +0.170；val EM 0.785 → 0.915，L4 指标达标） |
| 第 4 关 · 前沿改装：DAPO / Dr. GRPO 或 group size / KL 消融 | 用单变量对照理解 GRPO 各部件的作用，完成 L4 并形成“预测 → 实验 → 结论”闭环 | 至少跑 2 组不同 GRPO 配置：`--group_size 2`、`--beta 0.1`、`--adv_norm mean`（Dr. GRPO 式去 std 归一化）、`--clip_variant clip_higher`（DAPO 式非对称 clip 0.2/0.28）；把对比写入 `ablation.md` | 先预测：G=2 的 advantage 方差更大还是更小、reward gain 会升还是降？β=0.1 会压住漂移还是拖慢学习？去掉 std 除法后等效步长怎么变？clip-higher 会更激进探索吗？ | `grpo_history.jsonl` 中至少 2 个不同配置；计分板 4/4 PASS 并打印 `Ablation: ...` 行；能解释至少 2 个现象（实测见 [`README.md`](README.md) 消融表） |
| 第 5 关（进阶加练，不计入 L1–L4 计分板）· RL 变体对比与闭卷推导 | 把 CS336 A5 的 on-policy / off-policy 变体在 tiny 任务上落地，并用书面推导检验理解 | 读 `rl_variants.py` 与 [`QUESTIONS.md`](QUESTIONS.md)；运行 `rl_variants.py --check` / `--demo`；闭卷完成 Q1–Q5 写入 `questions_my.md` 并用 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 自评；按 `closed_book.py --init` 模板闭卷实现后 `--check` | 先预测：Dr. GRPO 去掉 std 后有效步长变小还是变大？RFT 与 GRPO 的梯度方向/方差何时相同？MaxRL 对难题权重如何变化？off-policy 为什么 clip fraction 随 inner 步数上升？再运行对照 | `rl_variants.py --check` 16/16 PASS；`--demo` 打印合成 rollout 表与 6 个变体 tiny 对比表（默认 CPU ≤ 60 s）；`closed_book.py --check` 21/21 PASS 并写 `closed_book_pass.json`；Q1–Q5 自评 ≥ 10/15 |

## 4. 交付物（落盘 `workspace/projects/p2_post_training_tiny/`）

1. `losses_my.py`：自己实现的 `dpo_loss`（含 `dpo_margin` / `implicit_reward`）、`grpo_advantages`、`grpo_policy_loss`、`ppo_clip_loss`（可复制参考函数签名），附与 `losses.py` 对齐或通过 selfcheck 检查的输出。
2. `train_log.md`：三条默认命令的最终计分板与关键日志；`artifacts/sft_result.json`、`dpo_result.json`、`grpo_result.json`（至少一条）关键字段副本：val exact-match、val CE、val 偏好准确率、margin、sampled reward、reward gain、kl_end、耗时、seed、preset。
3. `ablation.md`：至少 2 组 GRPO 配置对比表（`group_size` / `beta` / `adv_norm` / `clip_variant` → val exact-match、reward start→end、gain、预测 vs 实际），并解释 group size 与方差/采样成本、KL 系数、std 归一化、clip-higher 至少两项。
4. `notes.md`：1 页复盘——DPO 四步推导的代码落点、`val_pref_acc` 与 `policy_pref_acc` 的区别、`val_loss = ln 2` 的来源、GRPO advantage + KL + clip 的实现要点、和 Month 04 推导/踩坑的对应；仍不懂的 2–3 个问题。
5. `frontier_map.md`：把本项目的 SFT 冷启动、规则奖励、GRPO 组采样、DAPO clip-higher、Dr. GRPO 归一化修正对应到 R1-Zero/R1 流程、DAPO、Dr. GRPO 与 Qwen3 thinking/non-thinking（以 Qwen3 官方报告/blog 为准）；前沿数字只引用 [`../../SOURCES.md`](../../SOURCES.md)。
6. `questions_my.md`（进阶加练）：闭卷完成 [`QUESTIONS.md`](QUESTIONS.md) 的 Q1–Q5 书面推导（先闭卷写再看参考，关闭 AI 自动补全），附 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 自评表（满分 15，合格 ≥ 10 且无 0 分题）。
7. `closed_book_impl.py` + `closed_book_pass.json`（进阶加练）：`python closed_book.py --init` 生成模板后闭卷实现 DPO / GRPO / 聚合 / off-policy / RFT 损失（禁用 `torch.nn`、`torch.nn.functional`、`torch.optim` 与参考模块），`python closed_book.py --check` 21/21 PASS 后自动写 `closed_book_pass.json`。

## 5. 脚手架与命令

- 目录：`learning_env/projects/p2_post_training_tiny/`（自包含，只用 `torch` / `numpy` / 标准库，不 import 其他脚手架；产出写 `artifacts/` 与 `workspace/projects/p2_post_training_tiny/`）
- 文件：`tiny_lm.py`（`TinyLMConfig` / `TinyLM` / completion log-prob / SFT loss / 贪心与 Gumbel-max 采样）、`data.py`（`add2p1` 数据、确定性切分、`verifiable_reward`）、`losses.py`（DPO / GRPO / PPO clip / k3 KL）、`train.py`（`--stage sft|dpo|grpo` + 预设 + 评估 + 落盘）、`milestones.py`（4 关判定与计分板）、`selfcheck.py`（13 项快速自检）、`rl_variants.py`（Dr. GRPO / RFT / MaxRL / off-policy token clip / GSPO + `--check` 16 项 + `--demo`）、`closed_book.py`（闭卷模板 `--init` 与 AST 禁止项 + 20 项隐藏测试 `--check`）、`QUESTIONS.md`、`WRITEUP_RUBRIC.md`、`README.md`、`KNOWLEDGE.md`。
- 命令（仓根执行；或 `cd learning_env/projects/p2_post_training_tiny` 后去掉前缀）：

```bash
python learning_env/projects/p2_post_training_tiny/selfcheck.py
python learning_env/projects/p2_post_training_tiny/train.py --stage sft
python learning_env/projects/p2_post_training_tiny/train.py --stage dpo
python learning_env/projects/p2_post_training_tiny/train.py --stage grpo
python learning_env/projects/p2_post_training_tiny/train.py --stage grpo --group_size 2
python learning_env/projects/p2_post_training_tiny/train.py --stage grpo --beta 0.1
python learning_env/projects/p2_post_training_tiny/train.py --stage grpo --adv_norm mean
python learning_env/projects/p2_post_training_tiny/train.py --stage grpo --clip_variant clip_higher
python learning_env/projects/p2_post_training_tiny/train.py --stage sft --preset mac   # 48GB Apple Silicon；默认 device=auto
python learning_env/projects/p2_post_training_tiny/milestones.py                       # 从 artifacts/ 重新打印计分板

# 进阶加练：RL 变体检查与短对比（默认 CPU 约 20–40 s）
python learning_env/projects/p2_post_training_tiny/rl_variants.py --check               # 16/16 PASS
python learning_env/projects/p2_post_training_tiny/rl_variants.py --demo                # 合成 rollout 表 + 6 变体 tiny 表
# 闭卷：生成模板（不覆盖已有文件）→ 闭卷实现 → 检查（21/21 PASS 写 closed_book_pass.json）
python learning_env/projects/p2_post_training_tiny/closed_book.py --init
python learning_env/projects/p2_post_training_tiny/closed_book.py --check
python learning_env/projects/p2_post_training_tiny/closed_book.py --check --impl PATH   # 指定实现文件（测试用）
```

- 常用参数：`--stage sft|dpo|grpo`、`--preset smoke|mac`、`--steps N`、`--batch_size N`（SFT/DPO 为序列数，GRPO 为 prompts 数）、`--lr`、`--device auto|mps|cuda|cpu`、`--seed`、`--beta`（DPO 温度默认 0.1；GRPO KL 系数默认 0.01，mac 预设 0.03）、`--group_size`、`--clip`、`--clip_variant standard|clip_higher`、`--adv_norm std|mean`、`--inner_epochs`、`--temperature`、`--init PATH`、`--out DIR`、`--log_every N`。
- 流程说明：`dpo` 与 `grpo` 默认都从 `artifacts/sft_model.pt` 初始化（两条并行分支，不是 DPO → GRPO 串联）；若想从 DPO checkpoint 继续做 GRPO，可传 `--init artifacts/dpo_model.pt`。`train.py --stage dpo/grpo` 要求先跑过 SFT，否则会提示缺 checkpoint 并退出。
- 进阶产物：`rl_variants.py --check` 只打印；`--demo` 不写 `artifacts/`（纯内存对比）。`closed_book.py --init` 默认写 `workspace/projects/p2_post_training_tiny/closed_book_impl.py`（已存在则跳过）；`--check` 全过写 `workspace/projects/p2_post_training_tiny/closed_book_pass.json`。两条命令都不改动现有 `artifacts/` 或默认 `train.py` 行为。
- 落盘（默认 `artifacts/`，已在本目录 `.gitignore` 忽略）：`sft_model.pt`、`sft_result.json`、`dpo_model.pt`、`dpo_result.json`、`grpo_model.pt`、`grpo_result.json`、`grpo_history.jsonl`（每次 GRPO 追加一行，供消融与 L4 判定）、`selfcheck.json`。

## 6. 正反馈里程碑与徽章

阈值由 `milestones.py` 统一判定（smoke 预设、seed=0、CPU 校准；换 preset / seed 时门槛不变，实测数值会变）。随机猜测 3 位答案的 exact-match 概率为 `1/1000 = 0.001`，初始 CE 约 `ln(13) = 2.565`。

| 级别 | 徽章 | 数值阈值（smoke 预设置） | 怎么拿 | 即时反馈 |
| --- | --- | --- | --- | --- |
| L1 | 自检徽章 | `selfcheck.py` 13/13 PASS，退出码 0 | 运行 `python selfcheck.py` | 13 行 `[PASS]` + `All checks PASS` + `13/13 checks passed in ...s`，写 `artifacts/selfcheck.json` |
| L2 | SFT 学会加法徽章 | SFT `val_em ≥ 0.70`（实测 0.000 → **0.850**，val CE 2.564 → 0.164） | 默认 `train.py --stage sft`（400 步，batch 32） | 每 10% 步打印 loss / val_em / val_ce 进度；结束打印 `SFT done: ...` 与计分板 L2 PASS |
| L3 | DPO 偏好对齐徽章 | DPO `val_pref_acc ≥ 0.80` 且 `val_margin ≥ 1.00`（实测 0.500 → **1.000**，margin 0.00 → **9.31**，policy_pref_acc 0.950 → 1.000） | 默认 `train.py --stage dpo`（200 步，lr 2e-4，β=0.1） | 每 10% 步打印 train_loss / val_loss / val_pref_acc / val_margin / policy_pref_acc；结束打印 `DPO done: ...` 与 L3 PASS |
| L4 | GRPO 规则奖励徽章 | GRPO `val exact-match ≥ 0.85`、`reward gain ≥ 0.05`，且 `grpo_history.jsonl` 中至少 **2 个不同配置**（消融） | 默认 `train.py --stage grpo`（实测 reward 0.809 → 0.979，gain **+0.170**；val EM 0.785 → 0.915）；再跑任意一条消融命令（如 `--group_size 2` 或 `--beta 0.1`） | 指标达标但未消融时显示“还差一次消融”；消融后计分板 4/4 PASS 并多打印一行 `Ablation: g=8/... \| g=2/...` |

- **指标口径**：
  - SFT：`val_em` = 100 条验证题贪心 argmax 3 位全对的比例；`val_ce` = 仅答案 token 的平均交叉熵。
  - DPO：`val_margin = mean[(log π_w − log π_l) − (log π_ref,w − log π_ref,l)]`（200 条验证偏好对）；`val_pref_acc` = margin > 0 的比例，margin == 0 计 0.5（初始化 policy == ref 时 margin 全 0 → 0.500）；`policy_pref_acc` = 策略自身 `log π_w > log π_l` 的比例（初始化 0.950）。
  - GRPO：训练中每 10% 步打印的 `reward` 是**当前采样 batch** 的奖励均值（有采样噪声，不必单调）；`GRPO done` 与计分板里的 sampled reward 用固定验证口径（100 条验证题 × 每题 8 次采样、固定 seed `seed+999`，8 条不共享训练 generator），reward 单样本 = `1.0`（3 位全对）+ `0.1`（3 个 token 全是数字），单样本上限 1.1；`val_em` 是贪心 exact-match。
- **正反馈**：每个阶段都打印指标逐步变化；每次 `train.py` 结束都打印计分板（4 行 PASS 状态 + 下一关具体动作）；`python milestones.py` 可随时从 `artifacts/` 重放计分板。全部通过后提示把预测记录与消融结论写入 `workspace/projects/p2_post_training_tiny/`。
- **可复现**：数据切分、模型初始化、batch 采样、Gumbel 采样都用固定 seed；CPU smoke 默认 seed=0 两次运行数值一致（本机实测）。MPS 上浮点归约顺序可能不同，末位有差异，阈值留有余量。

## 7. 门禁（通过才进入 Month 05 新主题）

> L1–L4 与 `selfcheck.py` 13/13 保持原样；下列闭卷与变体项为进阶加练门禁，不改变 L1–L4 判定。

- [ ] `selfcheck.py` 退出码 0（L1，13/13 PASS）。
- [ ] 默认 smoke SFT 达到 L2：`val_em ≥ 0.70`（val CE 明显下降）。
- [ ] 默认 smoke DPO 达到 L3：`val_pref_acc ≥ 0.80` 且 `val_margin ≥ 1.00`，并能解释 `val_loss = ln 2` 与 `policy_pref_acc` vs `val_pref_acc`。
- [ ] 默认 smoke GRPO 达到 L4 指标：`val exact-match ≥ 0.85` 且 `reward_gain ≥ 0.05`，并完成至少 1 次 GRPO 消融（`grpo_history.jsonl` ≥ 2 个配置）→ 计分板 4/4 PASS。
- [ ] 白板 5 分钟：从 Bradley-Terry + KL 约束推出 DPO loss；写出 GRPO 组内 advantage、policy loss + KL/clip；对比 DPO（2 个模型、离线偏好对）与 GRPO（2 个模型 + 可采样策略、在线组采样、无 critic）。
- [ ] 能解释 completion-only log-prob 切片、冻结 reference、规则奖励与 reward hacking、group size 的方差/成本权衡、Dr. GRPO 的去 std 归一化、DAPO clip-higher。
- [ ] 交付物 5 项落盘 `workspace/projects/p2_post_training_tiny/`。
- [ ] 闭卷完成 [`QUESTIONS.md`](QUESTIONS.md) Q1–Q5 写进 `questions_my.md`，用 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 自评 ≥ 10/15 且无 0 分题；推导时关闭 AI 自动补全（先闭卷写再看参考）。
- [ ] `python rl_variants.py --check` 16/16 PASS；`python rl_variants.py --demo` 跑通（默认 CPU ≤ 60 s），能解释合成 rollout 表与 6 个变体的 tiny 对比结果。
- [ ] 闭卷代码：`python closed_book.py --init` 后按模板实现，`python closed_book.py --check` 21/21 PASS（AST 禁止 `torch.nn` / `torch.nn.functional` / `torch.optim` 与参考模块），并写出 `closed_book_pass.json`。

不过门禁不进入 Month 05 新主题：先补第 1–3 关（自检 → SFT → DPO → GRPO 指标）。

## 8. 常见失败模式

- 把 prompt token 算进 log-prob 或 SFT loss：忘记 `logits[:, P-1:, :]` 切片（`P = prompt 长度 6`），或把整段 9 个位置的平均 CE 当答案 CE。
- DPO reference 用了当前策略，或忘记 `requires_grad_(False)` / `torch.no_grad()`，导致 reference 没冻结、margin 恒为 0、loss 停在 ln 2；或 policy 与 reference 从不同 checkpoint 初始化。
- DPO 的 chosen / rejected 写反（margin 变负、loss 上升）；`β` 作用记反（β 越大越贴近 reference）；以为 `policy_pref_acc` 从 0.5 起步（实际初始已是 0.95，从 0.5 起步的是 `val_pref_acc`）。
- 偏好准确率不处理并列：policy == ref 时 margin 全 0，必须把并列计 0.5，否则初始准确率会显示 0.0。
- GRPO advantage 忘记减组内均值（直接 `-logp * r`），或忘记处理全对/全错组（std = 0 除零 / NaN）；用样本标准差 `unbiased=True` 与总体标准差混用导致 selfcheck 不过；单成员组（G=1）未归零。
- GRPO 的 old-policy log-prob 在参数更新后重算（ratio 恒为 1，clip 失效）；`inner_epochs > 1` 时没有固定首次采样时的 `old_seq` 与 `ref_tok`。
- ratio / advantage 形状错：序列级 ratio `(N,)` 与 token 级 `(N, T)` 广播错位；把 `-log p * A` 当成完整 PPO/GRPO（缺 ratio 和 clip）。
- KL 惩罚符号写成 `loss - beta * kl`；k3 估计在 policy == ref 时不为 0（应为 0）；β 过大把策略钉死在 SFT 上、过小放任漂移（KL 上升、val_em 回落）。
- 只看训练 batch 的 reward 曲线（噪声大、步间抖动），不看固定验证口径的 `reward_start → reward_end`、`val_em` 与 `kl_end`；或把训练 reward 当成“模型在验证集上的准确率”。
- reward hacking 的苗头：只优化格式项（任意数字串都能拿 0.1 格式分）、只刷训练 reward 而 val exact-match 不涨；评估必须看 held-out val。
- 改了数据/seed 却沿用旧 `artifacts/`（计分板混入旧结果）；DPO/GRPO 没先跑 SFT 或手动删了 `sft_model.pt`；在 `--out` 指向别的目录后忘记 selfcheck.json 不在该目录。
- MPS 兼容性：用 float64（MPS 不支持）；用 `torch.Generator(device="mps")`（本项目在 CPU 生成 Gumbel 噪声再搬到模型设备）；未设 seed 导致不可复现。
- 把 tiny 模型的绝对指标（0.85 / 9.31 / +0.170）与真实 LLM 的 DPO/GRPO 结果直接比较，或把消融的单 seed 观察说成普遍规律。
- 变体常见错误：把序列归一化与常数归一化在固定长度任务上的等价性忘掉（`add2p1` 答案固定 3 token，长度偏差只能靠变长 mask/任务观察）；RFT 误用 KL 或给错误 rollout 负优势；MaxRL 在全 0 奖励组忘记均值保护导致除零；off-policy token-level IS 当成精确无偏（只在第一步/与 π_old 相同时等价）；GSPO 先乘 token 比率再开方导致溢出（应先平均 log-ratio）；把 handout 的 GSPO cliprange 3e-4 与本项目 demo 的 0.2 混为一谈；闭卷实现中偷用 `torch.nn.functional.logsigmoid` 或直接 import 参考模块（AST 会拒绝）；`dpo_loss` 极端 logits 用朴素 `log(sigmoid(x))` 溢出/NaN。

## 9. 前沿模型连接

- **DeepSeek-R1-Zero 与 R1 流程**（arXiv:2501.12948；见 [`../../SOURCES.md`](../../SOURCES.md) §1）：
  - R1-Zero 跳过冷启动，直接在 base 模型上做 RL，奖励只用规则正确性 + 格式。本项目 GRPO 阶段的 `verifiable_reward = 1.0 * exact_match + 0.1 * all_tokens_are_digits` 就是这一思路的玩具类比：正确性奖励 + 格式奖励，全部由程序判定。
  - R1 为少量冷启动 SFT → 推理 RL → 拒绝采样（约 60 万推理 + 约 20 万非推理，合计约 80 万，2 epoch）→ 再 SFT → 蒸馏（蒸馏只用 SFT，约 80 万样本）。对应到本项目：SFT 阶段 ≈ 冷启动；GRPO 阶段 ≈ 规则奖励 RL；若把 GRPO 模型的正确回答采样出来再 SFT，就是“拒绝采样 → 再 SFT”的雏形。
- **GRPO**（DeepSeekMath，arXiv:2402.03300；R1-Zero/R1、DAPO、Dr. GRPO 等采用/改进）：组内均值/标准差作为 baseline，无 critic。本项目的 `grpo_advantages`（组内标准化）、`grpo_policy_loss`（ratio + clip + KL）与“同一 prompt 采样 G 条 completion”直接对应这条路线。
- **DAPO**（DAPO 论文，2025）：4 项技巧（动态采样、clip-higher、token-level loss、超长奖励塑形）并去掉 KL；Qwen2.5-32B 在 AIME（American Invitational Mathematics Examination，美国数学邀请赛）2024 得 50，约一半 step 超过 R1-Zero-Qwen-32B 的 47。本项目只实现了其中最易在 tiny 上落地的一个简化开关：`--clip_variant clip_higher`（下界 0.2、上界 0.28 的非对称 clip，见 `losses.grpo_policy_loss` 的 `clip_low` / `clip_high`）；KL 项仍保留为可调的 `--beta`（教学取舍，不是完整 DAPO）。实测 smoke 默认 200 步下 clip-higher 的 reward gain +0.205（val 0.925）略高于对称 clip 的 +0.170（val 0.915）；单 seed 玩具结果只用于建立直觉，不能当作 DAPO 在真实规模上的证据。
- **Dr. GRPO**（Dr. GRPO 论文，2025）：指出 GRPO 的长度/难度归一化引入优化偏差（倾向变长），给出无偏修正。本项目答案固定 3 个 token，不涉及长度归一化，只在 `--adv_norm mean` 中演示“去掉组内标准差除法、只减均值”这一简化变体。实测在本任务里它把 reward gain 从 +0.170 降到 +0.089（val 0.810），原因更可能是固定学习率下等效步长缩小（二值奖励混合组的 std ≤ 0.5，除以 std 相当于放大梯度），而不是“去归一化一定更差”，也不是对 Dr. GRPO 结论的反驳；公平对照还需重调 lr。
- **CS336 Spring 2026 Assignment 5（alignment / Reasoning RL）**（见 [`../../SOURCES.md`](../../SOURCES.md) §5）：handout §4–6 给出 on-policy GRPO、Dr. GRPO、RFT、MaxRL、off-policy token-level IS + clip 与 GSPO 的定义与实验默认（offpolicy_clip 0.2、offpolicy_gspo 3e-4）。本项目 `rl_variants.py` 在 `add2p1` 上独立实现并做 60 步短对比（见 [`README.md`](README.md) 实测表），`closed_book.py` 用 A1 式“禁用高层 API + 固定接口 + 隐藏测试”检查从零实现；推理/数学推导见 [`QUESTIONS.md`](QUESTIONS.md)。
- **Qwen3 thinking / non-thinking 混合模式**：以 Qwen3 官方报告/blog 为准（[`../../SOURCES.md`](../../SOURCES.md) 暂未收录具体数字，不在此编造）。本项目只有单一固定长度的答案模式，可以把“thinking / non-thinking 数据混合”类比为 SFT / 偏好 / 规则奖励数据的配比与阶段编排问题。
- **规模对照**（只作规模感，不声称 P2 配方可直接放大）：

| 对象 | 参数/规模 | 数据/采样 | 来源 |
| --- | --- | --- | --- |
| P2 smoke（本项目） | 58,272 参数（d_model 48、2 层、4 头、vocab 13） | SFT 400 步 × 32 × 3 答案 token；DPO 200 步 × 32 对；GRPO 200 步 × 32 prompts × 8 samples | 本机实测 |
| P2 mac 预设（本项目，CPU 上校验） | 152,000 参数（d_model 64、3 层、4 头、d_ff 256） | SFT 300 步 × 64；DPO 250 步 × 64；GRPO 300 步 × 32 × 8 | 本机实测 |
| Qwen2.5-32B（DAPO 报告） | 32B | AIME 2024 得 50（R1-Zero-Qwen-32B 为 47） | SOURCES.md §1（DAPO 论文） |
| DeepSeek-R1（R1 流程） | 见 arXiv:2501.12948 | 约 80 万拒绝采样样本（约 60 万推理 + 约 20 万非推理，2 epoch） | SOURCES.md §1 |
| DeepSeek-V3 | 671B 总参数 / 37B 激活 | 14.8T tokens | SOURCES.md §1 |

- **怎么读**：P2 复现的是“算法闭环”（任务 → 数据切分 → 策略/参考模型 → 损失 → 验证指标上升 → 消融结论），不是规模。真实的 R1 / DAPO 还涉及大规模采样基础设施、奖励设计、长度与熵的监控、数千 step 的稳定性；tiny 结果只用于验证公式与超参直觉，不要把它当成对前沿论文数字的复现或反驳。

## 10. 与前后的关系

- 前置 [Month 04 · 后训练与强化学习](../../monthly_tasks/month_04_post_training.md)：Month 04 用 NumPy 脚手架（[`losses.py`](../../scaffold/month_04_post_training/losses.py)、[`toy_demo.py`](../../scaffold/month_04_post_training/toy_demo.py)、[`KNOWLEDGE.md`](../../scaffold/month_04_post_training/KNOWLEDGE.md)）推导 DPO / GRPO / PPO 并做 bandit 玩具实验；P2 把这些公式接到一个真实的 PyTorch tiny 语言模型上：completion-only log-prob、冻结 reference checkpoint、验证集指标、KL/clip/advantage 的真实训练循环与消融历史。
- 前置项目 [P0 · nanoGPT 桥接](../p0_nanogpt_bridge/TASK.md)：P0 从零拼出 decoder-only GPT（Pre-LN、显式因果掩码、训练循环、采样）；P2 的 `tiny_lm.py` 沿用同一副骨架（更小、词表 13、固定长度答案），不再重复讲模型结构，而是把重点放在后训练的三种目标函数与数据流上。
- 前置/并行项目 [P1 · 注意力变体与 KV cache](../p1_attention_variants_gpt/TASK.md)：P1 在 tiny GPT 上换 GQA/MQA/MLA、RoPE 与 KV cache，属于架构与推理侧；P2 不改编解码结构（仍是普通 MHA），只在训练目标上做文章。P1 的采样/缓存视角可帮助理解 GRPO 每步要生成 `batch_prompts × group_size` 条 completion 的推理成本（推理加速的深入版本见后续 P4）。
- 下接 [Month 05 · MoE 与稀疏模型](../../monthly_tasks/month_05_moe.md)：完成 Month 04 + P2 后进入稀疏模型与系统估算；P2 的 `workspace/projects/p2_post_training_tiny/` 交付物与 `artifacts/` 可作为后续 Month 13 失败归因的 tiny run 素材，也可在 Month 15/16 的 memo / 面试中作为“亲手跑过后训练闭环”的项目证据。
- 更远：Month 13 的失败归因可用 P2 的某次失败/无效 run（例如 `--group_size 2` 或 `--adv_norm mean` 未达预期）写 3 假设卡；Month 15/16 的面试推导可复用本项目白板题（DPO loss、GRPO advantage、PPO clip）。
- 贯穿：每次实验前写可证伪预测；产出只落 `workspace/`；本项目的 `artifacts/` 已在本地 `.gitignore` 中忽略。

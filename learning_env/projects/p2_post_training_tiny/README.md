# P2 · 小模型后训练：SFT → DPO → GRPO/规则奖励（post-training tiny）

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)。本项目用一份自包含的 tiny 因果 Transformer（`TinyLM`，58,272 参数起）在离线合成的 `add2p1` 任务（两位数 + 一位数，带进位）上跑通三条真实训练循环：SFT（Supervised Fine-Tuning，监督微调）→ DPO（Direct Preference Optimization，直接偏好优化）→ GRPO（Group Relative Policy Optimization，组相对策略优化）+ 规则奖励，并支持 DAPO/Dr. GRPO 式变体消融。
> 任务卡：[`TASK.md`](TASK.md) · 原理详解：[`KNOWLEDGE.md`](KNOWLEDGE.md) · 书面推导题：[`QUESTIONS.md`](QUESTIONS.md) · 评分细则：[`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)

## 快速开始

无需下载、无需新依赖（只用 `torch` / `numpy` / 标准库）。默认 `device=auto`，按 MPS（Metal Performance Shaders，Apple 的 GPU 计算后端）> CUDA（Compute Unified Device Architecture，NVIDIA 的 GPU 计算平台）> CPU（Central Processing Unit，中央处理器）探测；本机为 CPU-only。在仓库根目录执行：

```bash
# 1) 自检（L1，约 2–4 s 训练逻辑，进程总耗时约 5–6 s，退出码 0 表示 13/13 PASS）
python learning_env/projects/p2_post_training_tiny/selfcheck.py

# 2) SFT（L2，CPU 约 3–6 s；写 artifacts/sft_model.pt + sft_result.json）
python learning_env/projects/p2_post_training_tiny/train.py --stage sft

# 3) DPO（L3，依赖上一步的 sft_model.pt；约 2.5–4 s；写 dpo_model.pt + dpo_result.json）
python learning_env/projects/p2_post_training_tiny/train.py --stage dpo

# 4) GRPO + 规则奖励（L4 指标；CPU 约 10–17 s；写 grpo_model.pt / grpo_result.json / grpo_history.jsonl）
python learning_env/projects/p2_post_training_tiny/train.py --stage grpo

# 5) L4 消融：换一个 GRPO 配置再跑一次（任选一条或都跑；历史会累积到 grpo_history.jsonl）
python learning_env/projects/p2_post_training_tiny/train.py --stage grpo --group_size 2
python learning_env/projects/p2_post_training_tiny/train.py --stage grpo --beta 0.1
python learning_env/projects/p2_post_training_tiny/train.py --stage grpo --adv_norm mean
python learning_env/projects/p2_post_training_tiny/train.py --stage grpo --clip_variant clip_higher

# 6) RL 变体：确定性检查 16/16 + 短对比（合成 rollout 表 + 6 变体 tiny 表；CPU 约 20–40 s）
python learning_env/projects/p2_post_training_tiny/rl_variants.py --check
python learning_env/projects/p2_post_training_tiny/rl_variants.py --demo

# 7) 闭卷代码（先闭卷写，再看参考；关闭 AI 自动补全）
python learning_env/projects/p2_post_training_tiny/closed_book.py --init    # 写模板（不覆盖已有文件）
python learning_env/projects/p2_post_training_tiny/closed_book.py --check   # 21/21 PASS 写 closed_book_pass.json
```

也可以先 `cd learning_env/projects/p2_post_training_tiny`，然后直接用 `python selfcheck.py`、`python train.py --stage sft` 等短命令（下同，省略目录前缀）。在 Mac 上把 `python` 换成 `python3` 即可。

## 文件表

| 文件 | 作用 |
| --- | --- |
| `tiny_lm.py` | `TinyLMConfig`、`TinyLM`（decoder-only：token + 可学习位置嵌入、Pre-LN（Pre-Layer Normalization，前置层归一化）Block、显式因果掩码 MHA（Multi-Head Attention，多头注意力）、GELU（Gaussian Error Linear Unit，高斯误差线性单元）MLP（Multi-Layer Perceptron，多层感知机）、`ln_f`、`lm_head`）；`completion_token_logprobs`、`completion_logprobs`、`sft_loss`、`greedy_generate`、`sample_completions`（Gumbel-max 采样，CPU generator 生成噪声再搬到模型设备） |
| `data.py` | `add2p1` 任务：`[BOS, a, b, PLUS, c, SEP]` → 3 位答案数字，词表 13；`make_splits(seed)` 把 1000 题确定性切成 `sft_train 400 / sft_val 100 / pref_train 300 / pref_val 200`；`verifiable_reward`（规则奖励：`1.0 × exact_match + 0.1 × all_digits`） |
| `losses.py` | PyTorch 损失：`dpo_margin`、`implicit_reward`、`dpo_loss`（返回 `(loss, margin)`）、`grpo_advantages`（组内标准化，退化组置 0；`normalize_std=False` 为 Dr. GRPO 式只减均值）、`grpo_policy_loss`（`clip_low` / `clip_high` 可解耦 + KL 项）、`ppo_clip_loss`、`kl_penalty_k3` |
| `train.py` | `--stage sft|dpo|grpo` 三条训练循环；预设 `smoke`（默认）与 `mac`；`pick_device("auto")`；评估（val CE / val exact-match / val 偏好准确率 / val margin / sampled reward / val exact-match）；保存 checkpoint 与 JSON 并打印计分板 |
| `milestones.py` | 4 关阈值与判定（`grade`）、`next_challenge`、`format_report`、`summarize_ablation`、`load_results`；也可单独运行 `python milestones.py` 从 `artifacts/` 重放计分板 |
| `rl_variants.py` | RL 变体独立实现（CS336 A5 §4–6 定义）：`group_normalized_advantages`（std / none / mean，退化组置 0）、`token_policy_gradient_loss` 与 `off_policy_clipped_loss`（none / noclip / grpo token clip / gspo 序列几何平均比率 clip）、`token_level_aggregation`（sequence / constant）、`rft_loss`；`--check` 16 项确定性数值/恒等/梯度测试；`--demo` 打印合成 rollout 表与 6 个变体（`grpo_constant` / `drgrpo` / `rft` / `maxrl` / `offpolicy_token_clip` / `gspo`）的 tiny 对比表 |
| `closed_book.py` | 闭卷从零实现检查：`--init` 写固定接口模板（`workspace/projects/p2_post_training_tiny/closed_book_impl.py`，不覆盖）；`--check [--impl PATH]` 用 AST 禁止 `torch.nn` / `torch.nn.functional` / `torch.optim` 导入与使用及参考模块导入，再跑 20 项隐藏边界测试（DPO / GRPO 组优势 / GRPO clip / token 聚合 / off-policy token IS + GSPO / RFT），共 21 项；全部通过写 `workspace/projects/p2_post_training_tiny/closed_book_pass.json`，缺失实现退出码 1 并打印指引 |
| `QUESTIONS.md` / `WRITEUP_RUBRIC.md` | 5 道闭卷书面推导题（策略梯度方差与 baseline、组均值/std 归一化、Dr. GRPO 长度/std 偏差、RFT vs GRPO、token IS / GSPO / MaxRL）与 0–3 档评分细则 + 答案要点 |
| `selfcheck.py` | 13 项快速自检（DPO 零 margin = ln 2、DPO 单调性与 implicit reward、DPO 解析梯度、GRPO advantage 均值 0/标准差 1/分组 reshape、退化组与 Dr. 变体、PPO clip 边界、clip-higher + KL、有限损失与反向、数据确定性与规则奖励、tiny 模型形状 + 单 batch 过拟合、一次优化更新改进 DPO/GRPO 目标、设备 helper + float32、里程碑 helper + 计分板），打印 `[PASS]` / `[FAIL]`，退出码 0/1，写 `artifacts/selfcheck.json`（L1 标记） |
| `.gitignore` | 忽略 `artifacts/`、`artifacts_*_tmp/` 与 `__pycache__/` |
| `TASK.md` / `README.md` / `KNOWLEDGE.md` | 任务卡 / 本文件 / 原理讲义（含 §5.8 RL 变体） |

`artifacts/`（运行时生成、不提交）：`selfcheck.json`、`sft_model.pt`、`sft_result.json`、`dpo_model.pt`、`dpo_result.json`、`grpo_model.pt`、`grpo_result.json`、`grpo_history.jsonl`（每次 GRPO 追加一行，消融按 `group_size / beta / adv_norm / clip_variant` 区分配置）。

## 命令

```bash
# 自检（L1，约 2–4 s；写 artifacts/selfcheck.json）
python learning_env/projects/p2_post_training_tiny/selfcheck.py

# 三阶段默认 smoke（先 sft；dpo 与 grpo 都从 sft_model.pt 初始化）
python learning_env/projects/p2_post_training_tiny/train.py --stage sft
python learning_env/projects/p2_post_training_tiny/train.py --stage dpo
python learning_env/projects/p2_post_training_tiny/train.py --stage grpo

# GRPO 消融（L4 需要至少 2 个不同配置；全部追加到 grpo_history.jsonl）
python learning_env/projects/p2_post_training_tiny/train.py --stage grpo --group_size 2
python learning_env/projects/p2_post_training_tiny/train.py --stage grpo --beta 0.1
python learning_env/projects/p2_post_training_tiny/train.py --stage grpo --adv_norm mean
python learning_env/projects/p2_post_training_tiny/train.py --stage grpo --clip_variant clip_higher

# 自定义步数 / 学习率 / seed / 设备 / 输出目录
python learning_env/projects/p2_post_training_tiny/train.py --stage sft --steps 200 --lr 2e-3 --seed 1
python learning_env/projects/p2_post_training_tiny/train.py --stage dpo --beta 0.2 --steps 100
python learning_env/projects/p2_post_training_tiny/train.py --stage grpo --group_size 4 --beta 0.05 --temperature 1.2
python learning_env/projects/p2_post_training_tiny/train.py --stage grpo --device cpu --out artifacts_try

# 从 DPO checkpoint 继续 GRPO（可选串联；GRPO 的 KL reference 也会变成 DPO 模型）
python learning_env/projects/p2_post_training_tiny/train.py --stage grpo --init artifacts/dpo_model.pt --out artifacts_chain

# Mac 48GB / Apple Silicon 较大预设（device=auto 自动选 mps；本机用 cpu 校验过数值）
python learning_env/projects/p2_post_training_tiny/train.py --stage sft --preset mac
python learning_env/projects/p2_post_training_tiny/train.py --stage dpo --preset mac
python learning_env/projects/p2_post_training_tiny/train.py --stage grpo --preset mac

# 重新打印计分板（读取 artifacts/）
python learning_env/projects/p2_post_training_tiny/milestones.py

# RL 变体：检查与短对比（不改 artifacts/、不跑 train.py）
python learning_env/projects/p2_post_training_tiny/rl_variants.py --check
python learning_env/projects/p2_post_training_tiny/rl_variants.py --demo
python learning_env/projects/p2_post_training_tiny/rl_variants.py --demo --steps 30 --lr 1e-3 --seed 1
python learning_env/projects/p2_post_training_tiny/rl_variants.py --help

# 闭卷检查：生成模板（已有则跳过，不覆盖）→ 闭卷实现 → 检查
python learning_env/projects/p2_post_training_tiny/closed_book.py --init
python learning_env/projects/p2_post_training_tiny/closed_book.py --check
python learning_env/projects/p2_post_training_tiny/closed_book.py --check --impl path/to/closed_book_impl.py
python learning_env/projects/p2_post_training_tiny/closed_book.py --help
```

常用参数（`train.py`）：`--stage sft|dpo|grpo`、`--preset smoke|mac`、`--steps`、`--batch_size`（SFT/DPO：序列数；GRPO：prompts 数）、`--lr`、`--device auto|mps|cuda|cpu`、`--seed`、`--beta`（DPO 温度默认 0.1；GRPO KL 系数默认 0.01，mac 预设 0.03）、`--group_size`（默认 8）、`--clip`（默认 0.2）、`--clip_variant standard|clip_higher`、`--adv_norm std|mean`、`--inner_epochs`（默认 2）、`--temperature`（默认 1.0）、`--init PATH`、`--out DIR`（默认 `./artifacts`）、`--log_every N`。

## 本机实测结果（Windows，CPU，Python 3.13.17，torch 2.15.0+cpu）

| 项目 | 结果 |
| --- | --- |
| `selfcheck.py` | 13/13 PASS，退出码 0，检查耗时约 1.9–2.4 s（进程总耗时约 5–6 s） |
| smoke 模型参数量 | **58,272**（d_model 48、2 层、4 头、d_ff 192、vocab 13、block_size 16） |
| SFT（400 步，batch 32，lr 3e-3） | val exact-match 0.000 → **0.850**；val CE 2.564 → **0.164**；训练循环 2.9–5.3 s |
| DPO（200 步，batch 32，lr 2e-4，β 0.1） | val 偏好准确率 0.500 → **1.000**；val margin 0.00 → **9.31**；val_loss 0.6931 → 0.3469；policy 偏好准确率 0.950 → 1.000；训练循环 2.5–3.6 s |
| GRPO 默认（200 步，lr 1.5e-3，batch_prompts 32，G=8，KL β 0.01，inner 2） | 固定验证 sampled reward 0.809 → **0.979**（gain **+0.170**）；val exact-match 0.785 → **0.915**；sampled_acc 0.709 → 0.879；kl_end 0.0780；训练循环 10.4–16.5 s |
| 计分板 | 默认跑完（不含消融）3/4 PASS：L1–L3 PASS，L4 提示“指标达标；还差一次消融”；跑任意一个消融配置后 4/4 PASS |

关键输出摘录（默认命令，seed=0；时间为实测一次，随机器负载略有波动）：

```text
# selfcheck.py
P2 post-training tiny self-check
  [PASS] DPO at zero margin = log(2)
  ...
  [PASS] milestone helper + scoreboard

13/13 checks passed in 2.4s
All checks PASS

# train.py --stage sft
[sft] task=add2p1 preset=smoke device=cpu params=58272 steps=400 lr=0.003 batch=32
  step    0/400 | loss    n/a | val_em 0.000 | val_ce 2.564 | elapsed 0.0s
  ...
  step  400/400 | loss 0.1633 | val_em 0.850 | val_ce 0.164 | elapsed 5.3s
SFT done: val exact-match 0.000 -> 0.850, val CE 2.564 -> 0.164, time 5.3s

# train.py --stage dpo
[dpo] task=add2p1 preset=smoke device=cpu init=sft_model.pt steps=200 lr=0.0002 beta=0.1 batch=32
  step    0/200 | train_loss    n/a | val_loss 0.6931 | val_pref_acc 0.500 | val_margin 0.00 | policy_pref_acc 0.950 | elapsed 0.0s
  step   20/200 | train_loss 0.5001 | val_loss 0.5244 | val_pref_acc 1.000 | val_margin 3.90 | policy_pref_acc 1.000 | elapsed 0.4s
  ...
  step  200/200 | train_loss 0.3299 | val_loss 0.3469 | val_pref_acc 1.000 | val_margin 9.31 | policy_pref_acc 1.000 | elapsed 3.6s
DPO done: val pref acc 0.500 -> 1.000, val margin 0.00 -> 9.31, policy pref acc 0.950 -> 1.000, time 3.6s

# train.py --stage grpo
[grpo] task=add2p1 preset=smoke device=cpu init=sft_model.pt steps=200 lr=0.0015 batch_prompts=32 group_size=8 beta(kl)=0.01 clip=[0.80,1.20] adv_norm=std inner=2 temp=1.0
  step    0/200 | reward 0.809 | val_em 0.785 | sampled_acc 0.709 | elapsed 0.1s
  step   20/200 | reward 0.944 | val_em 0.875 | sampled_acc 0.796 | kl 0.1609 | elapsed 1.3s
  ...
  step  200/200 | reward 1.053 | val_em 0.915 | sampled_acc 0.879 | kl 0.0780 | elapsed 16.5s
GRPO done: sampled reward 0.809 -> 0.979 (gain +0.170), val exact-match 0.785 -> 0.915, time 16.5s
```

> 注意：GRPO 训练中每行打印的 `reward` 是**当前采样 batch** 的奖励均值（有采样噪声，不单调）；`GRPO done` 与计分板中的 sampled reward 使用固定验证口径（100 条验证题 × 每题 8 次采样、固定 seed）。SFT 的 `val_ce` 是只算 3 个答案 token 的每 token 平均 CE（初始 ≈ `ln(13) = 2.5649`）。

### GRPO 消融实测（smoke，seed=0，200 步；与默认同一起点同一验证口径）

| 配置 | sampled reward（start → end） | reward gain | val exact-match | 训练循环耗时 |
| --- | --- | --- | --- | --- |
| 默认 `G=8, β=0.01, adv_norm=std, clip=0.2` | 0.809 → 0.979 | **+0.170** | 0.785 → 0.915 | 10.4–16.5 s |
| `--group_size 2` | 0.809 → 0.790 | **−0.019** | 0.785 → 0.710 | 8.1 s |
| `--beta 0.1` | 0.809 → 0.984 | **+0.175** | 0.785 → 0.905 | 10.9 s |
| `--adv_norm mean`（Dr. GRPO 式去 std 归一化） | 0.809 → 0.898 | **+0.089** | 0.785 → 0.810 | 10.8 s |
| `--clip_variant clip_higher`（DAPO 式 0.2/0.28 非对称 clip） | 0.809 → 1.014 | **+0.205** | 0.785 → 0.925 | 10.4 s |

全部 5 个配置写入 `grpo_history.jsonl` 后，`python milestones.py` 打印（`best_grpo_run` 取 reward gain 最高的一条作为 L4 展示，所以这里显示的是 clip-higher 的 0.925 / +0.205；若只跑了默认 + `--group_size 2`，L4 显示默认的 0.915 / +0.170、消融 2 个配置）：

```text
Milestone scoreboard (P2 post-training tiny): 4/4 PASS
  [PASS] L1 自检通过 - 13/13 checks
  [PASS] L2 SFT 学会加法 - val exact-match 0.850 (门槛 0.70)
  [PASS] L3 DPO 偏好对齐 - val 偏好准确率 1.000 (门槛 0.80), margin 9.31 (门槛 1.00)
  [PASS] L4 GRPO 规则奖励 - val exact-match 0.925, reward 增益 +0.205; 消融 5 个配置
  Ablation: g=8/beta=0.01/std/standard: val_acc 0.915, reward +0.170 | g=2/beta=0.01/std/standard: val_acc 0.710, reward -0.019 | g=8/beta=0.1/std/standard: val_acc 0.905, reward +0.175 | g=8/beta=0.01/mean/standard: val_acc 0.810, reward +0.089 | g=8/beta=0.01/std/clip_higher: val_acc 0.925, reward +0.205
Next challenge: 四关全部通过：把预测记录与消融结论写入 workspace/projects/p2_post_training_tiny/。
```

消融的详细解读（G=2 方差大、β 的稳定性作用、去 std 归一化在固定 lr 下等效步长变小、clip-higher 略好但只是单 seed 观察）见 [`KNOWLEDGE.md`](KNOWLEDGE.md) §5.6。

### RL 变体短对比实测（`rl_variants.py --demo`，smoke，seed=0）

默认参数：`--steps 60 --sft_steps 400 --batch_prompts 16 --group_size 8 --lr 1e-3 --kl_beta 0.01 --clip 0.2 --temperature 1.0 --eval_group_size 8`；先按 `train.py` 的 smoke SFT 配方跑 400 步得到公共起点（本机实测 val_em 0.785，sampled reward 0.809），再让 6 个变体各自做 60 次优化更新（on-policy 每批 rollout 1 次更新；off-policy 的 `offpolicy_token_clip` / `gspo` 每批 rollout 复用 2 次更新，因此只采样 30 批）。demo 总耗时随机器负载约 20–40 s（CPU 目标 ≤ 60 s）。

```bash
python rl_variants.py --check   # 16/16 PASS，约 0–1 s 检查（进程约 4–6 s）
python rl_variants.py --demo    # 合成表 + tiny 表，进程约 20–40 s
```

合成 rollout 表（3 prompts × 4 samples = 12 条 rollout，T=3，C=36，rewards ∈ {0.1, 1.1}；`rft` 保留 4/12 条正确样本；cliprange=0.2）：

| 变体 | mean_adv | mean_loss | clip_frac |
| --- | --- | --- | --- |
| `grpo_constant`（标准 GRPO：mean baseline + std + 常数归一化） | 0.000 | −0.1619 | 0.000 |
| `drgrpo`（mean + 无 std + 常数归一化） | −0.000 | −0.0717 | 0.000 |
| `rft`（只保留正确 rollout，阈值 1.0，常数归一化） | 0.433 | 0.2614 | 0.000 |
| `maxrl`（mean + 除以组均值 + 常数归一化） | 0.000 | −0.1906 | 0.000 |
| `offpolicy_token_clip`（mean + std + 序列归一化 + token 级 IS clip） | 0.000 | −0.0690 | 0.583 |
| `gspo`（mean + std + 序列归一化 + 序列几何平均比率 clip） | 0.000 | −0.0746 | 0.500 |

tiny 对比表（SFT 起点 val_em 0.785、reward 0.809、sampled_acc 0.709；每个变体 60 次更新）：

| 变体 | val_em | Δ val_em | sampled reward | Δ reward | sampled_acc | clip_fr | rollout 批数 | 耗时（参考） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `grpo_constant` | 0.910 | +0.125 | 0.949 | +0.139 | 0.849 | 0.000 | 60 | 1.8–2.0 s |
| `drgrpo` | 0.900 | +0.115 | 0.947 | +0.138 | 0.847 | 0.000 | 60 | 2.3–3.1 s |
| `rft` | 0.915 | +0.130 | 0.968 | +0.159 | 0.868 | 0.000 | 60 | 2.0–5.7 s |
| `maxrl` | 0.890 | +0.105 | 0.931 | +0.121 | 0.831 | 0.000 | 60 | 2.2–4.7 s |
| `offpolicy_token_clip` | 0.860 | +0.075 | 0.912 | +0.103 | 0.812 | 0.024 | 30 | 1.3–3.9 s |
| `gspo` | 0.865 | +0.080 | 0.904 | +0.094 | 0.804 | 0.028 | 30 | 1.6–6.2 s |

- 指标口径与数值完全确定（CPU 上默认两次运行数值一致；只有 `time_s` 随机器负载波动，表中给区间）。这是 60 次更新的单 seed 短对比，**不是基准测试**，不能据此给方法排座次；`--steps 30 --lr 3e-3` 会因步长过大导致所有变体回落，默认已改为 `--steps 60 --lr 1e-3`。
- 解读要点：固定 3-token 答案下序列归一化与常数归一化只差常数，`grpo_constant` 与 `drgrpo` 的差异主要来自 std 除法（有效步长）；`rft` 没有 KL 项、只对正确样本做监督，短跑里与 on-policy 变体接近；`maxrl` 按组均值（本任务均值 ≥ 0.1）归一化，等效放大难 prompt 权重；两个 off-policy 变体每批复用 2 次更新，`clip_fr` 为比率落在 [0.8, 1.2] 外的 token/序列比例（off-policy 采样批数是 30，其余 60）。GSPO 在此用 clip=0.2 是为了与 token clip 可比（教学取舍；CS336 A5 handout 实验默认 `offpolicy_gspo` 为 3e-4，见 [`../../SOURCES.md`](../../SOURCES.md) §5）。
- 变体定义与推导见 [`KNOWLEDGE.md`](KNOWLEDGE.md) §5.8；书面推导见 [`QUESTIONS.md`](QUESTIONS.md)。

### 闭卷检查实测（`closed_book.py`）

- 交付仓库里不预置 `workspace/projects/p2_post_training_tiny/closed_book_impl.py` 或 `closed_book_pass.json`；运行 `python closed_book.py --init` 生成模板（已存在则打印 `[SKIP]` 不覆盖），运行 `--check` 缺失实现时退出码 1 并打印 3 步指引。
- 验证方式：按模板 docstring 写一份临时实现（仅 `import torch`，`dpo_loss` 用 `torch.logaddexp(zeros, -x)` 稳定实现），`python closed_book.py --check --impl <临时文件>` 得到 **21/21 PASS**（AST 禁止项 1 项 + DPO 6 项 + GRPO 组优势 3 项 + GRPO clip/广播/KL/梯度 3 项 + token 聚合 2 项 + off-policy token IS / clip / GSPO 4 项 + RFT 2 项），耗时约 0.03 s，并生成 `closed_book_pass.json`（`passed: true, passed_count: 21, total: 21`）。验证后临时实现与生成物已清理。
- AST 禁止项实测：`import torch.nn.functional`、`from torch import optim`、`import losses`、`torch.nn.functional.relu` 等均在执行前被拒绝（退出码 1、不写 pass json）；只允许纯 `torch` 张量算子与标准库 `math`。

### `--preset mac` 实测（本机 CPU 上校验，Apple Silicon 未实测）

| 阶段 | 默认步数/超参 | 结果 |
| --- | --- | --- |
| SFT | 300 步，batch 64，lr 3e-3，152,000 参数 | val exact-match 0.000 → 0.810，val CE 2.657 → 0.171，CPU 4.5–6.1 s |
| DPO | 250 步，batch 64，lr 2e-4，β 0.1 | val 偏好准确率 0.500 → 1.000，margin 0.00 → 14.09，policy 偏好准确率 0.865 → 1.000，val_loss 0.6931 → 0.2386，CPU 8.9 s |
| GRPO | 300 步，batch_prompts 32，G=8，lr 5e-4，KL β 0.03，inner 2 | sampled reward 0.782 → 1.063（gain **+0.281**），val exact-match 0.755 → 0.985，sampled_acc 0.682 → 0.963，kl_end 0.0885，CPU 30–35 s |
| GRPO 消融 `--group_size 2` | 同上但 G=2 | sampled reward 0.782 → 1.018（gain +0.236），val exact-match 0.940，CPU 14.3 s |

`mac` 预设的 GRPO 默认 lr（5e-4）和 KL 系数（0.03）比 smoke 更保守：152K 模型 SFT 后起点更高（val 0.81），用 smoke 的 1.5e-3 会把策略推离最优点。L2–L4 在 mac 预设下也都达标（L1 由 `selfcheck.py` 写默认 `artifacts/selfcheck.json`，如果把 `--out` 指到别的目录，L1 需把 selfcheck 也写到同一目录或忽略）。

## Mac 48GB / MPS 说明

- **设备自动选择**：`train.pick_device("auto")` 按 `mps > cuda > cpu` 探测；本机（CPU-only）落到 `cpu`。`--device mps|cuda|cpu` 可显式指定。`selfcheck.py` 同样调用这个 helper 并在自身检查里验证返回值属于 `{mps, cuda, cpu}`。
- **MPS（Metal Performance Shaders，Apple 的 GPU 计算后端）兼容性**：全程 `float32`，不使用 `float64`（MPS 不支持）；不使用任何 CUDA 专属 API、flash-attn、triton、bitsandbytes 或 `torch.compile`；只用 `embedding`、`linear`、`softmax`、`masked_fill`、`layer_norm`、`gelu`、`log_softmax`、`gather`、`cross_entropy` 类常规算子；因果掩码与张量都在模型所在设备上用 `torch.triu` / `torch.ones(..., dtype=torch.bool)` 构造（torch 常规支持）。
- **随机数与设备无关**：`sample_completions` 用 Gumbel-max 在 CPU 的 `torch.Generator` 上抽噪声再 `.to(device)`，`train.py` 的 batch 索引也在 CPU generator 上抽；因此 MPS/CUDA/CPU 用同一套 seed 逻辑，不依赖设备专属 generator，也不碰 float64。
- **可选兜底**：若某个 torch 版本上个别算子缺 MPS kernel，可在命令前加 `PYTORCH_ENABLE_MPS_FALLBACK=1`（macOS / zsh 示例：`PYTORCH_ENABLE_MPS_FALLBACK=1 python3 train.py --stage grpo --preset mac`），缺的算子回落到 CPU（可能变慢）。
- **内存占用（48GB 统一内存远远够用）**：smoke 58,272 参数、mac 152,000 参数，float32 权重仅约 0.23 MB / 0.61 MB；权重 + 梯度 + AdamW 两阶状态也远小于 1 MB；GRPO 每步最多 32 prompts × 8 samples × 序列长 9（3-token completion 解码要跑 3 次前向）——全部激活与中间张量在 KB–MB 量级，离 48 GB 差好几个数量级。时间主要花在 Python/torch 小算子调度与 torch 导入（约 3–4 s），而不是算力或显存。
- **mac 预设**：`d_model 64, n_layer 3, n_head 4, d_ff 256`，SFT 300 步 / DPO 250 步 / GRPO 300 步，SFT/DPO batch 64，GRPO 32 prompts × 8 samples，GRPO lr 5e-4、KL β 0.03；比 smoke 略大、略长，在 Apple Silicon 上可用 `--device auto` 直接跑。本机没有 Apple Silicon，`mac` 预设只在 CPU 上验证了数值与里程碑，MPS 上的速度与末位浮点差异未实测；首次在 Mac 上跑建议先 `python selfcheck.py`，再 `python train.py --stage sft --preset mac --steps 50` 确认 `mps` 路径。

## 里程碑说明

阈值由 `milestones.py` 统一判定（smoke 预设、seed=0、CPU 校准）；每次 `train.py` 结束打印完整计分板与下一关动作，`python milestones.py` 可随时从 `artifacts/` 重放。

| 级别 | 名称 | 数值阈值（smoke） | 证据/落盘 |
| --- | --- | --- | --- |
| L1 | 自检通过 | `selfcheck.py` 13/13 PASS，退出码 0 | `artifacts/selfcheck.json` |
| L2 | SFT 学会加法 | SFT `val_em ≥ 0.70` | `artifacts/sft_result.json` |
| L3 | DPO 偏好对齐 | DPO `val_pref_acc ≥ 0.80` 且 `val_margin ≥ 1.00` | `artifacts/dpo_result.json` |
| L4 | GRPO 规则奖励 | GRPO `val_acc ≥ 0.85`（贪心 exact-match）且 `reward_gain ≥ 0.05`，并且 `grpo_history.jsonl` 中至少 2 个不同配置（`group_size / beta / adv_norm / clip_variant` 至少一项不同） | `artifacts/grpo_result.json` + `grpo_history.jsonl` |

- **L1**：`selfcheck.py` 把结果写到 `artifacts/selfcheck.json`；`train.py` 打印计分板时从同一 `--out` 目录读取。删掉 `artifacts/` 后要先重新跑 `selfcheck.py` 才能看到 L1 PASS。
- **L2**：只认 `sft_result.json` 的 `val_em`（贪心解码）。改动 `--steps` / `--lr` / `--seed` / `--preset` 都会改变实测值，但门槛不变。
- **L3**：`val_pref_acc` 与 `val_margin` 都来自 200 条验证偏好对；margin 是 `(log π_w − log π_l) − (log π_ref,w − log π_ref,l)` 的均值（对 3 个答案 token 的 log-prob 求和再作差）。`val_pref_acc` 对 margin == 0 计 0.5，所以初始 policy == ref 时是 0.500。
- **L4**：指标取 `grpo_history.jsonl` 中 `reward_gain` 最高的那条（`best_grpo_run`），消融判定按配置签名去重（`group_size, beta, adv_norm, clip_variant`）。同配置重复运行不会增加消融数；想清空历史可删除 `artifacts/grpo_history.jsonl` 或换 `--out`。用 `--out artifacts_try` 做探索不会污染默认计分板。
- **可复现**：数据切分（`random.Random(seed)`）、模型初始化（`torch.manual_seed`）、batch 索引（`torch.Generator(seed+101/202/303)`）、Gumbel 采样（同一 generator）都固定 seed；CPU 上默认 smoke 两次独立运行各指标一致。MPS 的浮点归约顺序可能不同，末位会有细微差异。

## 练习（对应 TASK.md 第 2–4 关）

1. **亲手实现 DPO**：在 `workspace/projects/p2_post_training_tiny/losses_my.py` 里重写 `dpo_margin`、`implicit_reward`、`dpo_loss`，用零 margin = ln 2、单调性、解析梯度（`-β σ(-β·margin)/B`）与 `losses.py` 对齐；再解释为什么初始化时 `policy_pref_acc = 0.95` 而 `val_pref_acc = 0.50`。
2. **β 的作用**：跑 `--stage dpo --beta 0.05`、`0.1`、`0.5`、`2.0`，记录 200 步后的 val margin、val_loss、偏好准确率，并解释 β 与最优 margin 尺度的关系。
3. **DPO 负例设计**：改 `data.make_pair` 的 rejected 生成方式（例如固定改百位/十位、随机扰动、或把另一道题的正确答案当 rejected），先预测 margin 曲线与偏好准确率的变化，再跑 200 步对照。
4. **grpo_advantages 的边界**：给 `grpo_advantages` 设计测试：全对/全错组、G=1、G=2 一对一错、奖励量纲放大 100 倍（std 归一化后 advantage 是否不变）、`normalize_std=False` 时的行为。
5. **group size 扫描**：跑 `--group_size 2/4/8/16`（seed=0；可选再扫 seed 1/2），记 reward gain、val exact-match、每步耗时，画/写“G vs 方差/成本”表，对照 Month 04 的 bandit 结果。
6. **KL 系数**：跑 `--beta 0`（无 KL）、`0.003`、`0.01`、`0.03`、`0.1`、`0.5`，记录 reward gain、val exact-match、kl_end，观察 β=0 的 seed 波动（再扫 seed 1/2）。
7. **DAPO clip-higher**：跑 `--clip_variant clip_higher`，再试 `--clip 0.1`、`--clip 0.3`（标准对称）与 `--clip_variant clip_higher --clip 0.25`（上界 1.28），解释非对称裁剪让哪一侧梯度更宽松。
8. **Dr. GRPO 式去归一化 + 重调 lr**：默认 `--adv_norm mean` 在固定 lr 1.5e-3 下只有 +0.089；试 `--adv_norm mean --lr 3e-3`、`--adv_norm mean --lr 5e-3`，看能否追平默认，体会“方法对照要控制有效步长”。
9. **inner_epochs 与 clip 是否生效**：对比 `--inner_epochs 1` 与 `2`、`4`，并记录 validation KL 与 reward，思考为什么 `inner_epochs=1` 时每次 ratio 恒为 1、clip 永远不触发。
10. **reward hacking 小实验**：把 `verifiable_reward` 的 format_bonus 改成 1.0（或只保留格式项），观察 sampled reward 与 val exact-match 的分离；再想一个在真实 RLVR 中可能被 hack 的规则及防御指标。
11. **温度与采样**：跑 `--temperature 0.7`、`1.0`、`1.2`，记录初始 sampled reward、探索程度（sampled_acc 与 val_em 的差）与最终 gain。
12. **拒绝采样 → 再 SFT**：写一个 30 行小脚本：用训练好的 `grpo_model.pt` 对 SFT 训练题每题采样 8 条，保留 exact-match 的答案当新 SFT 数据，再从 `sft_model.pt` 微调若干步，对比 val exact-match 与直接 GRPO 的差别（对应 R1 的“RL → 拒绝采样 → 再 SFT”）。
13. **DPO → GRPO 串联**：`--stage grpo --init artifacts/dpo_model.pt --out artifacts_chain`，先预测 DPO 后的初始 sampled reward（对比 SFT 的 0.809）与最终结果，再解释 GRPO 的 KL reference 为什么变成了 DPO checkpoint。
14. **变体复现**：跑 `python rl_variants.py --demo --steps 120 --seed 1`（或 `--batch_prompts 32 --group_size 8`），记录 6 个变体的 Δ val_em / Δ reward / clip_fr，先预测再对照默认 60 步表，解释哪些差异来自步数/inner 更新/单 seed。
15. **实现 GSPO 的紧 clip**：在 `rl_variants.py` 里把 `gspo` 的 `cliprange` 改成 3e-4（handout 默认）跑 `--demo`，先预测 `clip_fr` 与 reward 变化；再测 `offpolicy_token_clip` 在 `inner=1/2/4/8` 下的 `clip_fr` 与 val_em。
16. **RFT 阈值与 MaxRL 均值保护**：改 `VARIANTS["rft"]["threshold"]`（1.0 vs 0.5/1.1）与构造全 0 奖励组验证 MaxRL 退化组置 0；再用 `--kl_beta 0` 跑 RFT/GRPO 对照。
17. **闭卷白板**：关闭 AI 自动补全，限时 90 分钟完成 `QUESTIONS.md` Q1–Q5 的 bandit 推导（Q1、Q2、Q5(c)），再看 `WRITEUP_RUBRIC.md` 自评；随后 `python closed_book.py --init` 闭卷实现并 `--check`，目标 21/21 PASS。
18. **换任务**：修改 `data.py` 的 `make_example`/`make_pair`（例如两位数 + 两位数、乘法、带负号），重新校准 `PRESETS` 步数与里程碑阈值，观察 DPO/GRPO 是否仍有提升空间。

## 闭卷规则与书面题

- **先闭卷写，再看参考；推导与实现时关闭 AI 自动补全**（Copilot / IDE autocomplete / agent 补全）。
- 书面：先完成 [`QUESTIONS.md`](QUESTIONS.md) 的 Q1–Q5（写进 `workspace/projects/p2_post_training_tiny/questions_my.md`），再用 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 按 0–3 档自评（满分 15，合格 ≥ 10 且无 0 分题）；之后再对照 [`KNOWLEDGE.md`](KNOWLEDGE.md) §5.8、`losses.py`、`rl_variants.py` 修正。
- 代码：`python closed_book.py --init` 生成 `closed_book_impl.py` 模板（固定签名与 docstring，默认路径 `workspace/projects/p2_post_training_tiny/closed_book_impl.py`，不覆盖已有文件）；实现 `dpo_margin`、`implicit_reward`、`dpo_loss`、`grpo_group_advantages`、`grpo_policy_loss`、`token_level_aggregation`、`off_policy_clipped_loss`、`rft_loss`；`python closed_book.py --check` 通过后写 `closed_book_pass.json`（失败不写）。可用 `--impl PATH` 指定别的实现文件做测试。
- 规则：闭卷实现只可用 `torch` 张量算子与 `math`，禁止 `torch.nn`、`torch.nn.functional`、`torch.optim` 与参考模块（`losses` / `rl_variants` / `train` / `milestones` / `tiny_lm` / `data` 等）的导入或使用；`--check` 先做 AST 扫描，再用独立 naive math 期望值跑隐藏边界测试（全零/全同奖励、G=1、极端 log-prob ±1e4/±1e6、beta=0、clip 边界、mask、梯度、异常输入）。

## 说明与限制

- **任务很小、很干净**：固定 3 位答案、固定长度、词表 13、确定性 verifier；真实 LLM 的 DPO/GRPO 面对变长回答、长 CoT、噪声偏好、开放域 reward model 与大规模采样系统，本项目的绝对指标不能与真实模型直接比较。
- **实现取舍**：GRPO 的 ratio 是序列级（3 token log-prob 求和），不是 DAPO 的 token-level loss；没有动态采样过滤、没有超长惩罚；KL 用 k3 逐 token 估计取平均；DPO/GRPO 共享同一套 `TinyLM` 和同一条固定长度解码流程。
- **单 seed + 采样噪声**：默认实测全部 seed=0；GRPO 的固定验证 reward 由 100 题 × 8 采样估计（标准误约 0.01–0.015），消融间 0.02 以内的差异不要过度解读；下结论前至少扫 3 个 seed。`--beta 0` 的负面/波动观察、`--adv_norm mean` 的步长解释都需要更多 seed 与 lr 对照才能更稳。
- **`mac` 预设未在真实 Apple Silicon 上跑过**：数值在 CPU 上验证并通过 L2–L4；MPS 上的算子覆盖与速度请以首次运行为准（`--device cpu` 可作对照）。
- **阈值只在 smoke + seed=0 上校准**：换 seed/preset 后实测值会变（例如 mac 预设 SFT 0.81、GRPO gain +0.281），`milestones.py` 门槛保持不变，FAIL 不代表实现错，先看自己的曲线与基线。
- **`--out` 与计分板**：所有结果文件按 `--out` 目录读取；把某个阶段输出到别处后默认计分板不会包含它。`python milestones.py --out DIR` 可重新打印指定目录的计分板。
- **变体 demo 的口径**：`rl_variants.py --demo` 的单 seed、60 次更新短跑只用于验证实现与建立直觉（on-policy 每批 rollout 1 次更新、off-policy 2 次更新；GSPO 用 clip=0.2 而非 handout 的 3e-4；各变体学习率相同未单独调参；RFT 不计 KL）。`rl_variants.py` 不修改 `train.py` 的默认行为、阈值或 `artifacts/`。
- **闭卷生成物**：`closed_book_impl.py`、`closed_book_pass.json` 属于 `workspace/` 学员产物，交付仓库中不预置；`--init` 不会覆盖你已写好的实现。`closed_book.py` 的 20 项隐藏测试只覆盖核心公式与边界，不是完整数值优化测试；通过表示固定接口语义正确，不表示实现一定高效。
- 相关文档：Month 04 任务卡 [`../../monthly_tasks/month_04_post_training.md`](../../monthly_tasks/month_04_post_training.md)、Month 04 脚手架 [`../../scaffold/month_04_post_training/README.md`](../../scaffold/month_04_post_training/README.md)、Month 05 [`../../monthly_tasks/month_05_moe.md`](../../monthly_tasks/month_05_moe.md)、前沿模型事实来源 [`../../SOURCES.md`](../../SOURCES.md)。

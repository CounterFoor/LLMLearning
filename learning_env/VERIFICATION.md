# VERIFICATION.md — 本机运行验证结果

> 缩写全称见 [`GLOSSARY.md`](GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 验证环境：2026-11-22 记录于 Windows，`D:/Python/python.exe`（Python 3.14.6，
> numpy 2.4.6，torch 2.11.0+cu128）；2026-12-28 复测于另一台 Windows CPU-only
> 机器（Python 3.13.17，numpy 2.5.5，torch 2.15.0+cpu，无 CUDA/MPS）；2026-12-29
> 在同一台 Windows CPU-only 机器复验 CS336 借鉴增补（P6、闭卷/BPE/榜单/RL 变体、
> Month 06 纸面题、Month 09 数据实验室、Month 11 评测审计）。全部为真实运行输出，
> 非静态检查；Apple Silicon / MPS 路径未在真机验证（见文末）。
> 旧 12 个月研究材料已删除；本文件记录 Month 01—18 主线、projects/p0—p6 与上述增补。

## 汇总

| 月 | 脚手架 | 结果 |
| --- | --- | --- |
| 01 | `month_01_backprop_numpy` | selfcheck PASS；学员实现 PASS；参考训练 CONVERGED |
| 02 | `month_02_transformer_mha` | selfcheck PASS；backward rel_err ~1e-9 |
| 03 | `month_03_attention_variants` | 8/8 selfcheck PASS（含 MLA forward lab） |
| 04 | `month_04_post_training` | 9/9 PASS |
| 05 | `month_05_moe` | 7/7 PASS |
| 06 | `month_06_systems` | 11/11 PASS；新增 `WRITTEN_QUESTIONS.md` 10 题 / `WRITTEN_RUBRIC.md`（30 分，校验片段断言全过） |
| 07 | `month_07_synthesis` | 2/2 PASS（tiled == naive） |
| 08 | `month_08_pretrain_ablation` | 5/5 PASS；tiny 100 步 loss 4.21→0.04；评估口径链接 Month 11 `EVAL_CHECKLIST.md` |
| 09 | `month_09_data_pipeline` | 5/5 PASS；`data_lab.py --check` 13/13；`--demo` 合成 103→48 文档、下游 val loss 4.5158→4.2167 |
| 10 | `month_10_ablation_round1` | 3 arms PASS（mean_ce 0.0200/0.6594/0.0031） |
| 11 | `month_11_checkpoint_analysis` | 4/4 PASS；`eval_audit.py --check` 12/12；`--demo` 合成评测审计（pass@1 0.453、κ 0.865） |
| 12 | `month_12_ablation_round2` | 3/3 PASS |
| 13 | `month_13_failure_attribution` | 3/3 PASS |
| 14 | `month_14_scaling` | 5/5 PASS |
| 15 | `month_15_memo_interview` | selfcheck PASS；demo 输出 memo 骨架 |
| 16 | `month_16_interview_drills` | selfcheck PASS；60 题 / 9 类（含 frontier 15 题），`--check` OK |
| 17 | `month_17_deepseek_deepdive` | selfcheck PASS；10 张卡（含 V3/V3.2/R1/V4），`--check` OK |
| 18 | `month_18_mock_interview` | selfcheck PASS；`--check` OK；示例评分 PASS |

### 小项目 p0—p6 汇总（2026-12-28/29，Windows CPU）

| 项目 | 结果 |
| --- | --- |
| `projects/p0_nanogpt_bridge` | selfcheck 7/7 PASS；450 步 val CE 3.41→0.39，词形 0.98；`sample.py` 输出可读；L4 overfit 3.43→0.008；闭卷 `closed_book.py` 16/16、`bpe_lab.py` 11/11；`challenge.py --seconds 15`：378 步、val CE 0.4000（silver） |
| `projects/p1_attention_variants_gpt` | selfcheck 10/10 PASS；`mla_lab.py --check` 8 PASS；`bench.py` PASS（cached decode 1.95×，cache 4×/32×）；闭卷 13/13；`challenge.py --seconds 15` 训练 501 步 val CE 0.3017（GOLD）、decode 中位加速 1.94×（GOLD） |
| `projects/p2_post_training_tiny` | selfcheck 13/13 PASS；SFT val EM 0.850；DPO margin 0→9.31、偏好准确率 1.000；GRPO reward +0.170、EM 0.915；消融 5 配置可 4/4；`rl_variants.py --check` 16/16、`--demo` 6 变体；闭卷 21/21 |
| `projects/p3_tiny_moe` | selfcheck 11/11 PASS；bias 把 imbalance 1.181×→1.008×；val CE 0.6873；`analysis.py` 10/10 PASS；新增 `QUESTIONS.md` + `WRITEUP_RUBRIC.md`（纸面题） |
| `projects/p4_inference_lab` | selfcheck 12/12 PASS；`bench.py` 徽章 PASS（decode 2.23×、量化误差与字节账）；prefix 省 70.8%；投机接受率 0.706；milestones 4/4；新增 `QUESTIONS.md` + `WRITEUP_RUBRIC.md`（纸面题） |
| `projects/p5_frontier_config_lab` | selfcheck 16/16 PASS；官方数字命中 7/7；smoke 5 arms 消融约 62 s，3/4（L4 待 memo）；新增 `QUESTIONS.md` + `WRITEUP_RUBRIC.md`（纸面题） |
| `projects/p6_scaling_budget_lab` | selfcheck 17/17 PASS（约 6 s）；`lab.py --demo` efficient 4/4：24 次查询 11.625/24 单位（48.4%），拟合 R²=0.99990、RMSE=0.00215，gap +0.00236、pred_err 0.00502；full demo 24/24 单位：gap +0.00017、pred_err 0.01253（L1–L3 过，L4 待 memo） |

## 逐项记录

### Month 01 · backprop
- `python gradient_check.py` → exit 0；内置参考与学员实现均 PASS，梯度相对误差
  ~6e-11 级。
- `python train.py --reference` → exit 0；3000 步 loss 0.0435，test_acc 0.9625，
  CONVERGED。

### Month 02 · transformer_mha
- `python selfcheck.py` → PASS：参考 forward 形状/causal；backward dWq/dWk/dWv/dWo
  相对误差 1.28e-09 / 1.71e-09 / 1.91e-10 / 6.85e-11。
- `python test_attention_alignment.py --self-test` → exit 0；torch max|diff| ~2.84e-09。

### Month 03 · attention_variants
- `python selfcheck.py` → 7/7：RoPE 相对性、repeat_kv、softmax、GQA=MHA、
  causal、Llama-3-8B cache、MLA cache。
- `python demo.py` → MHA/GQA=4×、MHA/MQA=32×；Llama-3-8B 8K ctx = 1.00 GiB。
- `python mla_lab.py --check` → 6/6 PASS：输出/attn 形状、causal、cache bytes、latent 形状。

### Month 04 · post_training
- `python selfcheck.py` → 9/9：DPO 零 margin=log2、单调、有限差分、GRPO
  advantage、PPO clip、KL、形状。
- `python toy_demo.py` → DPO loss 0.744→0.513；GRPO bandit 准确率 1.00。

### Month 05 · moe
- `python selfcheck.py` → 7/7：路由、aux loss、bias 方向、均衡、all-to-all。
- `python demo.py` → 偏斜 [500,436,48,40] → [254,258,260,252]；256 MiB @100Gbps
  = 21.47 ms。

### Month 06 · systems
- `python selfcheck.py` → 11/11：7B 104.3 GiB、ZeRO、激活、KV、6ND、MFU、
  Chinchilla、PP bubble、70B planner、TP KV 回归、headroom。
- `python demo.py` → 7B ZeRO-3 14.29 GiB（ckpt）；70B/64×80G 最优 TP=8/PP=1/DP=8
  约 17.70 GiB。
- 审计修复：planner 原先 TP>1 时 KV cache 除两次 TP（8× 低估），已修 + 回归。
- `WRITTEN_QUESTIONS.md` / `WRITTEN_RUBRIC.md`（2026-12-29 新增）：10 道 off-GPU 纸面题
  （activation recomputation、mixed precision、DDP、optimizer-state sharding、FSDP、TP、
  2D FSDP×TP、alternate ring all-reduce、xl MFU/显存、0.60 s/step 诊断），0–3 分/题、
  共 30 分，通过线 ≥24 且无 0 分。`WRITTEN_RUBRIC.md` 末尾校验片段实际运行输出
  `WRITTEN_RUBRIC reference numbers: all assertions passed`（exit 0）。注：验证机
  CPU autocast 行为与 CUDA/CS336 语义不同，rubric 已按 CUDA/CS336 语义说明。

### Month 07 · synthesis
- `python selfcheck.py` → 2/2：tiled == naive（block 8/16/32/48）；
  causal 阻断。
- `python flash_attention.py --demo` → block 8/16/32/64 误差 ~5e-17。

### Month 08 · pretrain_ablation
- `python config.py` → tiny 0.10M / debug_1m 0.76M / small_100m 100.09M /
  medium_300m 297.45M。
- `python selfcheck.py` → 5/5。
- `python train.py --preset tiny --steps 100` → loss 4.205→0.039；
  `eval.py` mean_ce 0.038。
- `--save_every 50` → `artifacts/checkpoints/step_000050.pt`、
  `step_000100.pt` 生成，供 Month 11 使用。

### Month 09 · data_pipeline
- `python selfcheck.py` → 5/5：去重、哈希划分、packing、污染、data card。
- `python pipeline.py --demo` → 约 4K train / 1.6K val tokens；data card 生成。
- `python data_lab.py --check`（2026-12-29 新增，A4-lite）→ 13/13 PASS（约 1 s）。
- `python data_lab.py --demo --out <临时文件>`（约 0.4 s；不写仓库 `artifacts/`）→
  合成 103 篇 HTML 漏斗：raw 103 → language_id 95（−8）→ harmful 90（−5）→
  Gopher 76（−14）→ PII mask 76（email 8/phone 7/ip 6，6 篇）→ quality classifier 71
  （−5，LR train/val acc 1.000）→ exact line dedup 59（−12，去掉 227 条重复行）→
  MinHash+LSH 49（−10；K=128、16 bands×8 rows、5-gram、J≥0.7；candidates=10 全为真近重复，
  mean|est−true J|=0.0157）→ decontamination 48（−1；13-gram contamination 0.1024→0.0000）。
- 下游 tiny trigram LM（12 篇固定 eval，2,295 tokens）：raw-with-leak 103 篇/19,717 tokens/
  val loss 2.4482/PPL 11.57/contam 0.1024；raw decontaminated 102/19,503/retained 0.989/
  4.5158/91.45/0.0000；filtered 48/9,030/0.458/4.2167/67.81/0.0000；
  filtered − raw_decontaminated = +0.2991 nats/token。raw-with-leak 的 loss 更低是记忆/泄漏
  所致（raw − filtered = −1.7685），比较前必须先看污染。原始 pipeline 的 tracked artifacts
  未改动。

### Month 10 · ablation_round1
- `python selfcheck.py` → 3 arms；mean_ce 0.0200 / 0.6594 / 0.0031。

### Month 11 · checkpoint_analysis
- `python selfcheck.py` → 4/4：拐点、增长、effect/noise=127、CSV 往返。
- `python eval_audit.py --check`（2026-12-29 新增，A4/评测审计）→ 12/12 PASS。
- `python eval_audit.py --demo --out <临时文件>`（约 0.3 s；不写仓库 `artifacts/`）→
  eval set v1 60 题 fingerprint `818deae4fa40...`、rebuild match True、v2 `30ee60c376c0...`；
  coverage 100%（12/切片）；retention 59/60（98.3%，removed `dialogue-011`、added `dialogue-012`）；
  contamination 2/60（3.3%，`code-004`/`math-002`，word 4-gram overlap 0.0179）；
  pass@1/5/10 = 0.453/0.937/1.000（n=10）；pass@1 切片 web 0.617、code 0.358、math 0.342、
  wiki 0.458、dialogue 0.492；grader A-vs-B agreement 0.933、κ 0.865，B-repeat 0.867、κ 0.733；
  seed variance（n=5）baseline 0.415±0.010、treatment 0.454±0.002、delta +0.040 95% CI
  [+0.030,+0.049]；math 切片 delta +0.004 CI 含 0；warnings 2。`EVAL_CHECKLIST.md` 9 组 A–I；
  Month 08 README/任务卡已链接到该清单。注：数据为合成，κ 度量一致性而非正确性，
  t 区间假设近似正态。

### Month 12 · ablation_round2
- `python selfcheck.py` → 3/3：公平配置、混淆配置拒绝、缺预算拒绝。

### Month 13 · failure_attribution
- `python selfcheck.py` → 3/3：demo 记录、非法类别拒绝、缺字段拒绝。

### Month 14 · scaling
- `python selfcheck.py` → 5/5：无噪声恢复 α=0.300/c=0.500；噪声拟合；
  10× 预测/风险；<3 点拒绝。

### Month 15 · memo_interview
- `python memo_builder.py --demo` → 输出 6 节 memo 骨架；`questions.md` 20 问。

### Month 16 · interview_drills
- `python drill.py --check` → OK：60 题、9 类（新增 `frontier` 15 题）、每类 ≥3；
  `selfcheck.py` → `[PASS] 60 questions across 9 categories`。

### Month 17 · deepseek_deepdive
- `python quiz.py --check` → OK：10 张卡（新增 DeepSeek-V3、V3.2/DSA、R1/RLVR、V4）；
  `selfcheck.py` → `[PASS] 10 cards, 3 layers each`；`--layer 3 --topic MLA --answer` 正常。

### Month 18 · mock_interview
- `python mock.py --check` → OK；`--score 4 4 4 3 3` → 平均 3.6，PASS。

### 小项目 p0 · nanogpt_bridge（2026-12-28）
- `python selfcheck.py` → 7/7 PASS（约 3.3 s）：causal mask cut 前 diff 0.0、cut 后
  0.54；单 batch 过拟合 3.384 → 0.019。
- `python train.py`（默认 smoke，342,048 参数，450 步）→ val CE 3.4129 → 0.3898，
  词形比例 0.98；L2 在 step 50（1.2567 ≤ 1.6836）、L3 在 step 175（0.5995 ≤ 0.8418）；
  计分板 3/4（L4 待挑战）；CPU 墙钟约 19–27 s。
- `python sample.py --prompt "the " --max_new_tokens 100` → 可读英文短句；
  `--challenge overfit` → 3.4326 → 0.0084（约 3 s）。
- `mac` 预设（10,736,256 参数）只做配置/形状检查，未跑满步数。
- `closed_book.py --check --impl <临时参考实现>`（2026-12-29 新增）→ **16/16 PASS**
  （AST clean + 15 项隐藏边界测试，0.38 s）；缺失实现与含 `import torch.nn` 的负例均
  退出码 1（AST 报告 `forbidden import: torch.nn`）。临时实现与生成 badge 已清理，
  仓库不预置参考答案。
- `bpe_lab.py --check --impl <临时参考实现>` → **11/11 PASS**（0.07 s）：V=320、
  语料 492/1472=0.334×、held-out 49/133=0.368×、最长 token `' chases'` 7 B。
- `challenge.py --seconds 15` → 378 步、580,608 tokens、val CE 0.4000（随机基线
  3.3673，silver；墙钟成绩随 CPU 负载波动）；README 另记录 20 s 黄金档 0.3867、
  `--max-steps 450` 确定性 val CE 0.3885、`--max-steps 1000` 0.3763。
- `QUESTIONS.md` + `WRITEUP_RUBRIC.md` 为闭卷纸面题与评分细则，独立于 L1–L4。

### 小项目 p1 · attention_variants_gpt（2026-12-28）
- `python selfcheck.py` → 10/10 PASS（约 5 s）：6 组配置 cached decode（chunk 1/3）
  max|diff| 2.4e-07，贪心一致；GQA==MHA diff 0；滑窗/QK-Norm/MLA/cache 数字通过；
  40 步训练 3.191→0.250。
- `python mla_lab.py --check` → 8 PASS：cached diff 4.47e-08；MLA 576 元素/层、
  69,120 B/token；Llama-3-8B GQA 131,072 B/token。
- `python train.py --preset smoke --steps 200` → GQA 93,952 参数 val 3.2585→0.3235；
  MHA 102,144；MQA 89,856；`--use_rope 0` val 0.6210；`--qk_norm 1` 0.3211；`--window_size 4` 0.3486。
- `python bench.py`（约 12 s）→ MHA/GQA/MQA cache 4×/32×；tiny cached decode 中位
  加速 1.95×，max logit diff 5.96e-07。
- `closed_book.py --check --impl <临时参考实现>`（2026-12-29 新增）→ **13/13 PASS**，
  AST clean，0.11 s；临时实现与生成 badge 已清理。
- `challenge.py --seconds 15` → 训练 501 步、12.9 s、val CE 3.2585→0.3017（GOLD）；
  `--mode decode --seconds 15` → 5 次重复、中位加速 1.94×（MHA 2.08×/GQA 1.88×/MQA
  1.94×；cached 515.6 tok/s、uncached 263.0 tok/s，GOLD）。共享机器多次复跑为
  1.94–2.12×，步数随负载波动，val CE 稳定在 0.30 左右；标杆阈值已留余量。
- `QUESTIONS.md` + `WRITEUP_RUBRIC.md` 为闭卷纸面题与评分细则，独立于 L1–L4。

### 小项目 p2 · post_training_tiny（2026-12-28）
- `python selfcheck.py` → 13/13 PASS（约 2 s 检查，进程 5–6 s）。
- SFT 400 步 → val exact-match 0.000→0.850，val CE 2.564→0.164。
- DPO 200 步 → 偏好准确率 0.500→1.000，margin 0.00→9.31，val_loss 0.6931→0.3469。
- GRPO 200 步 → 固定验证 sampled reward 0.809→0.979（+0.170），val EM 0.785→0.915；
  消融：`G=2` −0.019、`beta 0.1` +0.175、`adv_norm mean` +0.089、`clip_higher` +0.205；
  5 个配置后计分板 4/4 PASS。
- `mac` 预设（152,000 参数）在 CPU 上跑通 SFT/DPO/GRPO（val EM 0.810 / margin 14.09 / reward +0.281）。
- `rl_variants.py --check`（2026-12-29 新增）→ **16/16 PASS**；`--demo`（复跑约 18 s，
  进程约 20 s）SFT 起点 val_em 0.785、reward 0.809、sampled_acc 0.709，6 变体：
  `grpo_constant` 0.910/+0.139、`drgrpo` 0.900/+0.138、`rft` 0.915/+0.159、
  `maxrl` 0.890/+0.121、`offpolicy_token_clip` 0.860/+0.103（clip_fr 0.024）、
  `gspo` 0.865/+0.094（clip_fr 0.028）。注：单 seed、60 次更新；GSPO 用 clip=0.2
  为与 token clip 可比（教学取舍，CS336 A5 默认 3e-4）；`--steps 30 --lr 3e-3` 会崩。
- `closed_book.py --check --impl <临时参考实现>` → **21/21 PASS**（20 项隐藏测试 + AST），
  临时实现与生成 badge 已清理；缺失实现退出码 1 并打印指引。
- `QUESTIONS.md` + `WRITEUP_RUBRIC.md` 为闭卷纸面题与评分细则，独立于 L1–L4。

### 小项目 p3 · tiny_moe（2026-12-28）
- `python selfcheck.py` → 11/11 PASS（约 2.5 s）。
- `train.py --preset smoke --balance none|bias|aux`（300 步，202,560 total / 137,024 active）：
  imbalance 1.181× / 1.008× / 1.079×；val CE 0.6981 / 0.6873 / 0.7364。
- `--compare-dense`：dense 136,512 参数 val CE 0.7500；MoE 0.6873。
- `python analysis.py` → 10/10 PASS：激活占比、EP all-to-all（top-8 512 MiB dispatch，
  21.47 ms @ 400 Gbps）与前沿 config 表。
- 新增 `QUESTIONS.md` + `WRITEUP_RUBRIC.md`（闭卷纸面题）；L1–L4 阈值不变，
  `selfcheck.py` 复跑 11/11 PASS。

### 小项目 p4 · inference_lab（2026-12-28）
- `python selfcheck.py` → 12/12 PASS（约 7.4 s）；`quant.py`：int8 rel_l2 0.00527、
  int4 0.07193、6-bit 0.01996。
- `python prefix_cache.py --demo` → 复用 121/171 token，prefill 省 70.8%；paged
  碎片 18.8% vs naive 69.5%。
- `python speculative.py` → Markov 贪心精确匹配；同分布接受率 1.000（4.92 tokens/call）；
  rejection 解析误差 0、经验 TV 0.0096；tiny GPT 默认接受率 0.706（3.76 tokens/call）。
- `python bench.py` → prefill 22,135 tok/s、decode+KV 343.3 tok/s、无 cache 154.0 tok/s
  （2.23×）；GQA int8/6-bit/int4 量化误差与字节账 PASS，argmax 不变。
- `python milestones.py` → 4/4。
- 新增 `QUESTIONS.md` + `WRITEUP_RUBRIC.md`（闭卷纸面题）；L1–L4 阈值不变，
  `selfcheck.py` 复跑 12/12 PASS。

### 小项目 p5 · frontier_config_lab（2026-12-28）
- `python selfcheck.py` → 16/16 PASS（约 4 s）；`configs.py` 20 条 / 19 必选模型 PASS。
- `python estimate.py` → 官方数字命中 7/7（DeepSeek-V2 MLA 576、Llama-3 8B/70B/405B、
  Mixtral 46.70B/12.88B、Llama-3-8B KV 128 KiB/token）；派生量以 `*` 标注。
- `python micro_ablation.py --preset smoke`（5 arms × 180 步，约 62 s）→ baseline 0.495；
  qk_norm 0.520；irope 0.503；mha 0.489；sliding 2.777（≈ ln 16）；计分板 3/4（L4 待 memo）。
- 新增 `QUESTIONS.md` + `WRITEUP_RUBRIC.md`（闭卷纸面题）；L1–L4 阈值不变，
  `selfcheck.py` 复跑 16/16 PASS。

### 小项目 p6 · scaling_budget_lab（2026-12-29）
- 纯 Python + NumPy、离线确定性（`sha256` 键控 ±0.005 噪声），不训练真实模型，无 torch/GPU 依赖。
- `python selfcheck.py` → **17/17 PASS**，退出码 0（约 6 s；写 `artifacts/selfcheck.json`，已清理）。
- `python lab.py --demo`（efficient）→ **4/4**：24 次查询、11.625/24 单位（48.4%）；
  拟合 n=16：`E=1.6878, A=416.41, α=0.3384, B=349.04, β=0.2732`，R²=0.99990、RMSE=0.00215；
  预测 `N_opt=7.7917e8, D_opt=2.4642e10`（D/N=31.6）、loss=2.60176；建议 lr=3.020e-4、
  batch=509、warmup=0.02；提交 realized 2.60679（pred_err=0.00502），oracle 2.60443
  （`N_opt=8.2766e8, D/N=28.0`），gap=+0.00236；计分板 4/4（L4 效率路径）。
- `lab.py --demo --mode full`（README 实测）→ 24.0/24 单位（100%）；n=17 R²=0.99991、
  RMSE=0.00189，realized 2.60460、pred_err=0.01253、gap=+0.00017；L1–L3 过、L4 需 memo。
- `python milestones.py` → 4/4（selfcheck + efficient demo 后）；`--reveal` 才对照隐藏
  `_HIDDEN` 常数。`artifacts/` 被 `.gitignore` 忽略，验证后已清理。
- `QUESTIONS.md` + `WRITEUP_RUBRIC.md`（5 题推导/解释，闭卷纸面题）；阈值按本隐藏面
  96 单位校准，只代表方法而非真实模型常数。

## 未在本机执行的项

- Month 06 的真实 FSDP/OOM/吞吐 lab：需要 torch + GPU（或 CPU offload）。
- Month 08—15 的真实 0.05B—0.5B 预训练：需要 uint16 token 数据 + 租用 GPU；
  本机只跑 tiny 合成任务。
- Month 09 的真实 tokenizer/近重复：基础脚手架用 byte tokenizer + 精确去重；
  `data_lab.py` 的 MinHash+LSH 只在 103 篇合成 HTML 文档上验证，过滤器为启发式，
  非真实 Common Crawl/fastText/430M 模型规模。
- P6 是解析式模拟训练 API（`L(N,D)=E+A/N^α+B/D^β` + 超参惩罚 + 键控噪声），
  没有真实前向/反向/优化器/数据顺序；阈值是教学校准，不是论文或真实模型常数。
- Month 11 `eval_audit.py` 使用合成评测数据；κ 只度量 grader 一致性而非正确性，
  t 区间假设近似正态，word n-gram 污染检测是简化口径。
- CS336 Spring 2026 的完整作业未照搬：未实现 Triton FlashAttention-2、真实 DDP/FSDP/
  TP、完整 Common Crawl 管线与 1B 模型 RL；闭卷/BPE/数据实验室/评测审计为离线等价练习。
- 闭卷/BPE 检查用临时参考实现验证（P0 16/16、P0 BPE 11/11、P1 13/13、P2 21/21），
  临时实现与生成物已清理，仓库不预置参考实现。
- `challenge.py` 的 `--seconds` 奖牌依赖墙钟与 CPU 负载（同一机器步数会波动）；
  需要确定性对照时用 `--max-steps`。
- **Apple Silicon / MPS（48GB 统一内存）**：验证机为 Windows CPU-only；小项目的
  `--device mps`、`mac` 预设与 `month_08_pretrain_ablation` 的 MPS 分支只做了
  代码检查与 CPU 数值/里程碑对照（P0/P2/P3/P5 的 `mac` 预设在 CPU 上跑过配置或
  短程；P1/P4 的 `mac` 路径未跑满）。MPS 上的速度、内存与末位浮点差异以真机为准；
  所有 selfcheck 不对 wall-clock 断言，跨设备确定性结果不变。
- HTML 手册：结构/JS 语法/本地链接已检查；未做真实浏览器截图验证。

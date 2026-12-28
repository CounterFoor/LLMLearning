# VERIFICATION.md — 本机运行验证结果

> 缩写全称见 [`GLOSSARY.md`](GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 验证环境：2026-11-22 记录于 Windows，`D:/Python/python.exe`（Python 3.14.6，
> numpy 2.4.6，torch 2.11.0+cu128）；2026-12-28 复测于另一台 Windows CPU-only
> 机器（Python 3.13.17，numpy 2.5.5，torch 2.15.0+cpu，无 CUDA/MPS）。全部为
> 真实运行输出，非静态检查；Apple Silicon / MPS 路径未在真机验证（见文末）。
> 旧 12 个月研究材料已删除；本文件只记录 Month 01—18 主线与 projects/p0—p5。

## 汇总

| 月 | 脚手架 | 结果 |
| --- | --- | --- |
| 01 | `month_01_backprop_numpy` | selfcheck PASS；学员实现 PASS；参考训练 CONVERGED |
| 02 | `month_02_transformer_mha` | selfcheck PASS；backward rel_err ~1e-9 |
| 03 | `month_03_attention_variants` | 8/8 selfcheck PASS（含 MLA forward lab） |
| 04 | `month_04_post_training` | 9/9 PASS |
| 05 | `month_05_moe` | 7/7 PASS |
| 06 | `month_06_systems` | 11/11 PASS |
| 07 | `month_07_synthesis` | 2/2 PASS（tiled == naive） |
| 08 | `month_08_pretrain_ablation` | 5/5 PASS；tiny 100 步 loss 4.21→0.04 |
| 09 | `month_09_data_pipeline` | 5/5 PASS |
| 10 | `month_10_ablation_round1` | 3 arms PASS（mean_ce 0.0200/0.6594/0.0031） |
| 11 | `month_11_checkpoint_analysis` | 4/4 PASS |
| 12 | `month_12_ablation_round2` | 3/3 PASS |
| 13 | `month_13_failure_attribution` | 3/3 PASS |
| 14 | `month_14_scaling` | 5/5 PASS |
| 15 | `month_15_memo_interview` | selfcheck PASS；demo 输出 memo 骨架 |
| 16 | `month_16_interview_drills` | selfcheck PASS；60 题 / 9 类（含 frontier 15 题），`--check` OK |
| 17 | `month_17_deepseek_deepdive` | selfcheck PASS；10 张卡（含 V3/V3.2/R1/V4），`--check` OK |
| 18 | `month_18_mock_interview` | selfcheck PASS；`--check` OK；示例评分 PASS |

### 小项目 p0—p5 汇总（2026-12-28，Windows CPU）

| 项目 | 结果 |
| --- | --- |
| `projects/p0_nanogpt_bridge` | selfcheck 7/7 PASS；450 步 val CE 3.41→0.39，词形 0.98；`sample.py` 输出可读；L4 overfit 3.43→0.008 |
| `projects/p1_attention_variants_gpt` | selfcheck 10/10 PASS；`mla_lab.py --check` 8 PASS；`bench.py` PASS（cached decode 1.95×，cache 4×/32×） |
| `projects/p2_post_training_tiny` | selfcheck 13/13 PASS；SFT val EM 0.850；DPO margin 0→9.31、偏好准确率 1.000；GRPO reward +0.170、EM 0.915；消融 5 配置可 4/4 |
| `projects/p3_tiny_moe` | selfcheck 11/11 PASS；bias 把 imbalance 1.181×→1.008×；val CE 0.6873；`analysis.py` 10/10 PASS |
| `projects/p4_inference_lab` | selfcheck 12/12 PASS；`bench.py` 徽章 PASS（decode 2.23×、量化误差与字节账）；prefix 省 70.8%；投机接受率 0.706；milestones 4/4 |
| `projects/p5_frontier_config_lab` | selfcheck 16/16 PASS；官方数字命中 7/7；smoke 5 arms 消融约 62 s，3/4（L4 待 memo） |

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

### Month 10 · ablation_round1
- `python selfcheck.py` → 3 arms；mean_ce 0.0200 / 0.6594 / 0.0031。

### Month 11 · checkpoint_analysis
- `python selfcheck.py` → 4/4：拐点、增长、effect/noise=127、CSV 往返。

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

### 小项目 p2 · post_training_tiny（2026-12-28）
- `python selfcheck.py` → 13/13 PASS（约 2 s 检查，进程 5–6 s）。
- SFT 400 步 → val exact-match 0.000→0.850，val CE 2.564→0.164。
- DPO 200 步 → 偏好准确率 0.500→1.000，margin 0.00→9.31，val_loss 0.6931→0.3469。
- GRPO 200 步 → 固定验证 sampled reward 0.809→0.979（+0.170），val EM 0.785→0.915；
  消融：`G=2` −0.019、`beta 0.1` +0.175、`adv_norm mean` +0.089、`clip_higher` +0.205；
  5 个配置后计分板 4/4 PASS。
- `mac` 预设（152,000 参数）在 CPU 上跑通 SFT/DPO/GRPO（val EM 0.810 / margin 14.09 / reward +0.281）。

### 小项目 p3 · tiny_moe（2026-12-28）
- `python selfcheck.py` → 11/11 PASS（约 2.5 s）。
- `train.py --preset smoke --balance none|bias|aux`（300 步，202,560 total / 137,024 active）：
  imbalance 1.181× / 1.008× / 1.079×；val CE 0.6981 / 0.6873 / 0.7364。
- `--compare-dense`：dense 136,512 参数 val CE 0.7500；MoE 0.6873。
- `python analysis.py` → 10/10 PASS：激活占比、EP all-to-all（top-8 512 MiB dispatch，
  21.47 ms @ 400 Gbps）与前沿 config 表。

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

### 小项目 p5 · frontier_config_lab（2026-12-28）
- `python selfcheck.py` → 16/16 PASS（约 4 s）；`configs.py` 20 条 / 19 必选模型 PASS。
- `python estimate.py` → 官方数字命中 7/7（DeepSeek-V2 MLA 576、Llama-3 8B/70B/405B、
  Mixtral 46.70B/12.88B、Llama-3-8B KV 128 KiB/token）；派生量以 `*` 标注。
- `python micro_ablation.py --preset smoke`（5 arms × 180 步，约 62 s）→ baseline 0.495；
  qk_norm 0.520；irope 0.503；mha 0.489；sliding 2.777（≈ ln 16）；计分板 3/4（L4 待 memo）。

## 未在本机执行的项

- Month 06 的真实 FSDP/OOM/吞吐 lab：需要 torch + GPU（或 CPU offload）。
- Month 08—15 的真实 0.05B—0.5B 预训练：需要 uint16 token 数据 + 租用 GPU；
  本机只跑 tiny 合成任务。
- Month 09 的真实 tokenizer/近重复：脚手架用 byte tokenizer + 精确去重。
- **Apple Silicon / MPS（48GB 统一内存）**：验证机为 Windows CPU-only；小项目的
  `--device mps`、`mac` 预设与 `month_08_pretrain_ablation` 的 MPS 分支只做了
  代码检查与 CPU 数值/里程碑对照（P0/P2/P3/P5 的 `mac` 预设在 CPU 上跑过配置或
  短程；P1/P4 的 `mac` 路径未跑满）。MPS 上的速度、内存与末位浮点差异以真机为准；
  所有 selfcheck 不对 wall-clock 断言，跨设备确定性结果不变。
- HTML 手册：结构/JS 语法/本地链接已检查；未做真实浏览器截图验证。

# VERIFICATION.md — 本机运行验证结果

> 缩写全称见 [`GLOSSARY.md`](GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 验证环境：Windows，`D:/Python/python.exe`（Python 3.14.6，numpy 2.4.6，
> torch 2.11.0+cu128）。全部为真实运行输出，非静态检查。
> 旧 12 个月研究材料已删除；本文件只记录 Month 01—18 主线。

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
| 16 | `month_16_interview_drills` | selfcheck PASS；45 题，`--check` OK |
| 17 | `month_17_deepseek_deepdive` | selfcheck PASS；6 张卡，`--check` OK |
| 18 | `month_18_mock_interview` | selfcheck PASS；`--check` OK；示例评分 PASS |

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
- `python drill.py --check` → OK：45 题、8 类、每类 ≥3。

### Month 17 · deepseek_deepdive
- `python quiz.py --check` → OK：6 张卡；`--layer 3 --topic MLA --answer` 正常。

### Month 18 · mock_interview
- `python mock.py --check` → OK；`--score 4 4 4 3 3` → 平均 3.6，PASS。

## 未在本机执行的项

- Month 06 的真实 FSDP/OOM/吞吐 lab：需要 torch + GPU（或 CPU offload）。
- Month 08—15 的真实 0.05B—0.5B 预训练：需要 uint16 token 数据 + 租用 GPU；
  本机只跑 tiny 合成任务。
- Month 09 的真实 tokenizer/近重复：脚手架用 byte tokenizer + 精确去重。
- HTML 手册：结构/JS 语法/本地链接已检查；未做真实浏览器截图验证。

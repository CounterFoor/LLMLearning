# 小项目轨道（projects/p0—p6）

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力；MoE = Mixture of Experts，混合专家；KV = Key-Value，键值；MPS = Metal Performance Shaders，Apple 的 GPU 计算后端）。
> 路线位置见 [`../ROADMAP_18M.md`](../ROADMAP_18M.md)；环境与全部命令见 [`../SETUP.md`](../SETUP.md)。

## 1. 为什么有这一轨

Month 03 起前沿模型内容密度很高，只读任务卡/看视频容易“名词都认识、代码落不了地”。本轨道在 Month 02—08 与 Month 14—15 之间穿插 **7 个自包含的小项目**（P0—P6，每个约 1 周；P0—P5 为 PyTorch 项目，P6 用纯 Python/NumPy 模拟训练 API 做 scaling 预算实验，不训练真实模型），把当月的概念变成一份**能训练、能采样、能测量、能拿 PASS** 的代码；同时把前沿开源模型的技术下沉到各月任务卡、`KNOWLEDGE.md` 与这些项目的对照实验里。

设计原则：

- **自包含、离线、确定性**：只用 `torch` / `numpy` / 标准库，不下载数据、不依赖其他脚手架、不 import 官方仓库；语料为内置确定性语料。
- **面向 Mac 48GB 统一内存**：默认 `--device auto`，按 `mps > cuda > cpu` 探测；全程 float32，不用 float64-on-MPS、`torch.compile`、flash-attn、triton、bitsandbytes 或 CUDA-only 算子。
- **小步快跑**：默认 `smoke` 预设在普通 CPU 上几十秒内跑完；`mac` 预设更大但仍远小于 8GB，48GB 统一内存绰绰有余。
- **正反馈**：每个项目都有 `selfcheck.py`（逐条 `[PASS]`、exit 0/1）和 `milestones.py`（L1—L4 计分板 + 下一挑战），先写预测再运行，猜对/猜错都有即时反馈。
- **边界诚实**：单 seed、tiny 模型、教学阈值；文档明确标注哪些是教学近似、哪些不能外推。

## 2. 插入顺序与一览

完整顺序：`M01 → M02 → P0 → M03 → P1 → M04 → P2 → M05 → P3 → M06 → P4 → M07 → P5 → M08 → … → M14 → P6 → M15 → … → M18`。
7 个项目各约 1 周，总工期为 72 周（18 个月 × 4 周）+ 7 个项目周 + 6 周缓冲 = **85 周**（Phase 2 week 35–67 → 2028-03-20；Phase 3 week 68–79 → 2028-06-12；缓冲 week 80–85 → 2028-07-24，约 2028-07 收尾）；不替代月份门禁。

| 位置 | 项目（目录） | 练什么 | 建议时长 | 里程碑（L1—L4） | 本机实测（Windows CPU，2026-12-28/29） |
| --- | --- | --- | --- | --- | --- |
| M02 → M03 | [`p0_nanogpt_bridge/`](p0_nanogpt_bridge/)（必修桥接） | 字符级 GPT 从零训练与采样：causal self-attention、Pre-LN、权重绑定、单 batch 过拟合 | 1 周 / 4–5 块 | L1 自检 7/7；L2 val CE ≤ 1.68（50 步）；L3 val CE ≤ 0.84 且词形可读（175 步）；L4 单 batch 过拟合或超参对照 | selfcheck 7/7（约 3 s）；450 步 val CE 3.41 → 0.39，词形 0.98，约 27 s；样本可读 |
| M03 → M04 | [`p1_attention_variants_gpt/`](p1_attention_variants_gpt/) | GQA/MQA、RoPE、QK-Norm、滑窗、cached decode 等价、简化 MLA 与 cache 记账、decode 基准 | 1 周 / 4–5 块 | L1 自检 10/10；L2 训练下降；L3 cached decode 等价与 cache 账；L4 QK-Norm/滑窗消融 | selfcheck 10/10（约 5 s）；cached decode max diff 2.4e-7；cache 4×/32×；decode 1.95× |
| M04 → M05 | [`p2_post_training_tiny/`](p2_post_training_tiny/) | SFT → DPO → GRPO + 可验证奖励；自己实现 DPO/GRPO loss；DAPO/Dr. GRPO 式消融 | 1 周 / 4–5 块 | L1 自检 13/13；L2 SFT val EM ≥ 0.70；L3 DPO 偏好准确率 ≥ 0.80 且 margin ≥ 1.0；L4 GRPO EM ≥ 0.85、reward gain ≥ 0.05 且 ≥ 2 组配置 | selfcheck 13/13；SFT EM 0.850；DPO margin 0→9.31；GRPO reward +0.170、EM 0.915 |
| M05 → M06 | [`p3_tiny_moe/`](p3_tiny_moe/) | tiny MoE-GPT：top-k 路由、共享专家、aux loss vs aux-loss-free bias、利用率/熵/不均衡诊断、前沿 config 表与 EP all-to-all 估算 | 1 周 / 4–5 块 | L1 自检 11/11；L2 训练；L3 none/aux/bias 对照（imbalance 与 val CE）；L4 前沿表与 all-to-all 10 项检查 | selfcheck 11/11；none 1.181× → bias 1.008×；val CE 0.6873；analysis 10/10 |
| M06 → M07 | [`p4_inference_lab/`](p4_inference_lab/) | int8/int4/6-bit KV 量化与 4-code→3-byte 打包、投机解码（贪心等价 + 拒绝采样）、前缀/Paged cache 模拟、prefill/decode bench | 1 周（可与 M06 复盘周合并） | L1 自检 12/12；L2 量化误差与字节账；L3 投机解码等价/分布保持/接受率；L4 bench 徽章 + prefix 数字 | selfcheck 12/12；prefix 省 70.8%；paged 碎片 18.8% vs 69.5%；投机接受率 0.706；decode 2.23× |
| M07 → M08 | [`p5_frontier_config_lab/`](p5_frontier_config_lab/) | 前沿 config 表（20 条）与解析估算（参数/激活/KV/FLOPs/MoE）；微型 GPT 消融（QK-Norm、iRoPE、GQA/MHA、滑窗） | 1 周 / 3–4 块 | L1 自检 16/16；L2 官方数字命中 7/7；L3 smoke 5 arms 消融；L4 选型 memo / 全量 7 arms | selfcheck 16/16；官方命中 7/7；smoke 消融 3/4（L4 待 memo） |
| M14 → M15 | [`p6_scaling_budget_lab/`](p6_scaling_budget_lab/) | Scaling 预算实验：模拟训练 API（Chinchilla IsoFLOPs、query 预算），在有限 query 预算内设计实验、拟合 IsoFLOPs 前沿并分配训练预算 | 1 周 / 3–5 块（每块 2h） | L1 自检通过；L2 query 预算内完成 IsoFLOPs 扫描；L3 预测并检验预算最优分配（含偏差判定）；L4 预算分配 memo 与复盘 | selfcheck 17/17（约 6 s）；efficient demo 4/4：24 次查询 11.625/24 单位（48.4%），R²=0.99990、RMSE=0.00215，gap +0.00236、pred_err 0.00502 |

每个项目目录下都有：

- `TASK.md`：10 节任务卡（元信息、能力目标、分关安排、交付物、脚手架与命令、里程碑、门禁、失败模式、前沿模型连接、与前后月关系）。
- `KNOWLEDGE.md`：该主题的系统讲义（原理 → 公式/形状 → 代码落点 → 常见错误 → 自检）。
- `README.md`：快速开始、文件表、命令、本机实测数字、Mac 说明、练习与限制。
- 可直接运行的代码与 `selfcheck.py` / `milestones.py`（P0 另有 `sample.py`、`closed_book.py`、`bpe_lab.py`、`challenge.py`；P1 另有 `bench.py`、`mla_lab.py`、`closed_book.py`、`challenge.py`；P2 另有 `losses.py`、`tiny_lm.py`、`closed_book.py`、`rl_variants.py`；P3 另有 `analysis.py`；P4 另有 `quant.py`、`speculative.py`、`prefix_cache.py`、`bench.py`；P5 另有 `configs.py`、`estimate.py`、`micro_gpt.py`、`micro_ablation.py`；P6 另有 `api_sim.py`、`scaling_fit.py`、`example_strategy.py`、`lab.py`）。
- P0—P6 各有 `QUESTIONS.md` + `WRITEUP_RUBRIC.md`（纸面题与评分细则）；闭卷/榜单等 CS336 借鉴机制见下文第 6 节。

## 3. 统一命令速查（仓库根目录执行）

```bash
# P0 · nanoGPT 桥接（Month 02 → 03）
python learning_env/projects/p0_nanogpt_bridge/selfcheck.py
python learning_env/projects/p0_nanogpt_bridge/train.py
python learning_env/projects/p0_nanogpt_bridge/sample.py --prompt "the " --max_new_tokens 100
python learning_env/projects/p0_nanogpt_bridge/closed_book.py --init
python learning_env/projects/p0_nanogpt_bridge/closed_book.py --check
python learning_env/projects/p0_nanogpt_bridge/bpe_lab.py --init
python learning_env/projects/p0_nanogpt_bridge/bpe_lab.py --check
python learning_env/projects/p0_nanogpt_bridge/challenge.py

# P1 · 注意力变体 GPT（Month 03 → 04）
python learning_env/projects/p1_attention_variants_gpt/selfcheck.py
python learning_env/projects/p1_attention_variants_gpt/mla_lab.py --check
python learning_env/projects/p1_attention_variants_gpt/train.py --preset smoke --steps 200
python learning_env/projects/p1_attention_variants_gpt/bench.py
python learning_env/projects/p1_attention_variants_gpt/closed_book.py --init
python learning_env/projects/p1_attention_variants_gpt/closed_book.py --check
python learning_env/projects/p1_attention_variants_gpt/challenge.py

# P2 · 小模型后训练（Month 04 → 05）
python learning_env/projects/p2_post_training_tiny/selfcheck.py
python learning_env/projects/p2_post_training_tiny/train.py --stage sft
python learning_env/projects/p2_post_training_tiny/train.py --stage dpo
python learning_env/projects/p2_post_training_tiny/train.py --stage grpo
python learning_env/projects/p2_post_training_tiny/milestones.py
python learning_env/projects/p2_post_training_tiny/closed_book.py --init
python learning_env/projects/p2_post_training_tiny/closed_book.py --check
python learning_env/projects/p2_post_training_tiny/rl_variants.py --check
python learning_env/projects/p2_post_training_tiny/rl_variants.py --demo
python learning_env/projects/p2_post_training_tiny/challenge.py

# P3 · 微型 MoE-GPT（Month 05 → 06）
python learning_env/projects/p3_tiny_moe/selfcheck.py
python learning_env/projects/p3_tiny_moe/train.py --preset smoke --balance none
python learning_env/projects/p3_tiny_moe/train.py --preset smoke --balance bias
python learning_env/projects/p3_tiny_moe/train.py --preset smoke --balance aux
python learning_env/projects/p3_tiny_moe/analysis.py

# P4 · 推理加速实验室（Month 06 → 07）
python learning_env/projects/p4_inference_lab/selfcheck.py
python learning_env/projects/p4_inference_lab/bench.py
python learning_env/projects/p4_inference_lab/prefix_cache.py --demo
python learning_env/projects/p4_inference_lab/speculative.py
python learning_env/projects/p4_inference_lab/milestones.py

# P5 · 前沿 config 对照与微型消融（Month 07 → 08）
python learning_env/projects/p5_frontier_config_lab/selfcheck.py
python learning_env/projects/p5_frontier_config_lab/estimate.py
python learning_env/projects/p5_frontier_config_lab/micro_ablation.py --preset smoke
python learning_env/projects/p5_frontier_config_lab/milestones.py

# P6 · Scaling 预算实验（Month 14 → 15）
python learning_env/projects/p6_scaling_budget_lab/selfcheck.py
python learning_env/projects/p6_scaling_budget_lab/milestones.py
```

在 Mac 上把 `python` 换成 `python3`；也可先 `cd` 进对应项目再用短命令。P6 的其他 CLI 命令（模拟训练 API、query 预算实验等）见其项目 `README.md`；各项目的 `mac` 预设命令见其 `README.md`。

## 4. 设备、Mac 48GB 与内存

- **自动设备**：所有项目的设备 helper 均按 `mps > cuda > cpu` 顺序探测；`--device auto|mps|cuda|cpu` 可覆盖。`selfcheck.py` 不断言 wall-clock，只检查确定性结果（形状、误差、等价性、字节数、里程碑逻辑）。
- **float32 全程**：不使用 float64（MPS 不支持）；随机数在 CPU `torch.Generator` 上生成后搬到设备，保证跨设备同 seed 逻辑一致。
- **不需要**：flash-attn、triton、bitsandbytes、`torch.compile`、CUDA-only API、任何下载或 API key。
- **48GB 统一内存足够**：最大的 `mac` 预设约 10.7M 参数（P0，float32 权重约 43 MB）与 2.6M 参数（P3）；其余项目 `mac` 预设也在千万参数以下。权重 + 优化器状态 + 激活 + KV cache 合计远小于 8GB。
- **兜底**：若某个 torch 版本上个别算子缺 MPS kernel，先 `--device cpu` 对照，或设置 `PYTORCH_ENABLE_MPS_FALLBACK=1`。`torch.load` 一律 `map_location="cpu"` 后再 `.to(device)`。
- **验证边界**：本仓库验证机为 Windows CPU-only；MPS/CUDA 分支只做代码检查与 `--device cpu` 对照，未在 Apple Silicon 真机跑满步数；速度/内存以真机为准，详见 [`../VERIFICATION.md`](../VERIFICATION.md)。

## 5. 正反馈机制（L1—L4）

| 级别 | 含义 | 你怎么看到它 |
| --- | --- | --- |
| L1 | 自检通过 | `selfcheck.py` 每项打印 `[PASS] ...`，最后 `All checks PASS`、exit 0 |
| L2 | 训练/指标达标 | `train.py` 跑完打印 `Milestone scoreboard` 与下一挑战；阈值是明确标注的教学阈值 |
| L3 | 预测/实验命中 | 如 P1 cached decode 等价、P4 量化误差/分布保持、P5 官方数字命中 |
| L4 | 挑战/消融/复盘 | 如 P0 单 batch 过拟合、P2 第二组 GRPO 配置、P5 选型 memo；写入 `workspace/projects/pX_.../` |

- 计分板可随时重放：`python learning_env/projects/pX_.../milestones.py`。
- 交付物落 `workspace/projects/pX_.../`（复盘、消融表、memo 等）；项目自身 `artifacts/` 是运行产物，已被 `.gitignore` 忽略。
- 阈值只在 `smoke` 预设 + seed=0 上校准；换 preset/seed 后数值会变，FAIL 先看自己的曲线与基线，不要把它当“实现错了”。
- **附加徽章**：P0—P2 的闭卷重建（`closed_book.py`）、P0/P1 的预算受限榜单挑战（`challenge.py`）、P0 的字节级 BPE（`bpe_lab.py`）与 P2 的 RL 变体（`rl_variants.py`），以及 P0—P6 各自的 `QUESTIONS.md` + `WRITEUP_RUBRIC.md` 是 L1—L4 之外的附加项，不替代、也不降低 L1—L4 里程碑要求。

## 6. 借鉴 Stanford CS336 2026 的增强（闭卷 / 榜单 / BPE / 数据实验室 / 评测审计 / 纸面题）

> 参考 Stanford CS336 Spring 2026（[官方站点](https://cs336.stanford.edu/)）的作业与评测形态，结合本机 Mac 48GB 统一内存与离线约束选择性借鉴；完整 Triton/DDP/FSDP 实现、完整 Common Crawl 管线与 1B 模型 RL 未照搬。

- **闭卷重建（closed-book）**：P0/P1/P2 的 `closed_book.py --init/--check`。`--init` 把待填实现骨架写到 `workspace/projects/pX_.../`（具体子目录以各项目 README 为准），自己写完后用 `--check` 做接口/行为自检并做 AST 检查：用户实现中禁止直接调用 `torch.nn`、`torch.nn.functional`、`torch.optim`。通过后记一枚额外 closed-book 徽章，L1—L4 里程碑仍按原标准判定。
- **学习规则**：**关闭 AI 自动补全，先闭卷写再看参考实现**。建议流程：`--init` → `--check` 看缺什么 → 卡住先记录问题 → 再看参考实现对照 → 重跑 `--check`。
- **字节级 BPE**：P0 的 `bpe_lab.py --init/--check` 从零实现 byte-level BPE（训练与编解码）。
- **预算受限榜单挑战**：P0/P1 的 `challenge.py` 在固定预算/步数上限内冲榜，结果与复盘写入 `workspace/projects/pX_.../`。
- **RL 变体**：P2 的 `rl_variants.py --check/--demo` 覆盖 Dr. GRPO、RFT、MaxRL、off-policy 重要性加权/裁剪、GSPO。
- **纸面题**：P0—P6 的 `QUESTIONS.md` + `WRITEUP_RUBRIC.md`；Month 06 的 `learning_env/scaffold/month_06_systems/WRITTEN_QUESTIONS.md` + `WRITTEN_RUBRIC.md`（A2 风格的离线纸面题）。
- **数据实验室（A4-lite）**：Month 09 的 `learning_env/scaffold/month_09_data_pipeline/data_lab.py --check/--demo`：合成 HTML→text、语言识别、PII、有害内容、Gopher 过滤、质量分类器、精确去重、MinHash+LSH、下游 tiny-LM val loss（raw vs filtered）与污染检查。
- **评测审计**：Month 11 的 `learning_env/scaffold/month_11_checkpoint_analysis/eval_audit.py --check/--demo` 与 `EVAL_CHECKLIST.md`：固定评测集、领域切片、污染、pass@k、grader 一致性、seed 方差/CI；Month 08 的评估口径链接到该清单。
- **验证口径**：实测数字见各项目/脚手架 README 与 [`../VERIFICATION.md`](../VERIFICATION.md)；P6 与上述新增命令已于 2026-12-29 在本机（Windows CPU）复验，汇总记录见 `VERIFICATION.md`。

## 7. 前沿内容如何下沉

- Month 02—18 的任务卡、`scaffold/month_XX_.../KNOWLEDGE.md` 与 `README.md` 已补充 `## 前沿模型连接`（GQA/MQA、MLA、RoPE 扩展、DSA、iRoPE、attention sinks、aux-loss-free、DAPO/Dr. GRPO、PagedAttention、PD 分离等），数字以 [`../SOURCES.md`](../SOURCES.md) 为准。
- Month 16 题库扩到 60 题 / 9 类（新增 `frontier` 类 15 题）；Month 17 追问卡扩到 10 张（新增 DeepSeek-V3、V3.2/DSA、R1/RLVR、V4）。
- 小项目里的对照实验直接用到这些技术：P1（GQA/RoPE/QK-Norm/滑窗/MLA）、P2（DPO/GRPO/RLVR/DAPO/Dr. GRPO，另有 `rl_variants.py` 覆盖 RFT/MaxRL/off-policy/GSPO）、P3（aux vs aux-loss-free、共享专家、EP all-to-all）、P4（KV 量化、投机解码、prefix/Paged cache、PD 相关指标）、P5（前沿 config 估算与 iRoPE/QK-Norm 微型消融）、P6（Chinchilla IsoFLOPs 与 query 预算下的 scaling 预算分配）。
- 借鉴 CS336 的数据/评测环节下沉到 Month 06（纸面题）、Month 09（`data_lab.py` 数据实验室）与 Month 11（`eval_audit.py` + `EVAL_CHECKLIST.md` 评测审计），详见第 6 节。

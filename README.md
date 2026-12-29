# LLM 学习工作区（18 个月 · Month 01—18）

> 目标来源：[`DS_jd_target.md`](DS_jd_target.md)（原始 18 个月岗位目标，保留原名）
> 执行路线：[`learning_env/ROADMAP_18M.md`](learning_env/ROADMAP_18M.md)
> 知识原理手册：[`llm_knowledge_map.html`](llm_knowledge_map.html)（单文件，浏览器打开）
> 项目问答：[`learning_env/FAQ.md`](learning_env/FAQ.md)（模板、命名、路线）
> 缩写与术语：[`learning_env/GLOSSARY.md`](learning_env/GLOSSARY.md)（英文全称、中文含义、一句话解释）

## 怎么开始

1. 从 `learning_env/monthly_tasks/month_01_backprop.md` 开始；Month 02 之后先做小项目 **P0（nanoGPT 桥接）** 再进 Month 03。完整顺序：`M01 → M02 → P0 → M03 → P1 → M04 → P2 → M05 → P3 → M06 → P4 → M07 → P5 → M08 → … → M14 → P6 → M15 → … → M18`，详见 [`learning_env/projects/README.md`](learning_env/projects/README.md)。
2. 每月的代码/记录/预测/复盘都放到 `workspace/month_XX/`；小项目产出放 `workspace/projects/pX_.../`。
3. 每月先读任务卡的“能力目标/门禁”，再跑对应 `scaffold/month_XX_.../` 的 `selfcheck.py`；小项目同样先跑 `selfcheck.py`，再看 `milestones.py` 计分板。
4. 环境与全部命令见 `learning_env/SETUP.md`；原理查 `llm_knowledge_map.html`。
5. 小项目 P0—P6 在普通 CPU 或 Apple Silicon（MPS，48GB 统一内存足够）上默认预设即可跑通（P6 用模拟训练 API，不训练真实模型）；Month 08—15 的真实预训练需要 GPU，先用 tiny 配置跑通管线。

## 记录约定（全项目通用）

所有月份共用同一条“预测 → 观察 → 判定”原则：**先写下可证伪的预测，再做实验，最后判断自己错在哪**。记录不是实验日志的重复，而是训练判断力的载体。

### 一个实验，多个观测对象

一次训练/实验可以有多条记录；每条 entry 对应一个**可观察量**（loss 曲线、`|dW2|` vs `|dW1|`、消融后的 MSE、专家利用率……），不是不同数据集，也不是重复实验。

### 字段怎么填

| 字段 | 含义 | 示例 |
| --- | --- | --- |
| 观测对象 / id | 这条记录在看什么 | `m1-loss-curve`：loss 曲线形状 |
| 预测 / expected | 可证伪的预测 | "前 20% 步快速下降，然后平台" |
| 理由 / reason | 为什么这么预测 | "两类点几乎可分，早期梯度大" |
| 方向 / direction | 趋势、大小关系、形状 | "单调下降"；"早期 \|dW2\| > \|dW1\|，差距缩小" |
| 实际 / observed | 实验后这个观测量的**事实**（数字/形状） | "0.679 → 0.081（step 10）→ 0.0435（step 3000）" |
| 偏差 / deviation | 预测 vs 实际的判定 | `基本吻合` / `偏乐观` / `偏悲观` / `方向错误` / `模糊不可判` |
| 结论 / verdict | 机制假设是否成立（Month 02 等） | `成立` / `不成立` / `部分成立` |

### 偏差五档

| 取值 | 含义 |
| --- | --- |
| `基本吻合` | 方向/量级与预测一致，偏差在噪声内 |
| `偏乐观` | 实际比预期更差/更慢/更高 |
| `偏悲观` | 实际比预期更好/更快/更低 |
| `方向错误` | 趋势或大小关系反了 |
| `模糊不可判` | 预测太模糊/数据不足/噪声太大，无法判定（这条本身要重写） |

简洁写法（等价于 JSON）：

```text
观测：loss 曲线
预测：前 20% 步快速下降，然后平台；理由：两类点几乎可分
实际：0.679 → 0.081（step 10）→ 0.0435（step 3000）
判定：偏悲观——实际比预期降得快得多
```

### 记录文件在哪里

| 文件 | 用途 |
| --- | --- |
| `scaffold/month_01_backprop_numpy/artifacts/predictions.json` | Month 01 的 loss/梯度预测记录 |
| `scaffold/month_02_transformer_mha/artifacts/ablation_hypotheses.json` | Month 02 的三个消融机制假设 |
| `templates/predictions_log.md` | 跨月预测档案（人工可读） |
| `templates/mechanism_hypothesis.md` | 单次消融/干预的机制假设 |
| `templates/experiment_design.md` | Month 08—15 的竞争假设与判别判据 |
| `templates/claim_evidence_table.md` | Month 15 的 claim—证据对齐 |
| `templates/weekly_deep_block.md` | 每周深度块记录 |
| `templates/question_list.md` | 重要问题清单（追加式演化） |
| `scaffold/month_13_failure_attribution/artifacts/failure_log.jsonl` | 失败归因记录 |

Month 10/11 的 `ablation_results.json`、checkpoint 评估 CSV 是 `observed` 的数据源；预测仍写在 `predictions_log.md` 或实验设计单里。

JSON 只是存储格式；如果只想快速记录，用上面的四行文本或 `predictions_log.md` 表格即可，字段含义完全一致。

**项目级问答**（命名、路线、模板设计）记到 [`learning_env/FAQ.md`](learning_env/FAQ.md)；**某个月任务里的具体问题**记到对应 `scaffold/month_XX_.../QA.md`（只有实际提问才创建）；**实验层面的预测**仍写 `predictions_log.md` 或对应 scaffold 的记录文件。三者不要混。

**每个月的知识详解**见该月 scaffold 下的 `KNOWLEDGE.md`（各月 README 顶部有引用）：它是系统讲解，QA 记录实际提问，二者互补。

**缩写约定**：正文首次出现关键缩写时写成 `缩写（English Full Name，中文）`；完整对照见 [`learning_env/GLOSSARY.md`](learning_env/GLOSSARY.md)。

## 工作区地图

```
LLMLearning/
├── DS_jd_target.md            # 原始 18 个月目标（保留原名）
├── llm_knowledge_map.html     # ★ 0→1 知识原理手册（单文件 HTML）
├── learning_env/              # ★ 学习环境（先读 SETUP.md）
│   ├── SETUP.md               # 环境指南 + 全部脚手架命令
│   ├── ROADMAP_18M.md         # ★ 18 个月路线：门禁、算力、资产映射
│   ├── SOURCES.md             # 事实核查与参考来源（2025–2026）
│   ├── FAQ.md                 # 项目级问答（模板/命名/路线）
│   ├── DECISIONS.md           # 设计决策 + 工具查证 + 调参教训
│   ├── VERIFICATION.md        # 全部脚手架本机验证结果
│   ├── requirements.txt       # 按月分组依赖
│   ├── monthly_tasks/         # ★ month_01…month_18 任务卡（18 张）
│   ├── scaffold/              # ★ month_01…month_18 脚手架（18 个）
│   ├── projects/              # ★ 7 个练手小项目 p0—p6（穿插在 Month 02—08 与 14—15 之间）
│   ├── templates/             # 7 类落盘模板
└── workspace/                 # ★ 你的产出（month_01..month_18 + projects + global）
```

## 18 个脚手架一览

| 月份 | 脚手架 | 覆盖 | 状态 |
| --- | --- | --- | --- |
| 01 | `month_01_backprop_numpy` | 两层网络、梯度检查、训练循环 | selfcheck PASS |
| 02 | `month_02_transformer_mha` | MHA forward/对齐 + backward 数值梯度 + 三类消融 | selfcheck PASS |
| 03 | `month_03_attention_variants` | MQA/GQA/MLA forward、RoPE、KV cache | 8/8 PASS |
| 04 | `month_04_post_training` | DPO/GRPO/PPO loss、bandit demo | 9/9 PASS |
| 05 | `month_05_moe` | top-k 路由、aux loss、aux-loss-free、all-to-all | 7/7 PASS |
| 06 | `month_06_systems` | 显存/FLOPs/并行 planner + NumPy 模拟 + 纸面题（`WRITTEN_QUESTIONS.md` / `WRITTEN_RUBRIC.md`） | 11/11 PASS |
| 07 | `month_07_synthesis` | FlashAttention tiled/online softmax + 提案模板 | selfcheck PASS |
| 08 | `month_08_pretrain_ablation` | PyTorch 小模型预训练/评估骨架（评估口径链接 Month 11 `EVAL_CHECKLIST.md`） | 5/5 PASS |
| 09 | `month_09_data_pipeline` | 去重/哈希划分/配比/packing/污染检查 + `data_lab.py --check/--demo`（A4-lite：HTML→text、语言识别、PII、有害内容、Gopher 过滤、质量分类器、精确去重、MinHash+LSH、下游 tiny-LM val loss raw vs filtered） | 5/5 PASS |
| 10 | `month_10_ablation_round1` | 受控消融运行器（调用 Month 08） | 3 arms PASS |
| 11 | `month_11_checkpoint_analysis` | checkpoint 轨迹/拐点/seed 噪声 + `eval_audit.py --check/--demo` + `EVAL_CHECKLIST.md`（固定评测集、领域切片、污染、pass@k、grader 一致性、seed 方差/CI） | 4/4 PASS |
| 12 | `month_12_ablation_round2` | 公平对照审计器 | 3/3 PASS |
| 13 | `month_13_failure_attribution` | 失败日志/分类/汇总 | 3/3 PASS |
| 14 | `month_14_scaling` | 幂律拟合 + 10× 外推 | 5/5 PASS |
| 15 | `month_15_memo_interview` | memo 骨架 + 20 个追问 | selfcheck PASS |
| 16 | `month_16_interview_drills` | 60 题题库（9 类，含 15 道前沿题）+ drill + 4h mock 模板 | 60/60 PASS |
| 17 | `month_17_deepseek_deepdive` | DeepSeek 10 个设计点三层追问 | 10 卡 PASS |
| 18 | `month_18_mock_interview` | 4h 模拟流程 + 五维评分 | selfcheck PASS |

## 小项目轨道一览（7 个，穿插在 Month 02—08 与 Month 14—15 之间）

每个小项目约 1 周，**离线、确定性、无需下载**，只依赖 `torch` / `numpy` / 标准库；默认自动选设备 `mps > cuda > cpu`，float32，默认 `smoke` 预设 CPU 几十秒内跑完，`mac` 预设面向 48GB 统一内存的 Apple Silicon。每个项目都有正向反馈的里程碑计分板（L1 自检 → L2 指标 → L3 预测/实验命中 → L4 挑战/消融）；P0—P2 另有闭卷重建、P0/P1 另有榜单挑战、P0—P6 各有纸面题等 CS336 风格附加徽章，不替代 L1—L4，详见 [`learning_env/projects/README.md`](learning_env/projects/README.md) 与下文“借鉴 CS336 2026 的增强”。

| 位置 | 项目 | 练什么 | 关键交付 |
| --- | --- | --- | --- |
| M02 → M03 | [`p0_nanogpt_bridge`](learning_env/projects/p0_nanogpt_bridge/)（必修） | 用自己的字符级 GPT 走通训练/采样全流程（MHA、Pre-LN、权重绑定） | `selfcheck.py` 7/7；450 步 val CE 3.41 → 0.39；样本可读 |
| M03 → M04 | [`p1_attention_variants_gpt`](learning_env/projects/p1_attention_variants_gpt/) | GQA/MQA、RoPE、QK-Norm、滑窗、cached decode 等价、简化 MLA | `selfcheck.py` 10/10；cache 账 4×/32×；cached decode 1.95× |
| M04 → M05 | [`p2_post_training_tiny`](learning_env/projects/p2_post_training_tiny/) | SFT → DPO → GRPO/规则奖励，自己实现 DPO/GRPO loss | `selfcheck.py` 13/13；DPO margin 0→9.31；GRPO reward +0.17 |
| M05 → M06 | [`p3_tiny_moe`](learning_env/projects/p3_tiny_moe/) | tiny MoE-GPT：top-k 路由、共享专家、aux vs aux-loss-free、利用率诊断 | `selfcheck.py` 11/11；imbalance 1.181× → 1.008×；前沿表 10/10 |
| M06 → M07 | [`p4_inference_lab`](learning_env/projects/p4_inference_lab/) | int8/int4/6-bit KV 量化与打包、投机解码、前缀/Paged cache、prefill/decode bench | `selfcheck.py` 12/12；prefix 省 70.8%；投机接受率 0.706 |
| M07 → M08 | [`p5_frontier_config_lab`](learning_env/projects/p5_frontier_config_lab/) | 前沿模型 config 估算（参数/激活/KV/FLOPs/MoE）+ 微型消融 | `selfcheck.py` 16/16；官方数字命中 7/7；5 arms 消融 |
| M14 → M15 | [`p6_scaling_budget_lab`](learning_env/projects/p6_scaling_budget_lab/) | Scaling 预算实验：模拟训练 API（Chinchilla IsoFLOPs、query 预算），在有限 query 预算内做实验设计与预算分配 | `selfcheck.py` 17/17；efficient demo 4/4：24 次查询 11.625/24 单位（48.4%），R²=0.99990，gap +0.00236、pred_err 0.00502 |

## 18 个月路线（一页版）

| 阶段 | 月份 | 内容 | 出口 |
| --- | --- | --- | --- |
| Phase 1 | 01—07（+P0—P5） | 反向传播 → Transformer/MHA → 注意力变体 → 后训练 → MoE → 分布式 → 综合/提案；每两月之间穿插 1 个小项目 | Month 07：4h 模拟，每项 ≥3/5 |
| Phase 2 | 08—15（+P6） | 立项/baseline → 数据管线 → 第一轮消融 → checkpoint → 第二轮 → 失败归因 → scaling → 预算实验 → memo | Month 15：3 组消融 + memo + 追问 |
| Phase 3 | 16—18 | 限时题库 → 项目追问/DeepSeek 专项 → 全真模拟/投递 | Month 18：4h 模拟 ≥3.5/5 |

7 个小项目各约 1 周，总工期为 72 周（18 个月 × 4 周）+ 7 个项目周 + 6 周缓冲 = **85 周**（Phase 2 week 35–67 → 2028-03-20；Phase 3 week 68–79 → 2028-06-12；缓冲 week 80–85 → 2028-07-24，约 2028-07 收尾）；详细周表、门禁、算力预算、旧资产映射见
[`learning_env/ROADMAP_18M.md`](learning_env/ROADMAP_18M.md)。

## 借鉴 CS336 2026 的增强（闭卷/榜单/BPE/数据实验室/评测审计/纸面题）

> 参考 Stanford CS336 Spring 2026（[官方站点](https://cs336.stanford.edu/)）的作业形态，结合本机 Mac 48GB 统一内存与离线约束选择性借鉴；完整 Triton/DDP/FSDP 实现、完整 Common Crawl 管线与 1B 模型 RL 未照搬。

- **闭卷重建（closed-book）**：P0/P1/P2 的 `closed_book.py --init/--check` 先用 `--init` 在工作区 `workspace/projects/pX_.../` 生成待填骨架，写完后 `--check` 做自检与 AST 检查（用户实现中禁止直接调用 `torch.nn` / `torch.nn.functional` / `torch.optim`）；通过后获得额外 closed-book 徽章，不替代 L1—L4 里程碑。
- **预算受限榜单挑战**：P0/P1 的 `challenge.py` 在固定预算/步数上限内冲榜（P0 训练 val CE、P1 训练 val CE 或 decode 加速比），记录落到 `workspace/projects/pX_.../`。
- **字节级 BPE**：P0 的 `bpe_lab.py --init/--check` 从零实现 byte-level BPE。
- **RL 变体**：P2 的 `rl_variants.py --check/--demo` 覆盖 Dr. GRPO、RFT、MaxRL、off-policy 重要性加权/裁剪、GSPO。
- **数据实验室（A4-lite）**：Month 09 的 `scaffold/month_09_data_pipeline/data_lab.py --check/--demo`：合成 HTML→text、语言识别、PII、有害内容、Gopher 过滤、质量分类器、精确去重、MinHash+LSH、下游 tiny-LM val loss（raw vs filtered）与污染检查。
- **评测审计**：Month 11 的 `scaffold/month_11_checkpoint_analysis/eval_audit.py --check/--demo` 与 `EVAL_CHECKLIST.md`：固定评测集、领域切片、污染、pass@k、grader 一致性、seed 方差/CI；Month 08 的评估口径链接到该清单。
- **纸面题**：P0—P6 的 `QUESTIONS.md` + `WRITEUP_RUBRIC.md`，以及 Month 06 的 `WRITTEN_QUESTIONS.md` + `WRITTEN_RUBRIC.md`（A2 风格的离线纸面题）。
- **学习规则**：关闭 AI 自动补全，先闭卷写再看参考实现。实测数字见各项目/脚手架 README 与 [`learning_env/VERIFICATION.md`](learning_env/VERIFICATION.md)。

## 怎么用知识手册

`llm_knowledge_map.html` 是 0→1 的原理教材，不是任务清单。14 个阶段：

0. 神经网络与反向传播（Month 01）
1. Transformer 与自注意力（Month 02）
2. 注意力变体与位置编码（Month 03）
3. 训练目标、优化与稳定性
4. 后训练与强化学习（Month 04）
5. MoE 与稀疏模型（Month 05）
6. 分布式训练与显存估算（Month 06）
7. 高效训练与推理系统
8. 预训练研究闭环（Month 08—15）
9. 评估、可复现性与工程
10. 前沿横向扩展
11. 面试形态化（Month 16—18）
12. 公式与数字速查
13. 参考来源与延伸阅读

每页含“为什么需要 → 原理 → 公式/形状 → 例子 → 常见错误 → 自检”。顶部按钮切换
阶段，左右方向键也能翻页；支持明暗主题。

## 规则备忘

- **产出只落 `workspace/`**；`learning_env/` 是环境与脚手架。
- **任务卡/路线里的“通过线”是硬门禁**：不过不进入下月新主题。
- **命名统一**：任务卡 `month_XX_能力.md`；脚手架 `month_XX_能力/`；不再使用
  `jd_` 前缀。旧 12 个月材料已删除。
- **事实核查**：`SOURCES.md` 区分“已核实”与“推断/待核实”；具体模型配置、
  论文数字、工具版本以官方来源为准。
- **环境**：Month 01—03 零安装可跑；小项目 P0—P5 需要 `torch`（CPU 即可，Apple Silicon 自动走 MPS），P6 与 Month 09/11 新增脚本只需 Python/NumPy；Month 06 的 FSDP/OOM lab 需要 torch + GPU；Month 08—15 真实训练需要 GPU。
- **闭卷优先**：关闭 AI 自动补全，先闭卷写再看参考实现；P0—P2 的闭卷徽章、P0/P1 的榜单挑战与 P0—P6 的纸面题是 L1—L4 之外的附加项，不替代里程碑。
- **小项目落盘**：`workspace/projects/pX_.../`；项目内的 `artifacts/` 是运行产物，不提交。

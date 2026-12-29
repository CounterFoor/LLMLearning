# 项目问答（FAQ）

> 缩写全称见 [`GLOSSARY.md`](GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 这里放**项目级**问题（命名、路线、模板设计、工程约定）。
> 每个 month 任务里的具体问题，记在对应 `scaffold/month_XX_.../QA.md`（有提问才建）。

## 分月问答

只有**实际问过问题**的月份才建 QA 文件，不预建空模板：

- Month 01 → [`scaffold/month_01_backprop_numpy/QA.md`](scaffold/month_01_backprop_numpy/QA.md)
- Month 02 → [`scaffold/month_02_transformer_mha/QA.md`](scaffold/month_02_transformer_mha/QA.md)
- Month 03 → [`scaffold/month_03_attention_variants/QA.md`](scaffold/month_03_attention_variants/QA.md)

之后某月出现问题时，再在对应 `scaffold/month_XX_.../QA.md` 追加；没有提问就不建文件。

## 记录与模板

### Q1. 为什么记录用 JSON，不直接用更通俗的 Markdown？

JSON 方便脚本读取和跨月汇总；但**不是唯一写法**。人工记录用
`templates/predictions_log.md` 的表格或四行文本即可，字段含义完全一致。

### Q2. 模板/脚手架命名规则是什么？

- 任务卡：`monthly_tasks/month_XX_能力.md`
- 脚手架：`scaffold/month_XX_能力/`
- 不使用 `jd_` 前缀；Month 01—18 一一对应。

### Q3. 为什么删除了旧 12 个月材料和 `assessments/`？

当前主线是 18 个月岗位路线；旧材料不再被引用，保留会造成命名/入口混乱。
关键内容（NumPy 分布式模拟等）已并入 `month_06_systems/simulations/`。

## 路线与工程

### Q4. 为什么从 12 个月改成 18 个月？

原 12 个月偏“研究能力培养”（机制诊断、论文闭环）；目标岗位要求补
MLA/GQA/RoPE、DPO/GRPO、MoE、分布式/FP8、限时面试与真实消融闭环。
18 个月路线见 `ROADMAP_18M.md`。

### Q5. 真实训练需要什么？

- Month 06 的 FSDP/OOM/吞吐：需要 GPU（或 CPU offload）。
- Month 08—15 的真实预训练：uint16 token 数据 + 租用 GPU；tiny 配置只验证管线。
- 算力估算见 `ROADMAP_18M.md` §5；0.1B/20B tokens 十 run 约 80–110 H100 GPUh。

### Q6. HTML 手册怎么用？

`../llm_knowledge_map.html` 是单文件 0→1 原理教材，14 个 stage；顶部按钮/方向键
切换。每页含“为什么需要 → 原理 → 公式/形状 → 例子 → 常见错误 → 自检”。
Stage 13 有 Month 01—18 的任务卡/脚手架索引。

## 追加规则

- 月内具体问题：追加到 `scaffold/month_XX_.../QA.md`（没有就新建）。
- 跨月/项目级问题：追加到本文件，并在对应月 QA 里留链接。
- 实验预测：写 `templates/predictions_log.md`，不要和项目 FAQ 混。

### Q7. 不同模型的训练种子一致吗？开源模型会公开训练种子吗？

- **“训练种子”不是单个数字**：至少有初始化 seed、数据采样/打乱 seed、dropout seed（LLM 常为 0）、RL rollout seed、评估采样 seed。不同模型/不同 run 通常各自不同；同一次训练的多个 checkpoint 共享同一条 RNG 轨迹。
- **开源权重 ≠ 开源训练**：多数模型只发布权重和论文/模型卡，不公开训练 seed；少数 fully open recipe（如 Pythia、OLMo 一类）会发布代码、配置、数据顺序，seed 可能在配置里。
- **即使公开 seed 也很难逐位复现**：GPU kernel 非确定性、NCCL/通信、数据版本、框架版本都会造成差异；严格确定性通常要以性能为代价。
- **实践**：小规模消融要跑 2–3 个 seed 估计方差；大规模预训练因成本通常只跑一个 seed。复现实验时记录 seed、数据采样 seed、配置哈希，比只记一个 `seed=42` 有用。

### Q8. Prefill 和 decode 各自做什么？PD 分离是 token 级串行吗？

- 请求带进来的是一整段 prompt（可能几十到几万 token），不是 1 个 token；tokenizer 后得到 token ids。
- **Prefill**：所有 prompt token 并行做 Q/K/V、causal self-attention（T×T）、MLP；写满 KV cache；用最后一个位置的 logits 采样第一个生成 token。长 prompt 可 chunked prefill：chunk 间串行，chunk 内并行。
- **Decode**：输入上一个 token（长度 1）；只算新 token 的 Q/K/V，追加 KV cache；用新 Q 对历史 K/V 做增量 attention；采样下一个 token，重复。两者都做 attention。
- **瓶颈**：prefill 是大 GEMM/高算术强度 → compute-bound；decode 是矩阵-向量/读权重与 KV cache → memory-bandwidth-bound。
- **PD 分离**：把 prefill 池和 decode 池分开，不是同一请求内 token 级交替；prompt 仍然一次/分块 prefill，生成阶段才逐 token decode。causal mask 是信息可见性，不是执行顺序。

### Q9. 为什么插入 7 个小项目？插入点在哪？

- **原因**：Month 03 起前沿模型内容密度很高，纯读任务卡/看视频容易出现“名词都认识、代码落不了地、看不到反馈”。用小而完整的 PyTorch 项目把概念变成能训练、能采样、能测出数字的代码。
- **顺序**：`M02 → P0 → M03 → P1 → M04 → P2 → M05 → P3 → M06 → P4 → M07 → P5 → M08`，每个约 1 周；另在 `M14 → P6 → M15` 插入 P6（2026-12-29 借鉴 CS336 新增，见 Q12）。共 7 个项目，总工期 72 + 7 项目周 + 6 buffer = 85 周。
  - P0 `p0_nanogpt_bridge`（必修）：字符级 GPT 训练/采样，把 Month 02 的 MHA 拼成完整模型。
  - P1 `p1_attention_variants_gpt`：GQA/MQA、RoPE、QK-Norm、滑窗、cached decode、简化 MLA。
  - P2 `p2_post_training_tiny`：SFT → DPO → GRPO/规则奖励。
  - P3 `p3_tiny_moe`：top-k 路由、共享专家、aux vs aux-loss-free、利用率诊断。
  - P4 `p4_inference_lab`：KV 量化与打包、投机解码、前缀/Paged cache、prefill/decode bench。
  - P5 `p5_frontier_config_lab`：前沿 config 估算（参数/激活/KV/FLOPs/MoE）+ 微型消融。
  - P6 `p6_scaling_budget_lab`：带 query budget 的确定性模拟训练 API，拟合 Chinchilla `L(N,D)=E+A/N^α+B/D^β` 与 IsoFLOP profiles，推荐 compute-optimal 配置并与 oracle 对比打分。
- **前沿内容下沉**：Month 02—18 的任务卡、KNOWLEDGE 与 README 均补充了 `## 前沿模型连接`（以 `SOURCES.md` 为准）；Month 16 题库扩到 60 题/9 类（新增前沿类 15 题），Month 17 追问卡扩到 10 张（新增 V3、V3.2/DSA、R1/RLVR、V4）。

### Q10. “正反馈”在项目里是怎么设计的？

- **每一关都有可见的 PASS**：`selfcheck.py` 逐条打印 `[PASS] ...`，最后 `All checks PASS`、退出码 0。
- **4 级里程碑计分板（L1—L4）**：L1 自检通过 → L2 训练/指标达标（如 P0 val CE ≤ 阈值、P2 DPO 偏好准确率 ≥0.80）→ L3 预测/实验命中（如 P1 cached decode 等价、P4 量化误差与分布保持）→ L4 挑战/消融/复盘。`milestones.py` 随时重放计分板并给出“下一挑战”。
- **阈值是教学阈值**：默认 tiny 配置在 CPU 上几十秒就能收敛/出数字，正确实现能稳定过线；L4 是加分挑战，不卡主线。所有结果标注单 seed/小模型的边界，不鼓励从 300 步实验过度外推。
- **先预测再运行**：每个项目都要求先写下数值预测再跑，计分板记录“预测 vs 实际”，把“猜对/猜错”本身变成反馈。

### Q11. Mac 48GB（Apple Silicon / MPS）怎么跑？验证过吗？

- 所有小项目默认 `--device auto`，按 `mps > cuda > cpu` 探测；全程 float32，不使用 CUDA-only 算子、`torch.compile` 或 flash-attn。
- 命令与 Windows/Linux 完全相同（把 `python` 换成 `python3`）；可显式 `--device cpu` 做对照；若个别算子报 MPS 不支持，设 `PYTORCH_ENABLE_MPS_FALLBACK=1`。
- 显存：默认 `smoke` 预设在 CPU 上几十秒内跑完；`mac` 预设最大约 10.7M 参数（P0）/ 2.6M 参数（P3），float32 权重、优化器状态与激活远小于 8GB，48GB 统一内存足够。
- **验证边界**：本仓库验证机是 Windows CPU-only；MPS 路径只做了代码检查与 `--device cpu` 对照，未在 Apple 真机跑满步数。自检不对 tok/s 等 wall-clock 断言，跨设备结果确定（形状、误差、字节数、等价性）不变；实际速度与内存以真机为准。

### Q12. 为什么借鉴 CS336、借鉴了什么、路线改了什么？

- **原因**：与 Stanford CS336 Spring 2026（5 个作业：basics / systems / scaling / data / alignment-reasoning RL）对照后，本路线强在前沿内容与预测—实验闭环，弱在“闭卷从零写 + 固定接口自动判分”、数据/评测审计与 scaling 预算定量。因此**选择性借鉴**，只吸收能在 Mac 48GB / CPU 离线确定性复现的部分。
- **借鉴项**：P6 Scaling 预算实验（`projects/p6_scaling_budget_lab/`，插在 M14→M15）；P0/P1/P2 的 closed-book 固定接口 harness（`closed_book.py --init/--check`）、P0 `bpe_lab.py`（从零 byte-level BPE）、P0/P1 `challenge.py`、P2 `rl_variants.py`（Dr. GRPO、RFT、MaxRL、off-policy token-level importance weighting + clipping、GSPO）、各项目 `QUESTIONS.md` + `WRITEUP_RUBRIC.md`；Month 09 `data_lab.py`（A4-lite 数据实验室）；Month 11 `eval_audit.py` + `EVAL_CHECKLIST.md`；Month 06 `WRITTEN_QUESTIONS.md` + `WRITTEN_RUBRIC.md`（A2 风格 off-GPU 书面题）。
- **路线变化**：项目 6 → 7 个，总工期 72 + 7 项目周 + 6 buffer = **85 周**；P6 插在 M14 与 M15 之间，其后阶段顺延（Phase 2 第 35—67 周 → 2028-03-20；Phase 3 第 68—79 周 → 2028-06-12；buffer 第 80—85 周 → 2028-07-24）。现有项目 L1—L4 与月份门禁不变。
- **未照搬**：Triton / FlashAttention-2 kernel、真实多 GPU DDP/FSDP 实现、完整 Common Crawl pipeline / 430M 8×B200 训练、OLMo-2-1B + vLLM RL 实验、完整 A1/A3 autograder 基础设施——受硬件、工期与离线确定性约束。完整决策见 `DECISIONS.md` §6。
- **学习规则**：采用“关闭 AI 自动补全，先闭卷写再看参考实现”。

### Q13. 闭卷 harness / `--init` / `--check` / challenge 怎么用？额外徽章是什么意思？

- **两个入口**：`--init` 在工作区生成/准备待写的实现骨架（`closed_book_impl.py`，不给参考实现）；写完后 `--check` 跑隐藏边界测试 + AST（Abstract Syntax Tree，抽象语法树）检查，禁用 `torch.nn` / `torch.nn.functional` / `torch.optim`，即前向、反向与优化器都要手写。逐行打印 `PASS`，全过即通过。
- **参考实现**在项目目录里；按学习规则先闭卷写完再看，不要先抄。
- **`bpe_lab.py --init/--check`**（P0）：在打包 mini 语料上从零实现 byte-level BPE（Byte Pair Encoding，字节对编码）。
- **`challenge.py`**（P0/P1）：榜单式、预算封顶的挑战（训练预算上限 / 解码速度），给分数与排名，属于加分挑战，不卡主线。
- **`rl_variants.py --check/--demo`**（P2）：检查 Dr. GRPO、RFT（Rejection Sampling Fine-Tuning，拒绝采样微调）、MaxRL、off-policy token-level importance weighting + clipping、GSPO（Group Sequence Policy Optimization，组序列策略优化）等变体实现并跑 demo。
- **额外 closed-book 徽章**：在原有 L1—L4 里程碑之外单独记一枚，表示“未借助 `torch.nn` / `torch.optim` 且通过隐藏边界测试”的闭卷通过；不影响 L1—L4 判定与门禁。

### Q14. 新的 Month 09 数据实验室、Month 11 评测审计与 P6 scaling 实验室怎么适配 Mac 48GB？

- 三者都**不训练真实大模型、不需要 GPU**，纯 CPU / NumPy / 标准库、离线、确定性，内存远小于 48GB：
  - **Month 09 `data_lab.py`**：在**合成语料**上跑 HTML→text、语言识别、PII（Personally Identifiable Information，个人身份信息）脱敏、有害内容、Gopher quality rules、质量分类器、精确行去重、MinHash+LSH（Locality-Sensitive Hashing，局部敏感哈希）近重复去重，再用极小 tiny-LM 对比 raw vs filtered 的 val loss 与 contamination；CPU 上分钟级。
  - **Month 11 `eval_audit.py` + `EVAL_CHECKLIST.md`**：在**合成评测数据**上做固定评测集 fingerprint、按域切片、contamination、pass@k、grader agreement、seed 方差与置信区间（CI）统计，纯数值计算。
  - **P6 Scaling 预算实验**：训练来自 `api_sim.py` 的**确定性模拟 API**（带 query budget），只做拟合 `L(N,D)=E+A/N^α+B/D^β` / IsoFLOP profiles 与配置推荐，无真实显存开销。
- 现有项目仍 `--device auto`（`mps > cuda > cpu`）、float32、`mac` 预设 <~8GB；本仓库验证机是 Windows CPU-only，MPS 真机未实测。
- **诚实边界**：模拟 API、合成语料、合成评测数据只验证方法链路（清洗→去重→评估→拟合→决策），数值结论不能当作真实训练曲线、真实网页数据或真实评测集的结论。

### Q15. 这算替代 CS336 吗？

不替代。本路线仍是主线，CS336 只作为**可选外部检查**：

- 最值得选做的是 **CS336 A1（basics）**：可在 TinyStories 上小规模 + MPS 跑通，与本项目 P0/P1 的闭卷 harness 互补；先完成本地项，学有余力再做。
- **A2 / A4 / A5** 需要多 GPU、真实数据或大规模 RL 实验，Mac 48GB 不适合全量复现；可只读讲义/题目，用本项目 Month 06 书面题（A2 风格）、Month 09 `data_lab.py`（A4-lite）、Month 11 `eval_audit.py`、P6（A3 scaling 预算）做 off-GPU 版本。
- 日后若有 GPU 预算，可按兴趣选做 CS336 作业作为外部检验；无论做不做，本路线门禁不变。



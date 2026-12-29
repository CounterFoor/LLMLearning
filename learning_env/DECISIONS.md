# DECISIONS.md — 路线决策与事实核查记录

> 缩写全称见 [`GLOSSARY.md`](GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 本文件记录路线设计决策、网上查证结论、以及验证过程中
> 发现的必须知晓的教训。

## 1. 历史说明

旧 12 个月方案的模板命名映射已随旧材料删除，不再保留。当前模板见
`templates/`（7 个），命名与 Month 01—18 任务卡一致。

## 2. 工具事实核查（2026-11-22 网上查证）

- **IRTK：未查证到。** 三轮检索均未找到符合旧方案描述（170+ 分析模块、
  logit lens / activation patching / circuit discovery / SAE / 表征工程）的
  LLM 机制可解释性工具；公开生态中 "IRTK" 指 Image Registration Toolkit
  （医学影像配准）。month_04 文档与任务卡均已如实标注，并给出等效指引
  （TransformerLens / nnsight）。学员若日后找到真实项目，按
  `scaffold/month_04_mech_tools/README.md` 的对照表替换即可。
- **CircuitKIT：真实存在。** github.com/Lexsi-Labs/CircuitKIT（Lexsi Labs），
  文档 circuitkit.lexsi.ai；`pip install circuitkit`；依赖 transformer-lens
  3.8.0 + transformers 5；官方支持 Python 3.10–3.12；许可 LSAL v1.2
  （学术研究与教学免费）。六维忠实性评分与旧方案描述吻合。
  → 因此环境策略定为**双环境**（见 SETUP.md §1）：`llm-study`（Python 3.14，
  跑第 1–3 月脚手架）+ `llm-study-mech`（Python 3.10–3.12，装 CircuitKIT）。

## 3. 脚手架设计决策与调参教训

- **month_01 数据/超参**：初版两簇高斯 scale=0.9、lr=0.5、2000 步 →
  test_acc 0.9375（贝叶斯最优 ≈94%，低于 0.95 收敛阈值，判定不收敛）。
  改 scale=0.7、lr=0.8、3000 步 → CONVERGED test_acc=0.9625。教训：
  教学数据集的难度必须让"正确实现"能过阈值、"错误实现"过不了。
- **month_01/02 退出码约定**：0=工具自检通过（含"学员未实现→打印指引"），
  1=工具自身缺陷，2=学员实现未通过。判定只看退出码与 stdout 行，方便脚本化。
- **month_02 指标**：初版用全 16 维余弦相似度 → 常数 CLS 通道与未建模维度
  污染指标（baseline 仅 0.582，消融分离度差）。改为 dims 0:4 的 MSE
  （种植机制所在子空间）→ 分离度 10–28 倍。教训：对齐指标要限定在机制
  所在的子空间，否则"正确实现"和"参考实现"都一起被污染。
- **month_03 三个真实 bug（char_gpt.py 数值梯度调试）**：
  ① 权重绑定链：`lnf.backward` 必须接收 `dlogits @ emb`（不是裸 dlogits）；
  ② `dWo = out_pre.T @ dy`（cache 必须带 out_pre）；
  ③ **残差梯度缺失（主 bug）**：`dx1 = dx1_mlp + dxf`（对应 x2=x1+m）、
  `dx0 = dx0_attn + dx1`（对应 x1=x0+a）。教训：各模块单独梯度测试全 PASS
  但组合仍错——残差属于组合层，模块级测试覆盖不到。
- **month_03 玩具语料的诚实结论**（已写入其 README，不粉饰）：
  * long_sequence 构造器在纯周期语料上无退化（ratio 0.05）——周期语料
    位置无关，未训练的位置行不携带信息；
  * long_dependency 构造器无 >1.5× 退化点——尾字符违反周期-5 与距离无关。
    结论：需要自然语言语料（nanoGPT 莎士比亚字符级）才有真实的这两类
    失效信号。这是教学点，不是脚手架缺陷。
- **month_04 intervention_hook.py**：TransformerLens 不可用时**优雅降级**
  （exit 4 + 打印安装指引），而不是崩溃——本机 Python 3.14 环境实测即走
  此路径，行为已验证。
- **month_05 判别度指标**：`discriminability = 1 - |corrcoef(A,B)|`。
  初版用归一化余弦，会把"线性增长 vs 饱和"（相关 0.99）判为不可区分
  （disc 0.011，判决 inconclusive）——其实是 demo 假设选得不好。换为
  "线性增长 vs 有界振荡"后 disc 0.879、判决干净。
- **month_07 pipeline 模拟**：不做逐槽 1F1B 排程（易错且无教学增量），
  改为从 (P, M) 解析计算 bubble ratio 与峰值激活内存，诚实指出 **1F1B 的
  真正收益是内存（M→P），不是 bubble**（两者渐近相同）。
- **month_09 确定性细节**：split manifest 存**相对路径**（绝对路径会破坏
  跨目录复现的 manifest 一致性）；config_freeze 的 verify 是 tripwire
  （配置被改而未重新冻结 → exit 2）。

## 4. 18 个月统一重构（2026-12-06）

- **主路线**：`ROADMAP_18M.md`（Month 01—18、阶段门禁、算力与资产映射）。
  原 12 个月研究材料已整体删除，不再作为主线。
- **命名统一**：任务卡 `monthly_tasks/month_XX_能力.md`，脚手架
  `scaffold/month_XX_能力/`；不再使用 `jd_` 前缀，按 Month 01—18 顺序执行。
- **18 个脚手架全部落地**：Month 01—18 各一个目录；Month 02/07/09—15/17/18
  为本轮新增。均为“完整参考实现 + 练习/模板”，不是 TODO 桩；selfcheck 见
  `VERIFICATION.md`。
- **planner KV 修复**：`month_06_systems/planner.py` 原先在 TP>1 时把 KV cache
  除了两次 TP（8× 低估）；已修复并加 `test_tp_kv_not_double_divided` 回归。
- **Month 02 升级**：新增 `backward_lab.py`（MHA backward + 数值梯度）和
  `selfcheck.py`；修了 `test_attention_alignment.py --self-test` 仍检查学员
  实现的 bug（现在 self-test 用参考实现）。
- **HTML 手册**：`llm_knowledge_map.html` 单文件、无 CDN、14 阶段；公式用
  HTML/CSS（无 MathJax），含自检与来源页。
- **事实核查**：`SOURCES.md` 记录 2026-12-06 可核实来源；教学近似
  （MLA 层数、400T FLOPs 口径等）单独标注。引用具体模型数字前回查官方。
- **算力口径**：H100 dense BF16 用 989 TFLOPS，MFU 30–40%；不得用 1,979
  稀疏峰值算 dense 训练。0.1B/20B tokens 十 run ≈ 80–110 H100 GPUh。

## 5. 小项目轨道与前沿内容下沉（2026-12-28）

- **动因**：Month 03 起前沿模型内容密度高，纯阅读/看视频缺少可运行的反馈回路。
  决策：在 Month 02—08 之间穿插 6 个自包含小项目（P0—P5，各约 1 周），把
  “前沿技术”落到可训练/可测量的 tiny PyTorch 实现上；月份主线与门禁不变，
  总工期 78 → 84 周（+6 项目周）。
- **插入点**：P0（M02→M03，必修桥接，nanoGPT 式字符级 GPT）、P1（M03→M04，
  注意力变体 GPT）、P2（M04→M05，SFT→DPO→GRPO）、P3（M05→M06，tiny MoE）、
  P4（M06→M07，推理加速实验室）、P5（M07→M08，前沿 config 对照+微型消融）。
  任务卡/README 元信息与 ROADMAP/SETUP/README 同步。
- **Mac 48GB / MPS 约束**：所有项目只用 torch/numpy/标准库、离线确定性语料、
  float32、设备自动 `mps > cuda > cpu`；不用 float64-on-MPS、`torch.compile`、
  flash-attn、triton、bitsandbytes 或 CUDA-only 算子；默认 `smoke` 预设 CPU
  几十秒，`mac` 预设 <~8GB。同时给 `month_08_pretrain_ablation/train.py` 与
  `eval.py` 加了 MPS 设备探测（autocast 仅 CUDA；`torch.load` 先 `map_location="cpu"`）。
- **正向反馈设计**：每个项目统一 `selfcheck.py`（逐行 `[PASS]`、exit 0/1）+
  `milestones.py`（L1 自检→L2 指标→L3 预测/实验命中→L4 挑战/消融，ASCII 计分板
  + 下一挑战）；L2/L3 阈值是明确标注的教学阈值，默认 tiny 配置可达；实验结论
  标注单 seed/小规模边界，避免过度外推。
- **前沿内容下沉**：Month 02—18 任务卡、KNOWLEDGE、README 增加“前沿模型连接”
  与可选前沿门禁，数字以 `SOURCES.md` 为准；Month 16 题库 45→60 题（8→9 类，
  新增 `frontier` 15 题）；Month 17 追问卡 6→10 张（新增 V3、V3.2/DSA、
  R1/RLVR、V4），其 `selfcheck.py` 卡数下限 6→10；Month 18 rubric 补前沿维度。
- **工程约定**：项目运行产物落各项目 `artifacts/`，根 `.gitignore` 增加
  `learning_env/projects/*/artifacts/`；交付物落 `workspace/projects/pX_.../`；
  不新增第三方依赖（仅 torch/numpy/标准库）。
- **未验证边界**：验证机为 Windows CPU-only；MPS/CUDA 分支按代码检查与
  `--device cpu` 对照验证，未在 Apple Silicon 真机跑满步数，已在 README/
  SETUP/FAQ/VERIFICATION 如实标注。

## 6. 借鉴 CS336 Spring 2026（2026-12-29）

- **动因**：把 18 个月路线与 Stanford CS336 Spring 2026（5 个作业：basics /
  systems / scaling / data / alignment-reasoning RL）逐项对照后，确认本路线强在
  岗位前沿内容与预测—实验闭环，弱在“闭卷从零写 + 固定接口自动判分”、数据/评测
  审计与 scaling 预算定量。用户批准**选择性借鉴**：只吸收能在本机（Mac 48GB /
  MPS、验证机 Windows CPU-only）离线确定性复现的部分，不照搬课程作业与集群实验。
- **P6 · Scaling 预算实验（M14→M15）**：新增第 7 个小项目
  `projects/p6_scaling_budget_lab/`（`api_sim.py`、`lab.py`、`selfcheck.py`、
  `milestones.py`、`QUESTIONS.md`、`WRITEUP_RUBRIC.md`）。内容：带 query budget
  的确定性模拟训练 API；拟合 Chinchilla 损失式 `L(N,D)=E+A/N^α+B/D^β` 与
  IsoFLOP profiles；推荐 compute-optimal 配置、提交并与 oracle 对比打分。
  总工期 72 + 7 项目周 + 6 buffer = **85 周**（Phase 2 第 35—67 周 → 2028-03-20；
  Phase 3 第 68—79 周 → 2028-06-12；buffer 第 80—85 周 → 2028-07-24）。
- **闭卷固定接口 harness（对标 CS336 A1）**：P0/P1/P2 增加
  `closed_book.py --init/--check`（学员在 workspace 写 `closed_book_impl.py`；
  AST（Abstract Syntax Tree，抽象语法树）检查禁用 `torch.nn` /
  `torch.nn.functional` / `torch.optim`；隐藏边界测试；逐行 `PASS`）；通过后得
  额外 closed-book 徽章，现有 L1—L4 里程碑不变。另加：P0
  `bpe_lab.py --init/--check`（打包 mini 语料上从零实现 byte-level
  BPE）；P0/P1 `challenge.py`（榜单式、预算封顶的训练 / 解码速度挑战）；
  P2 `rl_variants.py --check/--demo`（Dr. GRPO、RFT（Rejection Sampling
  Fine-Tuning，拒绝采样微调）、MaxRL、off-policy token-level importance
  weighting + clipping、GSPO（Group Sequence Policy Optimization，组序列策略
  优化））；各项目补 `QUESTIONS.md` 与 `WRITEUP_RUBRIC.md`。
- **Month 09 数据实验室（A4-lite）**：`month_09_data_pipeline/data_lab.py
  --check/--demo`，在合成语料上完成 HTML→text、语言识别、PII（Personally
  Identifiable Information，个人身份信息）脱敏、有害内容、Gopher quality
  rules、质量分类器、精确行去重、MinHash+LSH（Locality-Sensitive Hashing，
  局部敏感哈希）近重复去重，以及下游 tiny-LM val loss（raw vs filtered +
  contamination）。
- **Month 11 评测审计**：`month_11_checkpoint_analysis/eval_audit.py
  --check/--demo` + `EVAL_CHECKLIST.md`，覆盖固定评测集 fingerprint、按域切片、
  contamination、pass@k、grader agreement、seed 方差与置信区间。
- **Month 06 书面题（A2 风格，off-GPU）**：新增 `WRITTEN_QUESTIONS.md` +
  `WRITTEN_RUBRIC.md`，考 activation checkpointing、mixed precision、
  DDP/FSDP/TP accounting、ring all-reduce 的定量推导。
- **不照搬的内容与原因**：Triton / FlashAttention-2 kernel、真实多 GPU
  DDP/FSDP 实现、完整 Common Crawl pipeline / 430M 8×B200 训练、
  OLMo-2-1B + vLLM RL 实验、完整 A1/A3 autograder 基础设施——受硬件
  （Mac 48GB / MPS；验证机无 GPU）、工期与离线确定性约束，本地不伪造。
- **学习规则**：采用“关闭 AI 自动补全，先闭卷写再看参考实现”，闭卷 harness
  与书面题按此执行。
- **工程约定**：新增 lab 一律 CPU / NumPy 友好、离线、确定性；P6 的 API 是模拟
  训练、M09 语料是合成语料、M11 评测数据是合成数据；不新增第三方依赖；沿用逐行
  `[PASS]`、`artifacts/` 产物与 `workspace/` 交付约定。
- **未验证边界**：验证机为 Windows CPU-only；Mac 48GB / MPS 仍是设计目标而非
  实测环境。P6 / M09 / M11 的结论只在模拟 / 合成口径内成立，不能外推为真实
  训练曲线、真实网页数据或真实评测集上的结论，已在 README / FAQ /
  VERIFICATION 如实标注。

## 7. 边界声明

- `learning_env/` 提供任务卡、脚手架、模板；每月门禁写在任务卡里（通过线、
  产出清单、常见失败模式）。
- 旧 `assessments/` 与 56 点能力矩阵已删除；当前考核用 Month 16 题库 +
  Month 18 五维评分（推导/估算/项目/表达/品味）。
- 学员的一切产出只应落在 `workspace/`（按月或 global）。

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

### Q9. 为什么在 Month 02—08 之间插入 6 个小项目？插入点在哪？

- **原因**：Month 03 起前沿模型内容密度很高，纯读任务卡/看视频容易出现“名词都认识、代码落不了地、看不到反馈”。用小而完整的 PyTorch 项目把概念变成能训练、能采样、能测出数字的代码。
- **顺序**：`M02 → P0 → M03 → P1 → M04 → P2 → M05 → P3 → M06 → P4 → M07 → P5 → M08`，每个约 1 周（总工期 78 → 84 周）。
  - P0 `p0_nanogpt_bridge`（必修）：字符级 GPT 训练/采样，把 Month 02 的 MHA 拼成完整模型。
  - P1 `p1_attention_variants_gpt`：GQA/MQA、RoPE、QK-Norm、滑窗、cached decode、简化 MLA。
  - P2 `p2_post_training_tiny`：SFT → DPO → GRPO/规则奖励。
  - P3 `p3_tiny_moe`：top-k 路由、共享专家、aux vs aux-loss-free、利用率诊断。
  - P4 `p4_inference_lab`：KV 量化与打包、投机解码、前缀/Paged cache、prefill/decode bench。
  - P5 `p5_frontier_config_lab`：前沿 config 估算（参数/激活/KV/FLOPs/MoE）+ 微型消融。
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



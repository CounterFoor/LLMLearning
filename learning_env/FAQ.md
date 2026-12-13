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



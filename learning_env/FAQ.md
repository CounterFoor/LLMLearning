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

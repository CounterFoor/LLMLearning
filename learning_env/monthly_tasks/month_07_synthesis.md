# 第 07 月 · 综合压力与项目提案

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 07 月（共 18 月） |
| 阶段 | Phase 1 · 架构内化 |
| 能力重心 | 综合推导 + 系统估算 + 研究品味 |
| 前置 | 第 06 月：分布式训练与显存 + P4（`p4_inference_lab`） |
| 项目轨 | P4 `p4_inference_lab`（Month 06→07，前置）；P5 `p5_frontier_config_lab`（Month 07→08，本月后衔接）；任务卡见 `learning_env/projects/<folder>/TASK.md` |
| 本月主线 | FlashAttention 原理 → 4h 模拟面 → 阶段二项目提案 |
| 下月 | P5（小项目 `p5_frontier_config_lab`）→ 第 08 月：预训练立项与 baseline |

## 2. 本月能力目标

- 能解释 FlashAttention 的 IO-aware 分块与 online softmax，区分 FLOPs（Floating Point Operations，浮点运算次数） 与显存 IO。
- 能在 20 分钟内白板写出 MHA（Multi-Head Attention，多头注意力） 核心，并估算 sequence/batch/精度变化下的显存与计算量。
- 能用 KV（Key-Value，键-值） cache 与 6ND/注意力项公式估算并对比 2–3 个现代开源模型的缓存与计算量（P5 小实验）。
- 能写一个变量 ≤2、预算 ≤500 GPUh、有停止条件的项目提案。
- 能在 4h 模拟面中完成闭卷推导 + 提案答辩 + 复盘。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 读 FlashAttention 1/2/3（FlashAttention-3 用 Hopper 硬件特性 + FP8，1.5–2× 前向；见“前沿模型连接”） | 实现 tiled/online-softmax 注意力 | 对比标准注意力输出与显存 | 写 FlashAttention 卡 |
| 2 | 复习 MHA/显存/并行；浏览现代开源模型架构动物园（DeepSeek-V3、Llama 3/4、Qwen3、Kimi K2、GLM-4.5、Qwen3-Next、稀疏/混合注意力；见“前沿模型连接”） | 修一个 attention 小实现 | 单 batch 过拟合/梯度检查 | 写 20 分钟白板稿 |
| 3 | 写项目提案（问题/假设/变量/预算/停止条件）；对照开源预训练配方选变量 | 搭提案所需最小代码 | 预跑 baseline 可行性；小实验：用 P5 估算器计算/对比 2–3 个开源模型的 KV cache 与 FLOPs（Mac 48GB 可跑） | 提案自评 |
| 4 | 复习 | 修实现 | 4h 模拟面 | 复盘与补题 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_07/`）

1. FlashAttention 原理卡 + 一个可运行的 tiled 实现或对比实验。
2. 20 分钟 MHA 白板稿（可拍照/手写扫描）。
3. 阶段二项目提案（1–2 页）：问题、竞争假设、变量 ≤2、预算 ≤500 GPUh、停止条件。
4. 4h 模拟面记录与评分表。
5. 错题本与下阶段补测计划。
6. （可选·前沿）P5 小实验：2–3 个开源模型的 KV cache/FLOPs 对比表（接 P5 模板）。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_07_synthesis/`
- 文件：`flash_attention.py`、`selfcheck.py`、`README.md`、`proposal_template.md`
- 命令：

```bash
python learning_env/scaffold/month_07_synthesis/selfcheck.py
python learning_env/scaffold/month_07_synthesis/flash_attention.py --demo
```

- 4h 模拟面流程与评分表见 `learning_env/scaffold/month_16_interview_drills/mock_interview.md`（可提前使用）。
- 小项目（动手桥接）：P5 `learning_env/projects/p5_frontier_config_lab/TASK.md`（Month 07→08 前完成）；小实验用它计算/对比 2–3 个开源模型的 KV cache 与 FLOPs。P4 `learning_env/projects/p4_inference_lab/TASK.md` 为本月前置。
- Mac 48GB：本目录 demo 为纯 NumPy，可直接跑；P5 估算不需要 GPU。若接 torch 脚本，设备自动选择 cuda→mps（Metal Performance Shaders，Apple GPU 加速后端）→cpu。

## 6. 门禁（通过才进入下月新主题）

- [ ] 4h 模拟面每项 ≥3/5（推导/估算/项目/表达/品味）。
- [ ] 提案变量 ≤2、预算 ≤500 GPUh、有明确停止条件。
- [ ] 能解释 FlashAttention 为什么减少显存但不减少 FLOPs。
- [ ] `selfcheck.py` 全部 PASS。
- [ ] （可选·前沿）完成 P5 小实验：对比 2–3 个开源模型的 KV cache/FLOPs，并说明差异来自架构（如 GQA/MLA/稀疏）还是规模。

## 7. 常见失败模式

- 提案过大，变量 >2，无法在 8 个月内闭环。
- 只写“研究 MoE（Mixture of Experts，混合专家）”，没有竞争假设和停止条件。
- 把 FlashAttention 说成近似算法。
- 模拟面只背答案，不写假设。

## 前沿模型连接

> 下列事实来自 `../SOURCES.md`（引用前回查原始论文/model card）；缩写全称见 `../GLOSSARY.md`。P4（`../projects/p4_inference_lab/TASK.md`）在进入本月前完成，P5（`../projects/p5_frontier_config_lab/TASK.md`）是本月后、进入 Month 08 前的动手桥接。

| 模型/方向 | 关键架构与训练事实（提案语境） | 来源 |
| --- | --- | --- |
| DeepSeek-V3 | 671B 总参数 / 37B 激活；MLA（Multi-head Latent Attention，多头潜在注意力） + DeepSeekMoE（256 routed + 1 shared，top-8） + MTP（Multi-Token Prediction，多 token 预测） + FP8（8-bit Floating Point，8 位浮点）；14.8T tokens | arXiv:2412.19437 |
| Llama 3 8B/70B/405B | GQA（Grouped-Query Attention，分组查询注意力） 8 KV（Key-Value，键-值）头（32/64/128 query 头）、RoPE（Rotary Position Embedding，旋转位置编码） theta 500,000；3.1 扩到 128K | arXiv:2407.21783 |
| Llama 4 Scout/Maverick | top-1 MoE（Mixture of Experts，混合专家） + shared expert；iRoPE（interleaved Rotary Position Embedding，交错旋转位置编码）= 3 层 chunked RoPE（chunk 8192）+ 1 层 NoPE 全注意力；Scout 109B/17B、Maverick 400B/17B | HF blog llama4-release（2025-04-05） |
| Qwen3 | MoE 128 experts top-8、无 shared；全系 QK-Norm（Query-Key Normalization，查询-键归一化）；32K 原生，YaRN（Yet another RoPE extensioN，另一种 RoPE 扩展方法）+ Dual Chunk Attention 到 131K | arXiv:2505.09388 |
| Kimi K2 | 1T / 32B；384 routed + 1 shared，top-8；V3 风格 MLA；15.5T tokens | arXiv:2507.20534 |
| GLM-4.5 | 355B / 32B；160 experts top-8+1；GQA 96/8 + QK-Norm；loss-free balancing + 1 层 MTP | arXiv:2508.06471 |
| Qwen3-Next-80B-A3B | 3:1 Gated DeltaNet/Gated Attention 混合，48 层；512 experts（10 routed + 1 shared）；262K 原生，YaRN 到 1M；MTP | qwenlm.github.io/blog/qwen3_next（2025-09） |
| 稀疏注意力 | DeepSeek-V3.2-Exp 的 DSA（DeepSeek Sparse Attention，DeepSeek 稀疏注意力）：lightning indexer 选 top-k=2048 个 KV token，O(L²)→O(L·k)；NSA（Native Sparse Attention，原生稀疏注意力）：压缩块 + 选中块 + 滑窗 + 学习 gate，27B/3B 激活在 64K 解码最高 11.6× 加速 | V3.2-Exp 技术报告（GitHub deepseek-ai/DeepSeek-V3.2-Exp）；arXiv:2502.11089 |
| 注意力变体与混合 | gpt-oss-120b/20b：GQA、128/32 experts top-4、滑窗与全注意力交替、attention sinks、YaRN×32 到 128K；Mamba-2（SSM（State Space Model，状态空间模型） 与结构化 masked attention 对偶，比 Mamba-1 快 2–8×）、Jamba（1 层 Transformer + 7 层 Mamba 交错，52B/12B，16 experts top-2，256K）、Nemotron-H（约 92% 层换 Mamba-2，保留约 8% attention，最高 3× 推理加速） | gpt-oss model card（OpenAI，2025-08-05）；arXiv:2405.21060 / 2403.19887 / 2504.03624 |
| DeepSeek-V3.2 / V4（版本敏感） | V3.2 与 V3.2-Exp 架构相同，DSA 是相对 V3.1-Terminus 的唯一架构变化；V4 公开 config/docs 显示滑窗 + CSA + HCA 交错、mHC 多残差流、1M 上下文，V4-Pro 1.6T/49B、V4-Flash 284B/13B（引用前回查官方来源） | arXiv:2512.02556；HF Transformers DeepSeekV4 docs / model card |

- **FlashAttention-3**：Hopper TMA（Tensor Memory Accelerator，张量内存加速器）/WGMMA + FP8，1.5–2× FA2 前向，约 740 TFLOPs/s FP16（arXiv:2407.08608）；与本目录的 FlashAttention 1 分块思路对照。
- **小实验（P5）**：用 KV cache 公式 `2·L·H_kv·d_head·bytes/token`（together.ai KV cache blog）与训练 FLOPs ≈ 6ND + 长上下文注意力项 `12·L·H·d·s`（Kaplan / PaLM 附录 B），计算并对比 2–3 个开源模型的 cache 与计算量；Mac 48GB 上纯算术/NumPy 即可跑（P5 模板见 `learning_env/projects/p5_frontier_config_lab/TASK.md`）。

## 8. 与前后的关系

- 前置：第 06 月：分布式训练与显存；P4 小项目（`learning_env/projects/p4_inference_lab/TASK.md`）
- 后续：P5 小项目（`learning_env/projects/p5_frontier_config_lab/TASK.md`）→ 第 08 月：预训练立项与 baseline
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。
- 项目轨：P4（Month 06→07）与 P5（Month 07→08）插入在本月前后；P5 的配置/估算模板是本月的动手桥接，结果带入 Month 08 立项。

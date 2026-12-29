# 18 个月路线事实核查与参考来源

> 缩写全称见 [`GLOSSARY.md`](GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 核查日期：2026-12-06。只记录**能给出处**的事实；推断/教学近似单独标注。
> 论文/模型版本更新很快，引用具体数字前请回查官方来源。
>
> 本文件服务 `ROADMAP_18M.md` 与 `../llm_knowledge_map.html`。核查结论已整理在
> 本文件；临时下载/中间记录已清理。

## 1. DeepSeek 技术栈（已核实）

| 事实 | 来源 |
| --- | --- |
| DeepSeek-V2：236B 总参数 / 21B 激活；MLA 缓存 512 维 latent + 64 维解耦 RoPE（576/token/layer）；相对 DeepSeek 67B 的 KV cache 减少 93.3%；128K 上下文；8.1T 训练 token | arXiv:2405.04434 |
| DeepSeek-V3：671B / 37B 激活；MLA + DeepSeekMoE（256 routed + 1 shared，top-8）+ MTP + FP8；14.8T tokens；2048 H800；约 2.664M H800 GPU-hours；PP=16、EP=64、ZeRO-1、无 TP | arXiv:2412.19437 |
| DeepSeek-V3 FP8：E4M3 GEMM，激活按 1×128 tile、权重按 128×128 block scaling，每 128 元素提升到 CUDA core 累加；相对 BF16 loss 误差 <0.25% | arXiv:2412.19437 |
| DeepSeek-V3.2-Exp：DSA（DeepSeek Sparse Attention）用 lightning indexer 选 top-k=2048 KV token，O(L²)→O(L·k)；1,000 步 dense warmup + 15,000 步稀疏训练（约 943.7B tokens） | DeepSeek-V3.2-Exp 技术报告（GitHub deepseek-ai/DeepSeek-V3.2-Exp） |
| DeepSeek-V3.2（2025-12）：架构与 V3.2-Exp 相同，DSA 是相对 V3.1-Terminus 的唯一架构变化 | arXiv:2512.02556 |
| DeepSeek-V4（2026）：公开 config/docs 显示滑窗 + CSA + HCA 交错、mHC 多残差流、1M 上下文；V4-Pro 1.6T/49B，V4-Flash 284B/13B | HF Transformers DeepSeekV4 docs / DeepSeek-V4 model card（版本敏感，引用前回查） |
| DeepEP：2025-02-25 开源的 EP 通信库，支持 all-to-all dispatch/combine、NVLink/RDMA、FP8；V2 扩展到 EP2048 | github.com/deepseek-ai/DeepEP |

| DeepSeek-R1：R1-Zero 跳过冷启动，直接在 base 上 RL（规则正确性 + 格式奖励）；R1 为少量冷启动 SFT → 推理 RL → 拒绝采样（约 60 万推理 + 约 20 万非推理，合计约 80 万，2 epoch）→ 再 SFT → 蒸馏（蒸馏只用 SFT，约 80 万样本） | arXiv:2501.12948 |
| GRPO：组内均值/标准差 baseline，无 critic；DeepSeekMath 提出；R1-Zero/R1、DAPO、Dr. GRPO 等采用/改进 | arXiv:2402.03300 / arXiv:2501.12948 |
| DAPO：4 项技巧、去掉 KL；Qwen2.5-32B 在 AIME 2024 得 50，约一半 step 超过 R1-Zero-Qwen-32B 的 47 | DAPO 论文（2025） |
| Dr. GRPO：指出 GRPO 的长度/难度归一化引入优化偏差（倾向变长），给出无偏修正 | Dr. GRPO 论文（2025） |

## 2. 架构与训练（已核实）

| 事实 | 来源 |
| --- | --- |
| MQA：所有 query 头共享 1 组 K/V；Shazeer 2019 在 TPUv2 上把增量解码从 46 μs/token 降到 3.8 μs，BLEU 26.5 vs 26.7 | arXiv:1911.02150 |
| GQA：query 头分组共享 K/V；GQA-1=MQA，GQA-h=MHA；用约 5% 预训练算力 uptrain 可达 MHA 质量、MQA 速度 | arXiv:2305.13245 |
| Llama 3 8B/70B/405B：GQA 8 KV heads（32/64/128 query heads），RoPE theta 500,000；3.1 扩到 128K | arXiv:2407.21783 |
| Llama 4 Scout/Maverick：top-1 MoE + shared expert；iRoPE = 3 层 chunked RoPE（chunk 8192）+ 1 层 NoPE 全注意力；Scout 109B/17B、Maverick 400B/17B | HF blog llama4-release（2025-04-05） |
| Kimi K2：1T/32B；384 routed + 1 shared，top-8；DeepSeek-V3 风格 MLA；15.5T tokens | arXiv:2507.20534 |
| GLM-4.5：355B/32B；160 experts top-8+1；GQA 96/8 + QK-Norm；loss-free balancing + 1 层 MTP | arXiv:2508.06471 |
| Qwen3：MoE 128 experts top-8、无 shared；全系 QK-Norm；32K 原生，YaRN + Dual Chunk Attention 到 131K | arXiv:2505.09388 |
| Qwen3-Next-80B-A3B：3:1 Gated DeltaNet/Gated Attention 混合，48 层；512 experts（10 routed + 1 shared）；262K 原生，YaRN 到 1M；MTP | qwenlm.github.io/blog/qwen3_next（2025-09） |
| MiniMax-01：456B/45.9B；32 experts top-2；7/8 层 lightning linear attention + 1/8 softmax；1M 训练 / 4M 推理 | arXiv:2501.08313 |
| gpt-oss-120b/20b：GQA；128/32 experts top-4；滑窗与全注意力交替；attention sinks；YaRN×32 到 128K | OpenAI gpt-oss model card（2025-08-05） |
| NSA：压缩块 + 选中块 + 滑动窗口 + 学习 gate；27B/3B 激活在 64K 解码最高 11.6× 加速 | arXiv:2502.11089 |
| RoPE：旋转 Q/K 通道对，点积只依赖相对偏移 | arXiv:2104.09864 |
| Position Interpolation：位置缩放到训练范围，LLaMA 2K→32K，最多 1,000 步微调 | arXiv:2306.15595 |
| YaRN：NTK-by-parts + attention temperature，4K→128K，约 10× 更少 token、2.5× 更少 step | arXiv:2309.00071 |
| Mamba-2：SSM 与结构化 masked attention 的对偶；比 Mamba-1 快 2–8× | arXiv:2405.21060 |
| Jamba：1 层 Transformer + 7 层 Mamba 交错；52B/12B；16 experts top-2；256K | arXiv:2403.19887 |
| Nemotron-H：约 92% 层换 Mamba-2，保留约 8% attention；最高 3× 推理加速 | arXiv:2504.03624 |
| Switch Transformer：top-1 路由 + aux load-balancing loss；1.6T 参数、2,048 experts；最高 7× 预训练加速 | arXiv:2101.03961 |
| DeepSeekMoE：细粒度专家 + shared expert；16B 模型用约 40% 算力匹配 LLaMA2 7B | arXiv:2401.06066 |
| aux-loss-free balancing：给路由分数加 load-adjusted bias，不用 aux loss；验证到 3B/200B tokens，V3 采用 | arXiv:2408.15664 |
| Mixtral 8x7B：8 experts top-2；46.7B/12.9B；Switch aux loss + router z-loss | arXiv:2401.04088 |
| Pre-LN：稳定训练、减少 warmup，BERT 预训练约快 40% | arXiv:2002.04745 |
| RMSNorm：只按均方根归一化，无均值中心；Llama/Qwen/DeepSeek/Gemma/Mistral 采用 | arXiv:1910.07467 |
| SwiGLU：SiLU(W1x)*W3x 再 W2；同算力下质量更好 | arXiv:2002.05202 |
| QK-Norm：22B ViT 中 attention logits 超 50,000、约 8B 发散，Q/K LayerNorm 稳定训练 | arXiv:2302.05442 |
| Gemma 2：soft-cap attention logits 50、最终 logits 30；Gemma 3 改用 QK-Norm | arXiv:2408.00118 / arXiv:2503.19786 |
| Kimi K2 使用 MuonClip 优化器（Muon + QK-Clip）稳定 15.5T token 训练；具体细节以论文为准 | arXiv:2507.20534 |
| Qwen3 支持 thinking / non-thinking 两种推理模式切换；细节以官方报告/blog 为准 | arXiv:2505.09388 |
| MLA 推理实现可把 W_UK 吸收进 W_Q、W_UV 吸收进 W_O，使每头只操作 latent；属实现惯例，以官方实现为准 | DeepSeek-V2 论文 §3 / 官方实现 |

## 3. 系统、显存与推理（已核实）

| 事实 | 来源 |
| --- | --- |
| 混合精度 Adam：2+2+4+4+4 = 16 B/param；7B = 112 GB = 104.3 GiB | arXiv:1910.02054（ZeRO） |
| ZeRO-1/2/3：state 4+12/W、2+14/W、16/W bytes/param；stage-3 通信约 1.5× DDP | arXiv:1910.02054 |
| FSDP：FULL_SHARD 切参数+梯度+优化器状态，前向 all-gather、反向 reduce-scatter；SHARD_GRAD_OP 类似 ZeRO-2 | PyTorch FSDP docs |
| 激活估算：无重算 34·s·b·h·L bytes，全重算 2·s·b·h·L（BF16）；TP+SP 再除以 TP | arXiv:2205.05198（Megatron SP） |
| KV cache：2·L·H_kv·d_head·bytes/token；Llama-2 7B MHA 512 KiB/token，70B GQA 320 KiB/token | together.ai KV cache blog |
| Qwen2.5-0.5B：24 层、2 KV heads、head_dim 64、32K context；FP16 KV 12 KiB/token，32K 单序列 384 MiB | HF Qwen/Qwen2.5-0.5B |
| 并行选择顺序：先放进显存（TP≤8 节点内、PP 跨节点、ZeRO-3/FSDP、重算/累积），再目标 global batch（DP/累积、CP、EP），最后吞吐 | HF Ultra-Scale Playbook |
| Megatron TP：每层 GEMM 列并行/行并行，attention 按头切；每 block 前向 2 次、反向 2 次 all-reduce，通信量与 TP 度无关 | arXiv:1909.08053 |
| GPipe：PP bubble (p−1)/(m+p−1)；m≥4p 时约 8%（p=4,m=32） | arXiv:1811.06965 |
| 1F1B：峰值激活 O(p) 而非 O(m)，渐近 bubble 相同；interleaved 1F1B bubble (p−1)/(v·m) | arXiv:2104.04473 |
| DeepSeek-V3 训练：PP=16、EP=64（跨 8 节点）、ZeRO-1、无 TP；自定义 all-to-all，IB ~50 GB/s、NVLink ~160 GB/s，每 token 最多发 4 节点 | arXiv:2412.19437 |
| DualPipe：bubble (PP/2−1)(F&B+B−3W)；参数内存 2×、激活 buffer PP+1 | arXiv:2412.19437 |
| FP16 vs BF16：BF16 8 位指数、无需 loss scaling；FP16 5 位指数、需 FP32 master + loss scaling | arXiv:1710.03740 |
| FP8：E4M3 max ±448 适合权重/前向；E5M2 max ±57,344 适合梯度；H100 tensor core FP32 累加 | arXiv:2209.05433 |
| H100 SXM：989 TFLOPS dense BF16/FP16（1,979 稀疏）、1,979 dense FP8（3,958 稀疏）、80 GB HBM3 3.35 TB/s、NVLink 900 GB/s | NVIDIA H100 datasheet |
| 互联：节点内 NVLink 900 GB/s，节点间 NDR IB 400 Gb/s（50 GB/s），约 18× 差距 | NVIDIA H100 datasheet / Quantum-2 |
| FlashAttention：精确 IO-aware 分块 + online softmax，不物化 N×N；FLOPs 不变，显存 O(N) | arXiv:2307.08691 |
| FlashAttention-3：Hopper TMA/WGMMA + FP8，1.5–2× FA2 前向，约 740 TFLOPs/s FP16 | arXiv:2407.08608 |
| Activation checkpointing：存每 √n 层，重算其余；O(√n) 显存，约一次额外前向 | arXiv:1604.06174 |
| vLLM PagedAttention：固定 block + 页表，碎片 <4%，同延迟 2–4× 吞吐 | arXiv:2309.06180 |
| Continuous batching：迭代级调度，每 step 动态进出请求；Orca 报告 36.9× 吞吐 | USENIX OSDI 2022（Orca） |
| SGLang RadixAttention：radix tree 复用前缀 KV，LRU/引用计数；报告最高 5×（v1）/6.4×（NeurIPS） | arXiv:2312.07104 |
| 投机解码：draft 提议 K token，目标模型并行验证 + 拒绝采样，分布不变；T5-XXL 2–3× | arXiv:2211.17192 |
| PD 分离：DistServe 报告 7.4× 更多请求或 12.6× 更紧 SLO | arXiv:2401.09670 |
| 服务指标：TTFT、TPOT=(E2E−TTFT)/(output_len−1)、ITL、throughput、goodput；报告 P90/P99 | vLLM benchmark docs |
| FP8 KV cache 减半 per-token KV；INT4 权重（GPTQ/AWQ）主要加速带宽受限的 decode | vLLM quantized KV docs / GPTQ / AWQ |
| 训练 FLOPs ≈ 6ND；long-context attention 加 12·L·H·d·s 项 | arXiv:2001.08361（Kaplan）/ PaLM 附录 B |
| GPU-hours = FLOPs/(peak·MFU·3600)；7B/2T @ H100 40% MFU ≈ 59K GPUh | 推导；Llama 3 报告 405B 30.84M H100-hours |
| Chinchilla：70B/1.4T（约 20.2 tokens/param）同算力胜过 280B Gopher/300B | arXiv:2203.15556 |
| Scaling law 复现警告：Chinchilla 常数不一致；部署最优常远超 20 tokens/param；Llama 3 8B 用 15T tokens（~1,875/param） | arXiv:2404.10102；Llama 3 报告 |

## 4. 岗位与课程现实（已核实/注明推断）

| 事实 | 来源 |
| --- | --- |
| DeepSeek 2026-06-25 官方招聘开放 33 个岗位、7 类，称每个部门至少翻倍，北京/杭州，所有岗位接受实习 | 凤凰网等转载官方微信（2026-06-25） |
| DeepSeek 2026「预训练（数据/算法）研究员」JD 分算法（软硬件协同架构、高效优化器/训练动力学、scaling law、训练/推理加速、新架构）与数据（管线、治理/配比、多维评估、合成/扩展、多模态/agent/用户反馈/学术数据）；加分项含一作 100+ 引用论文、NOI/CMO/CPhO 银牌以上、顶校前 5%、顶 AI 实验室核心团队 1 年以上并贡献主线模型；无硬性学历门槛，博士优先 | 猎聘转载官方 JD（2026-06/07） |
| 候选人报告：DeepSeek 流程为一次笔试 + 三轮面试；笔试约 3h，20+ 单选、10+ 多选、3 道 ACM 式编程（禁 AI）；技术面 1.5–2h，考 ML 基础、手写 MHA、DPO 推导、MoE 通信、推理加速、DeepSeek 论文 | 牛客候选人报告（2026-07-26）；非官方格式 |
| 2026-09 DeepSeek 调整社招高级岗面试：笔试去掉 ACM 编程、改系统设计，算法题只需清晰推理/伪代码，流程缩短；校招保留旧格式 | 36Kr/QbitAI 引述招聘负责人（2026-09） |
| 2026 年末 H100 80GB on-demand 中位约 $3.25–3.45/h；neocloud 约 $2–4/h，hyperscaler $5–10/h，spot 约低 47–53% | CloudZero / GPU Economy / Silicon Data（2026-10/11） |
| 0.1B/20B tokens 约 1.2e19 FLOPs；H100 dense 989T、MFU 30–40% → 约 8–11 GPUh/run；10 runs 约 80–110 GPUh（约 $300–400） | 推导（6ND + H100 datasheet + 2026 租赁价） |
| DCLM 400M/8.2B tokens 公开锚点约 26 H100-hours/run；400M 模型能可靠区分数据质量 | arXiv:2406.11794 |
| llm.c 复现 GPT-2 124M/10B FineWeb tokens：8×A100 约 90 分钟（约 $20），8×H100 约 45 分钟 | github.com/karpathy/llm.c |
| FineWeb：15T 英文 token 语料 + 1.3T FineWeb-Edu；数据管线消融用 1.71B 模型/28B token 样本 | arXiv:2406.17557 |
| 0.5B/50B tokens 约 1.5e20 FLOPs；H100 30–40% MFU → 105–140 GPUh/run；4 arms 约 420–560 GPUh（约 $1.4k–1.8k @ $3.25/h） | 推导 |
| DeepSeek-V3 671B/37B/14.8T tokens 约 2.664M H800 GPU-hours（报告含上下文扩展/后训练为 2.788M）；Llama 3 405B 最高 16,384 H100、38–43% BF16 MFU | arXiv:2412.19437 / arXiv:2407.21783 |
| 2026 年第三方审计 173 条研究岗：最常要求 evals/benchmarks 62%、LLM 原理 61%、post-training 49%、论文 49%、agents 46%、RL 44%、PyTorch 44%、推理/服务 27%；PhD 硬性要求研究科学家 17% vs 研究工程师 8%；论文要求 49% vs 24% | profrod.ai 第三方统计（2026；非公司披露） |
| Anthropic 2026-10 官方报告：技术岗 junior 占比从 2025 初 21% 降到 14%，junior 技术招聘占比从 27% 降到 9%，junior 岗位约 6% | anthropic.com/research/employment-at-anthropic（2026-10-16） |
| 第三方分析：前沿实验室 onsite 到 offer 转化率 <1%，研究科学家 <0.5%；Anthropic 工程员工中位约 12.2 年经验，基础设施背景 40.4%、ML 28.3% | Sundeep Teki / Tencent Cloud 第三方分析（2026；推断性） |

> **解读**：岗位确实存在，但竞争极强；DeepSeek 的公开 JD 与面试报告支持
> “手写 MHA、DPO 推导、MoE 通信、推理加速、论文追问”这些准备方向。不要把
> “无硬性学历门槛”理解成“门槛低”——加分项和面试深度都很高。

## 5. CS336 Spring 2026（已核实，2026-12-29 访问）

> 课程：Stanford CS336（Language Modeling from Scratch），Spring 2026。官网
> https://cs336.stanford.edu/ ；GitHub 组织 https://github.com/stanford-cs336 。
> 以下事实来自 5 份 Spring 2026 assignment handout（basics / systems / scaling / data /
> alignment）与 handout 中给出的公开仓库；具体分数、版本与 API 细节以官网和 handout 为准。

| 事实 | 来源 |
| --- | --- |
| 课程与仓库：Stanford CS336 Spring 2026；官网 https://cs336.stanford.edu/ ，GitHub 组织 https://github.com/stanford-cs336 ；5 个作业仓库为 assignment1-basics、assignment2-systems、assignment3-scaling、assignment4-data、assignment5-alignment | cs336.stanford.edu；github.com/stanford-cs336；各 assignment handout 封面/仓库链接（2026-12-29 访问） |
| A1（basics，Building a Transformer LM，handout v26.0.3）：从零实现 BPE tokenizer、带 RMSNorm/RoPE/SwiGLU 的 Transformer LM、交叉熵损失、AdamW、带 warmup 的 cosine 学习率、梯度裁剪、训练循环与模型/优化器 checkpoint 存取；除少量 PyTorch 基类外不得使用 torch.nn/torch.nn.functional/torch.optim 高层定义 | CS336 A1 handout §1–5 |
| A1 数据与 leaderboard：TinyStories 与 OpenWebText 两个纯文本数据集；在 OpenWebText 上训练并提交 leaderboard，规则为单个 B200 最多 45 分钟，期望至少超过 5.0 loss 的朴素基线 | CS336 A1 handout §1、§7.5；github.com/stanford-cs336/assignment1-basics-leaderboard |
| A1 low-resource tip（官方）：用 staff solution 可在 Apple M4 Max（36 GB RAM）上训练小型 LM 生成相当流畅的文本，Metal GPU（MPS）约 <5 分钟、CPU 约 30 分钟 | CS336 A1 handout “Low-Resource Tip: Assignment 1 on Apple Silicon or CPU” |
| A2（systems，Systems and Parallelism，handout v26.1.3）：benchmarking/profiling harness（Nsight 等）、activation checkpointing、FlashAttention-2 的 Triton kernel（前向与反向）、DDP、optimizer state sharding、FSDP | CS336 A2 handout §1 |
| A2 leaderboard：8B 模型完整训练 step 速度；BF16、causal mask、batch size 2、seq_len 32,768，在 2×B200 上计时；限制是不能改变模型输入/输出行为 | CS336 A2 handout §9 |
| A3（scaling，Scaling Laws，handout v26.0.5）：用 IsoFLOPs 方法拟合缩放律；通过 training API 提交超参数并读回验证损失；目标是在 48 B200-hour 预算下选最优模型规模与超参；拟合缩放律的额外预算为 12 B200-hour（目标的 25%），超出即硬上限 | CS336 A3 handout §1–3 |
| A3 training API：在真实 B200 上运行训练任务（共享队列）；提交时按 max_runtime_seconds 预留预算，完成/失败后按实际运行时间重算并退回未用时间；所有 run 为单 B200；支持 AdamW/SGD 与 warmup-cosine 调度 | CS336 A3 handout §3（API 说明） |
| A4（data，Filtering Language Modeling Data，handout v26.0.1）：Common Crawl HTML→text（Resiliparse；WARC 遍历用 FastWARC）、fastText 语言识别（lid.176.bin）、PII 掩码（邮箱/电话/IP）、有害内容过滤、Gopher 质量过滤规则子集、fastText 质量分类器、精确行去重、MinHash+LSH 模糊文档去重 | CS336 A4 handout §1–3 |
| A4 训练与评测：在过滤后的数据上训练 GPT-2 small-shaped、约 430M 参数模型；8×B200 数据并行、每卡 batch size 128、16,384 步、context 512，约 2^33 ≈ 8.6B training tokens（handout 报告约 2 小时）；验证指标为 Paloma 的 C4 100 domains 子集困惑度 | CS336 A4 handout §4 与 scripts/train.py 说明 |
| A5（alignment，Reasoning RL，handout v26.0.0）：模型 OLMo-2-0425-1B，任务 GSM8K；实现 zero-shot / few-shot / chain-of-thought prompting 与 on-policy GRPO，并对比 RFT、Dr. GRPO、MaxRL 等 on-policy 变体 | CS336 A5 handout §1–5 |
| A5 off-policy 与 GSPO：一次推理后做多个 minibatch 更新；实现 importance reweighting 的 none / noclip / grpo（token 级 clip）/ gspo（序列级 clip，用序列内几何平均重要性权重）；实验默认 cliprange：offpolicy_clip 0.2、offpolicy_gspo 3e-4 | CS336 A5 handout §6 |
| A5 运行环境与可选补充：两张 GPU，一张用 Hugging Face transformers 训练（GPU 0），另一张跑 vLLM 推理（GPU 1），通过 NCCL 同步权重；handout 提到可选的 alignment/safety supplement（instruction tuning/alignment），主文未展开 DPO 细节 | CS336 A5 handout §3.1、§4.2.1–4.2.2、tests 说明（DPO 等细节需回查 supplement） |

## 6. 教学近似（不是官方数字）

- `month_03_attention_variants` 的 MLA 行用 60 层、128 头、d_c=512、d_rope=64
  做教学算术；DeepSeek-V2 的官方数字以论文/config 为准。
- `month_06_systems` 的激活估算用 34×/2× 一阶模型；真实框架受实现影响。
- `month_08_pretrain_ablation` 的 `small_100m` 为 100.09M 总参数（75.52M 非
  embedding），`medium_300m` 为 297.45M 总参数；用于预算/管线演练，不是
  任何官方模型复现。
- GPU-hours 用 400 TFLOPS/GPU、MFU 0.4 的教学假设；H100 dense BF16 峰值为
  989 TFLOPS，实际 MFU 常见 30–50%。
- `projects/p3_tiny_moe/analysis.py` 的 EP all-to-all 估算用 8192 token、hidden
  4096、FP16、400 Gbps 的显式教学假设；各模型配置以 `configs.py` 为准，缺项留 `?`。
- `projects/p4_inference_lab` 的 int8/int4/6-bit KV 量化是教学级 per-token 或
  per-group 仿射量化，不是任何官方推理引擎的逐位实现。
- `projects/p5_frontier_config_lab` 的参数/KV/FLOPs 是按公开 config 字段的解析
  估算；官方已给数字的项标注 `official` 并校验命中，派生量用 `*` 标注。
- P6（scaling budget lab）的 training API 是确定性模拟（deterministic simulation），
  只返回模拟验证损失，不跑真实 B200 训练，也不连接 CS336 A3 的真实训练队列；
  query budget 为教学设定的查询预算，不是 12 B200-hour 的真实 wall-clock 额度。
- Month 09 数据实验（A4-lite）使用合成语料，不包含真实 Common Crawl WARC/WET、
  fastText 模型或真实 PII/有害内容数据；HTML→text、语言 ID、PII、有害内容、
  Gopher 过滤、质量分类器、精确行去重、MinHash+LSH 近去重均在合成数据上演练。
- Month 11 评测审计使用合成评测数据，不包含真实 benchmark 污染、真实 grader 或
  真实模型采样；pass@k、grader agreement、seed variance/CI 为教学演示。
- 本仓库不包含完整的 Triton kernel、DDP/FSDP/TP 多卡训练、Common Crawl 管线或
  1B 级模型复现；CS336 A1–A5 的数字与配置仅作参考锚点，需回查官方 handout/站点。

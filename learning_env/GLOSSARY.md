# 缩写与术语表（Glossary）

> 本表收录项目文档中出现的缩写、英文全称与中文含义。读某月材料遇到不认识的缩写，先查这里。
> 约定：正文首次出现关键缩写时尽量写成 `缩写（English Full Name，中文）`；本表是完整对照。
> 专有名词（DeepSeek、PyTorch、NumPy、arXiv 等）不是缩写，不强行展开。

## 1. 注意力与模型架构

| 缩写 | 英文全称 | 中文含义 | 说明 |
| --- | --- | --- | --- |
| MHA | Multi-Head Attention | 多头注意力 | 每个 query head 有独立的一组 K/V |
| MQA | Multi-Query Attention | 多查询注意力 | 所有 query head 共享一组 K/V |
| GQA | Grouped-Query Attention | 分组查询注意力 | query head 分组共享 K/V；GQA-1=MQA，GQA-H=MHA |
| MLA | Multi-head Latent Attention | 多头潜在注意力 | 低秩 KV 压缩 + 解耦 RoPE |
| KV | Key-Value | 键-值 | KV cache 中缓存的 K 和 V |
| RoPE | Rotary Position Embedding | 旋转位置编码 | 旋转 Q/K 的通道对，点积只依赖相对位置 |
| PI | Position Interpolation | 位置插值 | 把超长位置缩放到训练范围内 |
| NTK | Neural Tangent Kernel | 神经正切核 | NTK-aware RoPE 缩放方法 |
| YaRN | Yet another RoPE extensioN | 另一种 RoPE 扩展方法 | 名称本身是递归缩写 |
| NoPE | No Positional Encoding | 无位置编码 | Llama 4 iRoPE 中的全注意力层 |
| iRoPE | interleaved Rotary Position Embedding | 交错旋转位置编码 | Llama 4 的 chunked RoPE 与 NoPE 交错 |
| MoE | Mixture of Experts | 混合专家 | 稀疏激活，只计算 top-k 专家 |
| FFN | Feed-Forward Network | 前馈网络 | Transformer 的 MLP 子层 |
| MLP | Multi-Layer Perceptron | 多层感知机 | 两层线性变换 + 激活，FFN 的实现形式 |
| LN | Layer Normalization | 层归一化 | 分为 Pre-LN 与 Post-LN |
| RMSNorm | Root Mean Square Layer Normalization | 均方根层归一化 | 不减去均值的归一化 |
| ReLU | Rectified Linear Unit | 修正线性单元 | `max(0, x)` |
| GELU | Gaussian Error Linear Unit | 高斯误差线性单元 | BERT/GPT 常用激活 |
| SiLU | Sigmoid Linear Unit | Sigmoid 线性单元 | `x * sigmoid(x)`，也叫 Swish |
| SwiGLU | Swish-Gated Linear Unit | Swish 门控线性单元 | LLaMA 系列 FFN |
| PE | Positional Encoding | 位置编码 | 给 token 注入位置信息 |
| QK-Norm | Query-Key Normalization | 查询-键归一化 | 对 Q/K 做归一化以稳定训练 |
| SSM | State Space Model | 状态空间模型 | Mamba 等线性序列模型的基础 |
| NSA | Native Sparse Attention | 原生稀疏注意力 | DeepSeek 的稀疏注意力方案 |
| DSA | DeepSeek Sparse Attention | DeepSeek 稀疏注意力 | DeepSeek-V3.2 的 lightning indexer + top-k |
| CSA | — | DeepSeek-V4 文档中的稀疏注意力组件 | 公开材料未给出全称，引用前回查 model card |
| HCA | — | DeepSeek-V4 文档中的混合注意力组件 | 公开材料未给出全称，引用前回查 model card |
| mHC | — | DeepSeek-V4 文档中的多残差流机制 | 公开材料未给出全称，引用前回查 model card |
| MTP | Multi-Token Prediction | 多 token 预测 | 一次预测多个未来 token |
| DualPipe | Dual Pipeline | 双向流水线 | DeepSeek 的流水线并行调度 |
| DeepEP | DeepSeek Expert Parallelism | DeepSeek 专家并行通信库 | 支持 all-to-all dispatch/combine |
| DeepSeekMoE | DeepSeek Mixture of Experts | DeepSeek 混合专家架构 | routed experts + shared expert |
| DeltaNet | Delta Network | Delta 网络 | 线性注意力/状态空间类架构 |
| GPipe | Google Pipeline | Google 流水线并行框架 | 经典 PP 实现 |
| Attention sink | Attention Sink | 注意力汇 | 首个 token 常吸收大量注意力；gpt-oss 等引入可学习 sink |
| Gated Attention | Gated Attention | 门控注意力 | Qwen3-Next 混合层中的 softmax 注意力（带输出门控） |
| Gated DeltaNet | Gated Delta Network | 门控 Delta 网络 | 线性注意力/状态空间类层；Qwen3-Next 按 3:1 与 Gated Attention 交错 |
| DCA | Dual Chunk Attention | 双块注意力 | Qwen3 长上下文外推：块内注意力 + 跨块注意力 |
| PagedAttention | Paged Attention | 分页注意力 | vLLM：KV cache 按固定大小 block 分页管理，降低碎片 |
| RadixAttention | Radix Attention | 基数注意力 | SGLang：用 radix tree 复用前缀 KV |
| Prefix cache | Prefix Cache | 前缀缓存 | 相同前缀直接复用已算 KV，跳过重复 prefill |
| Continuous batching | Continuous Batching | 连续批处理 | 迭代级调度，每个 decode step 动态进出请求 |
| Chunked prefill | Chunked Prefill | 分块预填充 | 把长 prompt 切块 prefill，与 decode 交错 |
| PD | Prefill-Decode | 预填充-解码 | PD 分离：prefill 池与 decode 池分开部署 |
| SLO | Service Level Objective | 服务等级目标 | 延迟/吞吐目标（如 P90 TTFT、TPOT） |
| TPOT | Time Per Output Token | 每输出 token 时间 | `(E2E − TTFT) / (output_len − 1)` |
| Speculative decoding | Speculative Decoding | 投机解码 | draft 提议 K 个 token，target 并行验证 |
| Rejection sampling | Rejection Sampling | 拒绝采样 | 投机解码中按概率接受/修正，保证输出分布不变 |
| KV quantization | KV Cache Quantization | KV 缓存量化 | INT8/INT4/FP8 等压缩 KV cache，减少显存与带宽 |
| Shared expert | Shared Expert | 共享专家 | 每个 token 都经过的专家（DeepSeekMoE 等） |
| Fine-grained experts | Fine-grained Experts | 细粒度专家 | 把专家切小、增加数量与 top-k（DeepSeekMoE） |
| Aux-loss-free balancing | Auxiliary-Loss-Free Load Balancing | 无辅助损失负载均衡 | 给路由打分加负载偏置 bias，不用 aux loss 调均衡 |
| Router z-loss | Router z-loss | 路由 z 损失 | 惩罚 router logits 过大以稳定训练（Mixtral 等） |
| Imbalance factor | Imbalance Factor | 不均衡因子 | `max_load / mean_load`；1 表示完全均衡 |

## 2. 后训练与强化学习

| 缩写 | 英文全称 | 中文含义 | 说明 |
| --- | --- | --- | --- |
| SFT | Supervised Fine-Tuning | 监督微调 | 用标注数据做指令微调 |
| RL | Reinforcement Learning | 强化学习 | 通过奖励信号优化策略 |
| RLHF | Reinforcement Learning from Human Feedback | 基于人类反馈的强化学习 | 经典三段式：SFT → RM → PPO |
| RLVR | Reinforcement Learning with Verifiable Rewards | 可验证奖励强化学习 | 用规则/答案校验代替奖励模型 |
| DPO | Direct Preference Optimization | 直接偏好优化 | 跳过显式奖励模型 |
| PPO | Proximal Policy Optimization | 近端策略优化 | 带 ratio clip 的策略梯度 |
| GRPO | Group Relative Policy Optimization | 组相对策略优化 | 组内相对优势，去掉 critic |
| DAPO | Decoupled Clip and Dynamic sAmpling Policy Optimization | 解耦裁剪与动态采样策略优化 | GRPO 的工程改进 |
| Dr. GRPO | — | 无偏 GRPO 变体 | 去掉组内 std 归一化与逐序列长度归一化，改用常数归一化；Dr. GRPO 论文指出长度/难度归一化引入优化偏差（2025；CS336 A5 §5.1） |
| RFT | Rejection Fine-Tuning | 拒绝采样微调 | 采样多条 rollout，只保留正确答案做 SFT；也叫 expert iteration（EI）（CS336 A5 §5.2） |
| MaxRL | Maximum Likelihood Reinforcement Learning | 最大似然强化学习 | 优势除以组内均值（而非 std 或常数），平均上更看重低通过率难题（CS336 A5 §5.3，据 Tajwar et al., 2026） |
| GSPO | Group Sequence Policy Optimization | 组序列策略优化 | 用序列内 token 重要性比率的几何平均做序列级重加权与 clip，替代 token 级 clip（CS336 A5 §6.3，据 Zheng et al., 2025） |
| on-policy / off-policy | On-Policy / Off-Policy | 同策略 / 异策略 | on-policy：每批 rollout 后立即更新；off-policy：一次推理后做多个 minibatch 更新，样本变旧（stale），需重要性重加权修正偏差 |
| Importance ratio | Importance Ratio | 重要性比率 | π_θ(y∣x) / π_old(y∣x)；off-policy 校正偏差但增大方差，PPO/GRPO 做 token 级 clip，GSPO 做序列级 clip |
| BT | Bradley-Terry | Bradley-Terry 模型 | 把成对偏好转成概率 |
| KL | Kullback-Leibler divergence | KL 散度 | 衡量两个分布的差异 |
| RM | Reward Model | 奖励模型 | 给回答打分 |
| PRM | Process Reward Model | 过程奖励模型 | 对推理中间步骤打分 |
| ORM | Outcome Reward Model | 结果奖励模型 | 只对最终结果打分 |
| GAE | Generalized Advantage Estimation | 广义优势估计 | PPO 中估计 advantage |
| aux | auxiliary | 辅助 | 如 aux loss（辅助负载均衡损失） |
| 1F1B | one forward, one backward | 一前一后调度 | 流水线并行调度 |
| WSD | Warmup-Stable-Decay | 预热-稳定-衰减 | 学习率调度 |
| AdamW | Adam with decoupled Weight decay | 解耦权重衰减的 Adam | 优化器 |
| SGD | Stochastic Gradient Descent | 随机梯度下降 | 优化器 |
| EMA | Exponential Moving Average | 指数移动平均 | 模型权重平滑 |

## 3. 数据、分词与评估

| 缩写 | 英文全称 | 中文含义 | 说明 |
| --- | --- | --- | --- |
| BPE | Byte Pair Encoding | 字节对编码 | 从字符对合并出子词 |
| WordPiece | Word Piece | 词片 | BERT 使用的分词算法 |
| SentencePiece | Sentence Piece | 句子片段 | 与语言无关的分词工具/算法 |
| EOS | End Of Sequence | 序列结束符 | 生成停止标志 |
| BOS | Beginning Of Sequence | 序列起始符 | 序列开头标志 |
| PAD | Padding | 填充 token | 对齐 batch 长度 |
| CLS | Classification | 分类 token | BERT 句首特殊 token |
| PPL | Perplexity | 困惑度 | 语言模型常用指标，`exp(loss)` |
| NLL | Negative Log-Likelihood | 负对数似然 | 交叉熵损失的另一视角 |
| CE | Cross-Entropy | 交叉熵 | 分类/语言建模损失 |
| MSE | Mean Squared Error | 均方误差 | 回归损失 |
| BCE | Binary Cross-Entropy | 二元交叉熵 | 二分类损失 |
| BLEU | Bilingual Evaluation Understudy | 双语评估替补 | 机器翻译常用评估指标 |
| MinHash | Min-wise independent permutations hashing | 最小哈希 | 估计集合 Jaccard 相似度 |
| SimHash | Similarity hashing | 相似哈希 | 近重复文本检测 |
| LSH | Locality-Sensitive Hashing | 局部敏感哈希 | 用哈希分桶快速找高相似项；MinHash + LSH 做模糊近重复文档去重（CS336 A4） |
| Exact line deduplication | Exact Line Deduplication | 精确行去重 | 只保留全语料中仅出现一次的行；去除逐字重复的模板/页眉页脚（CS336 A4 §3.1） |
| DCLM | DataComp-LM | DataComp 语言模型数据集 | 预训练数据基准 |
| FineWeb | — | 预训练数据集名 | 专有名词，不是缩写 |
| PII | Personally Identifiable Information | 个人可识别信息 | 姓名、邮箱、电话、IP、地址等；A4 用规则掩码/过滤邮箱、电话与 IPv4 |
| Gopher quality filters | Gopher Quality Filters | Gopher 质量过滤规则 | Gopher 论文的启发式规则：词数、平均词长、省略号行比例、含字母词比例等；A4 实现其子集 |
| Quality classifier | Quality Classifier | 质量分类器 | 用高质量/低质量样本训练分类器给网页打质量分，再按阈值过滤；A4 用 fastText |
| Contamination | Contamination | 评测污染 | 评测集内容泄漏进训练数据导致分数虚高；需做去重/污染检查 |
| Domain slice | Domain Slice | 领域切片 | 按领域/来源切分的评测子集（如 C4 100 domains），用于看分领域表现与退化 |
| pass@k | Pass at k | k 次通过率 | 采样 k 个候选、至少 1 个正确/通过测试的概率估计；代码与数学评测常用 |
| Grader agreement | Grader Agreement | 评分器一致性 | 不同评分器（人/模型/规则）判分的一致程度，可用一致率或 kappa 度量 |
| CI | Confidence Interval | 置信区间 | 统计置信区间（如 95% CI）；本表评测语境不是持续集成（Continuous Integration） |
| Seed variance | Seed Variance | 随机种子方差 | 同配置更换随机种子的结果波动；应报告多次运行的均值 ± 标准差 / CI |
| fastText | — | 文本分类库 | A4 用预训练模型 lid.176.bin 做语言识别，并用其训练质量分类器 |
| WARC / WET | Web ARChive / Web Extracted Text | 网页归档 / 网页提取文本 | Common Crawl 的原始网页归档（WARC）与提取后的纯文本（WET）；A4 从 WARC 提取文本并比对 WET |
| Common Crawl | — | 公开网页爬取语料 | 非营利组织提供的公开网页存档；A4 数据管线的起点 |
| Paloma | — | 语言模型评测基准 | 其 C4 100 domains 子集按 100 个常见域名切分；A4 用作验证集 |

## 4. 系统、并行与硬件

| 缩写 | 英文全称 | 中文含义 | 说明 |
| --- | --- | --- | --- |
| FSDP | Fully Sharded Data Parallel | 全分片数据并行 | 参数/梯度/优化器状态都分片 |
| ZeRO | Zero Redundancy Optimizer | 零冗余优化器 | stage 1/2/3 逐级切分 |
| DDP | Distributed Data Parallel | 分布式数据并行 | 每卡一份完整模型 |
| TP | Tensor Parallelism | 张量并行 | 按层内矩阵切分 |
| PP | Pipeline Parallelism | 流水线并行 | 按层切分到不同设备 |
| DP | Data Parallelism | 数据并行 | 每卡处理不同 batch |
| EP | Expert Parallelism | 专家并行 | MoE 专家分布到不同设备 |
| SP | Sequence Parallelism | 序列并行 | 按 token/序列维切分 |
| CP | Context Parallelism | 上下文并行 | 长上下文按序列切分 |
| MFU | Model FLOPs Utilization | 模型浮点运算利用率 | 实际算力 / 峰值算力 |
| FLOPs | Floating Point Operations | 浮点运算次数 | 计算量单位 |
| TFLOPS | Tera Floating Point Operations per Second | 每秒万亿次浮点运算 | 硬件吞吐单位 |
| GPU | Graphics Processing Unit | 图形处理器 | 本项目的主要算力 |
| CPU | Central Processing Unit | 中央处理器 | 通用处理器 |
| TPU | Tensor Processing Unit | 张量处理器 | Google 的加速器 |
| HBM | High Bandwidth Memory | 高带宽显存 | GPU 上的显存 |
| HBM3 | High Bandwidth Memory 3 | 第三代高带宽显存 | H100 使用 |
| SRAM | Static Random-Access Memory | 静态随机存取存储器 | GPU 片上高速缓存 |
| OOM | Out Of Memory | 显存/内存不足 | 训练常见错误 |
| NVLink | NVIDIA Link | NVIDIA 高速 GPU 互联 | 节点内 GPU 通信 |
| PCIe | Peripheral Component Interconnect Express | 高速外设互连 | CPU 与 GPU 等设备互连 |
| RDMA | Remote Direct Memory Access | 远程直接内存访问 | 跨节点低延迟通信 |
| IB | InfiniBand | 无限带宽网络 | 高性能集群互联 |
| NDR | Next Data Rate | InfiniBand NDR | 400 Gb/s 一代 |
| NCCL | NVIDIA Collective Communications Library | NVIDIA 集合通信库 | all-reduce/all-gather 等 |
| GEMM | General Matrix Multiply | 通用矩阵乘法 | 注意力/FFN 的核心算子 |
| TMA | Tensor Memory Accelerator | 张量内存加速器 | Hopper 架构的异步拷贝单元 |
| SXM | NVIDIA SXM module | NVIDIA SXM 模块形态 | 多 GPU 基板互联 |
| TTFT | Time To First Token | 首 token 延迟 | 推理服务指标 |
| GPTQ | GPT Quantization | GPT 量化 | 训练后权重量化 |
| AWQ | Activation-aware Weight Quantization | 激活感知权重量化 | 训练后权重量化 |
| vLLM | virtual Large Language Model | 虚拟大语言模型 | 推理引擎名，通常不展开 |
| CUDA | Compute Unified Device Architecture | 统一计算设备架构 | NVIDIA GPU 编程平台 |
| MPS | Metal Performance Shaders | Metal 性能着色器 | Apple GPU 计算后端；PyTorch 设备名 `mps` |
| Metal | Metal | 苹果图形计算 API | Apple Silicon 的 GPU 接口 |
| Unified memory | Unified Memory | 统一内存 | Apple Silicon CPU/GPU 共享内存池；48 GB 为整机上限 |
| FP8 | 8-bit Floating Point | 8 位浮点 | 训练/推理低精度格式 |
| FP16 | 16-bit Floating Point | 16 位浮点 | 半精度 |
| FP32 | 32-bit Floating Point | 32 位浮点 | 单精度 |
| BF16 | Brain Floating Point 16 | 16 位脑浮点 | 与 FP32 同指数范围 |
| E4M3 | Exponent 4, Mantissa 3 | 4 位指数 + 3 位尾数的 FP8 | 适合权重/前向 |
| E5M2 | Exponent 5, Mantissa 2 | 5 位指数 + 2 位尾数的 FP8 | 适合梯度 |
| H100 / H800 / A100 | NVIDIA GPU 型号 | NVIDIA GPU 型号 | 专有名词 |
| GB | Gigabyte | 吉字节 | 十进制 10^9 字节；显存/存储常用 |
| GiB | Gibibyte | 吉比字节 | 二进制 2^30 字节；`112 GB ≈ 104.3 GiB` |
| TB | Terabyte | 太字节 | 十进制 10^12 字节 |
| IO | Input/Output | 输入/输出 | 读写数据；FlashAttention 的 IO-aware 指减少 HBM 读写 |
| Triton | — | GPU kernel 编程语言/DSL | OpenAI 开源；CS336 A2 用 Triton 写 FlashAttention-2 前向/反向 kernel |
| Activation checkpointing | Activation Checkpointing | 激活检查点 / 梯度检查点 | 不保存全部激活，只保存部分检查点，反向时重算其余；用额外计算换显存（CS336 A2；约多一次前向） |
| Mixed precision | Mixed Precision | 混合精度 | 前向/反向用 BF16/FP16 低精度，master weights、优化器状态与累加保留 FP32；FP16 常需 loss scaling |
| Ring all-reduce | Ring All-Reduce | 环形全归约 | GPU 排成环做 reduce-scatter + all-gather；每卡通信量约 2(N−1)/N × 数据量，带宽最优（Month 06 / CS336 A2） |
| IsoFLOPs | Iso-FLOPs | 等算力曲线 | 固定训练 FLOPs 预算下扫描模型/数据规模，取 loss 最低点估计该预算的最优配置（CS336 A3） |
| Chinchilla scaling law | Chinchilla Scaling Law | Chinchilla 缩放律 | 算力最优时模型参数与训练 token 近似同比例扩展；Chinchilla 70B/1.4T ≈ 20 tokens/param（arXiv:2203.15556） |
| Compute-optimal | Compute-Optimal | 算力最优 | 给定算力预算下使 loss 最低的模型规模/数据量/超参组合 |
| Query budget | Query Budget | 查询预算 | 调用 training API 做 scaling 实验的额度；CS336 A3 为 12 B200 小时（目标 48 B200 小时训练的 25%），按预留/实际运行时间计 |
| Training API | Training API | 训练查询接口 | 提交模型/训练超参并取回验证损失的接口；CS336 A3 为真实 B200 任务队列，本项目 P6 为确定性模拟 |

## 5. 通用、工程与文档

| 缩写 | 英文全称 | 中文含义 | 说明 |
| --- | --- | --- | --- |
| LLM | Large Language Model | 大语言模型 | 本项目的研究对象 |
| LM | Language Model | 语言模型 | 预测下一个 token 的模型 |
| GPT | Generative Pre-trained Transformer | 生成式预训练 Transformer | 自回归语言模型架构 |
| BERT | Bidirectional Encoder Representations from Transformers | 双向编码器表示 | 双向 Transformer 编码器 |
| ViT | Vision Transformer | 视觉 Transformer | 把图像切成 patch 的 Transformer |
| AI | Artificial Intelligence | 人工智能 | 领域总称 |
| ML | Machine Learning | 机器学习 | 领域总称 |
| API | Application Programming Interface | 应用程序接口 | 程序间调用约定 |
| JSON | JavaScript Object Notation | JavaScript 对象表示法 | 常用数据交换格式 |
| CSV | Comma-Separated Values | 逗号分隔值 | 表格数据格式 |
| HTML | HyperText Markup Language | 超文本标记语言 | 网页结构 |
| CSS | Cascading Style Sheets | 层叠样式表 | 网页样式 |
| CDN | Content Delivery Network | 内容分发网络 | 静态资源加速 |
| JD | Job Description | 岗位描述 | 目标岗位说明 |
| DS | DeepSeek | 深度求索 | 目标公司/项目 |
| S1–S18 | Sprint 1–18 | 第 1–18 个 Sprint | `DS_jd_target.md` 的 Sprint 标签 |
| D/C/E/R/Q | Derivation / Coding / Experiment / Review / Quiz | 推导 / 编码 / 实验 / 复盘 / 测验 | 路线表每周任务类型 |
| HF | Hugging Face | Hugging Face | 模型/数据集社区平台 |
| NaN | Not a Number | 非数值 | 数值计算异常 |
| LR | Learning Rate | 学习率 | 优化器步长 |
| SAE | Sparse Autoencoder | 稀疏自编码器 | 机制可解释性工具 |
| AIME | American Invitational Mathematics Examination | 美国数学邀请赛 | 数学推理评测集 |
| GLM | General Language Model | 通用语言模型 | 智谱模型系列 |
| LLaMA | Large Language Model Meta AI | Meta 的大语言模型 | 模型系列名 |
| GPUh | GPU-hour | GPU 小时 | 算力预算单位 |
| A3B | 3B Active parameters | 30 亿激活参数 | Qwen3-Next-80B-A3B 的命名 |
| EP2048 | Expert Parallelism 2048 | 2048 专家并行规模 | DeepEP 的扩展规模 |
| README | Read Me | 项目说明 | 文件名 |
| TODO | To Do | 待办 | 代码/文档标记 |
| FAQ | Frequently Asked Questions | 常见问题 | 文件名 |
| QA | Question & Answer | 问答 | 文件名 |
| PASS | Pass | 通过 | 自检状态 |
| CONVERGED | Converged | 已收敛 | 训练状态 |
| YAML | YAML Ain't Markup Language | 一种配置格式 | 递归缩写 |
| OK | Okay | 正常 | 状态 |
| ACM | Association for Computing Machinery | 美国计算机协会 | “ACM 编程题”指该协会竞赛风格的算法题 |
| Closed-book | Closed-Book | 闭卷实现 | 不看参考实现/资料，独立从零写出组件或推导并通过测试（CS336 A1 风格；本项目 P0 用） |
| Adapter tests | Adapter Tests | 适配器测试 | 测试通过调用你实现的 adapter 钩子判分；只填实现，不改测试文件（CS336 A1–A5 与 A4-lite 形式） |

## 6. 项目内专名与待核实项

| 名称 | 全称/含义 | 说明 |
| --- | --- | --- |
| IRTK | — | 旧方案中的机制可解释性工具名。公开检索未找到对应项目；`DECISIONS.md` 记录公开生态中 IRTK 指 Image Registration Toolkit（医学影像配准），本项目按“未核实”处理 |
| NDIF | National Deep Inference Fabric | 美国国家深度推理设施；`nnsight` 的远程模型推理服务，需申请 API key |
| R1 | DeepSeek-R1 | DeepSeek 的推理模型名，不是缩写 |
| CS336 | Stanford CS336: Language Modeling from Scratch | 斯坦福大学“从零构建语言模型”课程；官网 cs336.stanford.edu、GitHub 组织 stanford-cs336 |
| V2 / V3 / V3.2 | DeepSeek-V2 / V3 / V3.2 | DeepSeek 模型版本号，不是缩写 |
| MH | Mechanism Hypothesis | 本项目“机制假设卡”编号前缀（如 MH-02-01） |
| DX | Design eXperiment | 本项目“实验设计”编号前缀（如 DX-08-01） |
| CircuitKIT | — | Lexsi Labs 的机制可解释性工具包，不是缩写 |
| LSAL | — | CircuitKIT 的许可标识（v1.2）；具体全称与条款以项目仓库为准 |
| DeepSeek / OpenAI / NVIDIA / GitHub / arXiv / PyTorch / NumPy / nanoGPT / MathJax / TransformerLens / nnsight | 专有名词 | 不展开 |

## 7. 数学符号与占位符

| 符号 | 含义 | 说明 |
| --- | --- | --- |
| QK | Query-Key | `QK^T` 表示 query 与 key 的点积 |
| dW / dQ / dK / dV / dS / dA / dO / dL | derivative / gradient | `dW = ∂L/∂W`；前缀 d 表示对损失的导数 |
| XWq / XWk / XWv | X times Wq/Wk/Wv | 矩阵乘法 `X @ Wq` 的简写，不是缩写 |
| YYYY-MM-DD | Year-Month-Day | 日期占位格式 |

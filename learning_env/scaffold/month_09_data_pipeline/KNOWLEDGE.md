# Month 09 知识详解 · 数据与训练管线

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_09_data_pipeline.md`](../../monthly_tasks/month_09_data_pipeline.md)
> 本月代码：[`README.md`](README.md)、[`QA.md`](QA.md)（有提问时创建）
> 本文讲解本月任务涉及的**知识**，不是任务清单；执行步骤与门禁见任务卡。

## 0. 知识地图

| # | 知识点 | 对应代码 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | tokenizer 与分词一致性 | `pipeline.py` | 能说清词表/特殊 token/版本 |
| 2 | 数据配比 | `pipeline.py` | 能设计 2–3 来源的采样权重 |
| 3 | 去重 | `pipeline.py` | 能区分精确去重与近似去重 |
| 4 | 内容哈希划分 | `pipeline.py` | 能保证 train/val 不泄漏 |
| 5 | packing 与 EOS/attention mask | `pipeline.py` | 能解释打包对 loss 的影响 |
| 6 | 污染检查 | `pipeline.py` | 能做 n-gram 重叠检查 |
| 7 | 存储/吞吐/成本估算 | 数据卡 | 能算 token 数与成本 |

## 1. Tokenizer 与分词一致性

- tokenizer 决定 **token 到 id 的映射**；词表、特殊 token、normalization 规则都属于版本的一部分。
- 训练/评估/推理必须用**同一个 tokenizer 版本**；换 tokenizer 等于换输入分布。
- 特殊 token：BOS / EOS（End Of Sequence，序列结束符）/ PAD 决定序列边界与 loss mask，必须显式处理。
- 去重、划分、污染检查都应基于 **原始文本或稳定 hash**，而不是分词后的 token（tokenizer 变了 id 就变了）。

## 2. 数据配比

多来源数据的常见策略：

```text
按来源权重采样，或按温度平滑后的权重采样
```

- 配比决定模型“看到什么世界”；代码、数学、多语种的比例会直接影响能力分布。
- 记录每个来源的 token 数、采样权重、实际消耗 token；只看“文档数”会被长短文档误导。
- 有效 token 数要考虑去重、截断、drop；去重前的 token 数会高估预算。

## 3. 去重

| 类型 | 方法 | 适用 |
| --- | --- | --- |
| 精确去重 | 文档/段落 hash | 完全重复 |
| 近似去重 | MinHash + LSH、SimHash | 模板化、轻微改动 |
| 子串去重 | n-gram 后缀数组 | 长段落重复 |

去重粒度（文档级/段落级/行级）影响很大：文档级去重保留更多上下文，行级去重更激进但可能切断语义。重复数据会让模型过拟合、浪费 token，也会加剧记忆与隐私风险。

## 4. 内容哈希划分

正确做法是**按文档内容 hash 划分**，而不是按行随机：

```text
split = hash(document) % 100 < 90 ? train : val
```

- 按行随机会让同一文档的不同行同时出现在 train 和 val，造成泄漏；
- 同一文档、同一模板的变体也可能泄漏，近似去重后再划分更稳；
- 记录 hash 算法与划分比例，保证他人可重建同一份划分。

## 5. Packing 与 EOS / attention mask

把多条短文档拼成固定长度序列：

```text
[doc1 tokens][EOS][doc2 tokens][EOS]...
```

- 必须保留 EOS，否则模型学不到“文档结束”；
- 需要 attention mask 防止跨文档注意力（或不 mask 但要接受文档间串扰）；
- loss 是否只在目标 token 上计、是否屏蔽 padding，会影响训练信号；
- packing 改变序列边界，是任务卡点名的常见错误来源。

## 6. 污染检查

评估集不能出现在训练数据里。常用做法：

- 取 eval 样本的 **n-gram**（如 13-gram），在 train 中做重叠检查；
- 精确匹配 + 近似匹配（归一化后）结合；
- 记录重叠率、命中样本、处理方式（删除/隔离）。

n-gram 检查会有假阳性（通用短语）和假阴性（改写），报告里要说明方法边界。

## 7. 存储/吞吐/成本估算

- uint16 存储：`bytes = tokens * 2`；10B token ≈ 20 GB。
- tokenizer 吞吐决定预处理时间；去重/污染检查通常是离线批处理。
- 成本估算要包含：原始数据存储、tokenized bin、去重中间结果、训练读取带宽。
- 记录数据卡：来源、token 数、重复率、配比、划分 hash、tokenizer 版本。

## 8. 常见错误清单

- 按行随机划分，导致同文档泄漏。
- 只看去重前 token 数，不知道有效 token。
- packing 改变 EOS/attention mask 却没有记录。
- 没有记录 tokenizer 版本。
- 用文档数而不是 token 数做配比。
- 污染检查只做精确匹配，漏掉改写。

## 前沿模型连接

以下事实来自 [`../../SOURCES.md`](../../SOURCES.md)；具体管线细节以论文/官方代码为准。P5（[`../../projects/p5_frontier_config_lab/TASK.md`](../../projects/p5_frontier_config_lab/TASK.md)）是 Month 07→08 的桥接，不插在 Month 08—12 之间。

- **FineWeb**（arXiv:2406.17557）：15T 英文 token 语料 + 1.3T FineWeb-Edu；数据管线消融用 1.71B 模型/28B token 样本。
- **DCLM**（arXiv:2406.11794）：400M/8.2B tokens 约 26 H100-hours/run，400M 模型能可靠区分数据质量；可作为本地配比消融的规模参照。
- **规模手算**：uint16 存储 `bytes = tokens × 2`，15T token ≈ 30 TB、1.3T ≈ 2.6 TB；本地 demo 的约 4K train token 只是管线最小版。
- **去重/划分/污染**：精确 hash 去重、内容哈希划分、n-gram 污染检查是可复现教学版；近重复（MinHash（Min-wise independent permutations hashing，最小哈希）/SimHash（Similarity hashing，相似哈希））与过滤阈值等论文细节未收入 `SOURCES.md`，以 FineWeb/DCLM 论文与官方管线为准。
- **实验落点**：用 `pipeline.py --demo` 做 mini-filtering/packing toy，把每个阶段映射到现代数据 mix 阅读笔记；100 step smoke 接 `month_08_pretrain_ablation/train.py`（Mac 48GB 自动 cuda→mps（Metal Performance Shaders，Apple GPU 加速后端）→cpu）。

## 9. 自检

- [ ] 说明 tokenizer 版本对数据管线的影响。
- [ ] 设计一个 2–3 来源的配比，并给出 token 级采样权重。
- [ ] 区分精确去重、近似去重、子串去重。
- [ ] 解释内容哈希划分为什么能避免泄漏。
- [ ] 说出 packing 时 EOS 与 attention mask 的作用。
- [ ] 设计一次 13-gram 污染检查并解释假阳性。
- [ ] 手算 10B token 的 uint16 存储与训练读取量。

## 10. 延伸

- baseline 与 eval harness 的冻结见 Month 08 的 [`KNOWLEDGE.md`](../month_08_pretrain_ablation/KNOWLEDGE.md)。
- 配比消融与归因见 Month 10 的 [`KNOWLEDGE.md`](../month_10_ablation_round1/KNOWLEDGE.md)。

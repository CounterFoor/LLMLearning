# Month 09 脚手架 · 可复现数据管线

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 本月知识详解见 [`KNOWLEDGE.md`](KNOWLEDGE.md)：tokenizer、配比、去重、内容哈希划分、packing、污染检查、成本估算。
> 前沿模型连接见 [`KNOWLEDGE.md`](KNOWLEDGE.md) 的 `前沿模型连接`（FineWeb 15T + 1.3T FineWeb-Edu、DCLM 400M/8.2B 与本地 toy 管线差异）。

> 对应任务卡：`../../monthly_tasks/month_09_data_pipeline.md`。
> 相关小项目：P5 [`../../projects/p5_frontier_config_lab/TASK.md`](../../projects/p5_frontier_config_lab/TASK.md)（Month 07→08 桥接，配置/估算模板可回看）。
> 完整参考实现 + 练习，不是 TODO 桩。

## 文件

| 文件 | 作用 |
| --- | --- |
| `pipeline.py` | byte tokenizer、去重、内容哈希划分、配比、packing、n-gram 污染检查 |
| `selfcheck.py` | 5 项自检（原有管线） |
| `synthetic_web.py` | 确定性合成网页语料（103 篇）：干净、精确重复、近重复、非英文、短页、省略号页、乱码页、模板页、PII、有害、评测泄漏 |
| `web_filters.py` | HTML→文本、语言识别、PII 掩码、有害关键词、Gopher 质量规则、行级精确去重、hashed 特征逻辑回归质量分类器 |
| `minhash_lsh.py` | 5-gram shingle、MinHash 签名、分带 LSH 候选对、精确 Jaccard 校验与聚类去重 |
| `downstream_lm.py` | 词级插值三元 LM、固定干净评测集 loss/PPL、13-gram 污染检查与去污染 |
| `data_lab.py` | A4-lite 数据过滤实验室 CLI：`--check`（13 项自检）与 `--demo`（漏斗表 + 摘要 JSON） |
| `artifacts/` | 原有 demo 生成的 `train.bin` / `val.bin` / `data_card.json`（已跟踪）；`data_lab.py --demo` 默认另写未跟踪的 `data_lab_summary.json`，验证建议用 `--out` 指向临时目录 |

## 命令

```bash
python learning_env/scaffold/month_09_data_pipeline/selfcheck.py
python learning_env/scaffold/month_09_data_pipeline/pipeline.py --demo
python learning_env/scaffold/month_09_data_pipeline/data_lab.py --check
python learning_env/scaffold/month_09_data_pipeline/data_lab.py --demo
# 不在 artifacts/ 留未跟踪摘要时，用 --out 指向临时路径：
python learning_env/scaffold/month_09_data_pipeline/data_lab.py --demo --out /tmp/m09_data_lab_summary.json
```

demo 产出约 4K train tokens / 1.6K val tokens；`data_card.json` 记录来源、
去重数、配比、划分 salt、污染率。

Mac 48GB：管线为纯 Python/NumPy，本机可直接跑；100 step smoke 接 `month_08_pretrain_ablation/train.py`（自动 cuda→mps（Metal Performance Shaders，Apple GPU 加速后端）→cpu）。

## 管线要点

1. **按内容哈希划分**：同一文档永远落在 train 或 val；不要按行随机切。
2. **精确去重**：sha256 去重；真实数据还需要近重复（MinHash/SimHash）。
3. **配比**：按来源权重采样；记录每个来源的有效 token 数，而不是原始行数。
4. **packing**：固定长度切块，尾部 padding；注意 EOS/attention mask。
5. **污染检查**：n-gram 重叠率；发现泄漏就换评测集或剔除。

## 练习

1. 把 `tokenize_bytes` 换成真实 BPE tokenizer（如 `tiktoken`），比较 token 数。
2. 实现近重复检测（5-gram MinHash 或 SimHash），报告去重率。
3. 改 `seq_len`/配比，观察 `train_sequences` 与有效 token 的变化。
4. 把 `artifacts/train.bin` 接到 `month_08_pretrain_ablation/train.py --data ...`。
5. 故意把 eval 文档混入 train，确认 `contamination_rate` 报警。

## 常见错误

- 按行随机划分，同一文档泄漏到两边。
- 只统计去重前 token，误导预算。
- 配比按文档数而不是 token 数。
- 忘记记录 tokenizer 版本/特殊 token。

## 数据过滤实验室（CS336 A4-lite）

> Stanford CS336（Language Modeling from Scratch，斯坦福“从零构建语言模型”课程）Assignment 4（A4，数据过滤作业）的离线精简版（A4-lite）。真实作业处理 Common Crawl（CC，公共网页抓取项目）WARC（Web ARChive format，网页归档格式）/WET（Web Extracted Text，网页抽取文本）并训练 430M GPT-2 small；本地只复现过滤、去重、下游评测的完整链路，语料为内置确定性合成网页（103 篇），不下载数据、不联网。

### 命令

```bash
python learning_env/scaffold/month_09_data_pipeline/data_lab.py --check
python learning_env/scaffold/month_09_data_pipeline/data_lab.py --demo --out /tmp/m09_data_lab_summary.json
# 调参数（练习用）：哈希数、bands 数、阈值
python learning_env/scaffold/month_09_data_pipeline/data_lab.py --demo --out /tmp/m09_mh.json --num-hashes 64 --bands 8 --threshold 0.7
```

- `--check`：13 项确定性自检（语料、HTML 清洗、语言识别、PII、有害过滤、Gopher 规则、质量分类器、行去重、MinHash 估计、LSH 召回、污染检测、下游确定性、摘要 JSON）。
- `--demo`：打印漏斗表（每阶段 docs in/out/removed）与下游 raw vs filtered 表，并把摘要 JSON 写到 `--out`（默认 `artifacts/data_lab_summary.json`，该文件不在 git 跟踪内；不想污染工作区就用 `--out` 指到临时目录）。
- 原有 `pipeline.py`、`selfcheck.py`（5/5）保持不变。

### 管线阶段与过滤器

| 阶段 | 实现（`web_filters.py` / `minhash_lsh.py` / `downstream_lm.py`） | 合成语料里的效果（Windows CPU 实测） |
| --- | --- | --- |
| HTML（HyperText Markup Language，超文本标记语言）→文本 | `html.parser` 去 `script/style`、块标签换行、实体解码（`&amp;`/`&nbsp;`/`&eacute;`）、行内空白折叠 | 103 → 103；脚本/样式文字不进入正文 |
| 语言识别 | 先看 CJK 字符占比，再看英文 vs 法/西语停用词比例，返回 `(lang, conf)`；筛选 `en` 且 `conf>=0.5` | 103 → 95（去掉 8 篇非英文：4 中文 + 2 法 + 2 西） |
| 有害内容 | 关键词短语表（含词边界），hits≥3 判为 harmful | 95 → 90（去掉 5 篇，命中 6–7 次） |
| Gopher 质量规则 | 词数 50–100000；平均词长 3–10；以 `...` 结尾的行 ≤30%；含字母词比例 ≥80%；英文停用词 ≥2 | 90 → 76（6 短页、4 省略号页、4 乱码页） |
| PII（Personally Identifiable Information，个人可识别信息）掩码 | 正则替换 email / IPv4 / 美式电话为 `|||EMAIL_ADDRESS|||` 等占位符并计数（不删文档） | 76 → 76；email=8、phone=7、ip=6，分布在 6 篇 |
| 质量分类器 | 512 维 signed hashing 的 unigram+bigram + 8 维统计特征（词数、平均词长、字母比、停用词比、TTR（Type-Token Ratio，词型/词例比）、省略号比、行数、数字比），NumPy 全批量逻辑回归（lr=0.5, 600 epochs, L2=1e-3）；训练池与语料分离 | 76 → 71（去掉 5 篇模板/登录页；train_acc=1.000, val_acc=1.000，val n=33） |
| 精确行去重 | 全语料按 SHA-256（Secure Hash Algorithm 256-bit，安全哈希算法 256 位）行哈希计数，只保留出现恰好 1 次的行，剩余 <20 字符的文档丢弃 | 71 → 59（删 227 次重复行；6 篇 exact_dup 与 6 篇被复制原文一起整篇消失） |
| MinHash（Min-wise independent permutations hashing，最小哈希）+ LSH（Locality-Sensitive Hashing，局部敏感哈希） | 文本转小写、NFD（Unicode Normalization Form D，Unicode 规范分解形式）去重音、去标点；词 5-gram shingle；K=128 个通用哈希 `(a*x+b) mod (2^31-1)` 取最小签名；16 bands × 8 rows 分桶得候选对；再用精确 Jaccard ≥0.7 校验并并查集聚类，每簇留最靠前文档 | 59 → 49（10 对候选 = 10 对真近重复，全部删对；|估计−真实 Jaccard| 均值 0.0157、最大 0.0477；真实 Jaccard 约 0.82–0.87） |
| 去污染（13-gram） | 评测集 token 的 13-gram 集合与每篇训练文档求重叠；`matched>=5 且 frac>=0.5` 判泄漏 | 49 → 48（抓住 1 篇植入的 eval_leak，覆盖率 177/177；污染率 0.1024 → 0.0000） |
| 最终语料 | 42 篇 clean + 6 篇 PII（已掩码） | 103 → 48 篇；保留 token 9,030 / 19,717（45.8%） |

### 下游效果（tiny interpolated trigram LM）

固定干净评测集：12 篇主题词与语料同域、但句式模板独立的文章（2,295 个词级 token）；LM 为词级插值（Dirichlet 平滑）三元模型，未登录词映射 `<unk>`；损失为 nats/token，PPL（Perplexity，困惑度）= `exp(loss)`。

| 训练语料 | 文档数 | Token 数 | 保留率 | Val loss | PPL | 13-gram 污染率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw（原样，含 1 篇泄漏） | 103 | 19,717 | 1.000 | 2.4482 | 11.57 | 0.1024 |
| raw（去污染后） | 102 | 19,503 | 0.989 | 4.5158 | 91.45 | 0.0000 |
| filtered（完整管线） | 48 | 9,030 | 0.458 | 4.2167 | 67.81 | 0.0000 |

- 公平对比是 raw（去污染后） vs filtered：过滤+去重让固定评测集 loss 降低 0.2991 nats/token（PPL 91.45 → 67.81）。
- raw（含泄漏）的 2.4482 是**假好**：被植入的评测文档直接抬高了 raw 的 eval 覆盖率并背下了评测文本；所以必须先看污染率，再看 loss。
- 保留率只有 45.8%：去掉了非英文/有害/低质/重复，且行去重会把“原文+副本”两边都删掉（丢掉 6 篇 clean 原文的词汇）；filtered 在评测集上有 210 个 `<unk>` 位置，多于 raw 的 161 个，但仍赢在概率质量集中。

实测运行时间（Windows 11 CPU，Python 3.13，NumPy 2.5.5，torch 2.15.0+cpu）：`--demo` 空载约 0.38 s，系统负载较高时约 1.1 s（其中空载时 HTML→文本 0.017 s、语言 0.013 s、有害 0.019 s、Gopher 0.008 s、PII 0.010 s、分类器 0.083 s、行去重 0.007 s、MinHash+LSH 0.044 s、去污染 0.024 s、下游 LM 0.152 s）；`--check` 13/13 PASS（含流水线缓存，约 1–2 s）；`selfcheck.py` 5/5 PASS。

### MinHash/LSH 参数实验（本机实测，K 为哈希数，每带 r 行、共 b 带，b×r=K）

| 参数 | 单带命中阈值 `(1/b)^(1/r)` | 候选对 | 真重复对 | 删除文档 |
| --- | ---: | ---: | ---: | ---: |
| K=128, 16 bands × 8 rows（默认） | 0.707 | 10 | 10 | 10 |
| K=64, 8 bands × 8 rows | 0.771 | 10 | 10 | 10 |
| K=128, 32 bands × 4 rows | 0.420 | 14 | 10 | 10 |
| K=128, 4 bands × 32 rows | 0.958 | 0 | 0 | 0 |
| K=64, 16 bands × 4 rows | 0.771 | 76 | 10 | 10 |

### 常见陷阱与边界

- **MinHash/LSH 参数**：`b×r` 必须等于 `K`（否则报错）；候选概率为 `1-(1-s^r)^b`，带多行少提高召回也增加候选，带少行多漏掉近重复；签名估计方差约 `sqrt(s(1-s)/K)`，所以 K 太小估计误差大；先对文本做规范化（小写、去重音、去标点、压空白）再切 5-gram shingle；LSH 只是候选生成，最终必须用精确 Jaccard 复核再聚类。
- **精确行去重语义**：一行出现 >1 次就从所有文档删掉，因此被整篇复制的原文与副本都会整篇消失；真实管线需决定是否接受这种“连带删除”。
- **PII 假阳性/假阴性**：合成语料故意使用保留域名/号码段（`example.org`、`555-01xx`、`203.0.113.0/24` 等）；真实网页里版本号 `1.2.3.4`、订单号/日期可能被误判为 IPv4/电话，国际号码、带分机号、`[at]` 变体又会漏；掩码本身也会改变下游 token 分布。
- **质量分类器泄漏**：若正负样本共享模板、near-dup 或同一域名同时进 train/val，val_acc 会虚高；本 lab 的 val_acc=1.000 是合成语料“太干净”的结果，不代表真实 Common Crawl；真实场景要按文档/域名/近重复簇分组划分，并监控阈值带来的 precision/recall 取舍。
- **为什么必须看下游评测**：过滤器的价值最终由固定干净评测集上的 loss/污染率判断，而不是删了多少文档；本 demo 里同事先看 raw loss 会得出“过滤变差了”的相反结论（因为泄漏与 `<unk>` 构成），去污染后才公平。tiny trigram 只是教学代理，不能替代 Transformer 规模结论。
- **诚实边界**：合成语料（103 篇 / 12 篇评测）与启发式语言识别/关键词有害过滤/正则 PII 均比真实管线（fastText（专有名词，Facebook AI Research 开源文本分类库）`lid.176`、Dolma fastText 分类器、Resiliparse 抽取等）简单得多；本地没有 Common Crawl 全量（250B+ 页面）与 430M 参数训练，任何百分比都不能外推到真实数据；真实 CC 子集可作为后续可选扩展。

### 练习

1. **换哈希**：把 `minhash_lsh.py` 的基础 shingle 哈希从 `zlib.crc32` 换成 `hashlib.blake2b(..., digest_size=8)` 取模，或改 `MinHasher(seed=...)`，比较签名估计误差与耗时（保持确定性）。
2. **调 bands/rows 与阈值**：用 `--num-hashes 64 --bands 8 --threshold 0.7`、`--num-hashes 128 --bands 4` 等参数跑 `--demo --out /tmp/...`，记录候选对/真重复/漏检，并画出 `1-(1-s^r)^b` 曲线。
3. **过滤消融**：在 `data_lab.py` 中临时跳过某个阶段（如质量分类器或 Gopher 规则、MinHash 去重），记录最终文档数、token 保留率、污染率与 eval loss 变化；解释每个过滤器贡献。
4. **PII 审计**：构造 `version 1.2.3.4`、`2026-01-15`、`order 12345678`、`+44 20 7946 0958` 等样本，统计误报/漏报并调整正则。
5. **接真实 LM**：把 `downstream_lm.py` 的 tiny LM 换成 `month_08_pretrain_ablation/train.py` 或字符级 GPT，比较 raw/raw 去污染/filtered 三组 loss 排序是否与 trigram 一致。
6. **可选真实 CC**：若能离线拿到小型 WARC/WET 样本，用现有 `extract_text`/`mask_pii` 处理 20 篇并人工审计；不要在默认命令里联网下载。

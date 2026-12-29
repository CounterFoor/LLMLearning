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
| 8 | HTML（HyperText Markup Language，超文本标记语言）→文本 | `web_filters.py` | 能说清 script/style、实体与空白处理 |
| 9 | 语言识别 | `web_filters.py` | 能解释启发式置信度、阈值与 fastText 对比 |
| 10 | PII（Personally Identifiable Information，个人可识别信息）掩码 | `web_filters.py` | 能区分掩码与删除、说出误报/漏报 |
| 11 | 有害内容过滤 | `web_filters.py` | 能说明关键词/分类器与误伤代价 |
| 12 | Gopher 质量过滤规则 | `web_filters.py` | 能列出规则与阈值并解释局限 |
| 13 | 质量分类器 | `web_filters.py` | 能解释 hashed 特征、val 准确率与泄漏风险 |
| 14 | 精确行去重 | `web_filters.py` | 能解释 hash 计数与连带删除 |
| 15 | MinHash（Min-wise independent permutations hashing，最小哈希）+ LSH（Locality-Sensitive Hashing，局部敏感哈希） | `minhash_lsh.py` | 能推导 Jaccard 估计与 bands/rows 阈值 |
| 16 | 下游训练效果与污染检查 | `downstream_lm.py` | 能解释为何看固定 eval 与污染率 |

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

## 8.5 数据过滤实验室（CS336 A4-lite）

> Stanford CS336（Language Modeling from Scratch，斯坦福“从零构建语言模型”课程）Assignment 4（A4，数据过滤作业）的离线精简版。代码：`web_filters.py`、`minhash_lsh.py`、`downstream_lm.py`、`synthetic_web.py`、`data_lab.py`。合成语料只有 103 篇、12 篇固定评测文档，所有数字只用于理解机制，不能外推到 Common Crawl（CC，公共网页抓取项目）。

### 为什么先过滤再训练

Common Crawl 原始页面是 HTML（HyperText Markup Language，超文本标记语言），混杂导航/脚本/广告、非英文、低质模板页、重复内容、PII（Personally Identifiable Information，个人可识别信息）与有害内容。直接训练会浪费 token、放大记忆与隐私风险、污染评测。CS336 A4 的管线顺序：HTML→文本 → 语言识别 → PII 掩码 → 有害内容 → Gopher 质量规则 → 质量分类器 → 精确行去重 → MinHash（Min-wise independent permutations hashing，最小哈希）+ LSH（Locality-Sensitive Hashing，局部敏感哈希）→ 下游训练。真实作业还涉及 WARC（Web ARChive format，网页归档格式）/WET（Web Extracted Text，网页抽取文本）解析与 430M GPT-2 small 训练，本地用合成语料与 tiny trigram LM 复现同构流程。

### 1. HTML→文本

- 目标：保留可见正文，去掉 `script`/`style`/模板噪声，解码实体（`&amp;`、`&nbsp;`、`&eacute;`），折叠空白。
- `web_filters.py` 用 `html.parser`（`convert_charrefs=True`）：跳过 `script/style/noscript/template/svg`，块标签前后插入换行，再按行压空白并去空行。
- 真实作业用 Resiliparse 做抽取和编码检测（UTF-8 之外还有 GBK 等）；本地只处理 Unicode 字符串。
- 常见错误：把脚本/JSON 文字带进正文、不解码实体导致 n-gram 被 `&amp;` 污染、把导航/页脚误当正文（它们会进入行去重和语言识别）。

### 2. 语言识别

- 目标：保留目标语言并给出置信度；CS336 A4 用 fastText（专有名词，Facebook AI Research 的文本分类库；不是缩写）`lid.176` 的英文概率 ≥0.7 作为英文过滤。
- 本地启发式：CJK 字符占比 ≥0.2 → `zh`；否则统计英文 vs 法/西语停用词比例，`conf = min(1, 0.5 + 2·margin)`，只保留 `en` 且 `conf ≥ 0.5`。
- 陷阱：网页导航/页脚（本地合成页的英文 nav/footer）会把乱码页“抬”成英文，最后靠 Gopher 规则才删掉；代码、短文本、双语页与相近语种（西/葡/法）容易误判；阈值低会漏进非目标语言，阈值高会误删短英文页。真实系统需在人工标注样本上校准阈值并报告混淆矩阵。

### 3. PII 掩码

- 三类：email、美式电话、IPv4（IPv6 未覆盖）；用 `|||EMAIL_ADDRESS|||` 等占位符替换并计数，不删除整篇文档。
- 边界设计：用 `(?<![\w.])`、`(?![\w.])` 避免把嵌入更长字符串的数字当电话；IPv4 用 0–255 分段与 `(?!\d|\.\d)` 允许句末句点；电话要求 3-3-4 分组。
- 误报/漏报：版本号 `1.2.3.4` 会命中 IPv4；日期 `2026-01-15`、订单号可能命中或漏掉；国际号码、分机号、`[at]` 混淆写法会漏。合成语料只用保留域名/号码段（`example.org`、`555-01xx`、`203.0.113.0/24`、`192.0.2.0/24`、`198.51.100.0/24`），避免真实 PII。
- 下游影响：占位符成为训练分布的一部分，掩码策略变化要记录；掩码不能阻止模型从其他字段推断隐私。

### 4. 有害内容过滤

- 两类常见：NSFW（Not Safe For Work，不适合工作场所内容）与 toxic speech（有毒言论）；真实作业用 Dolma 的 fastText 分类器（Jigsaw 数据训练）。
- 本地用关键词/短语表 + 词边界匹配，hits ≥3 判有害，并输出 hits 与每百词命中率。
- 误伤（医学、新闻引用、引号内讨论）与漏报（改写、隐晦表达）都存在；关键词有语言/文化偏差。过滤阈值本质是安全召回 vs 误删正常数据的取舍，需要人工抽检。

### 5. Gopher 质量规则

Gopher 论文（Rae et al., 2021）用简单启发式删明显低质网页；本地实现子集：

- 词数 <50 或 >100000；
- 平均词长不在 [3, 10]；
- 以 `...` 结尾的行占比 >30%；
- 含至少一个字母的词占比 <80%；
- 额外：英文停用词 <2（避免纯符号/代码片段）。

优点是可解释、零训练成本；缺点是模板/登录/付费墙/重复短语页全部能通过（合成 boilerplate 5 篇就是由质量分类器抓到），也会误删代码片段、短 FAQ、列表页。真实 Gopher Appendix A 还有文档/段落级规则与重复计数。

### 6. 质量分类器

- 真实思路：以可信来源（Wikipedia 外链、Reddit 高 karma 链接）网页为正例，Common Crawl 随机页为负例，训练 fastText 二分类器给全量页面打分，按阈值保留。
- 本地实现：512 维 signed feature hashing（`zlib.crc32` 取模得索引、符号位）+ 8 维统计特征（log 词数、平均词长、含字母比、停用词比、TTR（Type-Token Ratio，词型/词例比）、省略号行比、行数、数字比）；NumPy 全批量逻辑回归 `p = sigmoid(w·x + b)`，梯度 `Xᵀ(p-y)/n + λw`，lr=0.5、600 epochs、L2=1e-3。训练池 96 篇（63 train / 33 val）与主测试语料分离。
- 泄漏风险（重点）：(a) 正负样本共享模板、近重复或同域名同时进 train/val，val 准确率虚高；(b) 用被过滤语料本身的标签训练再评测同一批文档是循环论证；(c) 类别极不平衡时 accuracy 无意义，应看 precision/recall 与阈值；(d) 参考源（Wikipedia）分布偏移会系统性歧视口语/论坛/非英文优质内容。本 lab 的 val_acc=1.000 是合成语料过于简单的结果，不是真实能力声明。
- 过滤顺序：Gopher 已删掉短页/乱码/省略号页后，分类器在剩余文档上抓出 5 篇模板页；真实管线中分类器负责规则抓不到的“语义低质”。

### 7. 精确行去重

- CS336 方法：第一遍用行哈希（本地 SHA-256（Secure Hash Algorithm 256-bit，安全哈希算法 256 位））计数全语料每一行出现次数；第二遍只保留恰好出现 1 次的行；剩余太短的文档丢弃。
- 语义后果：跨页共享的页头/页脚/导航/版权行会被全部删掉；被整篇复制的页面因为每行都出现 2 次，**原文和副本一起消失**（本地 12 篇：6 原文 + 6 exact_dup）。这是“全局行去重”的预期行为，但会损失合法原文的词汇。
- 边界：只处理逐字相同的行；改写、空白差异不会命中；段落级/文档级去重是另外的粒度。

### 8. MinHash + LSH 近重复去重

1. **规范化**：NFD（Unicode Normalization Form D，Unicode 规范分解形式）去重音、小写、去标点、压缩空白（RefinedWeb 做法，减少表面差异漏检）。
2. **shingle**：词 5-gram 集合 `S(doc)`。
3. **Jaccard**：`J(A,B) = |A∩B| / |A∪B|`。
4. **MinHash**：k 个独立哈希 `h_i`，签名 `sig_i(A) = min_{x∈A} h_i(x)`。性质：`P(sig_i(A)=sig_i(B)) = J(A,B)`，因此签名对应位置相等的比例是无偏估计；方差约 `J(1-J)/k`（k=128 时标准差 ≤0.044）。本地用 `x = crc32(shingle) mod p`，`h_i(x) = (a_i x + b_i) mod p`，`p = 2^31-1`，`a_i,b_i` 由固定 seed 生成，int64 不溢出（`(p-1)^2 < 2^63`）。
5. **LSH**：把 K 维签名切成 b 个 band、每带 r 行（`b·r = K`）。两文档至少一个 band 完全相同即成为候选：`P(candidate | s) = 1 - (1 - s^r)^b`，S 曲线拐点约 `(1/b)^(1/r)`。b 多→召回高、候选多；b 少→候选少、易漏检。
6. **验证与聚类**：候选对计算精确 shingle Jaccard，`≥ threshold` 才 union-find 合并；每簇保留最小下标的代表文档，其余删除。LSH 只负责候选召回，不能用估计值直接决定删除。
7. **参数实测**（103 篇合成语料、10 对植入近重复，真实 Jaccard≈0.82–0.87，5-gram，阈值 0.7）：

| 参数 | 拐点 `(1/b)^(1/r)` | 候选对 | 真重复对 | 删除 |
| --- | ---: | ---: | ---: | ---: |
| K=128, 16×8 | 0.707 | 10 | 10 | 10 |
| K=64, 8×8 | 0.771 | 10 | 10 | 10 |
| K=128, 32×4 | 0.420 | 14 | 10 | 10 |
| K=128, 4×32 | 0.958 | 0 | 0 | 0 |
| K=64, 16×4 | 0.771 | 76 | 10 | 10 |

8. **陷阱**：忘记归一化；shingle 太短导致通用短语碰撞、太长导致改写漏检；K 太小估计噪声大；LSH 候选未做精确复核；band/row 与阈值不联动调参；删除簇时未定义确定性代表；把“估计 Jaccard 高”直接当重复而跳过验证。

### 9. 下游训练效果与污染检查

- 过滤器的价值最终由**固定干净评测集**上的 loss（或 PPL（Perplexity，困惑度）= `exp(loss)`）与污染率决定，而不是删了多少文档。
- 本地 tiny LM：词级 tokenizer（小写单词/数字/单符号）上的插值三元模型：
  - `P1(w) = (c(w)+α)/(N+αV)`，`α=0.5`；
  - `P2(w|h) = (c(h,w)+β·P1(w))/(c(h)+β)`；
  - `P3(w|h2,h1) = (c(h2,h1,w)+β·P2(w|h1))/(c(h2,h1)+β)`，`β=5`；
  - `loss = -mean(log P3)`（nats/token，含 `<eos>`）。
- 13-gram 污染：把评测文档切成 token 13-gram 集合，与训练文档求交集；`matched≥5 且 frac≥0.5` 判泄漏并去污染。合成语料植入 1 篇 verbatim eval 文档（去污染前污染率 0.1024，删除后 0）。
- demo 实测（Windows CPU 2026-12-29，详见 `README.md`）：raw（含泄漏）2.4482 / PPL 11.57 / 污染 0.1024；raw 去污染后 4.5158 / 91.45 / 0；filtered 4.2167 / 67.81 / 0。公平对比是 raw 去污染 vs filtered：过滤让 loss 降 0.2991 nats/token；保留 token 45.8%。
- 教训：含泄漏的 raw loss 反而最低（2.4482），因为它背下了评测文档并提高了 eval 词汇覆盖；必须同时报告污染率，不能只看 loss。filtered 的 `<unk>` 位置（210）多于 raw（161），因为词表更小且行去重丢掉了 6 篇被复制原文；但它仍赢在概率质量集中。
- 规模差异：CS336 A4 下游训练是 GPT-2 small 形状约 430M 参数、8×B200、16,384 步、约 `2^33 ≈ 8.6B` 训练 token，在 Paloma 的 C4（Colossal Clean Crawled Corpus，巨型干净网页语料库）100 domains（100 个高频域名子集）上评 loss；本地 tiny LM 只是 CPU 上的教学代理，排序结论不能外推到 Transformer。

### 10. 边界与自检

- 诚实边界：语料是代码生成的 103 篇（48 clean + 6 exact + 10 near + 8 非英文 + 6 short + 4 ellipsis + 4 garbled + 5 boilerplate + 6 PII + 5 harmful + 1 leak）；语言识别、有害过滤、PII 都是简化启发式；没有真实 WARC/WET、没有 Common Crawl 全量、没有 430M 训练。真实 CC 样本可作为后续可选扩展。
- 自检命令：`python learning_env/scaffold/month_09_data_pipeline/data_lab.py --check`（13 项）；`--demo --out /tmp/m09.json` 看漏斗与下游表。

## 9. 自检

- [ ] 说明 tokenizer 版本对数据管线的影响。
- [ ] 设计一个 2–3 来源的配比，并给出 token 级采样权重。
- [ ] 区分精确去重、近似去重、子串去重。
- [ ] 解释内容哈希划分为什么能避免泄漏。
- [ ] 说出 packing 时 EOS 与 attention mask 的作用。
- [ ] 设计一次 13-gram 污染检查并解释假阳性。
- [ ] 手算 10B token 的 uint16 存储与训练读取量。
- [ ] 解释 HTML→文本为什么要去 script/style 并解码实体。
- [ ] 区分 PII 掩码与文档删除，并各举一个误报和漏报。
- [ ] 写出 MinHash 的 Jaccard 估计性质与 LSH 候选概率 `1-(1-s^r)^b`，并说明 bands/rows 取舍。
- [ ] 列出至少 4 条 Gopher 质量规则，并解释模板页为什么能绕过它们。
- [ ] 说明质量分类器的两类泄漏（模板/近重复跨 split、用被过滤语料自评）以及为何要看固定评测集 loss + 污染率。

## 10. 延伸

- 数据过滤实验室（CS336 A4-lite）：`README.md` 的“数据过滤实验室（CS336 A4-lite）”一节、`data_lab.py --check/--demo`、`web_filters.py`、`minhash_lsh.py`、`downstream_lm.py`。真实数据过滤细节以 CS336 A4 讲义与 FineWeb/DCLM 论文为准。
- baseline 与 eval harness 的冻结见 Month 08 的 [`KNOWLEDGE.md`](../month_08_pretrain_ablation/KNOWLEDGE.md)。
- 配比消融与归因见 Month 10 的 [`KNOWLEDGE.md`](../month_10_ablation_round1/KNOWLEDGE.md)。

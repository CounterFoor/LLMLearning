# 第 09 月 · 数据与训练管线

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 09 月（共 18 月） |
| 阶段 | Phase 2 · 小规模预训练研究 |
| 能力重心 | 数据工程 + 可复现 |
| 前置 | 第 08 月：预训练立项与 baseline |
| 项目轨 | 无新项目（P0–P5 在 Month 02—08）；可回看 P5 `p5_frontier_config_lab` 的配置/估算模板 |
| 本月主线 | tokenizer → 配比 → 去重 → packing → 污染检查 → 100-step 管线 |
| 下月 | 第 10 月：第一轮消融 |

## 2. 本月能力目标

- 能构建可复现的 token 数据管线：tokenizer、配比、去重、packing、train/val 划分。
- 能用内容哈希划分数据，做 n-gram 污染检查。
- 能跑通 100 step 训练并产出可复现记录（命令/配置/哈希）。
- 能估算数据管线的存储/吞吐/成本。
- 能对照 FineWeb（15T 英文 token + 1.3T FineWeb-Edu）与 DCLM（DataComp-LM，DataComp 语言模型数据集）的规模与口径，说明本地 toy 管线与真实数据管线的差异（以论文/官方管线为准）。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 读 FineWeb/DCLM 数据管线（FineWeb 15T 英文 token + 1.3T FineWeb-Edu，管线消融 1.71B 模型/28B token；DCLM 400M/8.2B 锚点约 26 H100-hours/run；见“前沿模型连接”） | 跑 `pipeline.py` 生成 toy bins | 检查 token 数/重复率；用现有管线做 mini-filtering/packing toy | 写数据卡 + 现代数据 mix 阅读笔记 |
| 2 | 设计配比（2–3 来源）；对照现代数据 mix 阅读笔记 | 实现配比采样/打包 | 对比不同配比的 token 分布 | 写配比表 |
| 3 | 设计污染检查 | 实现 n-gram 重叠检查 | 检查 eval 泄漏 | 写污染报告 |
| 4 | 复习 | 修管线 | 100 step smoke（Mac 48GB 走 MPS 自动设备） | 2h 代码审查 + 成本估算 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_09/`）

1. 数据管线脚本/配置：tokenizer、配比、去重、packing、划分哈希。
2. 数据卡：来源、token 数、重复率、配比、划分哈希。
3. 污染检查报告（n-gram 重叠、发现的泄漏/无泄漏）。
4. 100 step smoke 记录与成本估算。
5. 2h 代码审查记录。
6. （可选·前沿）现代数据 mix 阅读笔记：FineWeb/FineWeb-Edu/DCLM 的规模、管线阶段与本地 toy 的差异。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_09_data_pipeline/`
- 文件：`pipeline.py`、`selfcheck.py`、`README.md`、`synthetic_web.py`、`web_filters.py`、`minhash_lsh.py`、`downstream_lm.py`、`data_lab.py`
- 命令：

```bash
python learning_env/scaffold/month_09_data_pipeline/selfcheck.py
python learning_env/scaffold/month_09_data_pipeline/pipeline.py --demo
```

- 产出 `artifacts/train.bin` / `val.bin` / `data_card.json`，可直接接
  `month_08_pretrain_ablation/train.py --data ...`。
- 小项目回看：P5 `learning_env/projects/p5_frontier_config_lab/TASK.md`（Month 07→08 桥接）。
- Mac 48GB：`pipeline.py`/`selfcheck.py` 为纯 Python/NumPy，本机可跑；100 step smoke 接 `month_08_pretrain_ablation/train.py`，设备自动 cuda→mps（Metal Performance Shaders，Apple GPU 加速后端）→cpu。

## 5.1 数据过滤实验室（CS336 A4-lite）

> Stanford CS336（Language Modeling from Scratch，斯坦福“从零构建语言模型”课程）Assignment 4（A4，数据过滤作业）的离线精简版：复现 HTML→文本、语言识别、PII 掩码、有害过滤、Gopher 规则、质量分类器、精确行去重、MinHash+LSH 近重复去重与下游评测。语料为代码生成的 103 篇合成网页（48 clean + 6 exact_dup + 10 near_dup + 8 非英文 + 6 short + 4 ellipsis + 4 garbled + 5 boilerplate + 6 PII + 5 harmful + 1 eval 泄漏）与 12 篇固定干净评测文档；不联网、确定性、纯 Python/NumPy，Windows CPU 空载约 0.4 s（负载高时约 1.1 s）跑完。

### 命令

```bash
python learning_env/scaffold/month_09_data_pipeline/data_lab.py --check
python learning_env/scaffold/month_09_data_pipeline/data_lab.py --demo --out /tmp/m09_data_lab_summary.json
# 参数练习（K、bands、阈值）：
python learning_env/scaffold/month_09_data_pipeline/data_lab.py --demo --out /tmp/m09_mh.json --num-hashes 64 --bands 8 --threshold 0.7
```

- 原有 `selfcheck.py`（5/5）与 `pipeline.py` 保持不变；`data_lab.py --check` 13 项 PASS。
- `--demo` 默认写 `artifacts/data_lab_summary.json`（未跟踪生成物）；验证或提交前用 `--out` 指向临时目录，避免污染已跟踪的 `artifacts/`（`train.bin`、`val.bin`、`data_card.json`）。

### 阶段与过滤器（合成语料实测漏斗 103 → 48）

| 阶段 | 做法 | 实测 |
| --- | --- | --- |
| HTML（HyperText Markup Language，超文本标记语言）→文本 | `html.parser` 去 `script/style`、块标签换行、实体解码、空白折叠 | 103 → 103 |
| 语言识别 | CJK 占比 + 英/法/西停用词比例，返回 `(lang, conf)`；保留 `en, conf≥0.5` | 103 → 95（删 8 非英文） |
| 有害内容 | 关键词短语 + 词边界，hits≥3 | 95 → 90（删 5） |
| Gopher 质量规则 | 词数 50–100000、平均词长 3–10、`...` 结尾行 ≤30%、含字母词 ≥80%、停用词 ≥2 | 90 → 76（删 6 短页、4 省略号页、4 乱码页） |
| PII（Personally Identifiable Information，个人可识别信息）掩码 | email / IPv4 / 美式电话正则替换为占位符并计数 | email=8、phone=7、ip=6（6 篇，不删文档） |
| 质量分类器 | 512 维 hashed unigram+bigram + 8 维统计特征 + NumPy 逻辑回归；训练池 96 篇（63/33）与语料分离 | 76 → 71（删 5 模板页）；train/val acc 1.000/1.000 |
| 精确行去重 | SHA-256（Secure Hash Algorithm 256-bit，安全哈希算法 256 位）行哈希全语料计数，仅留出现 1 次的行 | 71 → 59（删 227 次重复行；6 原文 + 6 exact_dup 整篇消失） |
| MinHash（Min-wise independent permutations hashing，最小哈希）+ LSH（Locality-Sensitive Hashing，局部敏感哈希） | NFD（Unicode Normalization Form D，Unicode 规范分解形式）去重音/小写/去标点；词 5-gram shingle；K=128 通用哈希签名；16 bands × 8 rows；精确 Jaccard ≥0.7 验证后并查集聚类 | 59 → 49（10 候选对 = 10 真近重复，全部删对；|估计−真实| 均值 0.0157） |
| 去污染 | 评测 token 的 13-gram 重叠：matched≥5 且 frac≥0.5 判泄漏 | 49 → 48（删 1 篇 eval 泄漏；污染率 0.1024 → 0.0000） |

### 下游效果（tiny interpolated trigram LM，固定 12 篇干净 eval，2,295 token）

| 训练语料 | 文档 | Token | 保留率 | Val loss | PPL | 13-gram 污染率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| raw（含泄漏） | 103 | 19,717 | 1.000 | 2.4482 | 11.57 | 0.1024 |
| raw 去污染后 | 102 | 19,503 | 0.989 | 4.5158 | 91.45 | 0.0000 |
| filtered（完整管线） | 48 | 9,030 | 0.458 | 4.2167 | 67.81 | 0.0000 |

- 公平对比（raw 去污染 vs filtered）：过滤+去重让固定评测集 loss 降低 0.2991 nats/token（PPL 91.45 → 67.81）；保留 45.8% token（去掉了非英文/有害/低质/重复，行去重连带删掉 6 篇原文）。
- raw 含泄漏时 loss 最低是“假好”：泄漏文档直接抬高了 eval 覆盖并背下评测文本；先看污染率再看 loss。
- 实测耗时空载约 0.38 s（负载高时约 1.1 s；分类器 0.083 s、MinHash+LSH 0.044 s、下游 LM 0.152 s、其余各 <0.03 s，为空载实测）。

### 陷阱（至少能口头解释）

- **MinHash/LSH 参数**：`bands×rows=K`；候选概率 `1-(1-s^r)^b`，拐点 `(1/b)^(1/r)`；实测 K=128 16×8 候选 10/删 10，K=128 32×4 候选 14/删 10，K=128 4×32（拐点 0.958）候选 0/删 0，K=64 16×4 候选 76/删 10；LSH 只产生候选，必须用精确 Jaccard 复核；规范化、shingle 长度与 K 都影响估计误差（方差约 `J(1-J)/K`）。
- **PII 假阳性/假阴性**：版本号 `1.2.3.4` 像 IPv4；日期/订单号/国际号码/分机/`[at]` 写法易误报或漏报；本地只用保留域名/号码段（`example.org`、`555-01xx`、`192.0.2.0/24` 等）；掩码占位符会进入下游 token 分布。
- **质量分类器泄漏**：模板/近重复/同域名同时出现在 train/val 会抬高 val 准确率；本 lab 用独立合成训练池但 val_acc=1.000 仍只是“合成语料太简单”，真实 CC 须按文档/域名/近重复簇分组划分，并看 precision/recall 与阈值；用被过滤语料自评是循环论证。
- **为什么下游评测重要**：过滤器价值由固定干净 eval 的 loss + 污染率决定，不是删了多少；泄漏会让 raw 看起来更好；tiny trigram 只是 CPU 教学代理，不能替代 430M Transformer 的结论。
- **行去重连带删除**：全局“只留唯一行”会让被整篇复制的原文与副本一起消失。

### 练习

1. **换哈希**：把 `minhash_lsh.py` 的基础 shingle 哈希从 `zlib.crc32` 换成 `blake2b` 取模（或改 `MinHasher` seed），比较签名估计误差与耗时（保持确定性）。
2. **调 bands/rows**：跑 `--num-hashes 64 --bands 8`、`--num-hashes 128 --bands 4` 等，记录候选对/真重复/漏检，推导 `1-(1-s^r)^b` 曲线并解释取舍。
3. **过滤消融**：临时跳过某个过滤阶段（质量分类器、Gopher、MinHash 或去污染），比较最终文档数、token 保留率、eval loss 与污染率，写一张消融表。
4. **PII 审计**：构造 `version 1.2.3.4`、`2026-01-15`、`+44 20 7946 0958` 等样本统计误报/漏报并调整正则。
5. **换下游模型**：把 `downstream_lm.py` 的 tiny LM 换成 `month_08_pretrain_ablation/train.py` 或字符级 GPT，比较三组语料的 loss 排序。
6. **可选真实 CC**：若能离线取得少量 WARC/WET 样本，用现有 `extract_text`/`mask_pii` 处理并人工审计 20 篇；默认命令不联网、不下载。

### 诚实边界

- 合成语料 103 篇、eval 12 篇；语言识别/有害过滤/PII/质量分类器都是简化启发式，真实作业用 fastText（专有名词，Facebook AI Research 开源文本分类库）`lid.176`、Dolma fastText、Resiliparse 等。
- 本地没有 Common Crawl 全量（250B+ 页面）、没有 430M GPT-2 small 训练（CS336 A4 用 8×B200、16,384 步约 8.6B token、在 Paloma 的 C4（Colossal Clean Crawled Corpus，巨型干净网页语料库）100 domains 子集评测）；任何百分比不能外推；真实 CC 子集只作为后续可选扩展。

## 6. 门禁（通过才进入下月新主题）

- [ ] 他人按 README + 配置能重建同一份划分（哈希一致）。
- [ ] eval 集固定且做过污染检查。
- [ ] 100 step 训练跑通，loss 有限且可复跑。
- [ ] `selfcheck.py` 全部 PASS。
- [ ] （可选·前沿）能用 FineWeb（15T / FineWeb-Edu 1.3T）与 DCLM（400M/8.2B）量级解释真实数据管线规模，并说明本地 toy 省略了哪些步骤（近重复/过滤等，以论文为准）。

## 7. 常见失败模式

- 按行随机划分导致同文档泄漏。
- 只看去重前 token 数，不知道有效 token。
- packing 改变 EOS（End Of Sequence，序列结束符）/attention mask。
- 没有记录 tokenizer 版本。

## 前沿模型连接

以下事实来自 `../SOURCES.md`（具体过滤/去重细节以论文与官方管线为准）；P5（`../projects/p5_frontier_config_lab/TASK.md`）是 Month 07→08 的桥接，不插在 Month 08—12 之间。

- **FineWeb**（arXiv:2406.17557）：15T 英文 token 语料 + 1.3T FineWeb-Edu；数据管线消融用 1.71B 模型/28B token 样本。
- **DCLM**（arXiv:2406.11794）：400M/8.2B tokens 公开锚点约 26 H100-hours/run，400M 模型能可靠区分数据质量——可作为本地数据配比消融的规模参照。
- **规模手算**：uint16 存储 `bytes = tokens × 2`；15T token ≈ 30 TB、1.3T ≈ 2.6 TB，对比本地 demo 的约 4K train tokens 可见真实管线量级。
- **去重/划分/污染**：`SOURCES.md` 未收录 FineWeb/DCLM 的具体近重复算法与过滤阈值；本地 `pipeline.py` 用精确 hash 去重、内容哈希划分、n-gram 污染检查做可复现教学版，真实步骤（MinHash（Min-wise independent permutations hashing，最小哈希）/SimHash（Similarity hashing，相似哈希）等）以论文与官方代码为准。
- **实验钩子**：跑 `pipeline.py --demo` 做 mini-filtering/packing toy，把每个阶段对应到现代数据 mix 阅读笔记；接 `month_08_pretrain_ablation/train.py` 做 100 step smoke（Mac 48GB 自动 cuda→mps→cpu）。

## 8. 与前后的关系

- 前置：第 08 月：预训练立项与 baseline
- 后续：第 10 月：第一轮消融
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。
- 项目轨：无新项目插入（P0–P5 在 Month 02—08）；可回看 P5 的配置/估算模板，训练基线沿用 Month 08 脚手架。

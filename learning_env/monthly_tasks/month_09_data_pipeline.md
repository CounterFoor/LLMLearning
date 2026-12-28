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
- 文件：`pipeline.py`、`selfcheck.py`、`README.md`
- 命令：

```bash
python learning_env/scaffold/month_09_data_pipeline/selfcheck.py
python learning_env/scaffold/month_09_data_pipeline/pipeline.py --demo
```

- 产出 `artifacts/train.bin` / `val.bin` / `data_card.json`，可直接接
  `month_08_pretrain_ablation/train.py --data ...`。
- 小项目回看：P5 `learning_env/projects/p5_frontier_config_lab/TASK.md`（Month 07→08 桥接）。
- Mac 48GB：`pipeline.py`/`selfcheck.py` 为纯 Python/NumPy，本机可跑；100 step smoke 接 `month_08_pretrain_ablation/train.py`，设备自动 cuda→mps（Metal Performance Shaders，Apple GPU 加速后端）→cpu。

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

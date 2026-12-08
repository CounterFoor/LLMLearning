# 第 09 月 · 数据与训练管线

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 09 月（共 18 月） |
| 阶段 | Phase 2 · 小规模预训练研究 |
| 能力重心 | 数据工程 + 可复现 |
| 前置 | 第 08 月：预训练立项与 baseline |
| 本月主线 | tokenizer → 配比 → 去重 → packing → 污染检查 → 100-step 管线 |
| 下月 | 第 10 月：第一轮消融 |

## 2. 本月能力目标

- 能构建可复现的 token 数据管线：tokenizer、配比、去重、packing、train/val 划分。
- 能用内容哈希划分数据，做 n-gram 污染检查。
- 能跑通 100 step 训练并产出可复现记录（命令/配置/哈希）。
- 能估算数据管线的存储/吞吐/成本。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 读 FineWeb/DCLM 数据管线 | 跑 `pipeline.py` 生成 toy bins | 检查 token 数/重复率 | 写数据卡 |
| 2 | 设计配比（2–3 来源） | 实现配比采样/打包 | 对比不同配比的 token 分布 | 写配比表 |
| 3 | 设计污染检查 | 实现 n-gram 重叠检查 | 检查 eval 泄漏 | 写污染报告 |
| 4 | 复习 | 修管线 | 100 step smoke | 2h 代码审查 + 成本估算 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_09/`）

1. 数据管线脚本/配置：tokenizer、配比、去重、packing、划分哈希。
2. 数据卡：来源、token 数、重复率、配比、划分哈希。
3. 污染检查报告（n-gram 重叠、发现的泄漏/无泄漏）。
4. 100 step smoke 记录与成本估算。
5. 2h 代码审查记录。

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

## 6. 门禁（通过才进入下月新主题）

- [ ] 他人按 README + 配置能重建同一份划分（哈希一致）。
- [ ] eval 集固定且做过污染检查。
- [ ] 100 step 训练跑通，loss 有限且可复跑。
- [ ] `selfcheck.py` 全部 PASS。

## 7. 常见失败模式

- 按行随机划分导致同文档泄漏。
- 只看去重前 token 数，不知道有效 token。
- packing 改变 EOS（End Of Sequence，序列结束符）/attention mask。
- 没有记录 tokenizer 版本。

## 8. 与前后的关系

- 前置：第 08 月：预训练立项与 baseline
- 后续：第 10 月：第一轮消融
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。

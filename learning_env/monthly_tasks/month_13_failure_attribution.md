# 第 13 月 · 失败归因

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 13 月（共 18 月） |
| 阶段 | Phase 2 · 小规模预训练研究 |
| 能力重心 | 判断力 + 诚实 |
| 前置 | 第 12 月：第二轮消融 |
| 项目轨 | 无新项目（P0–P5 在 Month 02—08）；可回引 P2 `p2_post_training_tiny` / P3 `p3_tiny_moe` 的 tiny run |
| 本月主线 | 复盘没 work 的实验 → 低成本验证 → 更新假设 → 决策 |
| 下月 | 第 14 月：Scaling 外推 |

## 2. 本月能力目标

- 能把“没 work”拆成假设错/实现错/评估不敏感/预算不足四类。
- 能设计低成本验证（小模型、短训练、阳性对照、增加 seed）。
- 能诚实归档被否定的假设，并接续下一个候选机制。
- 能写出“最可能原因 + 证据 + 下一步”。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 盘点失败/无效实验；读 `SOURCES.md` 真实失败锚点（V3 FP8、DSA warmup、DAPO/Dr. GRPO） | 建立失败日志 | 分类四类原因 | 写失败复盘草稿 |
| 2 | 设计低成本验证；写 3 假设卡的判别实验 | 跑阳性对照/小模型 | 记录结果；分析 Month 08–12 或 P2/P3 的失败 tiny run | 更新假设 |
| 3 | 做第二个验证；对照 DSA 1,000 dense + 15,000 sparse warmup 的调度敏感性 | 补 seed/指标 | 判断是否转向 | 写决策记录 |
| 4 | 复习 | 修日志 | 复核：前沿案例只作类比，不编造失败复盘 | 2h 失败复盘答辩 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_13/`）

1. 失败实验日志（条件、预期、实际、分类、证据）。
2. 至少 2 个低成本验证及结果。
3. 3 假设卡：从 Month 08–12 或 P2 `learning_env/projects/p2_post_training_tiny/` / P3 `learning_env/projects/p3_tiny_moe/` 选一次失败 tiny run，写 3 个竞争假设、各自可证伪预测、判别证据与 1 个低成本验证。
4. 被否定假设的归档 + 下一个候选机制。
5. 2h 失败复盘答辩记录。
6. 更新后的预测档案。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_13_failure_attribution/`
- 文件：`failure_log.py`、`README.md`
- 命令：

```bash
python learning_env/scaffold/month_13_failure_attribution/failure_log.py --demo
```

- 日志字段：实验 id、假设、预期、实际、分类、证据、下一步。

## 6. 门禁（通过才进入下月新主题）

- [ ] 能讲清“为什么没 work”，有证据而不是猜测。
- [ ] 被否定的假设被归档为研究产出。
- [ ] 至少一个低成本验证改变了你的判断。
- [ ] 有明确下一步。

## 7. 常见失败模式

- 把失败归因于“数据不好”但没有证据。
- 只重跑不改变任何条件。
- 不敢否定自己的假设。
- 失败日志只写结果，不写预期。

## 前沿模型连接

只引用 `SOURCES.md` 中可核实的公开失败/负向锚点；它们作为归因方法的参照，不编造模型训练事故复盘（postmortem）。

- **精度风险（FP8）**：DeepSeek-V3 的 FP8（8-bit Floating Point，8 位浮点）训练用 E4M3（Exponent 4, Mantissa 3，4 位指数 + 3 位尾数的 FP8）GEMM，激活按 1×128 tile、权重按 128×128 block scaling，每 128 个元素提升到 CUDA（Compute Unified Device Architecture，统一计算设备架构）core 累加；相对 BF16（Brain Floating Point 16，16 位脑浮点）loss 误差 <0.25%（arXiv:2412.19437）。tiny 实验出现 loss 抖动或发散时，先把“scaling/回退是否生效”列为候选假设。
- **调度敏感（DSA warmup）**：DeepSeek-V3.2-Exp 的 DSA（DeepSeek Sparse Attention，DeepSeek 稀疏注意力）用 lightning indexer 选 top-k=2048 个 KV（Key-Value，键值）token，把复杂度从 O(L²) 降到 O(L·k)；训练安排 1,000 步 dense warmup + 15,000 步稀疏训练（约 943.7B tokens）（DeepSeek-V3.2-Exp 技术报告，GitHub `deepseek-ai/DeepSeek-V3.2-Exp`）。tiny 复现稀疏/路由改动失败时，先检验 warmup 是否足够、变量是否真的生效，不要直接判“机制错”。
- **公开 RL 偏差**：DAPO（Decoupled Clip and Dynamic sAmpling Policy Optimization，解耦裁剪与动态采样策略优化）用 4 项技巧并去掉 KL（Kullback-Leibler divergence，KL 散度）；Dr. GRPO 指出 GRPO（Group Relative Policy Optimization，组相对策略优化）的长度/难度归一化引入优化偏差（倾向变长）（DAPO 论文 2025；Dr. GRPO 论文 2025）。RL（Reinforcement Learning，强化学习）类 tiny 实验要把“长度变化”与“真实能力提升”分开归因。
- **纪律**：版本敏感事实（如 DeepSeek-V4）引用前回查 `SOURCES.md` 与官方来源；失败 tiny run 的 observed 数字只能来自你自己的日志。

**本月实验（3 假设卡）**：从 Month 08—12 或 P2 `learning_env/projects/p2_post_training_tiny/`、P3 `learning_env/projects/p3_tiny_moe/` 的 tiny run 中选一次失败/无效 run，写一张 3 假设卡：3 个竞争假设（至少覆盖 hypothesis / implementation / evaluation / budget 四类中的两类）、每个假设的可证伪预测与判别证据、1 个最便宜的低成本验证；验证后把结果写回失败日志，并给出继续/停止/转向决策。

## 8. 与前后的关系

- 前置：第 12 月：第二轮消融
- 后续：第 14 月：Scaling 外推
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。
- 项目轨：P0–P5 已在 Month 02—08 插入（`learning_env/projects/`），本月不新增项目；3 假设卡的失败样本可来自 P2/P3 的 tiny run。

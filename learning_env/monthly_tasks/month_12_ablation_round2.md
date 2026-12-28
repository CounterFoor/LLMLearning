# 第 12 月 · 第二轮消融

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 12 月（共 18 月） |
| 阶段 | Phase 2 · 小规模预训练研究 |
| 能力重心 | 公平对照 + 停止条件 |
| 前置 | 第 11 月：Checkpoint 分析 |
| 项目轨 | 无新项目（P0–P5 在 Month 02—08）；可回看 P5 `p5_frontier_config_lab` 配置，训练复用 Month 10 runner |
| 本月主线 | 优化器/调度或 MoE 变量 → 公平对照 → 设计评审 → 执行 |
| 下月 | 第 13 月：失败归因 |

## 2. 本月能力目标

- 能选择一个与第一轮不同的变量：优化器/调度/MoE（Mixture of Experts，混合专家），设计公平对照。
- 能写清预期机制、判别指标、预算与停止条件。
- 能控制 token 预算、seed、数据顺序、评估 harness。
- 能在预算内做出“继续/停止/转向”的决策。
- 能把第二轮变量对应到开源 recipe 的讨论（MoE 均衡、优化器、学习率调度），并标明来源与“以论文为准”的边界。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 读优化器/调度/MoE 相关论文（MoE 均衡：aux-loss-free vs aux；Kimi K2 使用 Muon，以 arXiv:2507.20534 为准；WSD vs cosine 为阅读方向；见“前沿模型连接”） | 配置第二轮 arm（固定 token 预算） | 预跑 smoke | 写设计单 |
| 2 | 设计评审 | 固定对照 | 检查预算 | 评审记录 |
| 3 | 执行第二轮 | 记录 loss/梯度/吞吐 | 中期检查 | 更新预测 |
| 4 | 复习 | 修实验 | 复核 | 2h 设计评审 + 复盘 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_12/`）

1. 第二轮实验设计单（变量、机制、判别指标、预算、停止条件）。
2. 公平对照配置（token/seed/数据顺序/eval 一致）。
3. 运行记录与中期决策。
4. 2h 设计评审记录。
5. 与第一轮的对照表。
6. （可选·前沿）第二轮变量的“开源证据 vs 本实验条件”差异说明（标出来源与未核实项）。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_12_ablation_round2/`
- 文件：`compare.py`、`configs.json`、`README.md`
- 命令：

```bash
python learning_env/scaffold/month_12_ablation_round2/compare.py --demo
```

- 复用 `month_10_ablation_round1/run_ablation.py` 的运行器；本目录提供第二轮
  配置模板与对照检查。
- 小项目回看：P5 `learning_env/projects/p5_frontier_config_lab/TASK.md`（Month 07→08 桥接；配置/估算模板可回看）。
- Mac 48GB：`compare.py` 为纯 Python；tiny arm 训练复用 `month_10` runner + `month_08/train.py`，自动 cuda→mps（Metal Performance Shaders，Apple GPU 加速后端）→cpu；真实第二轮在 GPU 上跑，固定 token 预算。

## 6. 门禁（通过才进入下月新主题）

- [ ] 有停止条件；预算明确。
- [ ] 对照公平（token/seed/数据顺序/eval 一致）。
- [ ] 能说出预期机制与判别指标。
- [ ] 产出与第一轮可比的曲线/表。
- [ ] （可选·前沿）能说出一个第二轮变量在开源 recipe 中的对应证据（aux-loss-free、Muon、WSD/cosine 等），并标注“以论文/官方 config 为准”与固定 token 预算。

## 7. 常见失败模式

- 同时改优化器和数据配比。
- 预算超限才想停止条件。
- 对照的 token 预算不同。
- 只追求“更好看”的指标。

## 前沿模型连接

以下事实来自 `../SOURCES.md`（未收录项已标注“以论文/官方 config 为准”）；P5（`../projects/p5_frontier_config_lab/TASK.md`）是 Month 07→08 的桥接，不插在 Month 08—12 之间。无论选哪个变量，第二轮都在固定 token 预算下由 `compare.py` 审计公平对照。

- **MoE 均衡**：aux-loss-free balancing 给路由分数加 load-adjusted bias、不用 aux（auxiliary，辅助） loss，验证到 3B/200B tokens，DeepSeek-V3 采用（arXiv:2408.15664）；Switch Transformer 用 top-1 路由 + aux load-balancing loss（arXiv:2101.03961）；Mixtral 8x7B 用 Switch aux loss + router z-loss（arXiv:2401.04088）；GLM-4.5 用 loss-free balancing + 1 层 MTP（Multi-Token Prediction，多 token 预测）（arXiv:2508.06471）；DeepSeekMoE 用细粒度专家 + shared expert（arXiv:2401.06066）。
- **优化器**：Kimi K2 使用 Muon（arXiv:2507.20534，**以论文为准**；尚未收入 `SOURCES.md`）——做 AdamW（Adam with decoupled Weight decay，解耦权重衰减的 Adam） vs Muon 的变量时先核对论文设置。
- **学习率调度**：WSD（Warmup-Stable-Decay，预热-稳定-衰减） vs cosine 是阅读方向；`SOURCES.md` 未收录具体结论，以原论文/官方 config 为准，不引用未核实的数字。
- **固定预算锚点**：`steps = token_budget / (batch_size·seq_len·grad_accum)`；0.1B/20B tokens 约 8–11 GPUh/run、0.5B/50B tokens 约 105–140 GPUh/run（SOURCES §4 推导）；预算上限与停止条件在跑前写清。
- **实验落点**：训练复用 `month_10_ablation_round1/run_ablation.py` 与 `month_08_pretrain_ablation/train.py`；Mac 48GB 上 tiny demo 自动 cuda→mps→cpu，真实第二轮在 GPU 上跑。

## 8. 与前后的关系

- 前置：第 11 月：Checkpoint 分析
- 后续：第 13 月：失败归因
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。
- 项目轨：无新项目插入（P0–P5 在 Month 02—08）；第二轮训练复用 Month 10 runner 与 Month 08 trainer，配置/估算可回看 P5。

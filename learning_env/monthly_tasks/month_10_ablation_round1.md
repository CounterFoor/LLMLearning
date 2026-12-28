# 第 10 月 · 第一轮消融

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 10 月（共 18 月） |
| 阶段 | Phase 2 · 小规模预训练研究 |
| 能力重心 | 受控实验 + 归因 |
| 前置 | 第 09 月：数据与训练管线 |
| 项目轨 | 无新项目（P0–P5 在 Month 02—08）；可复用 P5 `p5_frontier_config_lab` 的配置/估算做 micro-ablation |
| 本月主线 | 3 组配比/变量 → 固定 token/seed → loss/梯度日志 → 拐点归因 |
| 下月 | 第 11 月：Checkpoint 分析 |

## 2. 本月能力目标

- 能设计 3 组受控消融（baseline + 2–3 个变量），固定 token 预算与 seed。
- 能记录 loss、梯度范数、吞吐、显存，并画出对比曲线。
- 能解释至少一个拐点，区分数据效应/优化效应/噪声。
- 能写实验前假设卡，事后对照偏差。
- 能把至少一个 arm 对应到现代开源 recipe 的消融点（混合专家负载均衡、注意力缓存与质量权衡、低精度稳定性），并说明规模/条件差异。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 写 3 组实验的假设卡；读现代开源 recipe 的消融点（aux-loss-free vs aux loss、MHA/GQA/MLA cache-质量权衡、FP8 vs BF16 稳定性；见“前沿模型连接”） | 配置 3 个 arm（可复用 P5 `p5_frontier_config_lab` 的配置/估算模板） | 预跑 50 step 检查（Mac 48GB 可用 MPS 跑 tiny） | 写实验设计单 |
| 2 | 固定 token/seed/eval | 跑 baseline + arm A | 记录 loss/grad norm | 更新预测档案 |
| 3 | 分析曲线；对照开源 recipe 归因 | 跑 arm B（必要时 C） | 找拐点/方差 | 写归因草稿 |
| 4 | 复习 | 修实验 | 复核 | 2h 归因报告 + 复盘 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_10/`）

1. 3 组实验的假设卡（实验前写）。
2. 固定 token/seed 的配置与运行记录。
3. loss/梯度范数/吞吐曲线（至少 3 个 arm）。
4. 拐点归因报告：证据、替代解释、下一步。
5. 2h 归因答辩记录。
6. （可选·前沿）把至少一个 arm 对应到公开 recipe 的消融结论（含来源与规模差异说明）。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_10_ablation_round1/`
- 文件：`run_ablation.py`、`configs.json`、`README.md`
- 命令：

```bash
python learning_env/scaffold/month_10_ablation_round1/run_ablation.py --demo
```

- 真实实验用 `month_08_pretrain_ablation/train.py`；本 runner 提供一个 CPU（Central Processing Unit，中央处理器） 可跑的
  受控消融演示与配置模板。
- 小项目回看：P5 `learning_env/projects/p5_frontier_config_lab/TASK.md`（Month 07→08 桥接；其配置/估算模板可复用于 arm 设计）。
- Mac 48GB：`run_ablation.py --demo` 调用 `month_08` 的 tiny 配置，可走 MPS（Metal Performance Shaders，Apple GPU 加速后端）；真实 0.1B arm 需要租用 GPU。

## 6. 门禁（通过才进入下月新主题）

- [ ] 变量受控（只改一个因素）；token 预算/seed 固定。
- [ ] 能解释至少一个拐点，并排除一个替代解释。
- [ ] 有实验前假设卡 + 事后偏差分类。
- [ ] 产出曲线与配置可复跑。
- [ ] （可选·前沿）能把一个 arm 的预期机制对应到开源 recipe 的证据（如 aux-loss-free vs aux、MHA/GQA/MLA、FP8 vs BF16），并标出模型规模/训练 token 差异。

## 7. 常见失败模式

- 固定 step 而不是 token 预算。
- 一个 seed 就下结论。
- 同时改多个变量，无法归因。
- 只记录最终 loss，没有曲线/梯度。

## 前沿模型连接

以下事实来自 `../SOURCES.md`（引用前回查原始论文）。P5（`../projects/p5_frontier_config_lab/TASK.md`）是 Month 07→08 的桥接，本月可复用它的配置/估算模板做 micro-ablation（不改动现有 `run_ablation.py` 与 `month_08` trainer）。

- **MoE（Mixture of Experts，混合专家）负载均衡**：aux-loss-free balancing 给路由分数加 load-adjusted bias、不用 aux（auxiliary，辅助） loss，验证到 3B/200B tokens，DeepSeek-V3 采用（arXiv:2408.15664）；Switch Transformer 用 top-1 + aux load-balancing（arXiv:2101.03961）；Mixtral 8x7B 用 Switch aux loss + router z-loss（arXiv:2401.04088）；GLM-4.5 用 loss-free balancing + 1 层 MTP（Multi-Token Prediction，多 token 预测）（arXiv:2508.06471）。
- **MHA/GQA/MLA 的 cache-质量权衡**：GQA（Grouped-Query Attention，分组查询注意力）-1=MQA（Multi-Query Attention，多查询注意力）、GQA-h=MHA（Multi-Head Attention，多头注意力），用约 5% 预训练算力 uptrain 可达 MHA 质量与 MQA 速度（arXiv:2305.13245）；MLA（Multi-head Latent Attention，多头潜在注意力） 缓存 576 维/token/layer，相对 DeepSeek 67B KV（Key-Value，键-值） cache 减少 93.3%（arXiv:2405.04434）；KV cache 公式 `2·L·H_kv·d_head·bytes/token`（together.ai KV cache blog）。
- **FP8 vs BF16 稳定性**：DeepSeek-V3 用 E4M3（Exponent 4, Mantissa 3，4 位指数 + 3 位尾数的 FP8（8-bit Floating Point，8 位浮点））GEMM（General Matrix Multiply，通用矩阵乘法），激活按 1×128 tile、权重按 128×128 block scaling，每 128 元素提升到 CUDA（Compute Unified Device Architecture，统一计算设备架构）core 累加，相对 BF16（Brain Floating Point 16，16 位脑浮点）loss 误差 <0.25%（arXiv:2412.19437）；E4M3 max ±448 适合权重/前向，E5M2（Exponent 5, Mantissa 2，5 位指数 + 2 位尾数的 FP8）max ±57,344 适合梯度（arXiv:2209.05433）。
- **数据配比消融锚点**：FineWeb 数据管线消融用 1.71B 模型/28B token 样本（arXiv:2406.17557）；DCLM（DataComp-LM，DataComp 语言模型数据集） 400M/8.2B tokens 约 26 H100-hours/run，400M 模型能可靠区分数据质量（arXiv:2406.11794）。
- **P5 复用与 Mac**：用 P5 的配置/估算做 micro-ablation 设计（如只改 `n_kv_head` 看 cache/参数量），训练仍走 `month_10_ablation_round1/run_ablation.py` + `month_08_pretrain_ablation/train.py`；Mac 48GB 上 tiny demo 自动 cuda→mps→cpu，真实 arm 用 GPU（Graphics Processing Unit，图形处理器）。

## 8. 与前后的关系

- 前置：第 09 月：数据与训练管线
- 后续：第 11 月：Checkpoint 分析
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。
- 项目轨：无新项目插入（P0–P5 在 Month 02—08）；可复用 P5 的配置/估算模板做 micro-ablation，训练仍复用 Month 08 trainer 与本月 runner。

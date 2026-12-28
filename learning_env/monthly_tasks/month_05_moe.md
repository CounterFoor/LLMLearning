# 第 05 月 · MoE 与稀疏模型

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 05 月（共 18 月） |
| 阶段 | Phase 1 · 架构内化 |
| 能力重心 | 机制理解 + 系统估算 |
| 前置 | 第 04 月 + P2（小项目，[p2_post_training_tiny](../projects/p2_post_training_tiny/TASK.md)）：后训练与强化学习 |
| 本月主线 | 路由 → 负载均衡 → 专家并行 → all-to-all 通信 |
| 下月 | P3（小项目，[p3_tiny_moe](../projects/p3_tiny_moe/TASK.md)）→ 第 06 月：分布式训练与显存 |

## 2. 本月能力目标

- 能区分总参数与激活参数，估算 MoE（Mixture of Experts，混合专家） 的 FLOPs（Floating Point Operations，浮点运算次数）。
- 能实现 top-k 路由、aux（auxiliary，辅助）loss、aux-loss-free bias，并诊断专家利用率。
- 能估算 EP（Expert Parallelism，专家并行） 的 all-to-all 字节数与理想传输时间。
- 能解释 DeepSeekMoE / Mixtral / Qwen3-MoE 的设计差异与取舍。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 读 DeepSeekMoE / Mixtral / Switch；对照 §8 前沿 MoE 配置表（DeepSeek-V3 / Qwen3 / Kimi K2 / GLM-4.5 / Llama 4 / gpt-oss） | 跑 `moe.py` 的 top-k 路由 | 记录专家计数/利用率 | 写路由与负载均衡卡 |
| 2 | 读 aux-loss-free 论文；对照 V3 采用 aux-loss-free、Mixtral 用 Switch aux loss + router z-loss | 实现 capacity factor / token drop | 画 dropped token 比例 vs capacity | 写均衡策略对比 |
| 3 | 读 DeepEP / EP 通信 | 估算 all-to-all 字节/时间 | 扫 tokens/top-k/hidden；在 P3 里跑 tiny MoE 对比 aux vs aux-loss-free bias | 写通信估算表 |
| 4 | 复习 | 修实现/测试 | 复核诊断 | 2h 估算 + 诊断设计测验 |

第 4 周只做 Q（测验）与复盘，不追新内容。测验不通过，不进入下月新主题，先用下月前两条补测。

## 4. 交付物（落盘 `workspace/month_05/`）

1. top-k 路由 + aux loss + aux-loss-free bias 的运行记录。
2. 专家利用率/计数图或表；偏斜路由的均衡前后对比。
3. all-to-all 估算表（至少 3 组参数）。
4. DeepSeekMoE/Mixtral 阅读卡与设计差异表。
5. 2h 测验答卷。

## 5. 脚手架与命令

- 目录：`learning_env/scaffold/month_05_moe/`
- 文件：`moe.py`、`comm_cost.py`、`demo.py`、`selfcheck.py`、`README.md`
- 命令：

```bash
python learning_env/scaffold/month_05_moe/selfcheck.py
python learning_env/scaffold/month_05_moe/demo.py
```

- 环境：本月脚本为 NumPy，Mac 48GB 可直接跑；P3 的 tiny MoE 可在 Apple Silicon 的 MPS（Metal Performance Shaders，Apple 的 GPU 计算后端）上跑，较大 MoE/多卡 EP 实验仍租卡。

## 6. 门禁（通过才进入下月新主题）

- [ ] 2h：给定 E/top-k/hidden/tokens/dtype，算 all-to-all 字节与传输时间。
- [ ] 设计一个负载不均衡诊断方案（指标、阈值、干预）。
- [ ] 解释 aux loss 与 aux-loss-free 的梯度/路由差异。
- [ ] `selfcheck.py` 7/7 PASS。
- [ ] （可选）说出至少 3 个前沿 MoE 的专家配置（routed/shared/top-k）与均衡策略差异。

## 7. 常见失败模式

- top-k gate 不归一化，输出尺度随 k 变化。
- aux loss 用 top-k 全部 assignment 算 f_i，定义不一致。
- bias 更新方向反了（过载专家应降 bias）。
- 只算 dispatch 不算 combine。

## 8. 前沿模型连接

- **DeepSeekMoE**（arXiv:2401.06066）：细粒度专家 + shared expert；16B 模型用约 40% 算力匹配 LLaMA2 7B。
- **aux-loss-free**（arXiv:2408.15664）：给路由分数加 load-adjusted bias、不用 aux loss；验证到 3B/200B tokens，DeepSeek-V3 采用。
- **主流 MoE 配置**（来源 `../SOURCES.md` §1–§2）：

| 模型 | 路由/专家配置 | 备注 |
| --- | --- | --- |
| Switch Transformer | top-1 | aux load-balancing loss；1.6T 参数、2,048 experts；最高 7× 预训练加速（arXiv:2101.03961） |
| Mixtral 8x7B | 8 experts，top-2 | 46.7B/12.9B；Switch aux loss + router z-loss（arXiv:2401.04088） |
| DeepSeekMoE | 细粒度专家 + shared expert | 16B 模型用约 40% 算力匹配 LLaMA2 7B（arXiv:2401.06066） |
| DeepSeek-V3 | 256 routed + 1 shared，top-8 | 671B/37B；采用 aux-loss-free（arXiv:2408.15664 / arXiv:2412.19437） |
| Qwen3 MoE | 128 experts，top-8，无 shared | arXiv:2505.09388 |
| Kimi K2 | 384 routed + 1 shared，top-8 | 1T/32B；DeepSeek-V3 风格 MLA（Multi-head Latent Attention，多头潜在注意力）（arXiv:2507.20534） |
| GLM-4.5 | 160 experts，top-8 + 1 | loss-free balancing + 1 层 MTP（Multi-Token Prediction，多 token 预测）（arXiv:2508.06471） |
| Llama 4 | top-1 MoE + shared | Scout 109B/17B、Maverick 400B/17B（Hugging Face blog llama4-release，2025-04-05） |
| gpt-oss | 128/32 experts，top-4 | gpt-oss-120b/20b（OpenAI gpt-oss model card，2025-08-05） |

- **实验钩子**：在 P3（[`../projects/p3_tiny_moe/TASK.md`](../projects/p3_tiny_moe/TASK.md)）里跑 tiny MoE，对比 aux loss 与 aux-loss-free bias 的专家利用率/均衡曲线；tiny 配置可在 Mac 48GB（MPS）上跑，较大 MoE/多卡 EP 仍租卡。

## 9. 与前后的关系

- 前置：第 04 月 + P2（小项目，[p2_post_training_tiny](../projects/p2_post_training_tiny/TASK.md)）：后训练与强化学习
- 后续：P3（小项目，[p3_tiny_moe](../projects/p3_tiny_moe/TASK.md)）→ 第 06 月：分布式训练与显存
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。

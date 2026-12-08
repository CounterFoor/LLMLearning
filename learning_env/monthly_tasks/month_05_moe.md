# 第 05 月 · MoE 与稀疏模型

> 缩写全称见 [`../GLOSSARY.md`](../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 月份 | 第 05 月（共 18 月） |
| 阶段 | Phase 1 · 架构内化 |
| 能力重心 | 机制理解 + 系统估算 |
| 前置 | 第 04 月：后训练与强化学习 |
| 本月主线 | 路由 → 负载均衡 → 专家并行 → all-to-all 通信 |
| 下月 | 第 06 月：分布式训练与显存 |

## 2. 本月能力目标

- 能区分总参数与激活参数，估算 MoE（Mixture of Experts，混合专家） 的 FLOPs（Floating Point Operations，浮点运算次数）。
- 能实现 top-k 路由、aux（auxiliary，辅助）loss、aux-loss-free bias，并诊断专家利用率。
- 能估算 EP（Expert Parallelism，专家并行） 的 all-to-all 字节数与理想传输时间。
- 能解释 DeepSeekMoE / Mixtral / Qwen3-MoE 的设计差异与取舍。

## 3. 四周安排

| 周 | D 推导/阅读 | C 编码 | E 实验/诊断 | R 复盘/写作 |
| --- | --- | --- | --- | --- |
| 1 | 读 DeepSeekMoE / Mixtral / Switch | 跑 `moe.py` 的 top-k 路由 | 记录专家计数/利用率 | 写路由与负载均衡卡 |
| 2 | 读 aux-loss-free 论文 | 实现 capacity factor / token drop | 画 dropped token 比例 vs capacity | 写均衡策略对比 |
| 3 | 读 DeepEP / EP 通信 | 估算 all-to-all 字节/时间 | 扫 tokens/top-k/hidden | 写通信估算表 |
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

## 6. 门禁（通过才进入下月新主题）

- [ ] 2h：给定 E/top-k/hidden/tokens/dtype，算 all-to-all 字节与传输时间。
- [ ] 设计一个负载不均衡诊断方案（指标、阈值、干预）。
- [ ] 解释 aux loss 与 aux-loss-free 的梯度/路由差异。
- [ ] `selfcheck.py` 7/7 PASS。

## 7. 常见失败模式

- top-k gate 不归一化，输出尺度随 k 变化。
- aux loss 用 top-k 全部 assignment 算 f_i，定义不一致。
- bias 更新方向反了（过载专家应降 bias）。
- 只算 dispatch 不算 combine。

## 8. 与前后的关系

- 前置：第 04 月：后训练与强化学习
- 后续：第 06 月：分布式训练与显存
- 贯穿：每次实验前写可证伪预测；每周保留 2–3h 不产出深度块；产出只落 `workspace/`。

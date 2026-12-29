# P6 · Scaling 预算实验（Chinchilla IsoFLOPs + 训练 API）（Month 14 → Month 15 桥接）

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 FLOPs = Floating Point Operations，浮点运算次数；API = Application Programming Interface，应用程序接口；IsoFLOP = Iso-Floating Point Operations，等算力曲线；LR = Learning Rate，学习率；R² = coefficient of determination，决定系数；RMSE = Root Mean Square Error，均方根误差；GPU-hours = Graphics Processing Unit hours，GPU 小时；MFU = Model FLOPs Utilization，模型算力利用率；CS336 = Stanford CS336: Language Modeling from Scratch，斯坦福「从零语言建模」课程；LLM = Large Language Model，大语言模型）。
> 配套材料：[`README.md`](README.md)（快速开始与命令）、[`KNOWLEDGE.md`](KNOWLEDGE.md)（原理详解）。
> 事实来源：本项目所有前沿模型数字以 [`../../SOURCES.md`](../../SOURCES.md)（核查日期 2026-12-06）为准；标「推导」或「教学估算」的数字不是官方数字，引用时须保留标注。
> 书面练习：[`QUESTIONS.md`](QUESTIONS.md) · 评分细则：[`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)（学习规则：关闭 AI 自动补全，先闭卷写再看参考要点）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 项目 | P6 · Scaling 预算实验（Chinchilla IsoFLOPs + 训练 API）（mini-project 轨道，建议必修桥接） |
| 插入位置 | Month 14 之后、Month 15 之前 |
| 建议时长 | 1 周 / 3–5 个 2h 块（约 6–10h） |
| 前置 | [Month 14 · Scaling 外推](../../monthly_tasks/month_14_scaling.md)（3–5 点拟合幂律、10× 方案、外推风险）+ [Month 06 · 系统与显存](../../monthly_tasks/month_06_systems.md)（`6ND` 训练 FLOPs、GPU-hours = FLOPs/(peak·MFU·3600)）；P5 [`p5_frontier_config_lab`](../p5_frontier_config_lab/) 的 `6ND` / 成本换算口径可选参考 |
| 下接 | [Month 15 · Memo 与追问](../../monthly_tasks/month_15_memo_interview.md)；10× 外推 memo 可直接成为 Month 15 技术 memo 的一节证据 |
| 能力重心 | 把「拟合 scaling law」从纸面公式变成有预算约束的实验设计：在 24 个 API 单位的查询预算内做超参探测 + 多档 IsoFLOP 扫描 → 拟合 `L(N,D) = E + A/N^α + B/D^β` → 推导并预测 96 单位目标算力下的 compute-optimal（算力最优）配置 → 提交并接受 gap 与预测误差检验 → 写 10× 外推 memo |
| 对应 JD 考点 | 从 `C = 6ND` 推 `N_opt(C)`、`D_opt(C)` 与 `D/N` 漂移；读 IsoFLOP profile 并判断「谷底有多平」；Chinchilla 参数化拟合与残差诊断；学习率 / batch / warmup 随模型规模缩放的直觉；外推风险（常数漂移、数据瓶颈、超参未缩放、评估污染）；在有限评估预算内规划实验；能说清「哪些是教学模拟、哪些是真实锚点」 |

## 2. 能力目标

- 能把算力账本算清楚：`C = 6ND`（forward 2ND + backward 4ND），1 个 API 单位 = `1.2e18` FLOPs = 一次 `0.1B × 2B tokens` 的训练，24 单位查询预算 vs 96 单位目标提交算力（25%，与课程作业中 12 B200-hours 查询预算对 48 B200-hours 目标运行的比值相同）。
- 能读懂 IsoFLOP profile：固定 `C = 6ND`，loss 关于 `N` 是 U 形，`N→0` 时 `A/N^α` 爆炸、`N→∞` 时 `B/D^β` 爆炸；谷底位置给出该算力下的 `D/N` 手感；谷底很平（本隐藏面 96 单位下 `D/N` 在约 11–72 之间 gap 都不超过阈值 0.010）。
- 能在有噪声（±0.005）和坏超参污染的数据上拟合 `L(N,D) = E + A/N^α + B/D^β`：理解变量投影（对 `α, β` 网格搜索，对 `E, A, B` 做线性最小二乘）、为何需要 `N` 与 `D` 各至少 5× 跨度、至少 10 个点、R² ≥ 0.995 且 RMSE ≤ 0.020；能用残差表（`OUTLIER?`）识别并剔除坏超参点。
- 能从拉格朗日条件 `αA/N^α = βB/D^β` 推出闭式解 `N_opt = G·(C/6)^{β/(α+β)}`、`D_opt = G^{-1}·(C/6)^{α/(α+β)}`，并说明 `D/N ∝ (C/6)^{(α−β)/(α+β)}` 不是常数；能算「算力 ×4 / ×10 时 `N_opt`、`D_opt`、`D/N`、loss 各变多少」。
- 能解释为什么学习率要随 `N` 增大而减小、batch 随 `N` 增大而增大、warmup 要占训练步数的一小段；能用自己的查询记录（各 `N` 档最低 loss 的 run）做 log-log 斜率估计，并知道这只是经验趋势而非定律。
- 能在 24 单位预算内做实验设计：小模型超参探测（坐标轮换 lr → batch → warmup）→ 3 档 IsoFLOP 扫描（每档 5 个几何间隔的 `N`）→ 拟合与预测 → 用剩余预算做确认 run → 提交 96 单位目标配置；能把提交用量压到 ≤ 60%（efficiency 路径）。
- 能写出 10× 外推 memo：用自己拟合的常数说明 `C → 10C` 时 `N`、`D`、`D/N`、loss 的预测，并列出至少 4 类会先崩的假设（常数漂移、`E`–`α` 相关导致的拟合不唯一、数据瓶颈/重复 epoch、超参未随规模调、架构或数据分布变化、compute-optimal 与 deployment-optimal 的差别）。
- 能诚实区分教学模拟与真实训练：模拟的 loss 是解析式 + 确定性噪声，「运行」是毫秒级查表而非真实 GPU 训练；能迁移的是方法（`6ND` 账本、IsoFLOP、拟合、预算分配、外推风险），不是常数或 loss 数值。

## 3. 分关安排

| 关 | 目标 | 动手 | 先预测后运行 | 验收 |
| --- | --- | --- | --- | --- |
| 第 1 关 · 读懂模拟 API 与预算账本 | 把 `6ND` 变成可查账的预算单位；知道缓存与拒绝规则 | 读 [`api_sim.py`](api_sim.py) 顶部说明与 `KNOWLEDGE.md` §1–§2；跑 `python selfcheck.py`（17 项）；跑 `python lab.py --reset`、`python lab.py --status`；用 `python lab.py --query --n 5e7 --d 5e8 --lr 6e-4 --batch 256 --warmup 0.02` 查 1 次（扣 0.125 单位），同配置再查一次看缓存（扣 0）；故意用超预算配置查询看拒绝 | 先写下：`N=5e7, D=5e8` 一次查询花多少单位？`D=5e8, batch=256, seq=2048` 要多少步？同一配置重复查询扣多少？ | `selfcheck.py` 输出 `All checks PASS (17/17)`（L1）；能复述 1 单位 = `1.2e18` FLOPs、默认 24 / 96 单位 |
| 第 2 关 · 超参探测 + IsoFLOP 扫描 + 拟合 | 拿到干净的多档 IsoFLOP 数据，拟合出可信的 scaling law | 先在小 `N`（如 `5e7`）做坐标轮换探测：lr 网格 5 档 → batch 3 档 → warmup 3 档（约 1.1 单位）；再用探测得到的趋势（lr 随 `N` 降、batch 随 `N` 升）做 3 档算力（如 0.3 / 0.6 / 1.2 单位）各 5 个 `N` 的扫描（每档 5 点共 1.5 / 3.0 / 6.0 单位，合计约 10.5 单位；可参考 [`example_strategy.py`](example_strategy.py)）；跑 `python lab.py --fit` 看残差表，把明显坏超参点用 `python lab.py --fit --exclude <ids>` 剔除（不剔除则被计分板重算时仍算在内） | 先写下：各 `N` 档的 lr/batch 最优值大致怎么变（`lr ∝ N^-0.25`、`batch ∝ N^+0.25` 的顺口溜可信吗）？3 档算力下谷底 `D/N` 会一样吗？哪些点残差会超 0.03？ | `artifacts/fit.json` 落盘且通过拟合门禁：`n ≥ 10`、`N` 与 `D` 各跨度 ≥ 5×、R² ≥ 0.995、RMSE ≤ 0.020（L2 解锁） |
| 第 3 关 · 预测并提交目标预算配置 | 把拟合变成可被 oracle 检验的决策 | 跑 `python lab.py --predict`，记录 `N_opt`、`D_opt`、`D/N`、预测 loss 与建议 lr/batch/warmup（工具会给出 20 tokens/param 法则的对照）；可选用剩余预算在预测 `N_opt` 处做一次确认 run（约 4.25 单位）再重拟合；然后 `python lab.py --submit --n <N_opt> --lr <lr> --batch <batch> --warmup <warmup>`（不给 `--d` 时按目标算力自动补 `D = C_target/(6N)`，利用率须在 95%–100% 之间）；提交后跑 `python lab.py --reveal` 对照隐藏真值 | 先写下：你的 `N_opt` 与 20 tokens/param 法则（`N` 约多少）差几倍？你的预测 loss 与 oracle loss 差多少？`D/N` 比 20 大还是小？ | 提交的 realized loss 与 oracle 最优 loss 的 `gap ≤ 0.010`，且提交时的预测误差 `pred_err ≤ 0.020`（L3 解锁，徽章「预算预言家」） |
| 第 4 关 · 10× 外推 + 效率 | 把「提交」升级为「有预算纪律 + 能外推」的研究判断 | 路线 A（效率路径）：用 `python lab.py --demo`（默认 efficient 计划，提交时只用 11.625/24 = 48.4% ≤ 60% 预算）或自己的计划在 ≤ 60% 预算内提交并拿到 L3；路线 B（memo 路径）：提交后写 `workspace/projects/p6_scaling_budget_lab/10x_memo.md`（≥ 300 字符），回答「目标算力从 96 单位扩到 960 单位：`N`、`D`、`D/N`、loss 怎么变，哪些假设先崩」；跑 `python milestones.py` 看计分板（或 `--self-report-l4` 自报） | 先写下：按你的拟合常数，`C×10` 时 `N_opt`、`D_opt`、`D/N` 各乘多少？你的 `pred_err` 是 0.005 还是 0.013，意味着 10× 外推误差会放大到多大？哪一条 SOURCES 锚点最直接反驳「20 tokens/param 是普适常数」？ | 计分板 L4 判定通过（提交预算占比 ≤ 60%，或 `10x_memo.md` 落盘 ≥ 300 字符），进度 4/4 |

- 第 2 关的 `example_strategy.py` 是**参考策略**，建议先自己写查询计划（至少 1 页查询账本）再对照；直接跑参考策略拿到的分数不代表你理解了 why。
- 第 4 关两条路线任选：效率路径证明「省预算也能过线」，memo 路径证明「能说清外推边界」；两条都做最好。
- 本机参考数字（Windows CPU，见 [`README.md`](README.md)）：efficient 计划 24 次查询、11.625/24 单位（48.4%）、`n=16`、R²=0.99990、RMSE=0.00215、`gap=+0.00236`、`pred_err=0.00502`、4/4；full 计划 24/24 单位（100%）、`gap=+0.00017`、`pred_err=0.01253`、L3 过但 L4 需 memo。

## 4. 交付物（落盘 `workspace/projects/p6_scaling_budget_lab/`）

1. `query_log.md`：你的查询计划与预算账本——每次探测/扫描的 `N`、`D`、`lr`、`batch`、`warmup`、loss、cost、剩余预算（可直接贴 `python lab.py --status` 的表），并写清为什么这样分配 24 单位（探测几档、IsoFLOP 几档、是否留确认 run、缓存省了哪些重复查询）。
2. `fit_report.md`：`python lab.py --fit` 与 `--fit --exclude ...` 的输出与解释：`E`、`A`、`α`、`B`、`β`、R²、RMSE、点数与 `N`/`D` 跨度；残差表里被 `OUTLIER?` 标出的点及剔除理由；`python lab.py --predict` 给出的 `N_opt`、`D_opt`、`D/N`、预测 loss、建议 lr/batch/warmup 与斜率；与 20 tokens/param 经验法则的对照。
3. `submission.md`：提交配置（`N`、`D`、`lr`、`batch`、`warmup`）与 `python lab.py --submit` 输出（realized loss、predicted loss、prediction error、oracle loss、gap、提交时预算占比）；提交后的 `python lab.py --reveal` 隐藏真值对照，写出你拟合的常数与隐藏真值的差异，并解释差异来源（噪声、点数、跨度、超参残差）。
4. `10x_memo.md`：1 页（≥ 300 字符，L4 memo 路径的判定文件）「10× 外推 memo」：目标算力 96 → 960 单位时，用你的拟合常数给出 `N`、`D`、`D/N`、loss 的预测与公式；用至少 1 条 SOURCES 锚点（如 Chinchilla 70B/1.4T 的 ~20.2 tokens/param、Llama 3 8B 的 15T tokens ≈ 1,875/param、arXiv:2404.10102 的复现警告）讨论「20 tokens/param」为什么不是普适常数；列出至少 3 条外推会先崩的假设与对应的检验方式。
5. `reflection.md`：1 页复盘——哪些步骤是教学模拟、哪些可迁移到真实训练；预算分配上哪一步最值/最后悔；若只给 12 单位会砍掉哪部分；仍不懂的 2–3 个问题。
6. `writeup.md`：闭卷完成 [`QUESTIONS.md`](QUESTIONS.md) 的 5 道题（推导 `N_opt`/`D_opt`、IsoFLOP profile、超参缩放、外推失效、预算分配），写完按 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 自评 0–3 分。

## 5. 脚手架与命令

- 目录：`learning_env/projects/p6_scaling_budget_lab/`（自包含，不 import 其他脚手架；交付物写 `workspace/projects/p6_scaling_budget_lab/`，运行时状态与 artifact 写本目录 `artifacts/`，已在本目录 `.gitignore` 中忽略）。
- 文件：`api_sim.py`（确定性模拟训练 API：隐藏 loss 面 + 超参惩罚 + 确定性噪声 + 预算/缓存/提交/状态持久化）、`scaling_fit.py`（Chinchilla 拟合、compute-optimal 闭式解、超参趋势建议、拟合门禁）、`lab.py`（argparse 命令行：`--status/--query/--fit/--predict/--submit/--reset/--reveal/--demo`）、`example_strategy.py`（参考查询策略：efficient / full）、`milestones.py`（L1–L4 计分板）、`selfcheck.py`（17 项确定性自检）、`README.md`、`KNOWLEDGE.md`、`TASK.md`、`QUESTIONS.md`、`WRITEUP_RUBRIC.md`。
- 命令（仓根执行；或 `cd learning_env/projects/p6_scaling_budget_lab` 后去掉前缀）：

```bash
python learning_env/projects/p6_scaling_budget_lab/selfcheck.py
python learning_env/projects/p6_scaling_budget_lab/lab.py --reset
python learning_env/projects/p6_scaling_budget_lab/lab.py --status
python learning_env/projects/p6_scaling_budget_lab/lab.py --query --n 5e7 --d 5e8 --lr 6e-4 --batch 256 --warmup 0.02
python learning_env/projects/p6_scaling_budget_lab/lab.py --query --n 5e7 --d 5e8 --lr 6e-4 --batch 256 --warmup 0.02
python learning_env/projects/p6_scaling_budget_lab/lab.py --fit
python learning_env/projects/p6_scaling_budget_lab/lab.py --fit --exclude 1,2,3
python learning_env/projects/p6_scaling_budget_lab/lab.py --predict
python learning_env/projects/p6_scaling_budget_lab/lab.py --submit --n 7.79e8 --lr 3.02e-4 --batch 509 --warmup 0.02
python learning_env/projects/p6_scaling_budget_lab/lab.py --reveal
python learning_env/projects/p6_scaling_budget_lab/lab.py --demo
python learning_env/projects/p6_scaling_budget_lab/lab.py --demo --mode full
python learning_env/projects/p6_scaling_budget_lab/example_strategy.py --mode efficient
python learning_env/projects/p6_scaling_budget_lab/milestones.py
```

- 常用参数：`lab.py`：`--n --d --lr --batch --warmup`（默认 lr `3e-4`、batch `256` 条序列 × `2048` token、warmup `0.02`）、`--exclude`（`--fit` 用，逗号分隔 query id 或 `none`）、`--target-units`（默认 96）、`--budget`（`--reset` 用，默认 24）、`--force`（覆盖已有提交）、`--mode efficient|full`（`--demo` 用）、`--no-reset`、`--state-dir`；`milestones.py`：`--state-dir`、`--memo`、`--selfcheck`、`--self-report-l4`。
- 落盘：`artifacts/state.json`（预算、查询记录、`fit_settings.exclude`、`last_fit`、`last_prediction`、`submission`）、`artifacts/submission.json`、`artifacts/fit.json`、`artifacts/prediction.json`、`artifacts/selfcheck.json`。
- 参数边界：`N ∈ [1e6, 1e11]`、`D ∈ [1e7, 1e13]`、`lr ∈ [1e-6, 1e-1]`、`batch ∈ [1, 65536]` 条序列、`warmup ∈ [0, 1]`，且 `steps = D/(batch·2048) ≥ 1`；超出范围或步数不足的查询/提交会被拒绝并报 `[ERROR]`（退出码 1）。

## 6. 正反馈里程碑与徽章

| 级别 | 徽章 | 数值阈值 | 怎么拿 | 即时反馈 |
| --- | --- | --- | --- | --- |
| L1 | 自检徽章 | `selfcheck.py` 全部 PASS 且检查数 ≥ 12（实际 17/17）；`artifacts/selfcheck.json` 的 `ok=true`、`passed=total` | 运行 `python selfcheck.py` | 17 行 `  [PASS] ...` + `All checks PASS (17/17)`，写入 `artifacts/selfcheck.json`；计分板 `[x] L1` |
| L2 | 拟合徽章 | 用 `artifacts/state.json` 的真实查询记录重算拟合：`n ≥ 10`、`N` 跨度 ≥ 5×、`D` 跨度 ≥ 5×、`0.05 ≤ α, β ≤ 0.8`、`E, A, B > 0`、R² ≥ 0.995、RMSE ≤ 0.020 | 超参探测 + 3 档 IsoFLOP 扫描后用 `python lab.py --fit`（剔除坏超参点后再看一次） | `--fit` 打印参数、R²/RMSE、逐点残差表（`OUTLIER?` 提示）与 `L2 fit gate: PASS`；计分板 `[x] L2` |
| L3 | 预算预言家 | 提交配置满足：用满目标算力 95%–100%；`gap = realized loss − oracle loss ≤ 0.010`；`pred_err = |fit 预测 loss − realized loss| ≤ 0.020` | `python lab.py --predict` → `python lab.py --submit --n ... --lr ... --batch ... --warmup ...` | `--submit` 打印 realized / predicted / oracle loss、gap、pred_err、预算占比、L3 检查与计分板；计分板 `[x] L3` |
| L4 | 外推研究员 | L3 已通过，且（提交时预算占比 ≤ 60%，或 `workspace/projects/p6_scaling_budget_lab/10x_memo.md` ≥ 300 字符；或 `--self-report-l4` 自报） | 用 ≤ 60% 预算提交（参考 `python lab.py --demo`），或写 10× memo 后运行 `python milestones.py` | 计分板 `[x] L4`，进度 4/4，下一挑战指向 Month 15 |

- 计分板由 `milestones.py` 统一判定；`lab.py --submit` 与 `--demo` 结束会自动打印一次，`python milestones.py` 可随时重放。
- 阈值是按本隐藏面校准的教学阈值：96 单位下 20 tokens/param 法则的 gap 约 0.0012（过线），但 `D/N=10` 时 gap ≈ 0.0111（不过线）、`D/N=100` 时 gap ≈ 0.0173（不过线），`N = 3·N_opt` 时 gap ≈ 0.0628；阈值 0.010 大约对应 `D/N ∈ [11, 72]`（本隐藏面推导）。
- 参考策略实测（Windows CPU，Python 3.13.17，numpy 2.5.5）：`--demo`（efficient）24 次查询 / 11.625 单位（48.4%）/ `n=16` / R²=0.99990 / RMSE=0.00215 / `gap=+0.00236` / `pred_err=0.00502` / 4/4，约 0.7–1.5 s；`--demo --mode full` 24 次查询 / 24.0 单位（100%）/ `n=17` / R²=0.99991 / RMSE=0.00189 / `gap=+0.00017` / `pred_err=0.01253`（约 1.5 s），L3 过、L4 需 memo。
- 为什么 full 计划更准的 `gap` 反而 `pred_err` 更大：它的确认 run 用目标 `N_opt` 附近的小 `D` 训练点，重拟合后 `E`、`β` 被拉向确认点，预测值整体上移约 0.0125；这说明「拟合残差小」不等于「外推准」——正是 L4 memo 要讨论的。

## 7. 门禁（通过才进入 Month 15 新主题）

- [ ] `python selfcheck.py` 退出码 0（17/17 PASS），`artifacts/selfcheck.json` 落盘。
- [ ] 能在 24 单位预算内完成至少 1 次超参探测 + 3 档 IsoFLOP 扫描，`python lab.py --fit` 通过 L2 门禁（`n ≥ 10`、`N`/`D` 跨度各 ≥ 5×、R² ≥ 0.995、RMSE ≤ 0.020）。
- [ ] 能闭卷写出拉格朗日推导 `αA/N^α = βB/D^β`、`N_opt = G·(C/6)^{β/(α+β)}`、`D_opt = G^{-1}·(C/6)^{α/(α+β)}`，并算出 `C×4` 或 `C×10` 时 `N_opt`、`D_opt`、`D/N`、loss 的变化。
- [ ] 已完成 `python lab.py --submit ...` 且 L3 过线（`gap ≤ 0.010`、`pred_err ≤ 0.020`、算力利用率 95%–100%）。
- [ ] 已用 `python lab.py --reveal` 对照隐藏真值，并在 `fit_report.md` / `submission.md` 中解释拟合常数与真值的差异。
- [ ] L4：提交预算占比 ≤ 60%，或 `workspace/projects/p6_scaling_budget_lab/10x_memo.md` 落盘 ≥ 300 字符；计分板 4/4。
- [ ] 交付物 6 项落盘 `workspace/projects/p6_scaling_budget_lab/`（含闭卷书面题 `writeup.md`）。
- [ ] 关闭 AI 自动补全，先闭卷完成 [`QUESTIONS.md`](QUESTIONS.md) 并落盘 `writeup.md`，再按 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 自评 0–3 分。

不过门禁不进入 Month 15 新主题：先补第 1–2 关（自检 + 干净拟合）。

## 8. 常见失败模式

- **不探测超参就直接扫描**：默认 `lr=3e-4, batch=256, warmup=0.02` 在小 `N`（如 `2e7`）处超参惩罚约 0.06，比噪声（±0.005）大一个量级；混进拟合后残差 RMSE 可从 0.002 涨到 0.024 以上，`E` 被抬高（原型里曾出现 `E≈1.40` 的假常数）、`α/β` 失真。
- **坏点不剔除**：`--fit` 对 `|resid| > 0.03` 的点标 `OUTLIER?`，但默认仍参与拟合；要 `--fit --exclude <ids>` 把坏超参点持久化到 `fit_settings.exclude`。注意 `--submit` 与 `milestones.py` 重算拟合时也会读这个 `exclude`——只在输出里口算剔除不算数。
- **只扫一档算力或只在固定 `D` 下扫 `N`**：`α` 与 `β` 不可辨识、`E` 与 `A/N^α` 强相关；必须至少 2–3 档 IsoFLOP 且 `N`、`D` 各 ≥ 5× 跨度。
- **把 `D/N` 当常数 20**：本隐藏面 96 单位的 oracle 是 `D/N = 28.0`，因为 `α > β` 时 `D/N ∝ C^{(α−β)/(α+β)}` 随算力增长；用 Chinchilla Approach 3 公布常数代同一闭式解，在 70B×1.4T 算力下隐含 `D/N ≈ 93`（本项目推导，教学估算），正是 SOURCES 复现警告（arXiv:2404.10102）的「常数不一致」。
- **算错预算**：IsoFLOP 扫描每档内所有点价格相同（都是该档算力单位数），5 点 × 0.3/0.6/1.2 档 = 1.5+3.0+6.0 = 10.5 单位；再加 9 次探测（每次 0.125）共 11.625 单位。忽略了探测费会超预算。
- **提交没用满目标算力**：`--submit --n <N>` 不给 `--d` 会自动补 `D = C_target/(6N)`；手填 `--d` 时利用率必须在 95%–100.05% 之间，否则被拒（报 `submission uses only ...` / `must be <= 100%`）。
- **重复提交刷分**：`--submit` 默认提交即终局（再次提交报 `a submission already exists`），只能用 `--force` 覆盖或 `--reset` 重来；把 L3 当抽奖会失去 `pred_err` 的意义。
- **用 `--reveal` 或 `_HIDDEN` 反推答案**：`api_sim.py` 的隐藏常数对你是开放的（教学模拟，不是真比赛），但用真值去提交或拟合学不到任何东西；约定是提交前只用查询 API，提交后才 `--reveal` 对照，并在文档里写明差异。
- **只看 `gap` 不看 `pred_err`**：full 计划 `gap=+0.00017` 很漂亮但 `pred_err=0.0125`，说明拟合曲线在训练区外整体偏高——外推 10× 时误差还会放大；`pred_err` 是「预测能力」的检验。
- **混淆「拟合 R² 高」与「外推准」**：R²=0.9999 只说明在你查询的 `N`/`D` 网格内吻合；`E`、`α`、`β` 之间的相关性会让曲线在大算力端分叉。
- **把模拟当真实训练**：本项目 loss 是解析式 + 超参惩罚 + `sha256` 确定性噪声，无架构、无优化器动力学、无数据重复（数据无限）、序列长度固定 2048；API 单位是 FLOPs 账本，不是墙钟时间或真实 GPU-hours。可迁移的是方法而非数值或常数。
- **`selfcheck.py` 通过 ≠ 你的方案通过**：L1 只检查工具正确性；L2–L4 由 `milestones.py` 用你自己的 `artifacts/state.json` 重算。`--demo` 跑出 4/4 也只是参考策略的分数。

## 9. 前沿模型连接

下表只摘 [`../../SOURCES.md`](../../SOURCES.md)（核查日期 2026-12-06）里与 scaling 预算直接相关的事实；标「推导」的换算为本项目按 `6ND` 与 H100 dense 989 TFLOPs、MFU 30–40% 做的教学估算，不是官方数字。

| 锚点 | SOURCES 核实事实（出处） | 与本项目的对应 |
| --- | --- | --- |
| Chinchilla | 70B 参数 / 1.4T tokens（约 20.2 tokens/param）同算力胜过 280B Gopher / 300B（arXiv:2203.15556） | 本项目 loss 面就是 Chinchilla 式 `L(N,D) = E + A/N^α + B/D^β`；隐藏面的 oracle 在 96 单位下是 `D/N = 28.0`（略高于 20，因为 `α > β` 时 `D/N` 随算力漂移） |
| 复现警告 | Scaling law 复现警告：Chinchilla 常数不一致；部署最优常远超 20 tokens/param；Llama 3 8B 用 15T tokens（约 1,875/param）（arXiv:2404.10102；Llama 3 报告） | 10× memo 的核心论据：拟合常数依赖方法与数据范围。本项目用 Chinchilla Approach 3 公布常数（E=1.69, A=406.4, α=0.34, B=410.7, β=0.28）代入同一闭式解，在 `6·70B·1.4T` 算力下隐含 `N_opt ≈ 32.5B`、`D_opt ≈ 3.0T`、`D/N ≈ 93`（本项目推导，教学估算）——与 70B/1.4T 的 20 不一致 |
| Llama 3 8B | 训练 15T tokens（约 1,875 tokens/param）（Llama 3 报告，SOURCES §3） | 说明「部署/推理预算主导时」最优配比远大于 compute-optimal 的 20：本项目只优化训练 loss，不建模推理成本 |
| DeepSeek-V3 | 671B 总参 / 37B 激活；14.8T tokens；2048 H800；约 2.664M H800 GPU-hours；`6ND` 用激活参数（arXiv:2412.19437） | 真实大规模训练里 `D` 远超 compute-optimal 配比（14.8T / 37B 激活 ≈ 400 tokens/param 激活）；MoE 的 `N` 应按激活参数代入 `6ND` |
| Llama 3 405B | 最高 16,384 H100、38–43% BF16 MFU、30.84M H100-hours（arXiv:2407.21783，SOURCES §3） | 说明 `GPU-hours = FLOPs/(peak·MFU·3600)` 里 MFU 的量级；本项目目标运行 96 单位 = `1.152e20` FLOPs ≈ 81–108 H100-hours（MFU 30–40%，推导）——比 30.84M 小 5 个量级，是教学尺度 |
| DCLM | 400M / 8.2B tokens 公开锚点约 26 H100-hours/run；400M 模型能可靠区分数据质量（arXiv:2406.11794） | 给「一次小 run 值几单位」的量级感：400M×8.2B 的 `6ND = 1.97e19` FLOPs ≈ 16 H100-hours（MFU 35%，推导），约 0.68 个查询预算（24 单位 ≈ 1.46 次 DCLM run）；也提示小模型扫描的实践价值 |
| 6ND | 训练 FLOPs ≈ `6ND`；long-context attention 加 `12·L·H·d·s` 项（arXiv:2001.08361；PaLM 附录 B） | 本项目预算与提交算力的唯一计算口径；不建模 attention 长上下文额外项（`SEQ_LEN=2048` 固定） |
| 课程类比 | CS336 scaling-law 作业用 12 B200-hours 查询预算去选 48 B200-hours 目标运行的配置 | 本项目 24 单位查询预算 / 96 单位目标算力 = 25%，同一比例；用 CPU 上毫秒级模拟 API 复现「查询预算 < 目标算力」的实验设计约束（课程信息非 SOURCES 条目） |
| Kimi K2 | 1T 总参 / 32B 激活；15.5T tokens（arXiv:2507.20534） | 与 DeepSeek-V3 一起说明真实前沿模型的数据量远超 compute-optimal 配比；15.5T tokens 的数据管线是真实「数据瓶颈」讨论的背景 |
| 成本口径 | `GPU-hours = FLOPs/(peak·MFU·3600)`；7B/2T @ H100 40% MFU ≈ 59K GPUh（推导）；0.1B/20B tokens 约 `1.2e19` FLOPs、约 8–11 H100 GPU-hours/run（推导） | 本项目 1 API 单位 = `1.2e18` FLOPs = `0.1B × 2B tokens`；一次 `0.1B × 20B tokens`（`1.2e19` FLOPs）正好 10 单位，与 SOURCES 的推算口径一致 |

- **怎么用这张表**：写 10× memo 时，至少引用 1 条核实锚点 + 1 条自己的推导（如 `D/N` 漂移、96 单位 ≈ 92 H100-hours @ 35% MFU）；不要把「推导/教学估算」写成官方事实。
- **本项目的常数不是 Chinchilla 常数**：隐藏面是对 Chinchilla 形式的轻微扰动（避免背诵），拟合得到的 `E/A/α/B/β` 与任何论文常数不同是正常的；`--reveal` 后可以对照，但结论要落在「方法可迁移、常数不可照搬」上。

## 10. 与前后的关系

- 前置 [Month 14 · Scaling 外推](../../monthly_tasks/month_14_scaling.md)：Month 14 用 3–5 个点拟合幂律并写 10× 方案；本项目把它升级为「有查询预算的 IsoFLOP 扫描 → 参数化 Chinchilla 拟合 → compute-optimal 推导 → 提交检验」。Month 14 的 `fit_scaling.py`（`learning_env/scaffold/month_14_scaling/`）只做单变量幂律/小曲线演示，本项目则同时拟合 `N` 与 `D` 两个项，并把 `N_opt`/`D_opt` 的闭式解与预算账本落到代码。
- 前置 [Month 06 · 系统与显存](../../monthly_tasks/month_06_systems.md)：`C = 6ND`、`GPU-hours = FLOPs/(peak·MFU·3600)` 与 0.1B/20B tokens ≈ `1.2e19` FLOPs 的口径直接来自 Month 06；P5 [`p5_frontier_config_lab`](../p5_frontier_config_lab/) 的 `estimate.py` 有同样的 `6ND` 换算，可以互相校验。
- 下接 [Month 15 · Memo 与追问](../../monthly_tasks/month_15_memo_interview.md)：`10x_memo.md`、`fit_report.md` 的拟合常数与 `submission.md` 的 gap/pred_err 是 Month 15 技术 memo 的一节现成证据；2 分钟口头版可以按「预算怎么花 → 拟合出什么 → 提交与 oracle 差多少 → 外推哪里会崩」讲。Month 15 的追问里「你的 scaling law 凭什么外推到 10×」「为什么不用 20 tokens/param」可以直接用本项目的 `pred_err` 与 `D/N` 漂移回答。
- 兄弟项目：P5 [`p5_frontier_config_lab`](../p5_frontier_config_lab/)（`6ND`、前沿 config 与成本换算，本项目的预算单位与它同一口径）；P0 [`p0_nanogpt_bridge`](../p0_nanogpt_bridge/)（真实训练循环与 `6ND`/GPU-hours 估算，本项目用模拟 API 替代真实训练以便在 CPU 上做预算实验）；P1 [`p1_attention_variants_gpt`](../p1_attention_variants_gpt/) / P3 [`p3_tiny_moe`](../p3_tiny_moe/)（若想把模拟 loss 面换成真实 tiny 训练，可参考它们的 GPT/MoE 实现，但那会引入 GPU/CPU 时间开销且不再是确定性 API）。

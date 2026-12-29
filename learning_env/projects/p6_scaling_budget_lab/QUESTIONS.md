# P6 书面题 · Scaling 预算实验

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 FLOPs = Floating Point Operations，浮点运算次数；API = Application Programming Interface，应用程序接口；IsoFLOP = Iso-Floating Point Operations，等算力曲线；LR = Learning Rate，学习率；R² = coefficient of determination，决定系数；RMSE = Root Mean Square Error，均方根误差；GPU-hours = Graphics Processing Unit hours，GPU 小时；MFU = Model FLOPs Utilization，模型算力利用率；CS336 = Stanford CS336: Language Modeling from Scratch，斯坦福「从零语言建模」课程）。
> 配套材料：[`TASK.md`](TASK.md) · [`README.md`](README.md) · [`KNOWLEDGE.md`](KNOWLEDGE.md) · 评分细则 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)。
> 学习规则：关闭 AI 自动补全，先闭卷写再看参考要点。建议把答案落盘到 `workspace/projects/p6_scaling_budget_lab/writeup.md`，每题注明假设与启示，写完后按 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 自评 0–3 分。

## 使用说明

- 共 5 题，均为推导/解释/设计题，不要求跑新实验；可以引用本项目文档已记录的数字（如 `--demo` 的实测结果、96 单位 oracle 的 `N_opt=8.2766e8, D_opt=2.3198e10, D/N=28.0, L*=2.60443`）与 [`../../SOURCES.md`](../../SOURCES.md) 的核实锚点。
- 每题包含「背景」「交付要求」「提示」。提示只指向 [`KNOWLEDGE.md`](KNOWLEDGE.md) 的对应小节与关键函数，不给出答案。
- 先关闭 AI 自动补全并闭卷作答，再回看 `scaling_fit.py`、`api_sim.py`、`example_strategy.py` 与评分细则对照。

## Q1 · 从 `L(N,D)` 推导 compute-optimal `N_opt(C)`、`D_opt(C)` 与 `D/N` 漂移

**背景**：`api_sim.py` 的隐藏 loss 面（clean 部分）为 `L(N,D) = E + A/N^α + B/D^β`，训练算力按 `C = 6ND` 计；`scaling_fit.py` 的 `compute_optimal(fit, C)` 用闭式公式返回 `N_opt`、`D_opt` 与 `D/N`。96 单位（`C = 1.152e20`）下 oracle 给出 `N_opt = 8.2766e8`、`D_opt = 2.3198e10`、`D/N = 28.0`、`L* = 2.60443`（`--predict`/`--submit`/`--reveal` 打印）。efficient 演示用 16 个查询点的拟合常数（`E≈1.688, A≈416, α≈0.338, B≈349, β≈0.273`）预测 `N_opt = 7.7917e8`、`D/N = 31.6`、`loss = 2.60176`。

**交付要求**：
1. 写出优化问题、拉格朗日函数与一阶条件，推出最优时 `αA/N^α = βB/D^β`（边际收益相等），并解释最优点头寸里容量项与数据项各占 headroom（`L* − E`）的多少。
2. 解出闭式解 `N_opt = G·(C/6)^{β/(α+β)}`、`D_opt = G^{-1}·(C/6)^{α/(α+β)}`（写出 `G`），并推出 `D/N = G^{-2}·(C/6)^{(α−β)/(α+β)}`。说明什么条件下 `D/N` 是常数、什么条件下随算力漂移、漂移方向由什么决定。
3. 用 Chinchilla 公布指数 `α=0.34, β=0.28`（或你自己的拟合常数 `α≈0.338, β≈0.273`）计算：`C×4` 与 `C×10` 时 `N_opt`、`D_opt`、`D/N` 各乘多少；并由 96 单位的 `N_opt`、`D_opt` 给出 960 单位与 9600 单位的 `N_opt`、`D_opt`、`D/N`（说明用到了哪个标度假设、结果对常数有多敏感）。
4. 用 `C = 6·70B·1.4T = 5.88e23` 与 Chinchilla Approach 3 公布常数（`E=1.69, A=406.4, α=0.34, B=410.7, β=0.28`，SOURCES 复现警告条目）算 `N_opt`、`D_opt`、`D/N`，与「70B/1.4T ≈ 20.2 tokens/param」比较，解释这个差异说明什么（标「推导」，注意是教学估算）。

**提示**：见 [`KNOWLEDGE.md`](KNOWLEDGE.md) §5 与 §8；对照 `scaling_fit.py` 的 `compute_optimal`、`predict_loss`；数值可用 `python lab.py --predict --target-units 960` 自检。

## Q2 · IsoFLOP profile：它告诉你什么、怎么设计扫描

**背景**：`example_strategy.py` 的 `_isoflop_sweeps` 在 0.3 / 0.6 / 1.2 单位三档算力上各取 5 个几何间隔 ×2 的 `N` 点（`D = C/(6N)`），中心 `n_center = sqrt(C/(6·20))`，沿 `N` 按 `lr ∝ N^{-0.25}`、`batch ∝ N^{+0.25}` 调超参。efficient 演示中 3 档 × 5 点花 `5×(0.3+0.6+1.2) = 10.5` 单位，探测花 1.125 单位，合计 11.625/24 单位。96 单位下 gap 地形为 `D/N=10 → +0.0111`、`20 → +0.0012`、`28 → 0`、`40 → +0.0013`、`60 → +0.0062`、`100 → +0.0173`。

**交付要求**：
1. 固定 `C = 6ND` 推出 `L(N) = E + A·N^{-α} + B·N^β·K^{-β}`（`K = C/6`）；说明 `N→0` 与 `N→∞` 两端为什么 loss 发散，log-log 图上左右两支的渐近斜率分别是什么，谷底满足什么条件。
2. 解释「一档 IsoFLOP profile 能读出什么」（谷底位置、左右斜率），以及为什么必须**多档**算力才能同时定出 `α`、`β`、`E`；为什么每档要 5 个点、几何间隔 ×2，而不是 3 个点或线性间隔。
3. 利用二阶展开 `ΔL ≈ ½·α·β·H·x²`（`x = ln(N/N_opt)`，`H = L* − E`）估算 96 单位下 `gap ≤ 0.010` 对应的 `D/N` 区间（取 `α≈0.34, β≈0.28, H≈0.884`，最优点 `D/N≈28`；也可用你的拟合常数），并与上面的 gap 地形表核对。说明「谷底很平」对提交策略意味着什么。
4. 用预算算术解释：为什么固定 `C` 时一档内每个 `N` 点价格相同？3 档 × 5 点的总价是多少？如果把预算砍到 12 单位，你会怎么改档位与点数并说明理由。

**提示**：见 [`KNOWLEDGE.md`](KNOWLEDGE.md) §3、§7；对照 `example_strategy.py` 的 `_isoflop_sweeps`、`api_sim.run_cost_units`、`scaling_fit.compute_optimal`。

## Q3 · 学习率、batch、warmup 为什么要随规模缩放，以及坏超参如何污染拟合

**背景**：隐藏面给 `lr`、`batch`、`warmup` 的偏离加二次惩罚；`--reveal` 会显示最优轨迹为 `lr*(N) ∝ N^{-0.3}`、`batch*(N) ∝ N^{+0.3}` 条序列（每条 2048 tokens）、`warmup* = 0.02`。`selfcheck.py` 记录：在 `N=1e8`（最优 `lr=5.99e-4, batch=257`）处，`lr×4` 罚 0.125、`lr/4` 罚 0.077、`lr×10` 罚 0.585、`batch×8` 罚 0.087、`warmup=0` 罚 0.064、`warmup=0.5` 罚 0.125；默认超参在 `N=2e7` 处罚约 0.060。`scaling_fit.suggest_hyperparams` 按 `N` 分组取最低 loss 的 run，对 `ln(lr)`、`ln(batch)` 与 `ln(N)` 做 log-log 最小二乘。

**交付要求**：
1. 解释为什么大模型的最优学习率通常更小、最优 batch 通常更大、warmup 通常占步数的一小段；至少各给一条直觉或机制（宽度缩放 / 梯度噪声尺度 / 早期不稳定性），并说明这些只是经验趋势而非普适定律（依赖优化器、schedule、batch、架构）。
2. 沿一档 IsoFLOP 扫描 5 点、`N` 跨 ×16 时，若固定 lr/batch 不调，两端点的惩罚各约多少？为什么这个量级足以破坏拟合（对比噪声标准差约 0.0029 与门禁 RMSE ≤ 0.020）？
3. efficient 演示的拟合 `RMSE=0.00215` 很漂亮，但原型里曾出现「不探测、直接用默认超参扫描」得到 RMSE 0.0245、`E≈1.40` 的假常数。请解释坏超参点如何抬高 `E`、扭曲 `α/β`，以及 `--fit` 的残差表（`OUTLIER?`，阈值 `|resid| > 0.03`）与 `--fit --exclude` 的用途；为什么 `exclude` 必须持久化到 `fit_settings` 而不只是终端上看一眼？
4. `--predict` 输出的建议 lr/batch 来自你自己的 run（efficient 演示：12 档 `N`，斜率 −0.25 / +0.25）。说明这个方法在什么情况下是「照搬假设」（只探测 1 个 `N` 档）、什么情况下是「数据驱动」；如果要验证斜率，最少还需要补几次查询、花多少预算（给出一个 ≤ 1 单位的方案）。

**提示**：见 [`KNOWLEDGE.md`](KNOWLEDGE.md) §2.2、§4、§6；对照 `scaling_fit.py` 的 `suggest_hyperparams`、`fit_chinchilla` 与 `api_sim.py` 的 `penalties_for`（提交后再 `--reveal` 看系数）。

## Q4 · 什么会破坏 10× 外推（`10x_memo.md` 的论述骨架）

**背景**：`milestones.py` 的 L4 要求提交预算占比 ≤ 60% 或写 `workspace/projects/p6_scaling_budget_lab/10x_memo.md`（≥ 300 字符），内容是把目标算力从 96 单位外推到 960 单位。实测里 full 演示在训练点 RMSE 仅 0.00189，但提交点的 `pred_err = 0.01253`（约为 RMSE 的 6.6 倍），`gap` 反而只有 +0.00017；efficient 演示 `pred_err = 0.00502`。SOURCES 的复现警告（arXiv:2404.10102；Llama 3 报告）记录：Chinchilla 常数不一致、部署最优常远超 20 tokens/param、Llama 3 8B 用 15T tokens（约 1,875/param）；DeepSeek-V3 用 14.8T tokens（671B 总参 / 37B 激活）；Kimi K2 用 15.5T tokens；DCLM 400M 模型筛数据质量。

**交付要求**：
1. 列出并解释至少 4 类会破坏 10× 外推的机制：常数不唯一 / `E`–`α` 相关、噪声与 headroom 缩小、文献常数不一致、数据瓶颈 / 重复 epoch、超参未随规模调、架构或数据分布变化、compute-optimal 与 deployment-optimal 的差别。每类说明「会观察到什么偏差」。
2. 用 full 演示的 `RMSE=0.00189` vs `pred_err=0.01253` 解释「拟合残差小 ≠ 外推准」；如果只有这组数据，你会怎样在查询预算内改进外推（给出具体做法与预算）。
3. 用至少两条 SOURCES 锚点（如 Chinchilla 70B/1.4T 的 ~20.2 tokens/param 与 Llama 3 8B 的 ~1,875 tokens/param；或 arXiv:2404.10102 的复现警告与 Approach 3 常数隐含的 `D/N≈93`）论证「20 tokens/param 不是普适常数」，并区分哪些是 SOURCES 核实事实、哪些是你的推导/教学估算。
4. 给出你的 10× memo 主线：用你的拟合常数（或 efficient 的 `α≈0.338, β≈0.273`）写出 96 → 960 单位的 `N_opt`、`D_opt`、`D/N`、loss 预测；指出哪一条假设最先崩、用什么观测（新的查询或公开锚点）可以证伪它。

**提示**：见 [`KNOWLEDGE.md`](KNOWLEDGE.md) §5.2、§8 与「前沿模型连接」；对照 `milestones.py` 的 `check_l4` 与 `TASK.md` 第 4 节交付物 4。

## Q5 · 24 单位查询预算怎么分配（含 12 单位变体）

**背景**：默认查询预算 24 单位、目标提交算力 96 单位（25%）；L4 的 efficiency 路径要求提交时预算占比 ≤ 60%（即 ≤ 14.4 单位）。efficient 参考方案：`N=5e7, D=5e8` 探测（每次 0.125 单位，11 次调用 / 9 次计费 = 1.125 单位）+ 3 档 `0.3/0.6/1.2` × 5 点（1.5+3.0+6.0 = 10.5 单位）= 11.625 单位（48.4%）。full 方案在 19.75 单位基础上再花剩余 4.25 单位在预测 `N_opt` 处做确认 run。同一配置重复查询命中缓存花费 0。

**交付要求**：
1. 写出预算账本：给定任意 `(N, D)` 的花费公式，并算 `5e7×5e8`、`5e7×1e9`、`1e8×2e9`、400M×8.2B 各花多少单位；说明 24 单位 ≈ 多少次 DCLM 400M/8.2B run（对照 SOURCES 锚点约 26 H100-hours/run），以及 96 单位折合多少 H100-hours（写出 MFU 与峰值的假设，标「推导」）。
2. 论证 efficient 方案为什么把预算这样切：为什么先探测（在最便宜的 `N` 做）、为什么必须 3 档而不是 1 档、为什么最大档（1.2）花掉 6 单位仍值得、为什么 5 点 ×2 间隔而不是 3 点或线性间隔。指出至少 3 种常见错误分配及其后果（例如全花在一次 24 单位 run、固定超参不探测、只扫一档）。
3. full 方案花光 24 单位（确认 run 4.25 单位）后 `gap` 更小但 `pred_err` 更大；从「加数据点」的角度解释这个反直觉结果，并说明 L4 为什么把「≤ 60% 预算」与「写 memo」设为两条并列路径。
4. 变体：若查询预算只有 12 单位（目标 96 不变），设计你的分配表（档位、点数、探测次数、是否留确认 run），说明哪一项被砍、预期 `gap`/`pred_err` 怎么变；再给出一个「预算是 24 但只能提交一次、不能 `--force`」情况下你会怎样保护自己（提示：确认 run 与提交点的关系）。

**提示**：见 [`KNOWLEDGE.md`](KNOWLEDGE.md) §1.2、§7；对照 `example_strategy.py` 的 `MODES`、`lab.py --reset --budget 12` 与 `api_sim.query`（缓存与拒绝逻辑）。

# P6 · Scaling 预算实验（Chinchilla IsoFLOPs + 训练 API）（Scaling Budget Lab）

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 FLOPs = Floating Point Operations，浮点运算次数；API = Application Programming Interface，应用程序接口；IsoFLOP = Iso-Floating Point Operations，等算力曲线；LR = Learning Rate，学习率；R² = coefficient of determination，决定系数；RMSE = Root Mean Square Error，均方根误差；GPU-hours = Graphics Processing Unit hours，GPU 小时；MFU = Model FLOPs Utilization，模型算力利用率；CS336 = Stanford CS336: Language Modeling from Scratch，斯坦福「从零语言建模」课程）。
> 本项目提供一个**离线、确定性、CPU 毫秒级**的模拟训练 API：查询预算 24 个单位（1 单位 = `1.2e18` FLOPs = `0.1B 参数 × 2B tokens`），目标提交算力 96 个单位（25%，与 CS336 scaling-law 作业 12 B200-hours 查询预算对 48 B200-hours 目标运行的设定同构）。在预算内做超参探测 + IsoFLOP 扫描 → 拟合 `L(N,D) = E + A/N^α + B/D^β` → 推导并预测 compute-optimal（算力最优）`N_opt`、`D_opt` → 提交配置并接受 loss gap 与预测误差检验 → 写 10× 外推 memo。
> 任务卡：[`TASK.md`](TASK.md) · 原理详解：[`KNOWLEDGE.md`](KNOWLEDGE.md)
> 书面练习：[`QUESTIONS.md`](QUESTIONS.md) · 评分细则：[`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)（学习规则：关闭 AI 自动补全，先闭卷写再看参考要点）。

## 快速开始

无需下载、无需新依赖（只用 Python 标准库 + NumPy；不需要 torch/MPS/CUDA），全部离线确定性。在仓库根目录执行：

```bash
# 1) 自检（L1，17 项，约 6 s，退出码 0 表示 17/17 PASS，写 artifacts/selfcheck.json）
python learning_env/projects/p6_scaling_budget_lab/selfcheck.py

# 2) 先跑一遍参考策略看完整流程（L1–L4，约 0.7–1.5 s；会重置 artifacts/state.json）
python learning_env/projects/p6_scaling_budget_lab/lab.py --demo

# 3) 看计分板（L1–L4 与下一挑战）
python learning_env/projects/p6_scaling_budget_lab/milestones.py

# 4) 自己动手（示意顺序：reset → 查询 → 拟合 → 预测 → 提交 → 提交后才 reveal；
#    只查 1 条就提交不会过 L3，完整流程先看 --demo 或按 TASK.md 第 2–3 关做 24 次查询）
python learning_env/projects/p6_scaling_budget_lab/lab.py --reset
python learning_env/projects/p6_scaling_budget_lab/lab.py --query --n 5e7 --d 5e8 --lr 6e-4 --batch 256 --warmup 0.02
python learning_env/projects/p6_scaling_budget_lab/lab.py --fit
python learning_env/projects/p6_scaling_budget_lab/lab.py --predict
python learning_env/projects/p6_scaling_budget_lab/lab.py --submit --n 7.79e8 --lr 3.02e-4 --batch 509 --warmup 0.02
python learning_env/projects/p6_scaling_budget_lab/lab.py --reveal
```

也可以先 `cd learning_env/projects/p6_scaling_budget_lab`，然后直接用 `python selfcheck.py` 等短命令（下同，省略目录前缀）。在 Mac 上把上面的 `python` 换成 `python3` 即可。

> 约定：`api_sim.py` 里的隐藏 loss 面常数对你是可读的（教学模拟，不是真比赛）；**提交前只用查询 API，提交后再 `--reveal` 对照**。`--demo` 是参考策略，先自己写查询计划再对照更有收获。

## 文件表

| 文件 | 作用 |
| --- | --- |
| `api_sim.py` | 确定性模拟训练 API：隐藏 loss 面 `L(N,D)=E+A/N^α+B/D^β` + lr/batch/warmup 惩罚（log 比值平方，偏大不对称）+ `sha256(secret\|config)` 键控的 ±0.005 噪声；预算模型（`UNIT_FLOPS=1.2e18`、默认 24 查询 / 96 目标）；`validate_config`、`config_key`、`run_cost_units`、`evaluate`、`oracle`、`reveal`；状态持久化 `state.json`（`load_state`/`save_state`/`reset_state`）；`query`（缓存命中花费 0、超预算拒绝）、`fit_from_state`、`submit`（校验 95%–100% 算力利用率、`--force`、算 gap/pred_err）、`status` |
| `scaling_fit.py` | 纯 NumPy 拟合与分配：`fit_chinchilla`（对 `α, β` 粗网格 + 4 轮局部细化、对 `E, A, B` 线性最小二乘）、`predict_loss`、`compute_optimal`（闭式 `N_opt = G(C/6)^{β/(α+β)}`、`D_opt = G^{-1}(C/6)^{α/(α+β)}`）、`fit_quality_gate`（n≥10、R²≥0.995、RMSE≤0.020、参数范围）、`spread_gate`（N/D 跨度各 ≥5×）、`extract_points`、`suggest_hyperparams`（按 N 分组的 log-log 斜率建议 lr/batch/warmup） |
| `lab.py` | 命令行（argparse）：`--status`、`--query`、`--fit`（残差表、`OUTLIER?`、`--exclude` 持久化）、`--predict`（`N_opt`/`D_opt`/`D/N`/建议超参/20 tokens/param 对照）、`--submit`（gap/pred_err/计分板）、`--reset`、`--reveal`、`--demo`；通用参数 `--n --d --lr --batch --warmup --target-units --budget --force --mode efficient\|full --no-reset --state-dir` |
| `example_strategy.py` | 参考查询策略：`MODES` = `efficient`（探测 `5e7×5e8`，3 档 `0.3/0.6/1.2` × 5 点，合计 11.625 单位 = 48.4%）与 `full`（探测 `D=1e9`，3 档 `0.5/1.0/2.0` × 5 点 + 预测 `N_opt` 处确认 run，用满 24 单位）；`_probe` 坐标轮换、`_isoflop_sweeps`、`_fit_and_predict`、`run_demo`；可独立运行 |
| `milestones.py` | L1–L4 计分板：`check_l1`（读 `artifacts/selfcheck.json`）、`check_l2`（用真实查询记录重算拟合）、`check_l3`（gap ≤ 0.010 且 pred_err ≤ 0.020）、`check_l4`（提交预算 ≤ 60% 或 `workspace/projects/p6_scaling_budget_lab/10x_memo.md` ≥ 300 字符，或 `--self-report-l4`）；`format_report` 打印 `[x]/[ ]` 与下一挑战，无 emoji |
| `selfcheck.py` | 17 项确定性自检：预算与缓存、loss 面对 N/D 单调、噪声确定性与有界、超参惩罚、oracle 闭式 vs 数值、无噪合成拟合恢复、含噪 IsoFLOP 网格拟合、门禁与坏点污染、compute-optimal 数学、efficient/full 参考策略、提交校验与坏 N、持久化/损坏 JSON/reset、计分板与 L1 文件规则、CLI 冒烟、CLI `--fit --exclude` 流程、跨目录运行 `example_strategy.py`；打印 `  [PASS]`/`  [FAIL]`，退出码 0/1，写 `artifacts/selfcheck.json` |
| `QUESTIONS.md` | 5 道书面推导/解释题（`N_opt`/`D_opt` 推导、IsoFLOP profile、lr/batch 缩放、外推失效、预算分配；不含答案） |
| `WRITEUP_RUBRIC.md` | 每题 0–3 分评分细则与关键答案要点（对照 `scaling_fit.py`、`api_sim.py`、`KNOWLEDGE.md` 与实测数字） |
| `.gitignore` | 忽略 `artifacts/` 与 `__pycache__/` |
| `TASK.md` / `README.md` / `KNOWLEDGE.md` | 任务卡 / 本文件 / 原理讲义 |

`artifacts/`（运行时生成、不提交）：`state.json`（预算、查询记录、`fit_settings.exclude`、`last_fit`、`last_prediction`、`submission`）、`submission.json`、`fit.json`、`prediction.json`、`selfcheck.json`。

## 命令

```bash
# 自检（L1，17 项；写 artifacts/selfcheck.json）
python learning_env/projects/p6_scaling_budget_lab/selfcheck.py

# 重置 / 查看状态（预算、查询表、提交）
python learning_env/projects/p6_scaling_budget_lab/lab.py --reset
python learning_env/projects/p6_scaling_budget_lab/lab.py --reset --budget 24 --target-units 96
python learning_env/projects/p6_scaling_budget_lab/lab.py --status

# 一次模拟训练查询（花费 6ND/1.2e18 单位；相同配置再查一次花费 0）
python learning_env/projects/p6_scaling_budget_lab/lab.py --query --n 5e7 --d 5e8 --lr 6e-4 --batch 256 --warmup 0.02
python learning_env/projects/p6_scaling_budget_lab/lab.py --query --n 1e8 --d 2e9          # 默认 lr 3e-4, batch 256, warmup 0.02; 花 1.0 单位

# 拟合（看残差表与 L2 fit gate）；剔除坏超参点（持久化到 state 的 fit_settings.exclude）
python learning_env/projects/p6_scaling_budget_lab/lab.py --fit
python learning_env/projects/p6_scaling_budget_lab/lab.py --fit --exclude 1,2,3
python learning_env/projects/p6_scaling_budget_lab/lab.py --fit --exclude none

# 预测目标算力下 compute-optimal 配置与建议超参（写 artifacts/prediction.json）
python learning_env/projects/p6_scaling_budget_lab/lab.py --predict
python learning_env/projects/p6_scaling_budget_lab/lab.py --predict --target-units 960   # 10x 外推用

# 提交（不给 --d 时自动按目标算力补 D = C_target/(6N)；利用率须 95%-100%；重复提交需 --force）
python learning_env/projects/p6_scaling_budget_lab/lab.py --submit --n 7.79e8 --lr 3.02e-4 --batch 509 --warmup 0.02
python learning_env/projects/p6_scaling_budget_lab/lab.py --submit --n 7.79e8 --d 2.46e10 --lr 3.02e-4 --batch 509 --warmup 0.02 --force

# 提交后对照隐藏真值（提交前不要用）
python learning_env/projects/p6_scaling_budget_lab/lab.py --reveal

# 参考策略一键演示（efficient 默认 4/4；full 用满预算，L4 需 memo 或 --self-report-l4）
python learning_env/projects/p6_scaling_budget_lab/lab.py --demo
python learning_env/projects/p6_scaling_budget_lab/lab.py --demo --mode full
python learning_env/projects/p6_scaling_budget_lab/example_strategy.py --mode efficient
python learning_env/projects/p6_scaling_budget_lab/example_strategy.py --mode full --quiet

# 计分板
python learning_env/projects/p6_scaling_budget_lab/milestones.py
python learning_env/projects/p6_scaling_budget_lab/milestones.py --self-report-l4
```

## 本机实测结果（Windows 11，CPU，Python 3.13.17，numpy 2.5.5）

| 命令 | 实测结果 | 用时 |
| --- | --- | --- |
| `python selfcheck.py` | `All checks PASS (17/17)`，退出码 0，写 `artifacts/selfcheck.json`（`ok=true`） | 约 6.2 s（热缓存；首次约 15 s） |
| `python lab.py --demo`（efficient） | 24 次调用、11.625/24 单位（48.4%）；拟合 `n=16`：`E=1.6878, A=416.41, α=0.3384, B=349.04, β=0.2732`，R²=0.99990，RMSE=0.00215；预测 `N_opt=7.7917e8, D_opt=2.4642e10, D/N=31.6, loss=2.60176`；建议 `lr=3.020e-4, batch=509, warmup=0.02`（12 档 N，斜率 −0.25/+0.25）；提交 realized 2.60679，pred 2.60176（`pred_err=0.00502`），oracle 2.60443（`N_opt=8.2766e8, D_opt=2.3198e10, D/N=28.0`），`gap=+0.00236`；计分板 4/4（L4 效率路径） | 约 0.7–1.5 s |
| `python lab.py --demo --mode full` | 24 次调用、24.0/24 单位（100%）；拟合 `n=16`：R²=0.99994，RMSE=0.00145，`N_opt=9.0767e8, D/N=23.3, loss=2.61303`；确认 run 后重拟合 `n=17`：R²=0.99991，RMSE=0.00189，`N_opt=8.7498e8, D/N=25.1, loss=2.61713`；realized 2.60460，`pred_err=0.01253`，`gap=+0.00017`；L1–L3 过、L4 需 memo | 约 0.7–1.5 s |
| `python milestones.py`（efficient 之后） | 进度 4/4，下一挑战指向 Month 15 | < 0.2 s |

96 单位下 gap 地形（隐藏面，`r = D/N` 变化时相对 oracle 的 loss 差）：`r=10 → +0.0111`、`20 → +0.0012`、`28 → 0`、`40 → +0.0013`、`60 → +0.0062`、`70 → +0.0089`、`100 → +0.0173`；阈值 `gap ≤ 0.010` 约对应 `r ∈ [11, 72]`。`N = 3·N_opt` 时 `gap = +0.0628`（L3 失败）。

解读：efficient 的 `pred_err=0.0050` 接近 ±0.005 噪声量级，说明拟合在噪声底；full 的 `gap` 更小但 `pred_err=0.0125` 更大，因为它在目标 `N_opt` 附近加了一个小 `D` 确认点，重拟合后 `E`、`β` 被拉高——「拟合 RMSE 小 ≠ 外推准」，这正是 L4 memo 要讨论的点。

## Mac 48GB / MPS 说明

- 本项目只用 Python 标准库 + NumPy，**不依赖 torch、MPS（Metal Performance Shaders）或 CUDA**，也不需要联网或下载数据；内存占用 < 50 MB。Mac 上把命令里的 `python` 换成 `python3` 即可，结果与 Windows 完全一致（确定性由 `sha256` 与固定常数保证，跨平台无随机数）。
- 没有任何 GPU 训练：一次「查询」是微秒级解析求值，所有耗时都来自 `selfcheck.py` 里约 12 次 CLI 子进程调用与两次演示。
- 若 `python3` 缺 NumPy（`ModuleNotFoundError: No module named 'numpy'`），装一次 `python3 -m pip install numpy` 即可，无需其他包。

## 里程碑说明

| 级别 | 徽章 | 判定（`milestones.py` 从 `artifacts/` 重算） |
| --- | --- | --- |
| L1 | 自检徽章 | `artifacts/selfcheck.json` 的 `ok=true`、`passed == total` 且 `total ≥ 12`（实际 17/17） |
| L2 | 拟合徽章 | 用 `artifacts/state.json` 的查询（遵守 `fit_settings.exclude`）重算拟合：`n ≥ 10`，`N` 与 `D` 跨度各 `≥ 5×`，`0.05 ≤ α, β ≤ 0.8`，`E, A, B > 0`，R² ≥ 0.995，RMSE ≤ 0.020 |
| L3 | 预算预言家 | 提交配置（利用率 95%–100%）的 `gap = realized − oracle ≤ 0.010` 且 `pred_err = |fit 预测 − realized| ≤ 0.020` |
| L4 | 外推研究员 | L3 通过且：提交时预算占比 ≤ 60%（efficient 为 48.4%），或 `workspace/projects/p6_scaling_budget_lab/10x_memo.md` ≥ 300 字符，或 `--self-report-l4` |

注意：`selfcheck.py`（L1）与 `--demo` 只证明工具正确与参考策略可行；L2–L4 的分数来自**你自己的** `artifacts/state.json` 与 `submission`，`--reset` 会清空它们（以及 `submission.json`/`fit.json`/`prediction.json`）。

## 练习（对应 TASK.md 第 3–4 关）

1. **12 单位挑战**：如果查询预算只有 12 单位（目标仍是 96），重排档位与点数（例如 0.25/0.5/1.0 档、每档 4–5 点），用 `python lab.py --reset --budget 12` 跑一遍；你的 `gap`、`pred_err` 与 efficient（24 单位）差多少？
2. **两点探测**：在 `N=2e7` 与 `N=2e8` 各做 3 档 lr 探测（约 0.5 单位），用两组最优 lr 的 log-log 斜率替代 `example_strategy` 里写死的 `−0.25`；比较扫描后拟合的 `α`、`β`、`pred_err`。
3. **log 空间拟合**：把 `scaling_fit.fit_chinchilla` 改成在对数 loss 空间（或 Huber）做外层目标，比较 96→960 单位预测 `N_opt`、loss 与线性空间拟合的差异，并说明哪个对低 loss 区更敏感。
4. **10× memo**：写完 `workspace/projects/p6_scaling_budget_lab/10x_memo.md` 后跑 `python lab.py --predict --target-units 960`，对照你的公式外推与工具用拟合常数给出的 10× 预测；再想一个能用额外查询（≤ 2 单位）检验「数据瓶颈」或「D/N 漂移」的实验。
5. **allocation 对比**：把探测换成「2 档 × 5 点、不探测、固定 lr/batch」，用 `--fit` 看残差表；解释 RMSE、`E` 与 `gap` 怎么坏掉。
6. **口头版**：按「预算怎么花（48.4%）→ 拟合出什么（R²=0.9999、RMSE=0.002）→ 提交与 oracle 差多少（gap +0.0024、pred_err 0.005）→ 10× 哪里会崩」讲 2 分钟。

## 说明与限制

- **这是教学模拟，不是真实训练器**：loss 由解析式 `E + A/N^α + B/D^β` + 手工超参惩罚 + `sha256` 键控的 ±0.005 噪声给出；没有模型前向/反向、没有优化器、没有数据顺序或重复 epoch、序列长度固定 2048、`N` 是直接进公式的参数而非架构。能迁移的是方法（`6ND` 账本、IsoFLOP 设计、变量投影拟合与残差诊断、compute-optimal 推导、预算分配、外推风险），不是常数、loss 数值或耗时。
- **隐藏真值的约定**：`api_sim.py` 的 `_HIDDEN` 常数是公开可读的（便于审计与教学），但请按约定提交前只用查询 API、提交后才 `--reveal`；否则拟合练习失去意义。
- **数值的出处**：前沿锚点以 [`../../SOURCES.md`](../../SOURCES.md)（核查日期 2026-12-06）为准；「24/96 单位折合 H100-hours」「Approach 3 常数隐含 `D/N≈93`」等均标注为本项目推导（教学估算），H100 dense 989 TFLOPs、MFU 30–40% 的假设见 `KNOWLEDGE.md`。
- **阈值是校准的**：`gap ≤ 0.010`、`pred_err ≤ 0.020`、效率 ≤ 60% 是按本隐藏面 96 单位调的教学阈值（见上方 gap 地形表），不对应任何真实模型或论文标准。
- **不建模**：长上下文 attention 项、MoE 激活参数、数据重复、推理成本（deployment-optimal）、评估污染、学习率 schedule/weight decay 等；这些是 `10x_memo.md` 与 `writeup.md` 里要主动讨论的局限。

# P2 书面推导题（闭卷先写，再看参考）

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 GRPO = Group Relative Policy Optimization，组相对策略优化；PPO = Proximal Policy Optimization，近端策略优化；DPO = Direct Preference Optimization，直接偏好优化；SFT = Supervised Fine-Tuning，监督微调；KL = Kullback-Leibler divergence，KL 散度；IS = Importance Sampling，重要性采样）。
> 配套：[`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)（评分细则与答案要点）、[`KNOWLEDGE.md`](KNOWLEDGE.md) §5（GRPO 与变体）、[`rl_variants.py`](rl_variants.py)（参考实现与 `--check` / `--demo`）。

## 使用规则（闭卷）

1. **先闭卷写，再看参考**：先只看每题的题面、记号与提示自己推导，把答案写进 `workspace/projects/p2_post_training_tiny/questions_my.md`；全部写完后才打开 `WRITEUP_RUBRIC.md`、`KNOWLEDGE.md`、`losses.py`、`rl_variants.py` 对照。
2. **关闭 AI 自动补全**：推导时关闭 IDE / Copilot / agent 的代码与文本补全，不要边写边搜现成答案；这是检验你是否真的能在面试白板上推出来。
3. 建议每题 30–45 分钟，共 5 题；先写“设什么、求什么、每一步用了什么恒等式”，再化简。允许用 Python/纸笔数值验证（例如取 $p=0.2,0.5,0.8$ 代入检查符号与量级）。
4. 代码部分另做闭卷实现：`python closed_book.py --init` 生成模板（默认写到 `workspace/projects/p2_post_training_tiny/closed_book_impl.py`，不会覆盖已有文件），按 docstring 实现后运行 `python closed_book.py --check`；通过会写 `closed_book_pass.json`。本文件只负责书面推导。

记号约定：策略 $\pi_\theta$；带参数 $\theta$ 的 logit（或单个可训练参数）；二元奖励 $R\in\{0,1\}$；$\nabla$ 默认对 $\theta$ 求梯度；$\sigma(z)=1/(1+e^{-z})$。题目中的“二元 bandit”都是一步决策：观测 prompt $x$（或没有 $x$），从 $\pi_\theta(a)$ 采一个动作 $a\in\{0,1\}$，得到奖励 $R=\mathbb{1}[a=1]$，成功概率记为 $p$（或 $p_x$）。

---

## Q1 策略梯度估计的方差与 baseline（10 分）

**题面**：考虑单步二元 bandit，令 $p=\pi_\theta(a=1)=\sigma(\theta)$，奖励 $R=\mathbb{1}[a=1]$。

1. 写出得分函数 $\nabla_\theta\log\pi_\theta(a)$ 在 $a=1$ 与 $a=0$ 时的值（用 $p$ 表示）。定义无 baseline 的单样本估计 $g=R\cdot\nabla_\theta\log\pi_\theta(a)$，求 $g$ 在两种动作下的取值、$\mathbb{E}[g]$、$\mathrm{Var}[g]$，并验证 $\mathbb{E}[g]=\nabla_\theta p$。
2. 引入与 $a$ 独立的常数 baseline $b$，估计量 $g_b=(R-b)\nabla_\theta\log\pi_\theta(a)$。证明 $\mathbb{E}[g_b]=\mathbb{E}[g]$（对任意 $b$），并推出 $\mathrm{Var}[g_b]=p(1-p)\,(b-(1-p))^2$。求使方差为 0 的最优 $b^\*$；分别在 $b=p=\mathbb{E}[R]$ 与 $b=0$ 时给方差，并说明 $b=p$ 相对无 baseline 在什么 $p$ 范围下降方差、什么范围反而增大（临界点是多少）。
3. 现在每个 prompt 采样 $G$ 条独立动作 $a_1,\dots,a_G$，用组内均值做 baseline：$A_i=r_i-\bar r$，其中 $\bar r=\frac1G\sum_{j=1}^G r_j$。求 $\mathbb{E}[A_i\nabla_\theta\log\pi_\theta(a_i)]$ 与 $\nabla_\theta p$ 的关系（说明 $(G-1)/G$ 从哪来）；如果改用“留一均值” $\bar r_{-i}=\frac{1}{G-1}\sum_{j\ne i}r_j$ 做 baseline，期望是否精确无偏？$G=1$ 时发生什么？

**提示**：$\mathbb{E}_{a\sim\pi_\theta}[\nabla_\theta\log\pi_\theta(a)]=0$；计算 $b$ 的方差时先算 $\mathbb{E}[g_b^2]$ 再减 $\mathbb{E}[g_b]^2$，把关于 $b$ 的式子配方。对第 3 问，把 $A_i$ 拆成“自己的 $r_i$”与“别的 $r_j$”，注意 $r_j$ 与 $a_i$ 独立。

**联系代码**：`losses.py::grpo_advantages`、`rl_variants.py::group_normalized_advantages`（`baseline="mean"` 对应本题第 3 问；退化组 $G=1$ 返回 0）；`rl_variants.py --check` 里 `degenerate groups` 测试。

---

## Q2 为什么用组均值 / 组标准差归一化（10 分）

**题面**：GRPO（Group Relative Policy Optimization，组相对策略优化）对每个 prompt $x$ 采样 $G$ 条 rollout，奖励 $r_1,\dots,r_G$，优势为

$$
A_i=\frac{r_i-\operatorname{mean}(r_1,\dots,r_G)}{\operatorname{std}(r_1,\dots,r_G)+\varepsilon}
$$

（$\operatorname{std}$ 用总体标准差 ddof=0）。

1. 从 Q1 的结论解释：为什么减去组均值（baseline）能降方差并让模型“比组内平均好才鼓励、比平均差就抑制”？若奖励是二元的，组均值作为 baseline 估的“目标”是什么？$G$ 变大时 baseline 的方差和 $(G-1)/G$ 因子怎么变？
2. 随机梯度写成“对 $\nabla_\theta p_x$ 的系数”形式：设 prompt 的成功概率 $p_x=\mathbb{E}[r]$。在二元奖励、忽略 $\varepsilon$ 与采样估计噪声的近似下，分别推导下列三种优势对应的 $\mathbb{E}[A_i\nabla_\theta\log\pi_\theta(a_i)]$ 与 $\nabla_\theta p_x$ 的比例系数 $f(p_x)$，以及梯度模长 $f(p_x)\cdot p_x(1-p_x)$：
   - Dr. GRPO 式只减均值：$A_i=r_i-\bar r$；
   - 标准 GRPO：$A_i=(r_i-\bar r)/(\widehat{\operatorname{std}}+\varepsilon)$；
   - MaxRL 式除以均值：$A_i=(r_i-\bar r)/(\bar r+\varepsilon)$。
3. 解释除以组内标准差还有“对奖励仿射变换不变”的作用：若把所有奖励作正比例缩放 $r\mapsto \alpha r$（$\alpha>0$），标准 GRPO 的优势如何变化？只减均值时呢？这和学习率、不同 prompt 的梯度量纲有什么关系？
4. 数值与边界：为什么必须有 $\varepsilon$ 与退化组处理？全对组、全错组、$G=1$ 时标准 GRPO 的 std 是多少、$A_i$ 应该是多少？如果某个全错组奖励全为 0 而用 MaxRL 的“除以均值”，会出现什么问题？

**提示**：第 2 问只需算 $\mathbb{E}[(r_i-p_x)\nabla\log\pi]=\nabla p_x$ 与 $\nabla p_x=p_x(1-p_x)\,\nabla\log p_x$（把 $\nabla p_x$ 当作链式法则的中间量）；$f(p_x)$ 是 $1$、$1/\sqrt{p_x(1-p_x)}$、$1/p_x$。想一想每种系数在 $p_x\to 0$ 或 $p_x\to 1$ 时的行为。

**联系代码**：`rl_variants.py::group_normalized_advantages`（`advantage_normalizer="std"|"none"|"mean"`）、`VARIANTS` 里的 `grpo_constant` / `drgrpo` / `maxrl`；`losses.py::grpo_advantages`。

---

## Q3 Dr. GRPO（无偏 GRPO 变体）：长度偏差、std 偏差与两种 loss 归一化（10 分）

**题面**：真实回答 $y_i$ 长度 $L_i$ 可变，每个 token 的对数似然记为 $\ell_{i,t}=\log\pi_\theta(y_{i,t}\mid x_i,y_{i,<t})$，优势 $A_i$ 是每条 rollout 的标量。两种 token 聚合方式：

- 序列归一化（sequence）：$L_{\text{seq}}=\frac{1}{B}\sum_{i=1}^{B}\frac{1}{L_i}\sum_{t=1}^{L_i}\ell_{i,t}$；
- 常数归一化（constant）：$L_{\text{const}}=\frac{1}{C}\sum_{i=1}^{B}\sum_{t=1}^{L_i}\ell_{i,t}$，$C$ 为固定常数（如 $B\cdot T_{\max}$）。

1. 计算 $\partial L_{\text{seq}}/\partial\ell_{i,t}$ 与 $\partial L_{\text{const}}/\partial\ell_{i,t}$。以 $B=2$、最大长度 $T=4$、$L_1=1$、$L_2=4$ 为例，列出两条序列里每个有效 token 的梯度权重（序列归一化 vs 常数归一化取 $C=B\cdot T=8$）。哪种方式会让短回答的 token 权重更大？这为什么会造成“长度偏差”？
2. 若优势取 Dr. GRPO 式 $A_i=r_i-\bar r$（不减 std），说明常数归一化 + 组均值 baseline 的目标在期望上对应什么（二元奖励下与 $\nabla p$ 的关系），以及它为什么能去掉 std 归一化带来的“难度偏差”（用 Q2 的 $f(p_x)$ 表和 $1/\sqrt{p_x(1-p_x)}$ 说明）。
3. 比较序列归一化与常数归一化的优缺点（各写 2 条）：每条回答的权重是否相等、token 梯度量纲、长度对梯度方差的影响、优化目标到底是“每个回答平均 log-likelihood”还是“token 总和 log-likelihood”。Dr. GRPO 为什么选择常数归一化（以及去 std）？
4. 本项目的 `add2p1` 任务答案固定 3 个 token。序列归一化与常数归一化在这个任务上是否等价（$C$ 怎么取才等价）？因此在 `rl_variants.py --demo` 里 `grpo_constant` 与 `drgrpo` 的差异主要来自哪一项？若要观察长度偏差需要改什么？

**提示**：第 1 问的权重就是 $1/(B L_i)$ vs $1/C$；第 2 问用 Q1 的 $(G-1)/G$ 因子：$\mathbb{E}[(r_i-\bar r)\nabla\log\pi]=((G-1)/G)\nabla p$。第 4 问里固定 $L_i=L$ 时两种归一化只差一个常数因子。

**联系代码**：`rl_variants.py::token_level_aggregation`（`"sequence"` / `"constant"`）、`rft_loss`（默认 $C=B\cdot T$）、`group_normalized_advantages`；`rl_variants.py --check` 中 `length normalization` 测试（构造了变长 mask 例子）；`train.py --adv_norm mean` 消融。

---

## Q4 RFT（Rejection Fine-Tuning，拒绝采样微调）对比 GRPO / Dr. GRPO（10 分）

**题面**：RFT 对每个 prompt 采样 $G$ 条 rollout，只保留正确样本（二元奖励 $r_i=\mathbb{1}[\text{correct}]$），目标为

$$
L_{\text{RFT}}(\theta)=-\frac{1}{C}\sum_{i=1}^{G}r_i\sum_{t=1}^{L_i}\log\pi_\theta(y_{i,t}\mid x_i,y_{i,<t})
$$

$C$ 为固定常数（例如 $G\cdot T_{\max}$ 或有效 token 总数）。

1. 写出单条 rollout 对 $\theta$ 的随机梯度（二元奖励、忽略长度按 token 求和写成序列 log-prob $\log\pi_\theta(y\mid x)$），证明 $\mathbb{E}[r\,\nabla_\theta\log\pi_\theta(y\mid x)]=\nabla_\theta p$，其中 $p=\mathbb{E}[r]$ 是该 prompt 的成功概率。它与 Q1 组均值 baseline 的 $(G-1)/G$ 差在哪？RFT 对错误 rollout 的梯度是多少？
2. 在单步二元 bandit 上比较两种标量梯度估计量的方差（用 $p$ 表示，可把组均值 baseline 近似成理想常数 $b=p$ 的 Q1 结果）：RFT 的 $g_{\text{RFT}}=r\cdot\nabla\log\pi$ 与“减均值 baseline”的 $g_b=(r-b)\nabla\log\pi$（$b=p$）。$\mathrm{Var}[g_{\text{RFT}}]=p(1-p)^3$ 与 $\mathrm{Var}[g_b]=p(1-p)(2p-1)^2$ 谁更小？临界点在哪？为什么说“RFT 方差总是更小”是错的？
3. RFT 为什么能省算力（拒绝采样过滤）？在什么情况下反而低效或方差很大（提示：$p$ 很小、$G$ 小、几乎全对、几乎全错）？RFT 没有负优势，这会带来什么优化上的局限（与有正有负优势的 GRPO/Dr. GRPO 对比）？
4. 从目标函数与梯度形式看，RFT 与 Dr. GRPO（组均值 baseline + 常数归一化）在二元奖励、单步 bandit 下的期望梯度方向是否一致？RFT 还少了哪些 GRPO 常见组件（KL 惩罚、old-policy ratio/clip）？分别在什么场景优先选 RFT、什么场景优先选 GRPO/Dr. GRPO？结合 `rl_variants.py --demo` 的实测（`rft` 与 `grpo_constant` / `drgrpo` 的 val exact-match、reward gain）说明这只是单 seed 短跑观察。

**提示**：第 1 问 $r=1$ 时 $\nabla\log\pi(y|x)$ 的期望就是 $\nabla\log p$ 的另一种写法（$\mathbb{E}_{y\sim\pi}[ r \nabla\log\pi(y|x)]=\nabla_\theta \mathbb{E}[r]=\nabla p$）。第 2 问直接用 Q1 的 $b=p$ 结果，比较 $(1-p)^2$ 与 $(2p-1)^2$。第 4 问可把 RFT 看成“只对正样本做常数归一化监督”，而 Dr. GRPO 是“正负样本都带中心化权重 $r_i-\bar r$”。

**联系代码**：`rl_variants.py::rft_loss`、`VARIANTS["rft"]`、`rl_variants.py --check` 的 `rft_loss` 测试；`train.py` 的规则奖励 `verifiable_reward`（精确匹配 1.1、其余 0.1，RFT 用 threshold=1.0 过滤）。

---

## Q5 off-policy 变体：token-level IS、GSPO（Group Sequence Policy Optimization，组序列策略优化）与 MaxRL（Maximum Likelihood Reinforcement Learning，最大似然强化学习）（15 分）

**题面**：一次 rollout 采样后复用同一批数据做多次梯度更新，行为策略记为 $\pi_{\text{old}}$，当前策略 $\pi_\theta$。单条回答 $y=(y_1,\dots,y_L)$，逐 token 对数比率 $d_t=\log\pi_\theta(y_t\mid\cdot)-\log\pi_{\text{old}}(y_t\mid\cdot)$，token 级重要性比率 $r_t=e^{d_t}$，序列级重要性比率 $R=\pi_\theta(y\mid x)/\pi_{\text{old}}(y\mid x)$。

### (a) token-level IS 与 PPO 式 clip（5 分）

1. 写出序列级 IS 的梯度估计与 token-level IS 的负替代损失：$r_t=\pi_\theta(y_t\mid x,y_{<t})/\pi_{\text{old}}(y_t\mid x,y_{<t})$，损失 $\ell_t=-A_i r_t$（our `method="noclip"`）。说明 $R=\prod_{t=1}^{L}r_t$；为什么序列级乘积 IS 的方差随长度 $L$ 指数增长，而 token-level 比率不会（但引入了什么问题）？
2. 对裁剪损失 $\ell_t=-\min(r_t A_i,\ \operatorname{clip}(r_t,1-\varepsilon_{\text{low}},1+\varepsilon_{\text{high}})\,A_i)$，分别对 $A_i>0$ 与 $A_i<0$ 写出“梯度不为 0 的 $r_t$ 区间”，并解释为什么 $A_i>0$ 时 $r_t$ 过小（$r_t<1-\varepsilon_{\text{low}}$）反而**不**被裁剪梯度，而 $r_t$ 过大才被截断；$A_i<0$ 时正好相反的是哪一侧？给定 $\varepsilon_{\text{low}}=\varepsilon_{\text{high}}=0.2$、$r_t=1.3$、$A_i=\pm 1$，分别算损失值与梯度是否被截断（对照 `rl_variants.py --check` 的 PPO clip 边界例子）。
3. 什么是 clip fraction（`rl_variants.py` 里统计的是“比率落在 $[1-\varepsilon_{\text{low}},1+\varepsilon_{\text{high}}]$ 之外的比例”）？它与“实际梯度被截断的 token 比例”有何区别？为什么 `inner_epochs` 越大 clip fraction 越高、token-level IS 的偏差也越大？解释“token-level 比率是对前缀分布变化的近似/有偏，但方差低”的直觉（前缀由 $\pi_\theta$ 而非 $\pi_{\text{old}}$ 生成时，单 token 比率不再无偏）。

### (b) GSPO 序列级比率与 clip（5 分）

1. GSPO 定义序列级长度归一化重要性比率
   $$R_i=\exp\!\left(\frac{1}{L_i}\sum_{t=1}^{L_i}d_{i,t}\right)=\left(\prod_{t=1}^{L_i}r_{i,t}\right)^{1/L_i}.$$
   它与普通序列级 IS 比率 $\prod_t r_{i,t}$ 相差什么？写出 GSPO 的 token 级损失 $\ell_{i,t}=-\min(R_i A_i,\operatorname{clip}(R_i,1-\varepsilon_{\text{low}},1+\varepsilon_{\text{high}})A_i)$（对同一序列所有 token 相同）。为什么先对 $d_t$ 求平均再 $\exp$ 在数值上更稳定？取 $L=3$、每个 token 的 $r_t=2$、$A_i=1$，$\varepsilon=0.2$，求 $R_i$ 与裁剪后的每个 token 损失。
2. 推导 $\partial \ell_{i,t}/\partial \ell_{i,t'}$（字符串内同一序列）：序列比率共享后，每个 token 的 log-prob 通过 $\frac{1}{L_i}\sum_{t'} d_{i,t'}$ 影响所有 token 的损失，梯度里多出什么因子？这相当于隐式做了什么长度归一化？
3. 为什么 GSPO 的比率比乘积 IS 方差小、且可以用很紧的 clip 阈值？CS336 A5 handout 的实验默认 `offpolicy_gspo` cliprange 是 3e-4，而 `offpolicy_clip` 是 0.2（见 [`../../SOURCES.md`](../../SOURCES.md) §5）；本项目 `rl_variants.py --demo` 为了可比性对 `gspo` 也用了 0.2，这是教学取舍还是 handout 默认值？GSPO 的代价是什么（偏差、共享权重、对 mask/padding 的处理）？`rl_variants.py` 里 GSPO 如何处理 padding mask 与正负很大（如 ±100）的 $d_t$？

### (c) MaxRL 按难度重加权（5 分）

1. MaxRL 使用 `advantage_normalizer="mean"`：
   $$A_i=\frac{r_i-\operatorname{mean}(r_1,\dots,r_G)}{\operatorname{mean}(r_1,\dots,r_G)+\varepsilon}.$$
   对二元奖励、成功概率 $p_x$ 的 prompt，用 Q2 的链式法则证明 $\mathbb{E}[A_i\nabla_\theta\log\pi_\theta(a_i)]\approx \frac{1}{p_x}\nabla_\theta p_x=\nabla_\theta\log p_x$（忽略 $\varepsilon$ 与有限 $G$ 的 $(G-1)/G$ 因子），并说明为什么叫“最大似然”：替代目标的期望近似于最大化 $\log p_\theta(x)$。
2. 结合 Q2 的 $f(p_x)$ 表（Dr. GRPO 常数 $1$、GRPO std $1/\sqrt{p_x(1-p_x)}$、MaxRL $1/p_x$），说明 MaxRL 如何按难度重加权：对低通过率（难）prompt 的权重是多少？与 Dr. GRPO 和标准 GRPO 比，难/易 prompt 的梯度权重分别差多少倍？会不会对 $p_x\to 0$ 的题目放大噪声？$\varepsilon$ 在这里起什么作用？
3. 本项目奖励为 `1.0*exact + 0.1*all_digits`，最差的组均值也可能是多少？全 0 奖励组在 MaxRL 下应输出什么（对照 `rl_variants.py` 的退化组处理）？结合 `rl_variants.py --demo` 中 `maxrl` 的实测（val exact-match、reward gain）与 `grpo_constant` / `drgrpo` 对比：为什么 short run 里 MaxRL 不一定最好？统计上要下结论还需要做什么（seed、步数、lr、采样量）？

**提示**：Q5(a) 的期望梯度从 $\mathbb{E}_{y\sim\pi_{\text{old}}}[\frac{\pi_\theta(y)}{\pi_{\text{old}}(y)}A\nabla\log\pi_\theta]$ 出发；token-level 版本把序列乘积换成逐 token 比率，前缀不匹配时不再无偏。Q5(c) 的链式法则：$\nabla_\theta p_x=p_x(1-p_x)\nabla_\theta\log\pi_\theta(\cdot)$；把 $A_i$ 的系数乘进去即可。数值验证可写小脚本算 $p=0.1,0.5,0.9$ 时三种 $f(p)$ 与梯度模长。

**联系代码**：`rl_variants.py::token_policy_gradient_loss`、`off_policy_clipped_loss`（`method` 取 `none|noclip|grpo|gspo`）、`group_normalized_advantages`、`--check` 里的 `token IS clip boundaries`、`GSPO sequence ratio`、`GSPO mask + extreme log diffs`、`MaxRL hand values` 测试；`rl_variants.py --demo` 的合成 rollout 表与 tiny 对比表；handout 来源见 [`../../SOURCES.md`](../../SOURCES.md) §5（CS336 Spring 2026 Assignment 5 §4–6）。

---

## 提交清单

- [ ] `workspace/projects/p2_post_training_tiny/questions_my.md`：Q1–Q5 全部手写推导（含公式、数值代入、边界情况与局限）。
- [ ] 自评：用 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 给自己每题 0–3 分，标出失分点并补写。
- [ ] 对照参考：`losses.py`、`rl_variants.py`，修正符号/因子错误（尤其是 $(G-1)/G$、$\varepsilon$、clip 方向、方差比较的临界点）。
- [ ] 代码闭卷：`python closed_book.py --check` 达到 21/21 PASS（通过后写 `closed_book_pass.json`）。
- [ ] `python rl_variants.py --check` 16/16 PASS，并跑一次 `python rl_variants.py --demo` 对照实测表。

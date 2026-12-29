# P2 书面推导题评分细则（WRITEUP_RUBRIC）

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 GRPO = Group Relative Policy Optimization，组相对策略优化；Dr. GRPO = 无偏 GRPO 变体，去掉组内 std 归一化与逐序列长度归一化；RFT = Rejection Fine-Tuning，拒绝采样微调；MaxRL = Maximum Likelihood Reinforcement Learning，最大似然强化学习；GSPO = Group Sequence Policy Optimization，组序列策略优化；PPO = Proximal Policy Optimization，近端策略优化；IS = Importance Sampling，重要性采样）。
> 题面见 [`QUESTIONS.md`](QUESTIONS.md)。本文件只用于**写完答案之后**自评或互评：先闭卷完成 `workspace/projects/p2_post_training_tiny/questions_my.md`，再逐题对照要点打分。

## 总则

- 满分 15 分：Q1 10 分、Q2 10 分、Q3 10 分、Q4 10 分、Q5 15 分（其中 (a) 5、(b) 5、(c) 5）。若按百分制换算：得分 ÷ 15 × 100。
- 每题用 0–3 的**档位分**（见每题细则），再映射到题目分值；建议合格线：**总分 ≥ 10/15 且没有任何一题 0 分**；≥ 13/15 为“可上白板面试”水平。
- 评分看**推导链条**而不只是最终公式：关键恒等式有没有写、符号/因子对不对、数值代入是否自洽、边界情况与局限有没有讨论。只背结论不推过程最多 1 档。
- 允许记号差异（例如把 $\theta$ 写成 logit、把 $\mathbb{E}$ 写成 $\sum_a \pi(a)$），只要等价即可。
- 闭卷诚信：在 `questions_my.md` 顶部注明是否闭卷、是否关闭自动补全、是否中途查阅参考；查阅后补写的内容如实记录。自评时对“看过参考后写对”的推导建议降一档记分，再参考补写部分单独标记。
- 不要求与本文措辞一致；数值例子只要正确即可。

## 档位定义（每题通用）

| 档位 | 含义 | 判定要点 |
| --- | --- | --- |
| 0 | 未作答或核心概念错误 | 没有有效推导；或公式方向/定义根本错误（如把 baseline 写成会改变期望） |
| 1 | 只写出定义/结论，推导缺失或关键步骤错误 | 知道要算什么，但方差/期望推导不成立，或只背公式；子问题大多缺答 |
| 2 | 主体正确，但有 1 处关键缺口或小错误 | 主要公式与推导成立，漏掉 $(G-1)/G$、边界/局限之一，或某一小问不完整、比较临界点算错 |
| 3 | 完整正确、推导自洽、边界与局限清楚 | 所有子问都有推导；符号、因子、数值例子正确；能指出适用条件与常见误区 |

---

## Q1 策略梯度估计的方差与 baseline（10 分）

### 答案要点

1. **得分函数与无 baseline 估计**（2 分）：
   - $p=\sigma(\theta)$，$\nabla_\theta\log\pi_\theta(1)=1-p$，$\nabla_\theta\log\pi_\theta(0)=-p$；$\nabla_\theta p=p(1-p)$。
   - $g(1)=1-p$，$g(0)=0$；$\mathbb{E}[g]=p(1-p)=\nabla_\theta p$；$\mathbb{E}[g^2]=p(1-p)^2$；$\mathrm{Var}[g]=p(1-p)^2-p^2(1-p)^2=p(1-p)^3$。
2. **常数 baseline**（4 分）：
   - $\mathbb{E}[g_b]=\mathbb{E}[R\nabla\log\pi]-b\,\mathbb{E}[\nabla\log\pi]=p(1-p)$，因为 $\mathbb{E}[\nabla\log\pi]=0$。
   - $\mathbb{E}[g_b^2]=p(1-b)^2(1-p)^2+(1-p)b^2p^2=p(1-p)\big[(1-b)^2(1-p)+b^2p\big]$。
   - $\mathrm{Var}[g_b]=p(1-p)\big[(1-b)^2(1-p)+b^2p-p(1-p)\big]=p(1-p)\,(b-(1-p))^2$（括号化简为 $b^2-2b(1-p)+(1-p)^2$）。
   - 最优 $b^\*=1-p$ 时方差为 0（两种动作给出相同的 $g_b=p(1-p)$）。
   - $b=0$：$\mathrm{Var}=p(1-p)^3$；$b=p=\mathbb{E}[R]$：$\mathrm{Var}=p(1-p)(2p-1)^2$。
   - 比较：$b=p$ 比 $b=0$ 方差小当且仅当 $(2p-1)^2<(1-p)^2$，即 $p<2/3$（$p<1/2$ 时自动成立）；$p=2/3$ 相等；$p>2/3$ 时 $b=p$ 反而更大。
   - 注意区分：$b^\*=1-p$ 是使方差为 0 的最优常数，不是 $\mathbb{E}[R]=p$；$b=p$ 只是“奖励期望”这个常用 baseline，并非本题最优点。
3. **组均值 baseline**（4 分）：
   - $A_i=r_i-\bar r$，$\bar r=\frac1G\sum_j r_j$。
   - $\mathbb{E}[A_i\nabla\log\pi(a_i)]=\frac{G-1}{G}\mathbb{E}[r_i\nabla\log\pi(a_i)]-\frac1G\sum_{j\ne i}\mathbb{E}[r_j]\underbrace{\mathbb{E}[\nabla\log\pi(a_i)]}_{=0}=\frac{G-1}{G}\nabla_\theta p$。
   - $(G-1)/G$ 来自 $r_i$ 自己也出现在 $\bar r$ 中（自己减掉自己 $1/G$）；$G\to\infty$ 趋于 1，$G=1$ 时 $A_i=0$、梯度为 0。
   - 留一均值 $\bar r_{-i}$ 与 $a_i$ 独立，$\mathbb{E}[(r_i-\bar r_{-i})\nabla\log\pi(a_i)]=\nabla_\theta p$，精确无偏；代价是每条样本要用不同 baseline（工程上多一次求和/除法即可）。

### 评分细则

| 档位 | 表现 |
| --- | --- |
| 0 | 得分函数写错；或认为加 baseline 会改变期望 |
| 1 | 能算出 $g(1)=1-p,g(0)=0$ 与 $\mathbb{E}[g]$，但 $\mathrm{Var}[g]$ 或 $b$ 的方差推导错误/缺失；第 3 问无思路 |
| 2 | 前两问基本正确，但把 $b^\*$ 写成 $p$、比较临界点漏/错，或第 3 问漏掉 $(G-1)/G$ 的来源/留一均值 |
| 3 | 三问推导完整，方差配方正确，$b^\*=1-p$ 与 $b=p$ 区分清楚，临界点 $p=2/3$ 正确，解释 $(G-1)/G$ 工作方式与 $G=1$ 退化 |

常见失分：$\mathbb{E}[g^2]$ 误写成 $p(1-p)$（忘了平方）；把 $b^\*$ 当成 $p$；把“$b=p$ 总是降方差”当定理；第 3 问忘记 $r_i$ 也在 $\bar r$ 中。

---

## Q2 为什么用组均值 / 组标准差归一化（10 分）

### 答案要点

1. **组均值 baseline 的作用**（2 分）：
   - 由 Q1：组均值 baseline 给 $\frac{G-1}{G}\nabla p$（近似无偏，$G$ 大时偏差可忽略；留一均值精确无偏），目的不是改方向而是降方差；无 baseline 时 $R\cdot\nabla\log\pi$ 只有正样本被鼓励，负样本梯度为 0；减去均值后正确样本优势为正、错误样本优势为负。
   - 组均值 $\bar r$ 是 $p_x$ 的 $G$ 样本估计，其方差 $p_x(1-p_x)/G$，$G$ 越大 baseline 越准、$(G-1)/G$ 越接近 1；$G$ 太大采样成本线性增长。
2. **三种归一化对 $\nabla p_x$ 的系数**（4 分）：二元奖励、忽略 $\varepsilon$ 与组内估计噪声：
   - 关键恒等式 $\mathbb{E}[(r_i-p_x)\nabla_\theta\log\pi_\theta(a_i)]=\nabla_\theta p_x$，且 $\nabla_\theta p_x=p_x(1-p_x)\,\nabla_\theta\log p_x$。
   - Dr. GRPO（只减均值）：$A_i=r_i-\bar r\approx r_i-p_x$，$\mathbb{E}[A_i\nabla\log\pi]\approx\nabla p_x$，$f(p_x)=1$，梯度模长 $p_x(1-p_x)$。
   - 标准 GRPO（除 $\widehat{\mathrm{std}}$）：$\widehat{\mathrm{std}}\approx\sqrt{p_x(1-p_x)}$，$\mathbb{E}[A_i\nabla\log\pi]\approx\frac{1}{\sqrt{p_x(1-p_x)}}\nabla p_x$，$f(p_x)=1/\sqrt{p_x(1-p_x)}$，梯度模长 $\sqrt{p_x(1-p_x)}$（最大在 $p_x=0.5$）。
   - MaxRL（除均值）：$\mathbb{E}[A_i\nabla\log\pi]\approx\frac{1}{p_x}\nabla p_x=\nabla\log p_x$，$f(p_x)=1/p_x$，梯度模长 $1-p_x$。
   - 用同一组样本时每种都再乘 $(G-1)/G$ 因子；这里讨论的是相对 $\nabla p_x$ 的权重 $f(p_x)$。
3. **仿射不变性**（2 分）：
   - $r\mapsto\alpha r$（$\alpha>0$）：$\operatorname{mean}$ 与 $\operatorname{std}$ 同乘 $\alpha$，标准 GRPO 的 $A_i$ 不变（奖励尺度被消掉，与 lr 解耦；$\varepsilon$ 相对奖励尺度的影响需注意，奖励很小时 eps 会改变结果）。
   - 只减均值：$A_i\mapsto\alpha A_i$，梯度整体乘 $\alpha$，等价于改了有效学习率；不同量纲/不同 prompt 的奖励尺度会直接变成步长差异。
   - 这说明“除以 std”让不同难度/尺度的 prompt 的梯度处在可比的量纲上，但也引入了 $f(p_x)=1/\sqrt{p_x(1-p_x)}$ 的难度依赖。
4. **数值与退化组**（2 分）：
   - $\varepsilon$ 防止除零/爆炸并限制最大权重（MaxRL 的权重上界约 $1/\varepsilon$）；$\varepsilon$ 太小 float32 下易溢出/产生 NaN，太大偏向均匀。
   - 全对、全错、$G=1$ 组：组内 std = 0；按约定 `std <= 1e-12` 时 $A_i$ 精确置 0（`grpo_advantages` / `group_normalized_advantages` 行为；$G=1$ 时 $r_i-\bar r=0$ 也自然为 0）。这些组没有组内对比信号，保留非零值只会放大噪声。
   - MaxRL 的全 0 奖励组（若可能）：$\bar r=0$，除均值会 0/0 或爆炸；约定 $|\text{mean}|\le 10^{-12}$ 时返回全 0；本任务的格式奖励使合法数字串至少 0.1，全 0 组主要出现在纯二元 rewards 场景。

### 评分细则

| 档位 | 表现 |
| --- | --- |
| 0 | 认为减均值/除 std 会改变期望；或把 GRPO 的优势写成原始奖励 |
| 1 | 能写公式与“减均值降方差”现象，但推不出三种 $f(p_x)$，或把 std 的作用说成“归一化到均值 0 方差 1 就无偏” |
| 2 | $f(p_x)$ 表基本正确但漏 $(G-1)/G$、仿射不变性只写了一半、或退化工全 0/$\varepsilon$ 讨论不完整 |
| 3 | 完整推出 $1$、$1/\sqrt{p_x(1-p_x)}$、$1/p_x$ 及各自梯度模长；解释 baseline 方差随 $G$ 的变化；说清仿射不变性、$\varepsilon$ 与三类退化组 |

常见失分：把 std 归一化当成“对所有 prompt 权重相同”（实际上 $f(p)$ 在 $p\to0,1$ 很大）；漏掉梯度模长与 $f(p)$ 的区别；认为组均值 baseline 精确无偏（忘了 $(G-1)/G$）；说 MaxRL 全 0 组会得到 NaN 而不提保护。

---

## Q3 Dr. GRPO：长度偏差、std 偏差与两种 loss 归一化（10 分）

### 答案要点

1. **梯度权重**（3 分）：
   - $\partial L_{\text{seq}}/\partial\ell_{i,t}=1/(B L_i)$（$t\le L_i$）；$\partial L_{\text{const}}/\partial\ell_{i,t}=1/C$。
   - 例子 $B=2,T=4,L_1=1,L_2=4,C=8$：序列归一化权重：序列 1 的唯一 token 为 $1/(2\cdot1)=0.5$，序列 2 每个 token 为 $1/(2\cdot4)=0.125$（相差 4 倍）；常数归一化所有有效 token 均为 $1/8=0.125$。
   - 序列归一化下短序列 token 权重更大：同样一条正确回答，若更短，其 token 获得更大梯度；这会把“回答变短/变长”混入目标（长度偏差），且每个 token 的权重依赖 $L_i$，对固定 token 级目标不是无偏的。
2. **Dr. GRPO 与常数归一化**（3 分）：
   - $A_i=r_i-\bar r$（不减 std），常数归一化；二元奖励下对每个 prompt 的期望梯度 $\mathbb{E}[A_i\nabla\log\pi]=\frac{G-1}{G}\nabla p$（$f(p)=1$ 与难度无关）。
   - 标准 GRPO 的 $f_{\text{std}}(p)=1/\sqrt{p(1-p)}$ 在 $p\to0$ 或 $p\to1$ 时趋于无穷（把很容易/很难的组的 $\nabla p$ 系数放大，等价于按难度改变步长），而 Dr. GRPO 的常数权重消除这种难度依赖。
   - 同时常数归一化去掉 $1/L_i$ 权重，消除长度偏差；两项合起来是 Dr. GRPO 的“无偏修正”（教学简化：仍保留 $(G-1)/G$ 的有限样本因子）。
3. **两种归一化的优缺点**（2 分）：
   - 序列归一化：每条回答权重相等（总权重 $1/B$），适合“每条回答同样重要”的目标；对每 token 平均 log-likelihood 的无偏估计；缺点是 token 权重 $1/(B L_i)$ 依赖长度、短回答 token 被放大、长回答被稀释；长度变化时目标含义漂移。
   - 常数归一化：所有有效 token 权重相同 $1/C$，无逐响应长度偏差，对应 token 总和（未平均的序列 log-likelihood）目标；缺点是长回答贡献更多 token/更大总梯度与方差，且每条回答权重不同；$C$ 固定使梯度尺度不随 batch 实际长度波动（但会影响有效 lr）。
   - 两者都需 mask 掉 padding；$C$ 常用 $B\cdot T_{\max}$（或历史平均 token 数）。
4. **在 `add2p1` 的退化**（2 分）：
   - 固定 $L_i=L=3$ 时，$L_{\text{seq}}=\frac{1}{B}\sum_i\frac13\sum_t\ell_{i,t}=\frac{1}{3B}\sum_{i,t}\ell_{i,t}$；$L_{\text{const}}$ 取 $C=3B$（即 `B*T`，$T=3$）时完全相同；取其他 $C$ 只差常数因子（等价于改 lr）。
   - 因此 demo 里 `grpo_constant`（std + 常数）与 `drgrpo`（无 std + 常数）的差别主要来自**是否除 std**（以及有效步长、KL 等），不来自长度归一化；要观察长度偏差必须换变长任务或构造变长 mask（`rl_variants.py --check` 的 `length normalization` 测试在合成张量上验证了两者差异）。

### 评分细则

| 档位 | 表现 |
| --- | --- |
| 0 | 分不清两种归一化；或认为两者对所有长度都等价 |
| 1 | 能写梯度权重，但例子算错；或只复述“Dr. GRPO 去掉两个偏差”而无 $f(p)$ 推导 |
| 2 | 梯度权重与例子正确、Dr. GRPO 理由基本对，但优缺点只写一两条、或没说清固定长度下等价条件 $C=3B$ |
| 3 | 权重公式与数值例子正确；能从 $f(p)$ 与 $1/L_i$ 两条线解释偏差；优缺点均衡（各 2 条）；正确指出 add2p1 上长度项退化、差异主要来自 std |

常见失分：把序列归一化当成“每个 token 权重更大所以更公平”；例子中常数归一化仍用 $1/(B L_i)$；漏掉固定长度下 $C=BL$ 的等价条件。

---

## Q4 RFT 对比 GRPO / Dr. GRPO（10 分）

### 答案要点

1. **RFT 的梯度**（3 分）：
   - 单条 rollout（按 token 求和写成序列 log-prob）：$\nabla_\theta L_{\text{RFT}}$ 的随机估计为 $-r\,\nabla_\theta\log\pi_\theta(y\mid x)$（下降方向）；奖励 $r=1$ 才非零，$r=0$ 时梯度精确为 0（没有负优势）。
   - $\mathbb{E}_{y\sim\pi_\theta}[r\nabla_\theta\log\pi_\theta(y\mid x)]=\sum_y \pi_\theta(y)\,r(y)\,\frac{\nabla_\theta\pi_\theta(y)}{\pi_\theta(y)}=\sum_y r(y)\nabla_\theta\pi_\theta(y)=\nabla_\theta\mathbb{E}[r]=\nabla_\theta p$；RFT 的期望方向就是 $\nabla_\theta p$（最大化正确率；也可以写成 $p\,\nabla_\theta\log p$），没有 $(G-1)/G$ 因子，也没有 baseline。
   - 与 Q1 组均值 baseline 对比：组均值给 $\frac{G-1}{G}\nabla p$（同方向、差一个有限样本因子）。
2. **方差比较**（3 分）：
   - 由 Q1：$\mathrm{Var}[g_{\text{RFT}}]=\mathrm{Var}[r\nabla\log\pi]=p(1-p)^3$。
   - 用理想常数 baseline $b=p$：$\mathrm{Var}[g_b]=p(1-p)(2p-1)^2$。
   - 比较 $(1-p)^2$ 与 $(2p-1)^2$：$(2p-1)^2-(1-p)^2=(3p-2)(p)$；$p>2/3$ 时 RFT 方差更小，$p<2/3$ 时减均值 baseline 方差更小，$p=2/3$ 相等（$p=0$ 都退化）。
   - 解释：$p$ 小（多数样本错误）时减均值 baseline 让错误样本也贡献负梯度信号，方差更低；$p$ 大（多数已正确）时 baseline 引入的“减去均值”噪声反而大，RFT 只保留正样本更稳。因此“RFT 方差总是更小”不成立；另注意本题最优常数 baseline $b^\*=1-p$ 方差为 0，两者都不是最优。
3. **算力、低效情形与局限**（2 分）：
   - 省算力：先按奖励过滤，只对保留的正确 rollout 做前向/反向/损失；常数 $C$ 固定，实现可丢弃错误序列（本项目 `rft_loss` 用 mask 乘 0，语义一致）。
   - 低效/高方差情形：$p$ 很小（通过率低）时保留样本少甚至 0 条（零梯度），有效样本量 $\approx Gp$，浪费大量采样；$p$ 很大时几乎全留，退化为对自身采样的 SFT（没有相对信号）；$G$ 太小过滤波动大。全错组零梯度不是错误而是无信号。
   - 无负优势的局限：不能显式压低错误回答的概率（只能靠 log-softmax 归一化间接压低）；缺少相对排名信号；容易在正样本上过拟合/模式坍缩；需要配合采样多样性。
4. **与 Dr. GRPO 的关系与选型**（2 分）：
   - 二元奖励、单步 bandit 下，Dr. GRPO（组均值 + 常数归一化）期望梯度 $\frac{G-1}{G}\nabla p$ 与 RFT 的 $\nabla p$ 同方向（差正因子），都把“提高正确率”作为目标。
   - RFT 缺少 GRPO 的 KL 惩罚、old-policy ratio/clip、组内负优势；实现更简单、无需 KL reference 与 ratio。
   - 场景：SFT 已有非平凡通过率、verifier 干净、想降低实现复杂度/过滤省算力 → RFT（也与 R1“拒绝采样 → 再 SFT”一致）；需要通过率很低、要从失败样本学习、需要在线相对比较与 KL 约束 → GRPO/Dr. GRPO。
   - 本项目 demo 实测（seed=0，60 updates）：`rft` val_em 0.915（+0.130）、reward 0.968（+0.159）；`grpo_constant` 0.910（+0.125）/+0.139；`drgrpo` 0.900（+0.115）/+0.138；合成表里 RFT 保留 4/12。只能说明该短跑里 RFT 不差，不能得出 RFT 普遍优于 GRPO（单 seed、30–60 步、无 lr 扫描）。

### 评分细则

| 档位 | 表现 |
| --- | --- |
| 0 | 认为 RFT 需要 baseline 或负优势；或把 RFT 梯度写成对错误样本也更新 |
| 1 | 能写 RFT 目标与“只留正确样本”，但 $\mathbb{E}[r\nabla\log\pi]=\nabla p$ 推不出；或方差比较错误 |
| 2 | 梯度与方差基本正确，但漏 $(G-1)/G$ 对比、低效/局限只写一条、或没联系 Dr. GRPO |
| 3 | 完整推导期望梯度；正确得出 $p>2/3$ 临界点与“不是总更小”的结论；说清过滤省算力与 $p$ 小/大时的失效；对比 Dr. GRPO 与选型，并对 demo 结果加了单 seed 限定 |

常见失分：把 RFT 的方差算成 $p(1-p)$；认为 $b=p$ 是最优 baseline（应为 $1-p$）；说“RFT 总比 GRPO 方差小”；忽略 RFT 没有 KL/clip。

---

## Q5 off-policy：token-level IS、GSPO 与 MaxRL（15 分）

### (a) token-level IS 与 clip（5 分）

**答案要点**：

1. **序列 IS vs token IS**（2 分）：
   - 序列级 IS 目标：$\mathbb{E}_{y\sim\pi_{\text{old}}}\!\left[\frac{\pi_\theta(y\mid x)}{\pi_{\text{old}}(y\mid x)}\,A\,\nabla_\theta\log\pi_\theta(y\mid x)\right]$，比率 $R=\prod_{t=1}^L r_t=\exp(\sum_t d_t)$；无偏但方差随 $L$ 可指数增长（乘积权重可爆炸/消失）。
   - token-level 负替代损失 $\ell_t=-A_i r_t$，$r_t=e^{d_t}$；它用逐 token 比率代替序列乘积，方差较低（clip 后每个 $r_t$ 有界），但**有偏**：只有在 $\pi_\theta=\pi_{\text{old}}$（第一次更新）时与 on-policy 等价；更新后前缀由 $\pi_\theta$ 而非 $\pi_{\text{old}}$ 生成，$\mathbb{E}[r_t]$ 不再等于 1，多个 token 的比率不能“望远镜”成序列比率，相当于优化一个“单步交换策略”的替代目标，偏差随 inner 步数增大。
2. **裁剪的梯度区间与数值**（2 分）：
   - $A_i>0$：梯度非零当 $r_t<1+\varepsilon_{\text{high}}$（$r$ 在边界以内时 $\min(rA,\text{clip}\cdot A)=rA$；$r>1+\varepsilon_{\text{high}}$ 时被截成常数 $(1+\varepsilon_{\text{high}})A$，梯度 0）。$r<1-\varepsilon_{\text{low}}$ 时 $\min$ 仍取 $rA$（较小），梯度保留（方向对但幅度小，悲观界不额外裁剪）。
   - $A_i<0$：梯度非零当 $r_t>1-\varepsilon_{\text{low}}$（$r$ 大于下界时 $rA<\text{clip}(r)A$，取 $rA$）；$r\le1-\varepsilon_{\text{low}}$ 时取常数 $(1-\varepsilon_{\text{low}})A$，梯度 0；$r>1+\varepsilon_{\text{high}}$ 时仍取 $rA$，梯度保留（坏方向的放大不被裁剪）。
   - 数值 $\varepsilon=0.2,r=1.3$：$A=1$ 时损失 $-1.2$、梯度截断；$A=-1$ 时损失 $+1.3$、梯度未截断。$r=0.5$：$A=1$ 损失 $-0.5$ 未截；$A=-1$ 损失 $+0.8$ 截断（与 `rl_variants.py --check` 对照）。
3. **clip fraction**（1 分）：
   - 定义：比率落在 $[1-\varepsilon_{\text{low}},1+\varepsilon_{\text{high}}]$ 之外的 token 比例（手算/日志统计，`meta["clip_fraction"]` 对 token-level 与 GSPO 都这样统计）。
   - 与“梯度实际被截断比例”的区别：后者还要看 $A$ 的符号（$A>0$ 只有 $r>1+\varepsilon_{\text{high}}$ 才截，$A<0$ 只有 $r<1-\varepsilon_{\text{low}}$ 才截），是前者的子集。
   - inner 步数越多，策略离 $\pi_{\text{old}}$ 越远，比率分布越宽 → clip fraction 上升、token-level 偏差增大；clip 是启发式偏差-方差权衡，不是无偏校正。demo 中 inner=2、30 rollout，token clip 的 clip_fr = 0.024。

### (b) GSPO 序列级比率与 clip（5 分）

**答案要点**：

1. **几何平均比率与数值**（2 分）：
   - GSPO 用长度归一化的序列比率 $R_i=\exp\!\big(\frac1{L_i}\sum_t d_{i,t}\big)=(\prod_t r_{i,t})^{1/L_i}$，即 token 比率的几何平均；普通序列 IS 是乘积 $\prod_t r_{i,t}=\exp(\sum_t d_{i,t})$，几何平均把指数中的和除以 $L$，避免随长度指数爆炸，$R_i$ 的量级保持 $O(1)$。
   - token 损失：同一序列每个 token 都取 $\ell_{i,t}=-\min(R_i A_i,\operatorname{clip}(R_i,1-\varepsilon_{\text{low}},1+\varepsilon_{\text{high}})A_i)$（包括被 mask 的 padding 位置在逐 token 输出中数值相同，聚合时再由 mask 乘 0）。
   - 数值：$L=3$、$r_t=2$、$A=1$、$\varepsilon=0.2$：$R_i=2$（乘积为 8，但几何平均为 $8^{1/3}=2$）；clip 上界 1.2 → 损失 $-1.2$（每 token）。$A=-1$：$\min(-2,-1.2)=-2$ → 损失 $+2$（未截断，因为坏方向比率大）。
   - 先平均 $d_t$ 再 $\exp$ 避免先乘出 $e^{100}$ 溢出；正负大 $d_t$ 抵消（±100 平均 0 → $R=1$）；mask 的 padding token 不进入平均（分母按 1 下限保护）。
2. **梯度耦合**（1.5 分）：
   - 对未裁剪的 token 损失 $-R_i A_i$，$\partial R_i/\partial\log\pi_\theta(y_{t'})=R_i/L_i$（对序列内每个 $t'$），故 $\partial\ell_{i,t}/\partial\log\pi_\theta(y_{t'})=-A_i R_i/L_i$（对所有 $t,t'$ 相同；被裁剪时为 0）。
   - 共享比率把每个 token 的 log-prob 通过 $R_i$ 影响整条序列的损失，并乘上 $1/L_i$ 因子：相当于对序列级权重做隐式长度归一化（每条序列的有效梯度被 $1/L$ 缩放）。
3. **方差、紧 clip 阈值与代价**（1.5 分）：
   - $\log R_i=\frac1L\sum d_t$ 是 token log-ratio 的平均，方差约为 token 级方差的 $1/L$（远小于乘积的指数增长）；$R_i$ 介于最小与最大 token 比率之间，集中在 1 附近，因此可用很紧的 clip 阈值。CS336 A5 handout 实验默认 `offpolicy_gspo` cliprange = 3e-4，而 `offpolicy_clip` = 0.2（[`../../SOURCES.md`](../../SOURCES.md) §5）；本项目 demo 为可比性对 GSPO 用 0.2，属于教学取舍，不是 handout 默认值。
   - 代价/偏差：几何平均不是精确的序列 IS 权重（有偏；由 Jensen 几何平均 ≤ 算术平均，权重不等同真实似然比）；clip 序列级会同时影响整条序列；$1/L$ 隐式改变长度权重；需要正确处理 padding mask；极端 log-ratio 时仍需平均后再 exp。demo 中 `gspo` clip_fr 0.028、val_em 0.865（+0.080）、reward +0.094（单 seed）。

### (c) MaxRL 按难度重加权（5 分）

**答案要点**：

1. **期望梯度 = $\nabla\log p_\theta$**（2 分）：
   - $A_i=(r_i-\bar r)/(\bar r+\varepsilon)\approx(r_i-p_x)/p_x$；$\mathbb{E}[A_i\nabla\log\pi]=\frac1{p_x}\mathbb{E}[(r_i-p_x)\nabla\log\pi]=\frac1{p_x}\nabla p_x=\nabla\log p_x$。
   - 用同组均值时有 $\frac{G-1}{G}$ 因子：替代目标的期望梯度 $\approx\frac{G-1}{G}\nabla\log p_\theta(x)$，即对 prompt 成功概率做最大似然（提高“解出这道题”的概率）；$\log p_\theta(x)$ 对 $p_x$ 的梯度正是 $\nabla p_x/p_x$。
2. **难度重加权对比**（2 分）：
   - $f(p)$：Dr. GRPO $=1$；GRPO std $=1/\sqrt{p(1-p)}$；MaxRL $=1/p$。
   - 相对 $\nabla p$：MaxRL 对难 prompt（$p$ 小）的权重是 Dr. GRPO 的 $1/p$（例如 $p=0.1$ 放大 10 倍，$p=0.9$ 仅 1.11 倍）；相对标准 GRPO 是 $\frac{1/p}{1/\sqrt{p(1-p)}}=\sqrt{\frac{1-p}{p}}$（$p=0.1$ 约 3 倍，$p=0.9$ 约 1/3）。梯度模长 $1-p$ 在难 prompt 大、易 prompt 小，与 Dr. GRPO 的 $p(1-p)$ 和 std 的 $\sqrt{p(1-p)}$ 形状不同；MaxRL 显著更看重低通过率题。
   - 风险：$p\to0$ 时 $1/p$ 爆炸，放大噪声和方差（小 $G$ 时 $\bar r$ 估计噪声经除法放大）；$\varepsilon$ 防止除零并把最大权重限制在约 $1/(\bar r+\varepsilon)$。
3. **本项目退化组与 demo 解读**（1 分）：
   - 规则奖励 $1.0\cdot\text{exact}+0.1\cdot\text{digits}$：在合法数字输出下最差组均值为 0.1（全错但格式对），所以 MaxRL 的均值至少约 0.1，$\varepsilon=10^{-8}$ 可忽略；若奖励全 0（纯二元且全错组），$\bar r=0$，约定 $|\bar r|\le10^{-12}$ 时返回全 0 优势（`group_normalized_advantages` 的退化组处理），避免 NaN/爆炸。
   - demo 实测（seed=0，60 updates，batch_prompts 16，G=8，KL β=0.01）：`maxrl` val_em 0.890（+0.105）、reward 0.931（+0.121），低于 `grpo_constant`（0.910 / +0.139）、`drgrpo`（0.900 / +0.138）、`rft`（0.915 / +0.159）。可能原因：短跑 60 步、学习率未按方法重调、难 prompt 权重放大噪声/方差、单 seed、每步仅 16 prompts × 8；要下结论需多种子、更长训练、lr 扫描、更大采样与验证集。

### 评分细则（Q5）

| 档位 | 表现 |
| --- | --- |
| 0 | 认为 token-level IS 无偏；或 clip 方向完全写反；或把 GSPO 比率当普通乘积；或 MaxRL 写成除 std |
| 1 | 能写出公式但推不出梯度区间/几何平均数值/$\nabla\log p$；偏差-方差权衡与 demo 局限性缺失 |
| 2 | 三部分主体正确，但 (a) 或 (b) 有一处区间/符号错误，(c) 漏 $\varepsilon$ 风险或把 handout 3e-4 与 demo 0.2 混为一谈 |
| 3 | (a) 推导+区间+数值+clip fraction 区别完整；(b) 几何平均/梯度 $1/L$ 耦合/方差与紧阈值/偏差与 mask 稳定处理完整；(c) $\nabla\log p$ 推导、$f(p)$ 对比、$\varepsilon$/退化组、demo 单 seed 局限齐全 |

常见失分：把 $r>1+\varepsilon$ 时 $A=-1$ 也当成被裁剪（实际未截）；认为 token-level IS 是“无偏但高方差”（恰好相反：低方差但非精确 IS）；忘记 GSPO 几何平均要先平均 log-ratio；误把 handout 的 GSPO cliprange 3e-4 说成本项目 demo 的 0.2 默认；MaxRL 归一化写成除以 std；漏掉 $(G-1)/G$ 或 $\varepsilon$。

---

## 自评记录表（写到 `questions_my.md` 末尾）

| 题 | 满分 | 我的得分（0–3 档） | 折算分 | 失分点 / 待补 | 是否闭卷完成 |
| --- | --- | --- | --- | --- | --- |
| Q1 方差与 baseline | 10 |  |  |  |  |
| Q2 组均值/std 归一化 | 10 |  |  |  |  |
| Q3 Dr. GRPO 长度/std 偏差 | 10 |  |  |  |  |
| Q4 RFT vs GRPO | 10 |  |  |  |  |
| Q5 off-policy IS/clip + GSPO + MaxRL | 15 |  |  |  |  |
| 合计 | 15 分制 | — |  | 合格线 ≥ 10/15 且无 0 分；≥ 13/15 为白板面试水平 |  |

- 折算：每题得分 = 档位分 ÷ 3 × 题目满分；总分 = 5 题折算分之和（满分 15）。
- 补写流程：标出失分点 → 回到 `QUESTIONS.md` 对应提示重推 → 对照 `losses.py` / `rl_variants.py` 与 [`KNOWLEDGE.md`](KNOWLEDGE.md) §5.8 → 把修正后的推导补进 `questions_my.md`（保留第一次闭卷版本便于对照）。

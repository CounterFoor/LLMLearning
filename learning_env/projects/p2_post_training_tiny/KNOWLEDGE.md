# P2 知识详解 · 小模型后训练：SFT → DPO → GRPO / 规则奖励

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 SFT = Supervised Fine-Tuning，监督微调；DPO = Direct Preference Optimization，直接偏好优化；GRPO = Group Relative Policy Optimization，组相对策略优化；PPO = Proximal Policy Optimization，近端策略优化；RLVR = Reinforcement Learning with Verifiable Rewards，可验证奖励强化学习；KL = Kullback-Leibler divergence，KL 散度）。
> 前置阅读：[Month 04 知识详解](../../scaffold/month_04_post_training/KNOWLEDGE.md)（DPO 四步推导、PPO/GRPO、RLVR、DAPO/Dr. GRPO 的公式来源）。
> 配套：[`TASK.md`](TASK.md)（任务卡与分关）、[`README.md`](README.md)（快速开始、命令与本机实测）。

> 记号约定：$\pi$ 指当前策略 $\pi_\theta$（这里是 `TinyLM`）；$\pi_{\text{ref}}$ 指冻结的参考策略（本项目固定为 SFT checkpoint 的副本）；$\pi_{\text{old}}$ 指 GRPO 里采样那一瞬间的旧策略；$\beta$ 在 DPO 里是温度系数、在 GRPO 里是 KL 系数——本项目命令行都叫 `--beta`，读日志时要看阶段区分。

## 0. 知识地图

| 阶段 | 目标函数（最小化） | 数据从哪来 | 需要几个模型 | 是否在线采样 | 本项目主指标 | 典型风险 |
| --- | --- | --- | --- | --- | --- | --- |
| SFT | completion 上的 next-token CE | 固定 `(prompt, 正确答案)` 对 | 1（policy） | 否 | val exact-match、val CE | 只会模仿，不会利用“错误答案差一点”的偏好信号 |
| DPO | $-\log\sigma(\beta\cdot\text{margin})$ | 固定 `(prompt, chosen, rejected)` 偏好对 | 2（policy + 冻结 reference） | 否 | val 偏好准确率、val margin | reference 未冻结 / 用错；偏好数据分布固定；β 过大或过小 |
| PPO | $-\min(\text{ratio}\,A,\ \text{clip}(\text{ratio})\,A) + \beta\,\text{KL}$ | 在线采样 + 奖励（传统上还需 critic 与 RM（Reward Model，奖励模型）） | 4（policy、critic、RM、reference） | 是 | （本项目只实现 clip 损失供对照） | 四模型成本高、超参敏感、reward hacking |
| GRPO | 同上，但 $A$ 由同 prompt 组内均值/标准差给出 | 在线组采样 + 规则奖励（无需 RM/critic） | 2–3（policy + reference；无 critic、无 RM） | 是（每 prompt 采样 G 条） | sampled reward、val exact-match、KL | group 太小方差大；KL 过弱漂移；长度/难度偏差；reward hacking |

一句话主线：**SFT 先学会答案长什么样；DPO 用偏好对把“正确答案相对差一点的答案”的差距拉大；GRPO 不再依赖标注偏好对，而是让模型自己采样、用规则奖励挑出更好的回答并强化。**

GRPO 还有一组变体与 off-policy 扩展（§5.8）：Dr. GRPO 去掉 std 与逐序列长度归一化；RFT（Rejection Fine-Tuning，拒绝采样微调）只保留正确 rollout 做监督学习；MaxRL（Maximum Likelihood Reinforcement Learning，最大似然强化学习）除以组均值按难度重加权；off-policy 复用同一批 rollout 时用 token-level 重要性采样（IS，Importance Sampling）或 GSPO（Group Sequence Policy Optimization，组序列策略优化）的序列几何平均比率 + clip 校正分布偏移。

## 1. 任务、数据与 tiny 模型

### 1.1 `add2p1`：两位数加一位数（带进位）

- prompt 固定 6 个 token：`[BOS, a, b, PLUS, c, SEP]`，表示 `10a + b + c`；答案固定 3 个 token，是结果的百位、十位、个位（范围 `000`–`108`，不足三位补零）。
- 词表 13 个 token：数字 `0`–`9`、`BOS=10`、`SEP=11`、`PLUS=12`；模型没有任何“算术归纳偏置”，只能从数据里学进位与逐位映射。
- 全部 1000 题（`a, b, c ∈ 0..9`）用固定 seed 洗牌后切成四份互斥集合：`sft_train 400`、`sft_val 100`、`pref_train 300`、`pref_val 200`。四份不重叠，val 不参与训练。随机猜中 3 位答案的概率是 $1/1000 = 0.001$。
- 为什么不用“太容易”的任务（例如三位数反转、简单排序）：如果 SFT 几十步就把 val 刷到 100%，DPO 和 GRPO 就没有提升空间，也看不到 margin/reward 上升。`add2p1` 的进位让 SFT 在 400 步左右停在 ~0.85，刚好给 DPO/GRPO 留出可见的改进空间。
- 偏好对：`chosen` = 正确答案；`rejected` = 差 1 的答案（`result - 1`，若 `result == 0` 则 `result + 1`）。两者常常只差最后一位（有时带连续借位），是典型的“几乎正确”的负例。

### 1.2 `TinyLM`：一份模型，三种角色

`tiny_lm.py` 实现一个标准 decoder-only 因果 Transformer：token 嵌入 + 可学习位置嵌入（`block_size=16`）→ N 层 Pre-LN（Pre-Layer Normalization，前置层归一化）Block（显式因果掩码的 MHA（Multi-Head Attention，多头注意力）+ GELU（Gaussian Error Linear Unit，高斯误差线性单元）MLP（Multi-Layer Perceptron，多层感知机））→ `ln_f` → `lm_head`。线性层与嵌入用 `std=0.02` 正态初始化，全部 float32，只用常规 PyTorch 算子，可在 CPU / CUDA / MPS（Metal Performance Shaders，Apple 的 GPU 计算后端）上跑，不依赖 `torch.compile` 或 CUDA 专属 API。

| 预设 | d_model | n_layer | n_head | d_ff | 参数量 | 用途 |
| --- | --- | --- | --- | --- | --- | --- |
| `smoke` | 48 | 2 | 4 | 192 | 58,272 | 默认，CPU 数秒到十几秒一个阶段 |
| `mac` | 64 | 3 | 4 | 256 | 152,000 | Apple Silicon 48GB 上的稍大配置（内存远小于 1 GB） |

同一个模型权重在三个阶段扮演不同角色：

- SFT：被训练的策略，只做前向与反向；
- DPO：`policy` 可训练，`ref` 是 SFT checkpoint 的深拷贝并冻结（`requires_grad_(False)`、`eval()`）；
- GRPO：`policy` 可训练且可随机采样；`ref` 同样冻结，用于 KL 惩罚；另有每步采样时的“旧策略” $\pi_{\text{old}}$（不是第四个网络，而是更新前那次前向的 log-prob 快照）。

### 1.3 completion-only log-prob：本项目最容易写错的一行

只对答案 token 计算对数概率，prompt 的 6 个 token 不进入 loss，也不进入 DPO/GRPO 的 log-prob。设 prompt 长度 $P=6$、答案长度 $C=3$：

```text
full = [prompt(6), completion(3)]                       # (B, 9)
logits = model(full[:, :-1])[:, P-1:, :]                # (B, 3, 13)
```

解释：`model(full[:, :-1])` 在位置 $i$ 的输出预测 `full[i+1]`。答案第 0 个 token 在位置 $P$，由输入位置 $P-1$ 的输出预测；因此只取 `P-1` 之后的 $C$ 个位置，正好对应答案的 3 个 token。`completion_token_logprobs` 返回 `(B, C)`，`completion_logprobs` 沿 token 维求和得到 `(B,)`（序列级对数概率），`sft_loss` 则对全部 token 取平均。

### 1.4 贪心评估 vs 随机采样

- 评估 `val_em` 用贪心 argmax（`greedy_generate`），确定性、可复现。
- GRPO 训练每步要从策略采样 completion（`sample_completions`），实现用 Gumbel-max 技巧：给 logits 加上 $-\log(-\log u)$ 噪声后取 argmax，等价于按 `softmax(logits / temperature)` 采样。随机数在 CPU 上用固定 `torch.Generator` 生成再搬到模型设备，避免 MPS/CUDA 设备 generator 差异，同时不用 float64（MPS 不支持 float64）。

## 2. SFT：next-token CE 与冷启动

### 2.1 目标函数

只对答案 token 的平均交叉熵（CE，Cross-Entropy）：

$$
L_{\text{SFT}}(\theta)=-\frac{1}{B\cdot C}\sum_{i=1}^{B}\sum_{t=1}^{C}
\log \pi_\theta\!\left(y_{i,t}\mid x_i, y_{i,<t}\right)
$$

- 随机初始化时，模型对 13 个 token 的输出接近均匀分布，初始 loss ≈ $\ln 13 = 2.5649$；本机实测初始 val CE 2.564，与理论一致。
- `val_em`（exact-match）= 100 条验证题中，贪心生成的 3 位数字全部正确的比例；随机基线 $0.001$。
- CE 低不等于所有题都全对：如果第一位常对、偶尔最后一位错，CE 可以不高但 exact-match 明显低；反过来，CE 对概率校准敏感，exact-match 只看 argmax。两条曲线要一起看。

### 2.2 本机实测（smoke，seed=0，400 步，batch 32，lr 3e-3，AdamW + 梯度裁剪 1.0）

| 步数 | train loss（该步 batch） | val exact-match | val CE |
| --- | --- | --- | --- |
| 0 | n/a | 0.000 | 2.564 |
| 40 | 1.4802 | 0.100 | 1.460 |
| 120 | 0.9934 | 0.080 | 1.036 |
| 200 | 0.9007 | 0.160 | 0.957 |
| 280 | 0.4177 | 0.550 | 0.412 |
| 360 | 0.0851 | 0.850 | 0.162 |
| 400 | 0.1633 | **0.850** | **0.164** |

曲线在 240–360 步之间出现明显“相变”：模型先记住个位规律，再在某一阶段学会进位，val exact-match 从 0.16 跃升到 0.85，val CE 同步从 0.96 降到 0.16。稀疏的 400 条训练样本无法让 58K 参数模型把 100 条验证题全部答对，这个“没饱和”的状态正好留给 DPO 与 GRPO。

### 2.3 SFT 给后训练留下什么

- 一个“已经会一点加法”的策略：DPO 从它出发，初始 `policy_pref_acc = 0.950`（策略原始 log-prob 已更偏好正确答案而非差 1 答案），但相对 reference 的 margin 还是 0。
- 一个可采样的 GRPO 初始策略：贪心 val EM 0.785，随机采样（temperature=1.0）exact-match 0.709，sampled reward 0.809——离满分（1.1）有真实提升空间。
- 一个冻结 reference：DPO 用它计算 implicit reward 基线；GRPO 用它计算 KL 惩罚，防止策略为了刷奖励把语言/格式丢掉。
- 与前沿流程的对应：R1 用“少量冷启动 SFT”让模型具备基本可读性，再进入 RL；R1-Zero 则跳过冷启动直接在 base 上 RL。本项目默认流程是 SFT → DPO/GRPO 分支；也可以实验把 `--init` 指向未训练的随机模型或更短的 SFT checkpoint，观察 GRPO 对冷启动的依赖。

## 3. DPO：从 Bradley-Terry + KL 约束到可实现的 loss

### 3.1 四步推导（Month 04 的复习 + 代码落点）

**(1) Bradley-Terry（BT）偏好模型**：对同一 prompt $x$，chosen 答 $y_w$ 优于 rejected 答 $y_l$ 的概率由隐式奖励差决定：

$$
P(y_w \succ y_l \mid x) = \sigma\!\left(r(x,y_w) - r(x,y_l)\right),
\qquad \sigma(z)=\frac{1}{1+e^{-z}}
$$

**(2) 带 KL 约束的 RL 目标**：在最大化期望奖励的同时，不让策略离 reference $\pi_{\text{ref}}$ 太远：

$$
\max_{\pi}\ \mathbb{E}_{x,\ y\sim\pi(\cdot\mid x)}\left[r(x,y)\right]
-\beta\,\mathrm{KL}\!\left(\pi(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\right)
$$

（这里把 KL 写成了对每个 prompt 的分布差异；完整推导中对所有可能 completion 求和。）

**(3) 最优策略的闭式解与奖励反解**：上式的最优策略满足

$$
\pi^*(y\mid x)=\frac{1}{Z(x)}\,\pi_{\text{ref}}(y\mid x)\,
\exp\!\left(\frac{r(x,y)}{\beta}\right),
\qquad
Z(x)=\sum_{y}\pi_{\text{ref}}(y\mid x)\exp\!\left(\frac{r(x,y)}{\beta}\right)
$$

两边取对数并解出 $r$：

$$
r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)}+\beta\log Z(x)
$$

**(4) 代回 Bradley-Terry**：$Z(x)$ 只依赖 prompt，两项相减时抵消，偏好概率只剩策略与 reference 的 log-prob 比：

$$
P(y_w\succ y_l\mid x)=
\sigma\!\left(
\beta\left[
\log\frac{\pi(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}
-\log\frac{\pi(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}
\right]
\right)
$$

对固定偏好数据最大化对数似然，得到 DPO（Direct Preference Optimization，直接偏好优化）损失：

$$
L_{\text{DPO}}=-\mathbb{E}_{(x,y_w,y_l)}
\left[\log\sigma\!\left(\beta\cdot\text{margin}\right)\right],
\qquad
\text{margin}=
\left(\log\pi(y_w)-\log\pi(y_l)\right)
-\left(\log\pi_{\text{ref}}(y_w)-\log\pi_{\text{ref}}(y_l)\right)
$$

`losses.dpo_margin`、`losses.dpo_loss` 就是这两行的直接翻译；`losses.implicit_reward(logp, ref_logp, beta) = β (logp − ref_logp)` 则是 $\hat r(y)=\beta\log\frac{\pi(y)}{\pi_{\text{ref}}(y)}$，满足 $\text{margin}=(\hat r_w-\hat r_l)/\beta$。

### 3.2 margin 的三种读法与梯度

- **读法 1（相对偏好）**：margin > 0 表示“策略比 reference 更偏好 chosen 而不是 rejected”。初始化 policy == ref 时，每一项 log-prob 差完全抵消：margin = 0。
- **读法 2（隐式奖励）**：margin = $(\hat r_w-\hat r_l)/\beta$，DPO 在训练一个没有显式 reward head 的隐式奖励。
- **读法 3（数值稳定性）**：loss 用 `logsigmoid` 计算，避免先算 $\sigma$ 再取 log 的溢出；$-\log\sigma(\beta m)=\operatorname{softplus}(-\beta m)$。

对 margin 求导（`selfcheck.py` 里用解析式对照自动求导）：

$$
\frac{\partial L}{\partial\,\text{margin}}=-\beta\,\sigma(-\beta\cdot\text{margin})
$$

- margin = 0 时：loss = $\ln 2 \approx 0.6931$，梯度 $= -\beta/2$（batch 平均后再除以样本数）。
- margin → $+\infty$：梯度 → 0（已经分得很开，loss 饱和）；margin → $-\infty$：梯度 → $-\beta$（被错分时持续拉回）。
- 代码里 `policy` 的 log-prob 是 3 个答案 token 的**和**（`completion_logprobs`），不是平均；换 token 长度会改变 margin 的尺度，所以本项目答案固定 3 位。

### 3.3 为什么初始化时 loss = ln 2、偏好准确率 = 0.5，而 policy_pref_acc = 0.95

`train.py --stage dpo` 从 `sft_model.pt` 复制出 policy 与 ref 两份完全相同的权重：

- 对每个验证对，policy 与 ref 的 log-prob 相同 → margin = 0 → `loss = -log σ(0) = ln 2 = 0.6931`，`val_margin = 0.00`。
- `val_pref_acc` 定义为 margin > 0 的比例，并列（margin == 0）计 0.5 → 初始正好 **0.500**。
- `policy_pref_acc` 是更朴素的指标：策略自己的 $ \log\pi_w > \log\pi_l$ 的比例。SFT 已经让正确答案概率略高于差 1 的答案，所以初始已达 **0.950**。DPO 要提升的是“相对 reference 的 margin”，不是从零学会区分对错。
- 这两个指标必须分开看：只看 `policy_pref_acc` 会误以为 DPO 没什么可学；只看 margin 又会忽略策略本身的答案概率是否退化。

### 3.4 β 的作用

- β 小（如默认 0.1）：KL 约束弱，允许策略大幅偏离 reference，margin 增长快、梯度大；太激进可能把概率质量推到少数样本上、丢失多样性或过拟合偏好数据。
- β 大：策略被拉在 reference 附近，更新保守，margin 增长慢。
- 在损失里 β 同时出现在 $\beta\cdot\text{margin}$ 与梯度前的系数中：β 越大策略越保守（单点 loss 趋于饱和的 margin 尺度约为 $1/\beta$ 量级），同时 β 也会改变更新的有效尺度；所以不能只看 margin 数值判断好坏。本机默认 β=0.1 跑 200 步后 val margin = 9.31，$\beta\cdot\text{margin}\approx 0.93$，对应单点 loss 约 $\operatorname{softplus}(-0.93)\approx 0.33$（实测 batch 平均 val_loss 0.3469，差异来自 Jensen 不等式与样本分布）。

### 3.5 本机实测（smoke，seed=0，200 步，batch 32，lr 2e-4，β=0.1）

| 步数 | train_loss | val_loss | val_pref_acc | val_margin | policy_pref_acc |
| --- | --- | --- | --- | --- | --- |
| 0 | n/a | 0.6931 | 0.500 | 0.00 | 0.950 |
| 20 | 0.5001 | 0.5244 | 1.000 | 3.90 | 1.000 |
| 100 | 0.3760 | 0.4105 | 1.000 | 7.11 | 1.000 |
| 200 | 0.3299 | **0.3469** | **1.000** | **9.31** | **1.000** |

读法：20 步内 margin 就从 0 升到 3.90，偏好准确率触顶 1.000；之后 180 步 margin 继续从 3.90 增长到 9.31，loss 继续下降——这正是 DPO 的特点：数据离线、目标简单、初期提升快，后期主要是把 margin 拉得更大，过拟合/退化风险也在后期积累（β 与早停是调节旋钮）。

### 3.6 DPO 与 PPO/GRPO 的对比

| 维度 | DPO | PPO | GRPO |
| --- | --- | --- | --- |
| 数据 | 固定偏好对（离线） | 在线采样 + 奖励 | 在线组采样 + 奖励 |
| 模型数 | 2（policy + reference） | 4（policy + critic + RM + reference） | 2–3（policy + reference，无 critic；有 verifier 时无 RM） |
| 是否需要 reward model | 否（偏好直接进 loss） | 通常需要 | 否（规则奖励可用） |
| 是否需要 critic | 否 | 是 | 否（组均值 baseline） |
| 主要成本 | 偏好数据质量与覆盖 | 采样 + 四模型显存/调参 | 每 prompt 采样 G 条 completion |
| 主要风险 | reference 用错；离线数据分布有限；margin 过拟合 | 不稳定、reward hacking、超参敏感 | group 方差、KL 漂移、长度/难度偏差 |

本项目默认 DPO 与 GRPO 都从同一个 SFT checkpoint 分支出发，互不依赖；如果串联（`--init artifacts/dpo_model.pt` 再跑 GRPO），可以观察“先偏好对齐再规则 RL”的效果，但要注意此时 GRPO 的 reference 也变成 DPO checkpoint（代码里 ref 从 `--init` 复制），KL 锚点随之改变。

## 4. PPO clip 与策略梯度

### 4.1 从策略梯度到 ratio

策略梯度的基本形式：$\nabla_\theta \mathbb{E}[r] = \mathbb{E}[\nabla_\theta \log\pi_\theta(a\mid s)\,A]$，其中 $A$ 是 advantage（回报减去 baseline）。减去只依赖状态的 baseline 不改变期望梯度，但能显著降低方差。

PPO（Proximal Policy Optimization，近端策略优化）用重要性采样把“旧策略采的数据”复用到新策略上：

$$
\text{ratio}=\frac{\pi_\theta(a\mid s)}{\pi_{\text{old}}(a\mid s)}
$$

$$
L_{\text{clip}}=-\mathbb{E}\left[\min\left(\text{ratio}\cdot A,\ \operatorname{clip}(\text{ratio},1-\varepsilon,1+\varepsilon)\cdot A\right)\right]
$$

### 4.2 clip 的“悲观界”行为

`losses.ppo_clip_loss(ratio, advantages, clip=0.2)` 是 `grpo_policy_loss(clip_low=clip, clip_high=clip)` 的对称包装。`selfcheck.py` 检查四个边界例子：

| ratio | A | $\text{ratio}\cdot A$ | $\text{clip}(\text{ratio})\cdot A$ | $\min$ | loss = $-\min$ | 说明 |
| --- | --- | --- | --- | --- | --- | --- |
| 2.0 | +1 | 2.0 | 1.2 | 1.2 | −1.2 | A>0 且 ratio 超过上界：截断，不再奖励继续增大 ratio |
| 2.0 | −1 | −2.0 | −1.2 | −2.0 | 2.0 | A<0 时 ratio 变大是变差，不截断，照常惩罚 |
| 0.5 | −1 | −0.5 | −0.8 | −0.8 | 0.8 | A<0 且 ratio 低于下界：截断，不再奖励继续减小 ratio |
| 0.9 | +1 | 0.9 | 0.9 | 0.9 | −0.9 | ratio 在 $[0.8,1.2]$ 内不裁剪 |

记忆法：**clip 只裁掉“往目标方向走过头”的那一侧梯度**（A>0 的上侧、A<0 的下侧）；另一侧保持原样甚至继续惩罚。这样新旧策略不会一步走太远，避免策略崩溃。

### 4.3 clip-higher（DAPO 式非对称裁剪）

`losses.grpo_policy_loss(ratio, advantages, clip_low=0.2, clip_high=0.28)` 允许上下界不同：下界仍是 $1-0.2=0.8$，上界放宽到 $1+0.28=1.28$。项目里由 `--clip_variant clip_higher` 打开（`clip_high = max(clip, 0.28)`）。动机来自 DAPO：对称 clip 会限制低概率 token 的上行空间，使策略过早变得确定/熵坍缩；把上界放宽给探索留出空间。本项目只实现这一个开关作为教学对照，0.28 是本项目的教学取值，不是 DAPO 原文唯一配方。

## 5. GRPO：组采样、组内 advantage、KL 与 clip

### 5.1 组相对 advantage（无 critic）

PPO 需要一个 critic $V_\phi(s)$ 估计 baseline。GRPO（Group Relative Policy Optimization，组相对策略优化）对每个 prompt $x$ 用旧策略独立采样 $G$ 条 completion $y_1,\dots,y_G$，用规则奖励打出 $r_1,\dots,r_G$，然后：

$$
A_i=\frac{r_i-\operatorname{mean}(r_1,\dots,r_G)}
{\operatorname{std}(r_1,\dots,r_G)+\varepsilon},
\qquad
\operatorname{std}\ \text{用总体标准差（ddof=0）}
$$

- 组均值是“这个 prompt 当前能拿多少分”的蒙特卡洛 baseline，减去它相当于“比平均水平好才鼓励、差才惩罚”。
- 不训练 value network：省掉一个和策略同规模的模型、省掉 GAE（Generalized Advantage Estimation，广义优势估计），代价是每个 prompt 要采样 $G$ 条 completion（采样成本与 $G$ 线性增长，显存里同时放 $B\cdot G$ 条序列）。
- 退化组：G=1，或组内奖励全相同（全对/全错）时 std = 0，`grpo_advantages` 返回精确 0，避免 0/0 与无意义梯度；`selfcheck.py` 专门检查这一点。
- 数值：本项目 smoke 每步 32 个 prompt × 8 条 = 256 条 3-token completion；全对/全错的组 advantage 为 0，只有“部分对部分错”的组贡献梯度。

### 5.2 Dr. GRPO 式变体：不除标准差

`--adv_norm mean` 调用 `grpo_advantages(..., normalize_std=False)`，只做 $A_i = r_i-\operatorname{mean}(r)$，不除以 std。Dr. GRPO 指出按组内长度/难度归一化会引入优化偏差（比如倾向让回答变长、改变不同难度题的梯度权重），并给出无偏修正；本项目答案固定 3 位、没有长度归一化项，只演示“去掉 std 除法”这一面。

在固定学习率下，二值奖励的组内 std $\le 0.5$，所以除以 std 实际上把梯度放大了至少 2 倍。去掉它后，同样 200 步内有效步长变小，reward gain 从 +0.170 降到 +0.089（见 §5.6 消融）。这说明对比要控制步长（重调 lr），不能把“去归一化后变慢”直接当成“方法更差”。

### 5.3 GRPO 目标、ratio、KL 与内层更新

本项目的 GRPO 训练循环（`train.py::run_grpo`）每一步：

1. 从 SFT 训练池（300 条偏好 prompt 的 prompt 部分，答案取 `chosen`）抽 32 个 prompt，每个采样 $G=8$ 条 3-token completion（Gumbel-max，temperature=1.0）。
2. 用规则奖励打分：$r_i = 1.0\cdot\mathbb{1}[\text{3 位全对}] + 0.1\cdot\mathbb{1}[\text{3 个 token 都是数字}]$，最大 1.1（全对必然是全数字）。这是 R1-Zero “规则正确性 + 格式奖励”的玩具类比（见 §6）。
3. 组内算 advantage $A_i$。
4. 用 `torch.no_grad()` 计算采样时的旧策略序列 log-prob $\log\pi_{\text{old}}(y_i\mid x)$ 与 reference 的逐 token log-prob $\log\pi_{\text{ref}}$。
5. 做 `inner_epochs=2` 次梯度更新，每次：

$$
\text{ratio}_i=\exp\!\left(\log\pi_\theta(y_i\mid x)-\log\pi_{\text{old}}(y_i\mid x)\right)
$$

$$
L=-\frac{1}{N}\sum_i \min\!\left(\text{ratio}_i A_i,\ \operatorname{clip}(\text{ratio}_i,1-\varepsilon_{\text{low}},1+\varepsilon_{\text{high}})\,A_i\right)
+\beta_{\text{KL}}\cdot\widehat{\mathrm{KL}}
$$

- 本项目的 ratio 是**序列级**的（3 个 token 的 log-prob 求和再作差），不是 DAPO 的 token-level loss；`grpo_policy_loss` 支持 ratio 带一个尾随 token 维 `(N, T)` 与 `(N,)` 的 advantage 广播（selfcheck 覆盖了这个形状），但训练循环用序列级 ratio。这是为了在 tiny 模型上保持公式清晰。
- KL 估计用 k3：`kl_penalty_k3(logp, ref_logp) = exp(ref - logp) - (ref - logp) - 1`（逐 token 计算再取均值）。它恒非负，且 policy == ref 时精确为 0；对采样分布来说它是 $\mathrm{KL}(\pi_\theta\|\pi_{\text{ref}})$ 的无偏估计。loss 里是 **加** $\beta_{\text{KL}}\cdot\text{KL}$（最小化 loss，所以 KL 会把策略拉回 reference）。
- `inner_epochs=2` 时，第二次更新复用同一批 `old_seq` 与 `ref_tok`，此时 ratio 可能偏离 1，clip 才开始真正起作用；这也是为什么 old log-prob 必须在更新前算好并固定。
- 优化器 AdamW（betas 0.9/0.95，weight_decay 0）、梯度裁剪 1.0；smoke 默认 lr 1.5e-3、KL 系数 0.01；mac 预设用更小的 lr 5e-4 与更强的 KL 0.03，因为更大的 SFT 模型起点更高（val 0.81）、离奖励天花板更近，需要稳住更新。

### 5.4 规则奖励与 RLVR

**RLVR（Reinforcement Learning with Verifiable Rewards，可验证奖励强化学习）**：奖励来自规则或程序，而不是学出来的 reward model：

- 数学：答案精确匹配或符号等价；
- 代码：单元测试通过；
- 格式：满足指定结构（如答案必须放在指定标签内、只输出数字）。

本项目的 verifier 是 `data.verifiable_reward`：确定性、零成本、不可被“收买”。它的边界也很明显：

- 只适用于有 verifier 的任务；开放域写作、主观对话没有现成规则奖励，通常仍需要 RM 或人类反馈。
- verifier 有漏洞时会被 hack：例如本项目有 0.1 的格式奖励，任意 3 个数字 token（哪怕全错）都能拿 0.1；如果 exact-match 权重太低，模型可能满足于“输出合法数字串”而不去学加法。正确性权重 1.0 远大于格式 0.1 是刻意的设计。
- 评估必须用 held-out val：训练 reward 是采样 batch 的均值（有噪声），本项目用固定验证口径（100 条验证题 × 每题 8 次采样，固定 seed `seed+999`）报告 `reward_start → reward_end` 与 `gain`，同时报告贪心 `val_em` 和 `sampled_acc`，三者一起看才能排除“只刷到格式分/只过拟合训练 prompt”。

### 5.5 本机实测（smoke，seed=0，200 步，lr 1.5e-3，batch_prompts 32，G=8，KL β=0.01，inner=2）

| 步数 | 训练 batch reward（有噪声） | 固定验证 sampled reward | val exact-match（贪心） | sampled_acc | KL |
| --- | --- | --- | --- | --- | --- |
| 0 | — | 0.809 | 0.785 | 0.709 | — |
| 20 | 0.944 | — | 0.875 | 0.796 | 0.1609 |
| 100 | 1.057 | — | 0.875 | 0.853 | 0.1711 |
| 140 | 0.870 | — | 0.930 | 0.903 | 0.1004 |
| 200 | 1.053 | **0.979** | **0.915** | **0.879** | 0.0780 |

- 结束时 `GRPO done: sampled reward 0.809 -> 0.979 (gain +0.170), val exact-match 0.785 -> 0.915`。
- 初始 sampled reward 0.809 ≈ sampled_acc 0.709 + 0.1 × 1.00：800 条验证采样几乎全部是合法数字 token（格式项基本拿满），所以 reward 的提升来自 exact-match 从 0.709 升到 0.879（约 17 个百分点）。终点 0.979 ≈ 0.879 + 0.1，同样吻合。
- 训练中打印的 `reward` 列是**当前采样 batch** 的奖励，步间波动很大（例如第 140 步 0.870、第 200 步 1.053），不要把它当作单调曲线；看趋势要看固定验证口径的 start/end 和 val exact-match。KL 列也有波动，最后一步是 0.0780，整个训练没有失控（一直 < 1）。

### 5.6 消融结果（smoke，seed=0，200 步；同一 SFT 起点、同一验证口径）

| 配置 | 关键参数 | sampled reward（start → end） | reward gain | val exact-match | 耗时（CPU，参考） |
| --- | --- | --- | --- | --- | --- |
| 默认 | G=8，KL β=0.01，adv_norm=std，clip 0.2 对称 | 0.809 → 0.979 | **+0.170** | 0.785 → 0.915 | 10.4–16.5 s |
| group size 小 | `--group_size 2` | 0.809 → 0.790 | **−0.019** | 0.785 → 0.710 | 8.1 s |
| 强 KL | `--beta 0.1` | 0.809 → 0.984 | **+0.175** | 0.785 → 0.905 | 10.9 s |
| 去 std 归一化（Dr. GRPO 式） | `--adv_norm mean` | 0.809 → 0.898 | **+0.089** | 0.785 → 0.810 | 10.8 s |
| clip-higher（DAPO 式） | `--clip_variant clip_higher` | 0.809 → 1.014 | **+0.205** | 0.785 → 0.925 | 10.4 s |

- **G=2 为什么变差**：二值奖励下，2 条样本只有“两条都对/两条都错”（组内 std=0，advantage 全 0）或“一对一错”（标准化后 advantage 为 ±1，梯度被放大）两种形态。有效梯度只来自混合对，且方向噪声大；组均值作为 baseline 的方差也大，最终 reward 不升反降。默认 G=8 时组内有更细的比例（0/8、1/8、…、8/8），advantage 更平滑。代价是每步采样 4 倍 completion；本任务序列短，成本可以忽略。
- **β=0.1 为什么差不多**：本任务分布窄、步数少（200 步），更强的 KL 锚定没有明显拖慢学习，val 略低（0.905 vs 0.915）但不改变结论。在更长的训练或更高 lr 下，β 太小会放任策略漂移；早期探索性扫描中关闭 KL（`--beta 0`）时不同 seed 的 reward gain 波动明显更大，甚至出现负增益，说明 KL 锚定对稳定性有实际价值。
- **adv_norm mean 为什么变差**：如上节所说，主要是固定 lr 下等效步长缩小（二值组 std ≤ 0.5，除 std 相当于放大梯度 ≥ 2 倍），不是“去归一化错误”。要公平比较需同时把 lr 调大（这是 L4 很好的加练：`--adv_norm mean --lr 3e-3`）。
- **clip-higher 为什么略好**：上界从 1.20 放宽到 1.28，让“好样本”的 ratio 可以多走一点，配合 inner_epochs=2 更少被过早截断；实测 gain +0.205、val 0.925，是 5 个配置里最高的，但只是单 seed 的小幅差异，不能当成 DAPO 在真实规模有效的证据。

### 5.7 GRPO 的边界与常见误区

- **组大小**：$G$ 越大，组均值/标准差估计越稳，但采样成本线性上升；$G$ 太小（2）方差大，甚至不如不训；实际系统常用动态采样过滤全对/全错组（DAPO 技巧之一），本项目没有实现过滤，但退化组 advantage 置 0 已避免除零。
- **KL 与 reward 的平衡**：reward 上升但 KL 爆炸/val 下降 = 策略漂移；KL 很小但 reward 不涨 = 学习率太小或被 clip 卡住。
- **长度与难度偏差**：真实任务里答案长度可变，GRPO 默认按组内 std 归一化 + 序列长度归一化可能产生长度偏置（更长的回答获得不同梯度）与难度偏置（简单题/难题的组内方差不同）；Dr. GRPO 讨论的就是这类偏差。本项目固定 3 token，没有长度项，这是教学简化。
- **方差来源**：采样噪声（temperature、G）、奖励稀疏（exact-match 是 0/1）、组内全同、验证集只有 100 题 × 8 采样（reward 估计的标准误约 0.01–0.015）。比较两个配置时，差 0.02 以内的 reward gain 不要过度解读。
- **单 seed**：所有实测都是 seed=0（除特别注明）；要下结论至少扫 3 个 seed，报告均值与范围。

### 5.8 RL 变体：Dr. GRPO、RFT、MaxRL、off-policy token-level IS 与 GSPO

来源：Stanford CS336 Spring 2026 Assignment 5（alignment / Reasoning RL，handout §4–6；事实见 [`../../SOURCES.md`](../../SOURCES.md) §5）。独立实现：[`rl_variants.py`](rl_variants.py)（复用 `tiny_lm` / `data` / `train` 的采样与评估，不修改 `train.py` 默认行为）；命令与实测见 [`README.md`](README.md)；书面推导题见 [`QUESTIONS.md`](QUESTIONS.md) 与 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)。

#### 5.8.1 统一接口：组归一化 × 聚合 × 重要性重加权

`group_normalized_advantages(rewards, group_size, baseline, advantage_normalizer, eps)` 支持 `baseline ∈ {mean, none}`、`advantage_normalizer ∈ {std, none, mean}`；退化规则与 `losses.grpo_advantages` 一致：std 归一化在组 std ≤ 1e-12（全同奖励或 G=1）时置 0，mean 归一化在 |组均值| ≤ 1e-12（全 0 奖励）时置 0。`token_level_aggregation` 提供 `"sequence"`（每条序列先对有效 token 平均再对序列平均）与 `"constant"`（所有有效 token 求和后除以固定常数 $C$，需显式传 `normalization_constant`）。`token_policy_gradient_loss` / `off_policy_clipped_loss` 提供 `method ∈ {none, noclip, grpo, gspo}`；`rft_loss` 只保留 reward ≥ threshold 的 rollout（`add2p1` 中精确匹配 1.1、其余 0.1，故 threshold=1.0 恰好只留正确样本）。

| 变体（`rl_variants.VARIANTS`） | baseline | normalizer | 聚合 | 重要性重加权 | KL | 每批 rollout 更新次数 |
| --- | --- | --- | --- | --- | --- | --- |
| `grpo_constant`（标准 GRPO 对照） | mean | std | constant | 无（on-policy） | 有 | 1 |
| `drgrpo`（Dr. GRPO） | mean | none | constant | 无 | 有 | 1 |
| `rft`（RFT） | 无（保留指示） | none | constant | 无 | 无 | 1 |
| `maxrl`（MaxRL） | mean | mean | constant | 无 | 有 | 1 |
| `offpolicy_token_clip` | mean | std | sequence | token 级 IS + clip（`method="grpo"`） | 有 | 2 |
| `gspo` | mean | std | sequence | 序列几何平均比率 + clip（`method="gspo"`） | 有 | 2 |

#### 5.8.2 Dr. GRPO / RFT / MaxRL：对 $\nabla p_x$ 的重加权

设 prompt $x$ 的成功概率 $p_x=\mathbb{E}[r]$，二元奖励 $r\in\{0,1\}$，用同一组 $G$ 条样本估均值/标准差时还带 $(G-1)/G$ 因子（§5.1、Q1）。忽略有限 $G$ 噪声，三种优势的期望梯度都指向 $\nabla p_x$，但系数不同（$\nabla p_x=p_x(1-p_x)\nabla\log p_x$）：

| 方法 | 优势 $A_i$ | $\mathbb{E}[A_i\nabla\log\pi]$ | 相对 $\nabla p_x$ 的系数 $f(p_x)$ | 梯度模长 |
| --- | --- | --- | --- | --- |
| Dr. GRPO | $r_i-\bar r$ | $\nabla p_x$ | $1$ | $p_x(1-p_x)$ |
| 标准 GRPO | $(r_i-\bar r)/(\widehat{\mathrm{std}}+\varepsilon)$ | $\frac{1}{\sqrt{p_x(1-p_x)}}\nabla p_x$ | $1/\sqrt{p_x(1-p_x)}$ | $\sqrt{p_x(1-p_x)}$ |
| MaxRL | $(r_i-\bar r)/(\bar r+\varepsilon)$ | $\frac{1}{p_x}\nabla p_x=\nabla\log p_x$ | $1/p_x$ | $1-p_x$ |
| RFT | $r_i$（只留正确） | $\nabla p_x$ | $1$（无 $(G-1)/G$） | $p_x(1-p_x)$ |

- **Dr. GRPO** 同时去掉 std 除法（难度依赖的 $1/\sqrt{p_x(1-p_x)}$）与逐序列 $1/L_i$ 长度权重（改用常数归一化，见 §5.2 与 QUESTIONS Q3）。固定长度 `add2p1` 上序列与常数归一化只差常数，`grpo_constant` vs `drgrpo` 主要是有效步长差别。
- **RFT**（CS336 A5 §5.2）目标 $L_{\text{RFT}}=-\frac{1}{C}\sum_i r_i\sum_t\log\pi_\theta(y_{i,t}\mid x_i,y_{i,<t})$，错误 rollout 梯度为 0，没有负优势；$\mathbb{E}[r\nabla\log\pi]=\nabla p$ 精确成立。单步二元 bandit 上 $\mathrm{Var}[g_{\text{RFT}}]=p(1-p)^3$，而理想均值基线 $b=p$ 的 $\mathrm{Var}[g_b]=p(1-p)(2p-1)^2$：$p>2/3$ 时 RFT 方差更小，$p<2/3$ 时减均值基线更小（临界点 $p=2/3$），所以“RFT 方差总是更小”是错的。过滤错误样本能省算力，但通过率很低时保留样本少/零梯度、方差大；与 R1 的“拒绝采样 → 再 SFT”同源。
- **MaxRL**（CS336 A5 §5.3）除以组均值，等价于把目标变成对“解出 prompt”的成功概率做最大似然（期望替代梯度约 $\nabla\log p_\theta(x)$），对低通过率难题的权重是 Dr. GRPO 的 $1/p_x$ 倍（相对标准 GRPO 为 $\sqrt{(1-p_x)/p_x}$ 倍）。$\varepsilon$ 与 $|\text{mean}|\le10^{-12}$ 置 0 的退化保护防止除零并把最大权重限制在约 $1/\varepsilon$；$p_x$ 很小时 $1/p_x$ 会放大采样噪声。

#### 5.8.3 off-policy：token-level IS + clip 与 GSPO

一次 rollout 采样后复用同一批数据更新多次时，当前策略 $\pi_\theta$ 与行为策略 $\pi_{\text{old}}$ 出现偏差，需要重要性重加权。记 $d_t=\log\pi_\theta(y_t\mid\cdot)-\log\pi_{\text{old}}(y_t\mid\cdot)$，token 比率 $r_t=e^{d_t}$，序列比率 $R=\prod_t r_t=e^{\sum_t d_t}$。

- **token-level IS + clip**（`method="grpo"`）：$\ell_t=-A_i r_t$（`noclip`）或 $\ell_t=-\min(r_t A_i,\operatorname{clip}(r_t,1-\varepsilon_{\text{low}},1+\varepsilon_{\text{high}})A_i)$。梯度非零区间：$A_i>0$ 时 $r_t<1+\varepsilon_{\text{high}}$，$A_i<0$ 时 $r_t>1-\varepsilon_{\text{low}}$（不利方向的越界不被裁剪，这是悲观界；`clip_fraction` 统计的是比率落在 $[1-\varepsilon_{\text{low}},1+\varepsilon_{\text{high}}]$ 之外的比例，比“实际梯度被截断比例”更大）。token 比率方差低、比序列乘积稳定，但**有偏**：只在 $\pi_\theta=\pi_{\text{old}}$（第一步）与 on-policy 等价，之后前缀分布不匹配，乘积不能写成逐 token 比率之和的期望；inner 步数越多偏差与 clip_fraction 越大。
- **GSPO**（`method="gspo"`，CS336 A5 §6.3）：序列级长度归一化比率
  $$R_i^{\text{seq}}=\exp\!\Big(\frac{1}{L_i}\sum_{t=1}^{L_i}d_{i,t}\Big)=\Big(\prod_t r_{i,t}\Big)^{1/L_i},$$
  同一序列所有 token 共用 $\ell_{i,t}=-\min(R_i^{\text{seq}} A_i,\operatorname{clip}(R_i^{\text{seq}},1-\varepsilon_{\text{low}},1+\varepsilon_{\text{high}})A_i)$。它是对 token 比率的几何平均（不是乘积 IS，故有偏），方差远小于乘积、数值上先平均 $d_t$ 再 `exp`（正负 ±100 抵消、避免溢出）；mask 掉的 padding 不进入平均；共享比率使每个 token 的梯度多乘 $1/L_i$，相当于隐式长度归一化。正因为比率集中，handout 实验默认 `offpolicy_gspo` cliprange 仅 $3\times10^{-4}$（`offpolicy_clip` 为 0.2，见 SOURCES §5）；本项目 `--demo` 为可比性对 GSPO 也用 0.2，是教学取舍。

#### 5.8.4 本机实测（`rl_variants.py --demo`，smoke，seed=0，60 次更新）

公共起点为 400 步 smoke SFT（val_em 0.785、sampled reward 0.809、sampled_acc 0.709）；`--lr 1e-3 --batch_prompts 16 --group_size 8 --kl_beta 0.01 --clip 0.2`；on-policy 变体每批 rollout 1 次更新（60 批），off-policy 变体每批 2 次（30 批）；完整表见 [`README.md`](README.md)。val_em 变化：`grpo_constant` 0.910（+0.125）、`drgrpo` 0.900（+0.115）、`rft` 0.915（+0.130）、`maxrl` 0.890（+0.105）、`offpolicy_token_clip` 0.860（+0.075，clip_fr 0.024）、`gspo` 0.865（+0.080，clip_fr 0.028）；sampled reward gain 分别为 +0.139、+0.138、+0.159、+0.121、+0.103、+0.094。`--check` 16/16 PASS（与 `losses.py` 的 std/Dr/PPO-clip 一致性、MaxRL 手算值、退化组、RFT、变长聚合、GSPO 几何平均/恒等/极值稳定性、off-policy ratio=1 与 autograd 恒等）。这是单 seed 60 步短对比，只验证实现与量级，不能给方法排座次；`--steps 30 --lr 3e-3` 会步长过大导致回落。demo 默认总耗时约 20–40 s（CPU ≤ 60 s）。

#### 5.8.5 闭卷与书面题

- [`closed_book.py`](closed_book.py)：`--init` 写固定接口模板 `workspace/projects/p2_post_training_tiny/closed_book_impl.py`（不覆盖已有文件）；`--check [--impl PATH]` 先 AST 禁止 `torch.nn`、`torch.nn.functional`、`torch.optim` 与参考模块导入/使用，再跑 20 项隐藏边界测试（`dpo_margin`、`implicit_reward`、`dpo_loss` 的 beta/reference/极端 logits 稳定性、`grpo_group_advantages` 的 std/mean/退化组、`grpo_policy_loss` 标准与 clip-higher/广播/KL、`token_level_aggregation` 的 sequence/constant/mask/梯度、`off_policy_clipped_loss` 的 none/noclip/grpo/gspo 及 mask/极值、`rft_loss` 的阈值/mask/全错零梯度），共 21 项 PASS；全过写 `workspace/projects/p2_post_training_tiny/closed_book_pass.json`，缺失实现退出码 1 并打印指引。测试期望值在脚本内用独立 Python `math` / 直接循环算出，不 import `losses.py` 或 `rl_variants.py`。
- 检验方式借用 CS336 A1 风格（ban 高层 API + 固定接口 + 隐藏测试）；书面题 [`QUESTIONS.md`](QUESTIONS.md) 5 题（Q1 方差与 baseline、Q2 组均值/std 归一化、Q3 Dr. GRPO 长度/std 偏差、Q4 RFT vs GRPO、Q5 token IS/clip + GSPO + MaxRL），评分见 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)（0–3 档，满分 15，合格 ≥ 10 且无 0 分题）。
- 规则：**先闭卷写，再看参考；推导与实现时关闭 AI 自动补全**。写完 `questions_my.md` / `closed_book_impl.py` 并自评后，再回看 `losses.py`、`rl_variants.py` 与本文件对照修正。

## 6. RLVR、规则奖励与 reward hacking

| 概念 | 在本项目中的落点 | 在真实后训练中的形态 |
| --- | --- | --- |
| 可验证奖励 | `data.verifiable_reward`：exact-match + 格式分 | 数学答案匹配、代码单测、格式/标签约束 |
| 规则正确性奖励 | 3 位全对得 1.0 | R1-Zero 的答案正确性奖励 |
| 格式奖励 | 3 个 token 全是数字得 0.1 | R1 的格式奖励（如把推理放进指定标签） |
| 冷启动 SFT | `--stage sft` 输出 `sft_model.pt` | R1 用少量长 CoT SFT 做冷启动；R1-Zero 跳过 |
| 拒绝采样再 SFT | 可选实验：用 GRPO 模型采样正确回答再 SFT | R1 流程中 RL 后约 80 万样本的拒绝采样与再 SFT |
| 蒸馏 | 未实现（tiny 模型没有教师） | R1 蒸馏只用 SFT，约 80 万样本 |

**Reward hacking 的检查清单**（P2 已内置的防线 + 真实系统应补充的）：

- 不要只看训练 reward：本项目同时看固定验证口径的 sampled reward、贪心 `val_em`、`sampled_acc` 与 KL。
- 不要只优化格式项：0.1 的格式分对“任意数字串”都可得，正确性 1.0 才是主奖励。
- 不要只看一个 seed：方差、组内全同比例、采样温度都会影响 reward 曲线。
- 真实 RLVR 还应监控：回答长度分布、熵/多样性、重复率、训练/验证差距、KL 与 clip 触发比例；本题固定长度且只有 3 个 token，这些风险被最小化了。

## 7. 常见错误清单

- 把 prompt token 算进 log-prob 或 SFT loss（忘记切片 `logits[:, P-1:, :]`，或把整段 9 个位置平均）。
- DPO 的 reference 用了当前策略，或忘记 `requires_grad_(False)` / `no_grad()`；或者 policy 与 reference 没有从同一 SFT checkpoint 初始化。
- 偏好对 chosen/rejected 写反；忘记并列 margin == 0 计 0.5，导致初始偏好准确率显示 0.0 而不是 0.5；混淆 `val_pref_acc`（相对 reference）与 `policy_pref_acc`（原始 log-prob）。
- DPO 重复使用验证对做训练（本项目 `pref_train` 与 `pref_val` 互斥）；把 SFT 的 `sft_val` 与偏好切分搞混。
- GRPO 忘记减组内均值（直接 `-logp * r`）；忘记处理全对/全错组（std=0 除零）；用 `unbiased=True` 与总体 std 混用；单成员组（G=1）未归零。
- 在参数更新后才计算 `old_seq`（ratio 恒为 1，clip 失效）；`inner_epochs > 1` 时没有复用同一份 `old_seq` / `ref_tok`；把 `ref` 模型也设成训练模式或让它参与反向。
- ratio / advantage 形状错：序列级 `(N,)` 与 token 级 `(N,T)` 广播错误；把 `-log p * A` 当完整 PPO/GRPO（缺 ratio/clip）。
- KL 项符号写成 `loss - beta * kl`；k3 在 policy == ref 时不为 0；β 过大把策略钉死、过小放任漂移。
- 训练日志看错行：把 `step ... reward`（当前 batch 采样均值）当成验证 reward；忽略 `val_em` 的贪心口径与 sampled_acc 的采样口径不同。
- 只看 reward 不看 KL、验证准确率、组内退化比例；或者用训练 prompt 上的 reward 当泛化指标。
- 用 float64（MPS 不支持）；在 MPS 上用设备专属 generator（本项目在 CPU 生成 Gumbel 噪声再搬设备）；不设 seed 却比较两次运行。
- 修改 `SPLIT_SIZES` 或数据后沿用旧 `artifacts/`，计分板与当前数据不一致；用 `--out` 分开不同实验。
- 把 tiny 的 +0.170 / 0.925 等数字当成对真实 LLM 的定量结论。

## 8. 自检

- [ ] 闭卷从 Bradley-Terry + KL 约束四步推出 DPO loss，并写出 $\partial L/\partial\,\text{margin}$。
- [ ] 解释 DPO 初始化时 `loss = ln 2`、`val_pref_acc = 0.5`、`policy_pref_acc = 0.95` 分别为什么成立。
- [ ] 说明 `dpo_margin`、`implicit_reward` 与 `dpo_loss` 的关系，以及 β 调大/调小的效果。
- [ ] 写出 PPO clip 目标，并用 ratio=2 / A=±1 的例子说明 `min` 与 `clip` 的悲观界行为。
- [ ] 写出 GRPO 的组内 advantage（含 std、eps、退化组处理）与带 KL/clip 的 loss，解释为什么不需要 critic。
- [ ] 说明 `completion_token_logprobs` 的切片为什么是 `[:, P-1:, :]`。
- [ ] 说明 `kl_penalty_k3` 的含义（恒非负、policy == ref 为 0、无偏估计），以及它在 loss 里为什么是加号。
- [ ] 解释 G=2 比 G=8 差、`--adv_norm mean` 比默认差（固定 lr）、clip-higher 略好的可能原因，并知道单 seed 的局限。
- [ ] 说出 RLVR 的两个优点与两个边界，以及至少 3 种 reward hacking 的监测手段。
- [ ] 把 R1-Zero / R1 / DAPO / Dr. GRPO 的关键词与本项目对应起来，且不引用 `SOURCES.md` 之外的前沿数字。
- [ ] 闭卷推导：二元 bandit 无 baseline/有 baseline 的方差（$p(1-p)^3$ 与 $p(1-p)(b-(1-p))^2$，$b^*=1-p$，$b=p$ 的临界 $p=2/3$）；三种归一化的 $f(p)$ 表（$1$、$1/\sqrt{p(1-p)}$、$1/p$）；RFT 的 $
abla p$ 与方差比较；token-level IS 的偏差/裁剪区间；GSPO 几何平均比率与 $1/L$ 梯度耦合。
- [ ] `rl_variants.py --check` 16/16 PASS、`rl_variants.py --demo` 跑通并解释 6 个变体差异（固定长度下 sequence≈constant、std 有效步长、RFT 无 KL、off-policy 2 次更新与 clip_fr、GSPO 用 0.2 的教学取舍）。
- [ ] 闭卷完成 `QUESTIONS.md` Q1–Q5 并自评；`closed_book.py --check` 21/21 PASS（无 `torch.nn` / `torch.nn.functional` / `torch.optim`），写 `closed_book_pass.json`。

## 9. 本项目实测读数速查

| 阶段（smoke，seed=0） | 起始 | 结束 | 门槛 |
| --- | --- | --- | --- |
| SFT（400 步） | val_em 0.000，val_ce 2.564 | val_em **0.850**，val_ce 0.164 | val_em ≥ 0.70（L2） |
| DPO（200 步，lr 2e-4，β 0.1） | val_pref_acc 0.500，val_margin 0.00，val_loss 0.6931，policy_pref_acc 0.950 | val_pref_acc **1.000**，val_margin **9.31**，val_loss 0.3469，policy_pref_acc 1.000 | acc ≥ 0.80 且 margin ≥ 1.0（L3） |
| GRPO（200 步，lr 1.5e-3，G=8，KL β 0.01） | sampled reward 0.809，val_em 0.785，sampled_acc 0.709 | sampled reward **0.979**（gain **+0.170**），val_em **0.915**，sampled_acc 0.879 | val_em ≥ 0.85 且 gain ≥ 0.05 + 1 次消融（L4） |
| mac 预设（SFT 300 / DPO 250 / GRPO 300 步） | 0.810 / 0.500 & margin 0.00 / reward 0.782 | 0.810 / 1.000 & margin 14.09 / reward 1.063（gain +0.281，val_em 0.985） | 同上，均达标 |
| `rl_variants.py --demo`（SFT 起点后 60 次更新，seed=0） | val_em 0.785，reward 0.809 | grpo_constant 0.910 / +0.139；drgrpo 0.900 / +0.138；rft 0.915 / +0.159；maxrl 0.890 / +0.121；offpolicy_token_clip 0.860 / +0.103；gspo 0.865 / +0.094（均为 val_em / reward gain） | 无门槛，进阶加练 |
| `rl_variants.py --check` / `closed_book.py --check` | — | 16/16 PASS / 21/21 PASS（闭卷实现通过后写 `closed_book_pass.json`） | 进阶门禁 |

## 10. 前沿模型连接

- **DeepSeek-R1**（arXiv:2501.12948；来源 [`../../SOURCES.md`](../../SOURCES.md) §1）：R1-Zero 跳过冷启动，直接在 base 上 RL，奖励只用规则正确性 + 格式；R1 为少量冷启动 SFT → 推理 RL → 拒绝采样（约 60 万推理 + 约 20 万非推理，合计约 80 万，2 epoch）→ 再 SFT → 蒸馏（蒸馏只用 SFT，约 80 万样本）。本项目对应：SFT = 冷启动，规则奖励 GRPO = RL，采样正确回答再 SFT = 拒绝采样的雏形。
- **GRPO**（DeepSeekMath，arXiv:2402.03300；R1-Zero/R1、DAPO、Dr. GRPO 等采用/改进）：组内均值/标准差 baseline，无 critic。对应 `grpo_advantages` 与 `grpo_policy_loss`。
- **DAPO**（DAPO 论文，2025）：4 项技巧（动态采样、clip-higher、token-level loss、超长奖励塑形）并去掉 KL；Qwen2.5-32B 在 AIME（American Invitational Mathematics Examination，美国数学邀请赛）2024 得 50，约一半 step 超过 R1-Zero-Qwen-32B 的 47。本项目只实现 `--clip_variant clip_higher` 这一简化开关，不是完整 DAPO。
- **Dr. GRPO**（Dr. GRPO 论文，2025）：指出 GRPO 的长度/难度归一化引入优化偏差（倾向变长），给出无偏修正。本项目固定长度，只在 `--adv_norm mean` 演示去 std 归一化；实测差异主要来自固定 lr 下的步长变化，不能简单外推。
- **Qwen3 thinking / non-thinking 混合模式**：以 Qwen3 官方报告/blog 为准（`SOURCES.md` 暂未收录具体数字，不在此展开）。

## 11. 延伸

- DPO / GRPO / PPO 的公式推导与 bandit 玩具：[`../../scaffold/month_04_post_training/KNOWLEDGE.md`](../../scaffold/month_04_post_training/KNOWLEDGE.md)。
- CS336 Spring 2026 Assignment 5（alignment，handout §4–6）关于 GRPO / Dr. GRPO / RFT / MaxRL / off-policy IS 与 GSPO 的定义与实验默认：见 [`../../SOURCES.md`](../../SOURCES.md) §5；本项目变体实现与闭卷检查见 [`rl_variants.py`](rl_variants.py)、[`closed_book.py`](closed_book.py)，书面题见 [`QUESTIONS.md`](QUESTIONS.md)、[`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)。
- 面试限时推导：Month 16 的 [`KNOWLEDGE.md`](../../scaffold/month_16_interview_drills/KNOWLEDGE.md)；DeepSeek 的 GRPO 实践：Month 17 的 [`KNOWLEDGE.md`](../../scaffold/month_17_deepseek_deepdive/KNOWLEDGE.md)。
- 失败归因练习：Month 13 可用本项目 `--group_size 2` 或 `--adv_norm mean` 的负结果写 3 假设卡（[`../../monthly_tasks/month_13_failure_attribution.md`](../../monthly_tasks/month_13_failure_attribution.md)）。

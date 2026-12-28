# Month 04 知识详解 · 后训练与强化学习

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`../../monthly_tasks/month_04_post_training.md`](../../monthly_tasks/month_04_post_training.md)
> 本月代码：[`README.md`](README.md)、[`QA.md`](QA.md)（有提问时创建）
> 本文讲解本月任务涉及的**知识**，不是任务清单；实现步骤与门禁见任务卡。

## 0. 知识地图

| # | 知识点 | 对应代码 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | SFT 与偏好数据 | `toy_demo.py` | 能说清 SFT 与偏好优化的分工 |
| 2 | Bradley-Terry 与 RLHF 目标 | `losses.py` | 能写出最优策略形式 |
| 3 | DPO 四步推导与 `β` | `losses.py` | 能闭卷推出 DPO loss |
| 4 | PPO 的 ratio / clip / 四个模型 | `losses.py` | 能指出与 DPO 的模型数量差异 |
| 5 | GRPO 组内 advantage、无 critic | `losses.py` | 能写目标并解释 group size |
| 6 | RLVR 与 R1 流程 | 任务卡第 3 周 | 能说适用边界 |
| 7 | DAPO / Dr. GRPO 的修正 | 任务卡第 3 周 | 能说出各自去掉的偏差 |

## 1. SFT 与偏好数据

- **SFT（Supervised Fine-Tuning，监督微调）**：在 `(prompt, 高质量回答)` 上做 next-token cross-entropy，教模型“怎么回答”。
- **偏好优化**：在 `(prompt, chosen, rejected)` 上优化“哪个回答更好”，教模型“怎么选”。

SFT 是后训练的第一步；偏好优化通常接在 SFT 之后。没有 SFT 直接做偏好优化，模型可能连基本格式都不稳。

## 2. Bradley-Terry 与 RLHF 目标

Bradley-Terry 模型假设回答的偏好由隐式奖励差决定：

$$
P(y_w\succ y_l\mid x)=\sigma\left(r(x,y_w)-r(x,y_l)\right)
$$

RLHF（Reinforcement Learning from Human Feedback，基于人类反馈的强化学习） 的优化目标：

$$
\max_{\pi}\ \mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi(\cdot\mid x)}\left[r(x,y)\right]
-\beta\,D_{\mathrm{KL}}\left(\pi(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\right)
$$

- 第一项：让策略输出奖励高的回答；
- 第二项：别离参考策略 `π_ref` 太远，防止 reward hacking 和语言退化；
- `β` 越大，KL（Kullback-Leibler divergence，KL 散度） 约束越强，策略越保守。

该目标的最优策略有闭式解：

$$
\pi^*(y\mid x)=\frac{1}{Z(x)}\,\pi_{\text{ref}}(y\mid x)\,
\exp\left(\frac{r(x,y)}{\beta}\right)
$$

反解出奖励：

$$
r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\text{ref}}(y\mid x)}+\beta\log Z(x)
$$

`Z(x)` 只与 prompt 有关，在偏好差的比较中会抵消——这正是 DPO（Direct Preference Optimization，直接偏好优化） 能绕开显式 reward model 的关键。

## 3. DPO 四步推导

1. 写出 Bradley-Terry 偏好概率。
2. 写出带 KL 约束的 RL 目标，并得到最优策略 `π*`。
3. 从 `π*` 反解奖励 `r(x,y) = β log(π*/π_ref) + β log Z(x)`。
4. 代回 Bradley-Terry，`Z(x)` 抵消，得到只含策略的损失：

$$
L_{\text{DPO}}
=-\mathbb{E}_{(x,y_w,y_l)}\left[
\log\sigma\left(
\beta\left[
\log\frac{\pi(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)}
-\log\frac{\pi(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}
\right]
\right)
\right]
$$

实现要点：

- `π_ref` 是**冻结的参考模型**，不参与梯度；常见 bug 是把当前策略当 reference。
- 只对回答 token 计算 log-prob，不把 prompt 算进去。
- `β` 控制“允许偏离 reference 多少”：β 小 → 约束弱、更新激进；β 大 → 更保守。

## 4. PPO

PPO（Proximal Policy Optimization，近端策略优化） 是 on-policy 策略梯度：

$$
\text{ratio}=\frac{\pi_\theta(a\mid s)}{\pi_{\text{old}}(a\mid s)}
$$
$$
L_{\text{clip}}=-\mathbb{E}\left[
\min\left(
\text{ratio}\cdot A,\;
\operatorname{clip}(\text{ratio},1-\varepsilon,1+\varepsilon)\cdot A
\right)
\right]
$$

四个模型：

| 模型 | 作用 |
| --- | --- |
| policy `π_θ` | 被优化的策略 |
| value / critic `V` | 估计 baseline，算 advantage |
| reward model | 给回答打分 |
| reference `π_ref` | KL 约束的锚点 |

风险：训练不稳定、超参敏感、四模型显存与工程成本高；reward model 可能被 hack。

## 5. GRPO

GRPO（Group Relative Policy Optimization，组相对策略优化） 去掉 critic，用**同一 prompt 的一组采样**估计 baseline：

对每个 prompt 采样 $G$ 个回答，奖励 $r_1,\dots,r_G$：

$$
A_i=\frac{r_i-\operatorname{mean}(r)}{\operatorname{std}(r)},\qquad
\text{ratio}_i=\frac{\pi_\theta(y_i\mid x)}{\pi_{\text{old}}(y_i\mid x)}
$$
$$
L=-\frac{1}{G}\sum_{i=1}^{G}
\min\left(\text{ratio}_i A_i,\;
\operatorname{clip}(\text{ratio}_i,1-\varepsilon,1+\varepsilon)A_i\right)
+\beta\,D_{\mathrm{KL}}\left(\pi_\theta\,\|\,\pi_{\text{ref}}\right)
$$

- **不需要 value model**：组均值就是 baseline，组内标准差做尺度归一化。
- `G` 越大，advantage 估计方差越小，但采样成本线性增长；任务卡要求对比 `G=2/4/32` 的收敛步数与方差。
- 单成员组（G=1）标准差为 0，要加 `eps` 或跳过。
- GRPO 仍然**需要采样**，不是“无采样”的离线算法。

## 6. RLVR 与 R1 流程

**RLVR（Reinforcement Learning with Verifiable Rewards，可验证奖励强化学习）**：奖励来自规则/程序，而不是 reward model：

- 数学：答案精确匹配或符号等价；
- 代码：单元测试通过；
- 格式：满足指定结构。

优点：奖励客观、不易 hack；边界：只适用于有 verifier 的任务，开放域写作不适用。

**DeepSeek-R1 类流程**：

1. **R1-Zero**：基座模型直接做 RLVR，推理能力自发出现，但可读性/语言混杂较差；
2. **R1**：冷启动 SFT → RLVR → 拒绝采样生成高质量数据 → 再 SFT。

“先探索再固化”：RL 阶段鼓励探索出推理行为，SFT 阶段把行为固化成稳定格式。

## 7. DAPO 与 Dr. GRPO 的修正

| 方法 | 修正的问题 |
| --- | --- |
| DAPO | 动态采样（过滤全对/全错组）、clip-higher（上下界解耦）、token-level loss、超长奖励塑形 |
| Dr. GRPO | 去掉按长度归一化和按标准差归一化带来的偏差（长度偏置、难度偏置） |

理解重点不是背名字，而是知道**原始 GRPO 的哪些归一化会引入偏置**：

- 按回答长度归一化 → 偏向长/短回答；
- 按组内 std 归一化 → 简单题（全对）和难题（全错）的梯度被异常放大或缩小。

## 8. 常见错误清单

- DPO 的 reference log-prob 用了当前策略。
- 只对 completion 算 log-prob，却把 prompt token 也算进去（或反过来）。
- GRPO 忘记 `eps`，单成员组除零。
- 把 `-log p · A` 当成完整 PPO（缺 ratio 和 clip）。
- 认为 GRPO 不需要采样。
- 把 RLVR 用到没有 verifier 的开放任务上。
- 只看平均奖励，不看方差和长度分布。

## 9. 自检

- [ ] 闭卷从 Bradley-Terry + KL 推到 DPO loss。
- [ ] 解释 `β` 在两个方向上的作用。
- [ ] 写出 PPO 的 clip 目标，并指出四个模型。
- [ ] 写出 GRPO 的组内 advantage 与 loss，解释为什么不需要 critic。
- [ ] 说明 group size 对方差与采样成本的影响。
- [ ] 说出 RLVR 的适用边界与 R1 两阶段流程。
- [ ] 指出 DAPO（Decoupled Clip and Dynamic sAmpling Policy Optimization，解耦裁剪与动态采样策略优化） / Dr. GRPO 各自修正的偏差。

## 10. 前沿模型连接

- **DeepSeek-R1 流程**（arXiv:2501.12948；来源 [`../../SOURCES.md`](../../SOURCES.md) §1）：R1-Zero 跳过冷启动、直接在 base 上 RL（规则正确性 + 格式奖励）；R1 为少量冷启动 SFT → 推理 RL → 拒绝采样（约 60 万推理 + 约 20 万非推理，合计约 80 万，2 epoch）→ 再 SFT → 蒸馏（蒸馏只用 SFT，约 80 万样本）。
- **GRPO 系改进**：GRPO 组内均值/标准差 baseline、无 critic（DeepSeekMath，arXiv:2402.03300）；DAPO（Decoupled Clip and Dynamic sAmpling Policy Optimization，解耦裁剪与动态采样策略优化）4 项技巧并去掉 KL，Qwen2.5-32B 在 AIME（American Invitational Mathematics Examination，美国数学邀请赛）2024 得 50，约一半 step 超过 R1-Zero-Qwen-32B 的 47（DAPO 论文，2025）；Dr. GRPO 指出组内长度/难度归一化引入优化偏差（倾向变长），给出无偏修正（Dr. GRPO 论文，2025）。
- **Qwen3 thinking/non-thinking 混合模式**：以 Qwen3 官方报告/blog 为准（`../../SOURCES.md` 暂未收录具体数字）。
- **动手**：P2（[`../../projects/p2_post_training_tiny/TASK.md`](../../projects/p2_post_training_tiny/TASK.md)）用 tiny 模型对比 group size、KL 项与 DAPO 式 clip-higher；tiny 配置可在 Mac 48GB MPS 上跑，较大模型仍租卡。

## 11. 延伸

- DPO/GRPO 的面试限时推导见 Month 16 的 [`KNOWLEDGE.md`](../month_16_interview_drills/KNOWLEDGE.md)。
- DeepSeek 的 GRPO 实践见 Month 17 的 [`KNOWLEDGE.md`](../month_17_deepseek_deepdive/KNOWLEDGE.md)。

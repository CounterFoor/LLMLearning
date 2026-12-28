# Month 04 脚手架 · DPO / GRPO / PPO 的后训练小实验

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 本月知识详解见 [`KNOWLEDGE.md`](KNOWLEDGE.md)：SFT、Bradley-Terry、DPO 推导、PPO/GRPO、RLVR、DAPO/Dr. GRPO。

> 对应任务卡：`../../monthly_tasks/month_04_post_training.md`。本目录是**完整参考实现 + 玩具实验**，
> 不是 TODO 桩。先把公式推一遍，再跑 `selfcheck.py` 和 `toy_demo.py`。

> 动手强化见 P2（小项目）：[`../../projects/p2_post_training_tiny/TASK.md`](../../projects/p2_post_training_tiny/TASK.md)（tiny 后训练实验，衔接 Month 04 → Month 05）。

## 文件

| 文件 | 作用 |
| --- | --- |
| `losses.py` | DPO、GRPO advantage、PPO clip、KL 惩罚 |
| `toy_demo.py` | DPO loss 曲线 + 2-context/3-action bandit 上的 GRPO |
| `selfcheck.py` | 9 项自检（含有限差分梯度） |

## 快速验证

```bash
python selfcheck.py   # 期望：All checks PASS
python toy_demo.py    # 期望：GRPO 把 bandit 准确率从 ~0.97 拉到 1.00
```

> 环境：本月脚本为 NumPy，Mac 48GB 可直接跑；P2 的 tiny 配置可在 MPS（Metal Performance Shaders，Apple 的 GPU 计算后端）上跑，更大模型/真实 GPU 仍租卡。

## 公式（先手推）

### DPO

Bradley-Terry 偏好模型：$P(y_w\succ y_l)=\sigma\left(r(y_w)-r(y_l)\right)$。把最优策略
写成 reward 的函数并消掉 reward，得到：

$$
\text{margin}=\left(\log\pi(y_w)-\log\pi(y_l)\right)
-\left(\log\pi_{\text{ref}}(y_w)-\log\pi_{\text{ref}}(y_l)\right)
$$
$$
\text{loss}=-\log\sigma\left(\beta\cdot\text{margin}\right)
$$

关键：**不需要 reward model，也不需要在线采样**，只需要偏好对和参考策略的
log-prob。`beta` 越大，策略越不敢偏离参考策略。

对 margin 的导数（自检里用有限差分验证）：

$$
\frac{d\,\text{loss}}{d\,\text{margin}}=-\beta\,\sigma\left(-\beta\cdot\text{margin}\right)
$$

### GRPO

对同一个 prompt 采样一组 G 个回答，用组内均值/标准差做 baseline：

$$
A_i=\frac{r_i-\operatorname{mean}(r_1,\dots,r_G)}
{\operatorname{std}(r_1,\dots,r_G)+\varepsilon},\qquad
\text{loss}=-\operatorname{mean}\left(\log\pi(a_i)\,A_i\right)
$$

不需要 critic（value network）。代价是每个 prompt 要采样多次，组大小 G 影响
方差：G 太小 advantage 噪声大，G 太大采样成本高。

### PPO clip

$$
\text{loss}=-\operatorname{mean}\left(
\min\left(
\text{ratio}\cdot A,\;
\operatorname{clip}(\text{ratio},1-\varepsilon,1+\varepsilon)\cdot A
\right)
\right)
$$

## 练习

1. 手推 DPO loss 对 `log pi(y_w)` 的偏导，并解释 `beta -> 0` / `beta -> inf`
   两个极限的行为。
2. 在 `toy_demo.py` 里把 `group_size` 改成 2/4/32，记录收敛步数和方差；
   画一条“group size vs 收敛步数”的表。
3. 实现 **DAPO 的 clip-higher**（非对称 clip）或 **Dr. GRPO**（去掉 std
   归一化）的一个变体，说明它解决什么问题。
4. 把 bandit 换成有 4 个 context 的任务，验证 GRPO 仍然收敛；再故意把某一组
   reward 全设为相同值，观察 advantage 是否全零。
5. 面试题：PPO/DPO/GRPO 各自需要什么模型、什么数据、什么在线采样成本？
   为什么 R1 类工作偏向 GRPO 而不是 PPO？

## 常见错误

- DPO 的参考 log-prob 用了当前策略：必须来自冻结的 reference model。
- GRPO 的 std 用了 `ddof=1` 或忘记加 `eps`：单成员组会除零。
- 把 `-log p * A` 当成完整 PPO：缺少 importance ratio 和 clip。
- 以为 GRPO 不需要采样：它省掉 critic，但每个 prompt 仍要采一组回答。
- 用训练 reward 的均值当 baseline 却不减去它：advantage 会有偏。

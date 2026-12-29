# P0 书面题（闭卷，CS336 Assignment 1 风格）

> 学习规则：**先闭卷写，再看参考实现**；作答时**关闭 AI（Artificial Intelligence，人工智能）自动补全**，不要先看 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 或本目录的校验/参考代码。写完后再运行相关脚本核对数字，并按 rubric 自评。
> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 BPE = Byte Pair Encoding，字节对编码；CE = Cross-Entropy，交叉熵；GPT = Generative Pre-trained Transformer，生成式预训练 Transformer）。
> 对应任务卡：[`TASK.md`](TASK.md)；命令与文件说明：[`README.md`](README.md)；原理背景：[`KNOWLEDGE.md`](KNOWLEDGE.md)。

建议把 5 题的答案写到 `workspace/projects/p0_nanogpt_bridge/questions_answers.md`（先独立作答，再对照 rubric 修订；可附上你运行得到的数字和命令）。每题建议 150–300 字，公式、数字与实验证据比空泛描述更有说服力；满分 15 分（每题 0–3 分），自评规则见 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)。书面题是附加练习，不改变 L1–L4 里程碑阈值。

## Q1. BPE（Byte Pair Encoding，字节对编码）与字符级 tokenizer 的取舍

先完成（闭卷实现）`bpe_lab.py --init` 生成的 `bpe_impl.py` 并运行 `python learning_env/projects/p0_nanogpt_bridge/bpe_lab.py --check`，记录输出里的 bytes / char / BPE 对比表（本机打包 mini 语料上 BPE 训练得到 V=320：256 个基础字节 + 64 次合并；语料 1472 字符，BPE 编码 492 个 token）。

1. 说明 byte-level BPE 为什么对任意 Unicode 字符串都没有 OOV（Out-of-Vocabulary，词表外），以及为什么 `decode` 必须先把 bytes 拼完再以 UTF-8 解码（非法字节用 `errors="replace"`），而不是逐 token 单独解码。
2. 对比字符级（char）与字节级 BPE 在以下方面的取舍：词表大小 V、序列长度与固定上下文窗口能覆盖的字符数、embedding 与 LM（Language Model，语言模型）head 参数量、每 token 随机基线 `ln(V)`、以及不同 tokenizer 的 CE（Cross-Entropy，交叉熵）能否直接比较。用对比表中的实测数字说明为什么“每 token loss”不可跨 tokenizer 直接比较，并给出一种按每字符（per-char）对齐的公平比较方式（提示：`ln(V) × tokens/char`）。
3. 各举一个反例：字符级 tokenizer 的一个优点；BPE 预分词或合并顺序（merge order）处理不当时可能出现的边界问题（例如前导空格、跨 pre-token 合并不应发生、`encode` 按 merges 创建顺序应用而不是贪心最长匹配）。

## Q2. 为什么用 Pre-LN（Pre-Layer Normalization，前置层归一化）与残差流

参考 `model.py` 的 `Block` 与 `GPT`（smoke：`n_layer=3, n_head=4, n_embd=96`），回答：

1. 写出 Post-LN（Post-Layer Normalization，后置层归一化）与 Pre-LN 两种 block 的公式（`x <- ...`），并说明 LN（Layer Normalization，层归一化）在 `(B,T,C)` 上沿哪个维度统计均值/方差。
2. 从梯度路径解释：残差连接如何形成“残差流”（residual stream），Pre-LN 为什么让梯度更直接地回传到浅层、对深层训练和 warmup 更不敏感；Post-LN 的梯度为什么要多穿过每层的 LN 雅可比，容易出现什么问题。
3. 为什么 Pre-LN 结构最后仍需要一个 `ln_f` 才能接 `lm_head`？如果把 LN 移到残差之后、或删掉残差，会发生什么？
4. 顺带说明现代模型常用的 RMSNorm（Root Mean Square Layer Normalization，均方根层归一化）与 LayerNorm 的一个公式差别（见 `closed_book.py --init` 生成的 `rmsnorm` 签名），以及它不中心化（不减均值）意味着什么。

## Q3. AdamW（Adam with decoupled Weight decay，解耦权重衰减的 Adam）的解耦权重衰减与 L2 正则

参考 `train.py` 的优化器设置（`betas=(0.9, 0.95)`、`weight_decay=0.05`）和 `closed_book.py --init` 生成的 `adamw_step` docstring：

1. 写出 AdamW 一步更新的完整公式：一阶/二阶动量 `m_t`、`v_t`、偏差修正 `m_hat`、`v_hat`、参数更新 `theta <- theta - lr * (...)`，标明 `eps` 与 `weight_decay` 的位置。
2. 解释“解耦权重衰减”与“把 `lambda * theta` 加进梯度再做 Adam（即 L2 正则）”的区别：L2 项会怎样进入 `m_t`、`v_t` 并被自适应分母 `sqrt(v_hat) + eps` 缩放？为什么这种耦合会让不同梯度尺度的参数受到不一致的有效衰减？解耦写法为什么更好调？
3. 用 `closed_book` 的边界情形推导：若 `step=1`、`g=0`、`m=v=0`，AdamW 一步后参数变成什么？由此说明 `weight_decay` 是直接乘在参数上（`p*(1 - lr*wd)`）而不是只依赖梯度。
4. 指出一个实现细节错误（例如先更新 `p` 再用更新后的 `p` 做 weight decay、忘记偏差修正、或忘记跳过 `grad is None` 的参数）分别会导致什么偏差。

## Q4. Warmup、cosine 学习率调度与梯度裁剪

参考 `train.py` smoke 默认配置（450 步、`lr=3e-3`、`min_lr=3e-4`、warmup=40、`grad_clip=1.0`）以及 `closed_book.py --init` 中 `cosine_lr` / `clip_grad_norm_` 的规格：

1. 写出 `cosine_lr(step, total_steps, warmup_steps, max_lr, min_lr)` 的三段行为：`step < warmup_steps` 时、`warmup_steps <= step < total_steps - 1` 时、`step >= total_steps - 1` 时，并给出 smoke 设置下第 0 步、第 39 步、第 40 步与最后一步（第 449 步）的值（或表达式）。
2. 解释为什么 Adam 类优化器需要 warmup（早期二阶动量估计噪声、梯度大时步长可能失控），以及 cosine 衰减到 `min_lr` 相比全程固定 lr 的好处与代价；如果 warmup 太短或峰值 lr 太大，训练曲线可能出现什么现象？
3. 说明梯度裁剪的语义：对所有参数梯度计算全局 L2 范数（global norm），当 `total > max_norm` 时按 `max_norm / (total + 1e-6)` 统一缩放所有梯度（保持方向、就地修改），并返回裁剪前的 `total`。解释为什么用全局范数而不是逐张量裁剪，以及梯度裁剪不能解决哪些问题（如错误符号、坏数据、lr 量级错误）。
4. 先预测再验证：把 warmup 从 40 降到 0、或把 `grad_clip` 设为 0（关闭），smoke 前 100 步 train loss 曲线可能怎样变？写出一个 1–2 步的验证命令或对照设计（无需真的改仓库文件）。

## Q5. 权重绑定、train/val 差距与 temperature 采样

参考 `model.py` 的 `GPTConfig(tie_weights=True)`、`train.py` smoke 实测（最终 train_loss 0.3853、val_loss 0.3898；单 batch 过拟合 loss 0.0084）和 `sample.py` / `KNOWLEDGE.md` §8：

1. **权重绑定**：说明 `lm_head.weight = wte.weight` 共享了什么、为什么能省参数（用 smoke 的 `V=29, C=96` 计算绑定前后的参数量差），以及它在数据效率/正则化上的直觉。绑定时输入查表与输出打分都会给同一张量贡献梯度，工程上要注意什么（例如手动遍历参数或优化器 state 时不要重复/漏算）？
2. **train/val 差距**：smoke 最终 train_loss 与 val_loss 只差约 0.005，为什么这个任务上差距这么小？而单 batch 过拟合能把 loss 压到 0.0084，这两个事实一起说明模型容量与泛化的什么关系？列出 3 种诊断：train 低 val 高、train 与 val 都高、val 曲线先降后升，分别说明什么、可采取什么措施（固定验证 batch、dropout、数据量、正则化等）。
3. **temperature / top-k 采样**：写出带 temperature $\tau$ 与 top-k 的采样分布公式，说明 $\tau<1$、$\tau>1$、$\tau\to 0$（贪心）对多样性、重复与错误率的影响；为什么贪心容易陷入循环？比较高/低 temperature 输出时，必须固定哪些东西？为什么“temperature 太高导致乱码”不能直接推出“模型没学会”？

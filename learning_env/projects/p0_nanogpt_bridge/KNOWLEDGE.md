# P0 知识详解 · nanoGPT 从零训练（字符级 GPT）

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 GPT = Generative Pre-trained Transformer，生成式预训练 Transformer；MHA = Multi-Head Attention，多头注意力）。

> 对应任务卡：[`TASK.md`](TASK.md)
> 本项目代码与命令：[`README.md`](README.md)
> 本文讲解本项目涉及的**知识**，不是任务清单；分关、门禁与交付物见任务卡。

## 0. 知识地图

| # | 知识点 | 对应代码 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | 自回归语言模型与 next-token CE | `model.py` 的 `GPT.forward` | 能手推 `L = -(1/T)Σlog p`，说出 `ln(V)` 基线 |
| 2 | 因果自注意力与形状 | `CausalSelfAttention` | 能画 `(B,T,C)→(B,H,T,hd)→(B,H,T,T)` 链路 |
| 3 | 多头注意力与 `Wo` | `CausalSelfAttention` | 能解释分头/合头为什么先 transpose 再 reshape |
| 4 | MLP / GELU / SwiGLU | `MLP` | 能算参数量并说出两种 FFN 的区别 |
| 5 | 残差 + LayerNorm（Pre-LN） | `Block`、`ln_f` | 能解释 Pre-LN 为什么梯度更稳 |
| 6 | token/位置嵌入与权重绑定 | `GPT.__init__` | 能算 embedding 与 tied LM head 的参数 |
| 7 | 训练循环：AdamW、warmup/cosine、梯度裁剪 | `train.py` | 能解释每个超参的作用与 token 预算 |
| 8 | 采样：temperature / top-k | `GPT.generate`、`sample.py` | 能预测参数变化对输出的影响 |
| 9 | 为什么先做字符级 | `data.py` | 能说出字符级的好处与局限 |
| 10 | 与 Month 02 / Month 03 的对应 | 整个目录 | 能指出每个模块如何替换成变体 |
| 11 | 闭卷 from-scratch 组件（RMSNorm/SwiGLU/CE/调度/裁剪/AdamW/checkpoint） | `closed_book.py` | 能闭卷写出公式与边界条件，通过 16 项检查与静态禁用检查 |
| 12 | byte-level BPE 与 tokenizer 对比 | `bpe_lab.py` | 能实现训练/编码/解码，解释压缩比与 `ln(V)` / 每字符 loss 换算 |
| 13 | 墙钟预算榜单与奖牌校准 | `challenge.py` | 能解释固定验证 batch、墙钟 vs 固定步数、阈值余量与调参 |

## 1. 自回归语言模型与 next-token CE

### 为什么需要

语言模型（LM，Language Model，语言模型）要回答一个问题：给定前文，下一个 token 是什么概率分布。把这个问题在整段文本上连乘，就得到整段文本的概率。GPT 类模型不直接建模整句，而是用链式法则拆成“每个位置预测下一个 token”的分类问题——这就是**自回归**（autoregressive）：一次只预测一个 token，再把预测接回输入。

### 原理与公式

对 token 序列 $x_1,\dots,x_{T+1}$：

$$
p(x_1,\dots,x_{T+1})=\prod_{t=1}^{T}p(x_{t+1}\mid x_1,\dots,x_t)
$$

训练时用 teacher forcing：把真实前缀一次性喂进去（mask 保证不看未来），所有位置**并行**算 logits，再和右移一位的 targets 做交叉熵（CE，Cross-Entropy，交叉熵）：

$$
\text{logits}=f_\theta(x_{1:T})\in\mathbb{R}^{B\times T\times V},\qquad
L=-\frac{1}{BT}\sum_{b,t}\log\operatorname{softmax}(\text{logits}_{b,t})_{y_{b,t}}
$$

其中 $y_{b,t}=x_{b,t+1}$。如果模型完全随机、在 $V$ 个字符上均匀猜测，则 $p=1/V$，损失恰好是

$$
L_{\text{random}}=\ln V
$$

这就是本项目的**随机基线**：smoke 预设字符表 29 个字符，$\ln 29\approx 3.3673$。困惑度（PPL，Perplexity，困惑度）$=\exp(L)$，可以理解为“模型平均在多少个候选里犹豫”；基线 PPL 就是 29。

### 形状

```text
idx:      (B, T)        int64，取值 0..V-1
targets:  (B, T)        int64，y[:, t] = 连续语料里的下一个字符
logits:   (B, T, V)
loss:     ()            标量；F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))
```

### 例子（smoke 预置实测）

- 初始化时 val loss ≈ 3.41（PPL ≈ 30.4），接近 $\ln 29=3.367$；
- 450 步后 val loss ≈ 0.390（PPL ≈ 1.48），即基线的 11.6%；
- 所以里程碑 L2**条件**是 val loss ≤ 0.50 × 基线 = 1.6836，L3 条件之一是 val loss ≤ 0.25 × 基线 = 0.8418。

### 常见错误

- **错位两次**：`get_batch` 已经让 `y = x` 右移一位；模型里不要再 shift。
- **reshape 顺序错**：`logits.view(-1, V)` 与 `targets.view(-1)` 必须逐位置对齐（`reshape` 等价，因为 logits 末维是 V）。
- **loss 除以了错误的数量**（比如 batch 数而不是 token 数）——`F.cross_entropy` 默认对全部元素取均值，不需要再手动平均。
- 用一个模型的 loss 和另一个**不同词表**的 loss 直接比较（基线 $\ln V$ 不同）。

## 2. 因果自注意力（带形状）

### 为什么需要

自回归要求位置 $t$ 的预测只能依赖 $\le t$ 的信息。但训练时为了并行，我们把整段 $x_{1:T}$ 一起送进 Transformer；如果没有约束，位置 $t$ 会直接“看到”$x_{t+1}$，任务退化成抄答案。**因果掩码**（causal mask）在 softmax 前把 $j>i$ 的分数置为 $-\infty$，让每个位置只聚合自己和左侧。

### 公式与形状

```text
x:      (B, T, C)
q,k,v = x @ W_qkv 后 split 成三份 (B, T, C)
q,k,v → view(B, T, H, hd) → transpose(1, 2) → (B, H, T, hd)   # hd = C / H
scores = q @ k.transpose(-2, -1) / sqrt(hd)     → (B, H, T, T)
scores = scores.masked_fill(mask_upper_tri, -inf)
attn   = softmax(scores, dim=-1)                 → (B, H, T, T)
out    = attn @ v                                → (B, H, T, hd)
out    → transpose(1, 2).contiguous().view(B, T, C) → c_proj → (B, T, C)
```

- 掩码是 `torch.triu(ones(T, T, dtype=bool), diagonal=1)`：**保留对角线**（位置可以看自己），严格上三角才是 True（被屏蔽）。
- 掩码在模块初始化时在 CPU（Central Processing Unit，中央处理器）上建好并注册成 buffer（`persistent=False`，不进 state_dict），随 `.to(device)` 一起搬走——避免在 MPS（Metal Performance Shaders，Apple 的 GPU 计算后端）上调用 `triu` 的兼容风险。
- 除以 $\sqrt{hd}$ 的原因见 Month 02：点积方差随维度线性增长，不缩放会让 softmax 饱和。

### 例子

- smoke：`B=24, H=4, T=64, hd=24`，每层注意力分数张量是 `(24, 4, 64, 64)`，约 39.3 万个 float32（约 1.5 MB），比同层激活 `(24, 64, 96)` 的 14.7 万个元素还大；这就是 Month 02 说的 $T^2$ 项。
- 自检里的因果测试：把位置 `cut` 的输入 token 换掉，`logits[:, :cut]` 必须**完全不变**（实测最大差 0.0），而 `logits[:, cut:]` 必须变化（实测 0.54）——同时验证“没有泄露”和“扰动确实生效”。

### 常见错误

- mask 放在 softmax **之后**：行和不再为 1，相当于偷偷把概率质量丢掉。
- `diagonal=0`：把对角线（自己）也屏蔽，早期位置整行 $-\infty$ → NaN。
- 广播轴错：`(T, T)` 掩码遮 `(B, H, T, T)` 时直接写 `mask` 会按最后一维对齐，应写 `mask[:T, :T]`（或用 `(1,1,T,T)` 形状）。
- 用 `-1e9` 可以跑，但现代 PyTorch 用 `float("-inf")` + `masked_fill` 更干净；每一行至少有对角线合法，不会整行 `-inf`。

## 3. 多头注意力

### 原理

Month 02 已经推过：把 $C=d_{\text{model}}$ 维拆成 $H$ 个头，每个头在 $hd=C/H$ 的子空间里独立做注意力，最后拼接再过输出投影 $W_o$。注意 `c_attn` 是**一次**算出 `3C` 维再 split，不是三个独立矩阵乘；数学上等价，实现更快。

### 形状与参数量

- smoke：`C=96, H=4, hd=24`；`c_attn: Linear(96, 288, bias=False)`，`c_proj: Linear(96, 96, bias=False)`。
- 每层注意力参数 $=3C^2+C^2=4C^2=4\times 96^2=36{,}864$。
- 合头时 `transpose(1, 2).contiguous().view(B, T, C)`：先换回 `(B, T, H, hd)` 再合并；顺序反了会把不同头的通道搅在一起。
- `Wo` 不能省：它把各头的信息重新混合并映射回残差流维度。

### 常见错误

- 分头时把 `(B, T, H, hd)` 当成 `(B, H, T, hd)`，忘了 `transpose(1, 2)`。
- 把 `hd` 写成 `d_model`（缩放用错）。
- 以为多头的头数是“模型宽度”，忘了 `H * hd = C`。

## 4. MLP：GELU 与 SwiGLU

### 为什么需要

注意力负责**跨位置**混合信息；每个位置内部还需要一个非线性的逐位置变换来加工特征，这就是前馈网络（FFN，Feed-Forward Network，前馈网络）/ 多层感知机（MLP，Multi-Layer Perceptron，多层感知机）。它对每个 `(b, t)` 独立作用，不跨 token。

### 两种写法

本项目的 `MLP` 是 GPT-2 风格：升维 4 倍、高斯误差线性单元（GELU，Gaussian Error Linear Unit，高斯误差线性单元）激活、再降维：

$$
\operatorname{MLP}(x)=W_2\,\operatorname{GELU}(W_1 x),\qquad
C\to 4C\to C
$$

$$
\operatorname{GELU}(x)=x\,\Phi(x)\approx 0.5x\left(1+\tanh\sqrt{\tfrac{2}{\pi}}\,(x+0.044715x^3)\right)
$$

现代开源模型（Llama 3、DeepSeek-V3 等）多用 SwiGLU（Swish-Gated Linear Unit，Swish 门控线性单元）：三条矩阵，两个升维投影做逐元素门控，再用降维投影回去：

$$
\operatorname{SwiGLU}(x)=W_2\left(\operatorname{SiLU}(W_1x)\odot W_3x\right),\qquad
\operatorname{SiLU}(z)=z\,\sigma(z)
$$

- SwiGLU 的隐藏维通常取约 $\tfrac{8}{3}C$（并对齐到 8 的倍数），使总参数量与 $4C$ 的 GELU MLP 接近（都是约 $8C^2$）。
- `SOURCES.md` §2 记录：SwiGLU 在同算力下质量更好（arXiv:2002.05202）；Month 08 脚手架已经用 SwiGLU。本项目故意用 GPT-2 的 GELU，保持与 nanoGPT 结构一致、便于逐行对照。

### 参数量例子

- smoke：$C=96$，隐藏维 $4C=384$；每层 MLP 参数 $=C\cdot 4C + 4C\cdot C=8C^2=73{,}728$（无 bias）。
- 每层总参数：LN $2\times 2C=384$ + attn $36{,}864$ + MLP $73{,}728$ = **110,976**。

### 常见错误

- 把 `F.gelu` 写成 `torch.relu` 还能跑，但和 GPT-2 配方不一致；做对照时要写清。
- SwiGLU 忘了“两条升维都来自同一个 x”（不是串联）。
- 误以为 MLP 会跨 token 混合——不会，跨 token 只在 attention。

## 5. 残差 + LayerNorm（Pre-LN）

### 原理与公式

层归一化（LN，Layer Normalization，层归一化）对每个 token 的最后一维 $C$ 做标准化，再乘可学习缩放 $\gamma$、加偏置 $\beta$：

$$
\operatorname{LN}(x)=\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta,\qquad
\mu,\sigma^2 \text{ 在最后一维上统计}
$$

Pre-LN（Pre-Layer Normalization，前置层归一化）把 LN 放在子层**之前**，残差主干保持干净：

$$
x\leftarrow x+\operatorname{Attn}(\operatorname{LN}_1(x)),\qquad
x\leftarrow x+\operatorname{MLP}(\operatorname{LN}_2(x))
$$

全部 block 之后再做一次 `ln_f` 才送进 `lm_head`。对比 Post-LN（Post-Layer Normalization，后置层归一化）$x\leftarrow\operatorname{LN}(x+\operatorname{Sublayer}(x))$：Pre-LN 的梯度可以沿残差捷径直接回传到浅层，不需要穿过每层的 LN 雅可比，深层训练更稳、对 warmup 不敏感；`SOURCES.md` §2 记录 Pre-LN 让 BERT 预训练约快 40%（arXiv:2002.04745）。

- 现代模型常把 LN 换成均方根层归一化（RMSNorm，Root Mean Square Layer Normalization，均方根层归一化）：不减均值、只除均方根，Llama/Qwen/DeepSeek 等采用（`SOURCES.md` §2）。
- 形状：LN 不改变 `(B, T, C)`；统计的是最后一维 C，不是 T 或 B。

### 常见错误

- 把 LN 写成对序列维 T 归一化（`LayerNorm` 默认最后一个维度，一般不会错，但手写时容易搞反）。
- 忘记最终 `ln_f`：block 输出直接进 `lm_head`，logits 尺度会漂。
- 在 `ln_1(x)` 外面又加残差（`x + x + attn(...)`）。
- 残差分支不是恒等初始化也没关系，但深度大时 GPT-2 会把残差输出投影按 $0.02/\sqrt{2L}$ 缩小初始化（本项目照做）。

## 6. Token 嵌入、位置嵌入与权重绑定

### 原理与形状

```text
wte: Embedding(V, C) → 查表 (B, T, C)
wpe: Embedding(block_size, C) → 取前 T 行 (T, C) → 广播加
x = dropout(wte(idx) + wpe(arange(T)))          # (B, T, C)
...
logits = lm_head(ln_f(x))                       # Linear(C, V, bias=False) → (B,T,V)
```

- 注意力本身对顺序不敏感，位置嵌入把“第几个字符”注入残差流；本项目用**可学习**位置表 `wpe`（GPT-2 做法），窗口受 `block_size` 限制，超出会报错。Month 03 的 RoPE（Rotary Position Embedding，旋转位置编码）改成旋转 Q/K，不占位置表参数，且能处理训练长度外的相对位置。
- **权重绑定**（weight tying）：当 `tie_weights=True` 时 `lm_head.weight = wte.weight`，输入查表与输出打分共用同一个 `(V, C)` 矩阵。直觉：两者都在 token 身份与 `C` 维语义空间之间做映射。节省 $V\cdot C$ 个参数；词表大时收益巨大（Month 08 的 `small_100m`：$32000\times 768\approx 24.6$M）。

### 参数量例子（smoke，`V=29, T=64, C=96, H=4, L=3`）

| 项 | 公式 | 参数 |
| --- | --- | --- |
| token embedding | $V\cdot C=29\times 96$ | 2,784 |
| positional embedding | $T\cdot C=64\times 96$ | 6,144 |
| 每个 block | $4C^2+8C^2+4C$ | 110,976 |
| 3 个 block | $3\times110{,}976$ | 332,928 |
| final LN | $2C$ | 192 |
| lm_head（tied） | 复用 wte | 0 |
| **合计** | | **342,048** |

非嵌入参数 333,120（$342{,}048-2{,}784-6{,}144$）。mac 预设（`L=6, H=6, C=384, T=256`）合计 **10,736,256**。

### 常见错误

- 权重绑定后把 `lm_head` 再单独初始化/再放进优化器一次（`model.parameters()` 会自动去重，但手动遍历 `named_parameters()` 的值时要注意共享）。
- 冻结 `wte` 却忘了 `lm_head` 也被冻结。
- 用 `wpe` 时位置从 1 开始或忘了 cutoff（`generate` 里要 `idx[:, -block_size:]` 裁剪）。
- 把 embedding 替换成 one-hot 矩阵乘（数学等价，但浪费算力）。

## 7. 训练循环：AdamW、warmup/cosine、梯度裁剪

### 优化器与调度

- **AdamW**（Adam with decoupled Weight decay，解耦权重衰减的 Adam）：一阶/二阶动量 `betas=(0.9, 0.95)`；权重衰减不混进梯度，而是直接缩权重：$\theta\leftarrow\theta-\eta\,( \hat m/(\sqrt{\hat v}+\epsilon)+\lambda\theta)$。本项目对全部参数用 `weight_decay=0.05`。
- **warmup + cosine**：前 `warmup` 步学习率（LR，Learning Rate，学习率）从 0 线性升到峰值 `peak_lr`，之后按余弦降到 `0.1 × peak_lr`。warmup 防止早期 Adam 二阶统计不稳时迈大步；cosine 让后期小步收敛。smoke：`lr=3e-3 → 3e-4`，warmup=40 步。
- **梯度裁剪**：每步 `clip_grad_norm_(params, 1.0)`，把所有参数梯度拼成的全局 L2 范数截到 1.0，抑制偶发 loss spike。
- **token 预算**：每步 token 数 $=B\cdot T=24\times64=1536$；450 步共 **691,200** token（字符）。对照 `SOURCES.md` §3 的 $6ND$ 估算：$6\times342{,}048\times691{,}200\approx1.42\times10^{12}$ FLOPs（约 1.4 TFLOPs）；本机 CPU（Central Processing Unit，中央处理器）实测 18.8–26.6 s 跑完，约 53–75 GFLOPS 有效吞吐。

### 实测轨迹（smoke，seed=0）

| step | train_loss | val_loss | 事件 |
| --- | --- | --- | --- |
| 0（初始化） | — | 3.4129 | 接近基线 3.3673 |
| 25 | 1.85 | 1.7580 | |
| 50 | 1.35 | 1.2567 | 解锁 L2（≤ 1.6836） |
| 125 | 0.80 | 0.8215 | val 首次低于 L3 线 0.8418 |
| 175 | 0.59 | 0.5995 | 解锁 L3（词形合法率达标） |
| 450 | 0.39 | 0.3898 | 最终；基线 11.6% |

### 可复现性与设备

- 模型初始化 `torch.manual_seed(seed)`；训练 batch 用 `np.random.default_rng(seed+1)`；验证 batch 用 `seed+2` 且**固定复用**；采样用 `seed+777`。同一台机器同一设备下 `seed=0` 两次运行结果逐位一致（本机实测两次 val_loss 均为 0.3898）。
- CPU / MPS / CUDA（Compute Unified Device Architecture，统一计算设备架构）都用 **float32**；不用 float64（MPS 不支持），不用 CUDA 专属算子。MPS 上多线程归约顺序不同，结果可能与 CPU 有微小数值差，同 seed 只是近似复现。
- 设备由 `pick_device("auto")` 决定：MPS > CUDA > CPU；显式 `--device cpu` 可强制回退。

### 常见错误

- lr 太大 → loss 震荡/NaN；先看 warmup 与梯度范数。
- 忘记 `optimizer.zero_grad(set_to_none=True)`（梯度累积）。
- 评估时忘记 `model.eval()` / `torch.no_grad()`，dropout 让 val loss 抖动。
- 每次评估重新随机抽验证 batch，导致曲线噪声大、不可比。
- 只报告最后一个 batch 的 train loss：拿最近 20 步均值更稳。

## 8. 采样：temperature 与 top-k

### 公式

自回归采样每一步只用最后一个位置的 logits $z\in\mathbb{R}^{V}$：

$$
p_i=\frac{\exp(z_i/\tau)}{\sum_j\exp(z_j/\tau)},\qquad i\in\operatorname{TopK}(z,k)
$$

- **temperature $\tau$**：$\tau<1$ 让分布更尖（更保守、更接近高频套路）；$\tau>1$ 让分布更平（更多样、更易出错）；$\tau\to0$ 退化为贪心（argmax）。
- **top-k**：只保留 logits 最大的 $k$ 个 token，其余置 $-\infty$ 再 softmax；$k=1$ 等价贪心，$k\ge V$ 或关闭等价于不截断。
- 本项目 **没有**实现 top-p（nucleus）采样，留给练习。

### 实测对比（同一 checkpoint，`--prompt "the "`，`--max_new_tokens 80`）

| 参数 | 输出片段 |
| --- | --- |
| $\tau=0.5$, top_k=5 | `the moon sees a fox. the fish chases the moon. the dog finds the sun.` |
| $\tau=0.0$（贪心） | `the fish sees the sun. the sun finds the fish. the fish is soft and old.` |
| $\tau=1.2$, top_k 关闭 | `the big sun moon by the lake. the bird likes the moon on the hill.` |

注意贪心模式容易重复（`the fish ... the fish`），这正是训练/推理里常用 temperature + top-k 的原因。

### 实现细节与常见错误

- `generate()` 每步把前缀裁到 `block_size` 再整段重算，复杂度随长度 $O(T^2)$；**没有 KV（Key-Value，键值）cache**。Month 03 会给注意力加 cache，把每步降到只算新 token 的 Q/K/V。
- 采样要 `model.eval()` 且 `@torch.no_grad()`；本项目 `generate` 内部做了 train/eval 恢复。
- 固定 `temperature`、`top_k`、`seed` 再比较不同 checkpoint，否则差异无法归因。
- $\tau=0$ 直接相除会得到 NaN/报错——本实现把 `temperature <= 0` 分支成 argmax。
- 生成结果按 `block_size` 截断时可能停在半个词上（如 `a fox sees the r`），做“词形合法率”时最后一个残词会计入分母。

## 9. 为什么先做字符级

- **词表小**：mini-English 字符表 29 个（换行、空格、a–z、句点），`wte` 只有 2,784 个参数，`lm_head` 输出 29 维，CPU 上几百步就能看到可读文本，反馈极快。
- **零依赖、可离线**：不用下载或训练分词器；`--data` 任意文本文件，词表从文件字符自动构建。
- **每个字符都是 token**：形状小到可以手算（`(24, 64, 29)`），因果掩码、位置嵌入、交叉熵都能直接观察。
- **局限**：真实大模型用子词 tokenizer（如 BPE（Byte Pair Encoding，字节对编码）/WordPiece），每个 token 平均携带多个字符的信息；**字符级 loss 数值不能和子词模型的 loss 直接比较**，`ln(V)` 基线也不同。字符级只用于建立机制手感，token 预算、吞吐、loss 规模的直觉要回到 Month 08—15 的子词/token 级实验。

## 10. nanoGPT 与 Month 02 / Month 03 概念的对应

nanoGPT（Karpathy 的开源极简 GPT 训练项目）按 GPT-2 的结构与配方（可学习位置嵌入、Pre-LN、GELU、无 bias 线性层、权重绑定）写了一个可读的训练/采样仓库，常以 char-level 莎士比亚作入门语料。`SOURCES.md` §3 也记录了同作者的 llm.c：GPT-2 124M / 10B FineWeb tokens，8×A100 约 90 分钟、8×H100 约 45 分钟。本项目的 `model.py` 是**自包含的教学重写**（不是官方代码拷贝），结构对齐 GPT-2，方便逐个模块对应前两个月：

| 本项目 | Month 02（已学） | Month 03 / 后续（要学） |
| --- | --- | --- |
| `CausalSelfAttention.forward` | MHA（Multi-Head Attention，多头注意力）forward、`1/√dk`、分头/合头、mask 在 softmax 前 | 把 `n_head` 推广成 `n_head`/`n_kv_heads` 的 GQA（Grouped-Query Attention，分组查询注意力）/MQA（Multi-Query Attention，多查询注意力）；MLA（Multi-head Latent Attention，多头潜在注意力） |
| `causal_mask` buffer | 因果掩码 | 同上；KV cache 下 mask 偏移 |
| `wpe` 可学习位置表 | 位置编码注入方式 | 换成 RoPE：只旋转 Q/K，不碰 V，支持相对位置 |
| `Block` 的 Pre-LN + residual | Pre/Post-LN 梯度对比 | 现代模型换 RMSNorm |
| `MLP` 的 GELU | FFN 结构 | SwiGLU（Month 08 已用） |
| `lm_head.weight = wte.weight` | — | Month 08 `tie_weights` |
| `generate()` 无 cache | — | Month 03 加 KV cache，逐 token 解码与全序列一致 |
| `train.py` 的 AdamW/warmup/cosine/裁剪 | 单 batch 过拟合（Month 02 门禁） | Month 08 预训练骨架、Month 06 显存/FLOPs |

**前沿连接（事实均来自 `SOURCES.md`）**：decoder-only + causal self-attention + next-token CE 是所有主流大模型的共同主干，差别在组件与规模——Llama 3 8B/70B/405B 用 GQA 8 个 KV 头（对应 32/64/128 个 query 头）、RoPE $\theta=500{,}000$；DeepSeek-V3 671B 总参数/37B 激活，用 MLA + DeepSeekMoE + MTP + FP8，训练 14.8T tokens、约 2.664M H800 GPU-hours；Llama 3 8B 训练 15T tokens；FineWeb 英文语料 15T tokens。本项目的 smoke 只有 342,048 个参数、看 69.1 万个字符（约 2 token/参数）——规模差十余个数量级，但每一行前向/损失/采样代码的结构与大模型同构。

## 11. 常见错误清单

- 因果掩码放在 softmax 之后，或 `diagonal=0` 把自己也屏蔽。
- 分头/合头忘记 `transpose(1, 2)`，3 维张量用 `.T` 反转全部轴。
- 缩放用 `d_model` 而不是 `head_dim`，或忘记缩放。
- 位置嵌入加到 V 上（本项目加到输入残差流 `wte + wpe`，Month 03 的 RoPE 只作用 Q/K）。
- 权重绑定后重复计参数或重复交给优化器。
- 训练 batch 未按 seed 固定、验证 batch 每次重抽，loss 曲线不可比。
- 评估时忘了 `model.eval()` / `torch.no_grad()`。
- 采样时 `temperature` 过高或未固定 `top_k`，把乱码误判成模型没学会。
- 自定义 `--data` 换词表后仍用旧 checkpoint 的 `sample.py` prompt（字符不在词表会报错）。
- MPS 上混入 float64 / CUDA 专属调用；遇到不支持的算子用 `PYTORCH_ENABLE_MPS_FALLBACK=1` 回退并记下原因。

## 12. 自检

- [ ] 写出 next-token CE 公式与 `logits (B,T,V)` / `targets (B,T)` 的形状，解释 $\ln V$ 基线。
- [ ] 白板画出 `CausalSelfAttention` 从 `(B,T,C)` 到 `(B,T,C)` 的完整形状链。
- [ ] 解释 causal mask 为什么必须在 softmax 前、为什么保留对角线。
- [ ] 写出 Pre-LN block 两行公式，说出它比 Post-LN 稳的原因。
- [ ] 手算 smoke 的参数量（342,048），并说出权重绑定省了多少。
- [ ] 说出 GELU MLP 与 SwiGLU 的结构与参数差异。
- [ ] 解释 warmup、cosine 衰减、梯度裁剪分别防什么问题。
- [ ] 预测 `temperature` 与 `top_k` 变化对采样结果的影响，并用 `sample.py` 验证。
- [ ] 说出字符级 GPT 与子词大模型在词表、loss、token 预算上的区别。
- [ ] 指出把本项目升级到 GQA + RoPE + KV cache 需要改哪几处。

## 13. 延伸

- Month 02：Transformer 与 MHA 的 forward/backward 推导见 [`../month_02_transformer_mha/KNOWLEDGE.md`](../../scaffold/month_02_transformer_mha/KNOWLEDGE.md)。
- Month 03：注意力变体、RoPE、KV cache、MLA 见 [`../month_03_attention_variants/KNOWLEDGE.md`](../../scaffold/month_03_attention_variants/KNOWLEDGE.md)。
- Month 08：预训练骨架（RMSNorm、SwiGLU、RoPE、GQA）见 [`../month_08_pretrain_ablation/KNOWLEDGE.md`](../../scaffold/month_08_pretrain_ablation/KNOWLEDGE.md)。
- 事实与来源：[`../../SOURCES.md`](../../SOURCES.md) §1–§3。

## 14. 闭卷 from-scratch 组件（`closed_book.py`）

**学习规则**：先闭卷写（关闭 AI（Artificial Intelligence，人工智能）自动补全），再看参考实现与判分代码。`python closed_book.py --init` 生成 `workspace/projects/p0_nanogpt_bridge/closed_book_impl.py` 骨架（只有签名与 docstring，已存在不覆盖），补全 8 个函数后 `--check`。这样练的是面试/白板常见要求：不依赖 `torch.nn` / `torch.optim` 也能把公式写成数值稳定、边界正确的张量代码。

- **RMSNorm（Root Mean Square Layer Normalization，均方根层归一化）**：`ms = (x*x).mean(dim=-1, keepdim=True)`，`y = x / sqrt(ms + eps) * weight`；不减均值、无偏置；`eps=1e-6` 防止零向量除零，`weight` 沿最后一维广播；对 `(..., D)` 任意形状通用。
- **SwiGLU（Swish-Gated Linear Unit，Swish 门控线性单元）**：`gate = x @ W_gate^T`，`up = x @ W_up^T`，`hidden = gate * sigmoid(gate) * up`（即 `SiLU(gate) * up`，`SiLU(z)=z*sigmoid(z)`），`out = hidden @ W_down^T`；输入 `(..., C)`，`W_gate/W_up` 为 `(H, C)`，`W_down` 为 `(C, H)`；门控/升维都来自同一个 `x`，C 与 H 可不等（非整除/矩形测试）。
- **数值稳定 cross_entropy**：对 logits `(..., V)` 与 targets `(...,)`，先每行减去 `max`，`log_probs = shifted - log(exp(shifted).sum(-1, keepdim=True))`，取 target 位置后对所有位置取均值。极端 logits（±1e4）也有限，且对整体平移不变；均匀 logits 时等于 `ln(V)`。
- **cosine_lr（0-based step）**：`warmup_steps > 0` 且 `step < warmup_steps`：`max_lr*(step+1)/warmup_steps`；`step >= total_steps - 1`：`min_lr`；否则 `p = clamp((step - warmup_steps)/max(1, total_steps - 1 - warmup_steps), 0, 1)`，`lr = min_lr + 0.5*(max_lr-min_lr)*(1+cos(pi*p))`。smoke（450 步，warmup=40，3e-3→3e-4）：step 0 为 `7.5e-5`，step 39 为 `3e-3`，step 40 为 `3e-3`，step 449 为 `3e-4`。端点与 `warmup=0`、`total_steps=1` 边界都有隐藏测试。
- **clip_grad_norm_**：把所有参数的 `p.grad` 拼成一个全局向量求 L2 范数 `total`；若 `total > max_norm`，`scale = max_norm / (total + 1e-6)`，对所有梯度就地 `mul_(scale)`；**返回裁剪前的 `total`**（不是裁剪后）。全局缩放保持方向；空参数/None 梯度/零梯度都要安全，极小梯度不触发裁剪，`1e10` 量级梯度要有限。
- **AdamW（Adam with decoupled Weight decay，解耦权重衰减的 Adam）**：`m <- b1*m + (1-b1)*g`，`v <- b2*v + (1-b2)*g*g`，`m_hat = m/(1-b1^step)`，`v_hat = v/(1-b2^step)`，`p <- p - lr*(m_hat/(sqrt(v_hat)+eps) + wd*p)`。实现时先用旧 `p` 乘 `(1-lr*wd)` 再做自适应更新；跳过 `g is None`；`p/m/v` 就地更新，返回 `None`；`g` 不变。零梯度（`m=v=0`）时只剩 `p*(1-lr*wd)`（如 `p=[2,-4], lr=0.1, wd=0.5 -> [1.9,-3.8]`），说明权重衰减与自适应分母解耦。
- **checkpoint**：`save_checkpoint(path, payload)` 用 `torch.save(payload, path)`；`load_checkpoint(path)` 用 `torch.load(path, map_location="cpu", weights_only=False)`，支持嵌套 dict/list/tensor/primitive/`None`/tuple 往返与覆盖写。

**AST（Abstract Syntax Tree，抽象语法树）禁用检查**：`closed_book.py --check` 用 `ast` 静态解析实现文件，禁止 `import torch.nn`、`import torch.nn.functional`、`import torch.optim`、`from torch import nn/functional/optim` 及其别名/属性使用（如 `torch.nn.Linear(...)`、`F.relu`），只允许 torch 张量运算、`math` 与标准库；`torch.save`/`torch.load` 用于 checkpoint 例外放行。检查共 16 项 = 1 项 AST + 15 项隐藏边界测试（接口、形状、零向量、eps、极端 logits、调度端点、梯度边界、AdamW 首步/多步/零梯度/原地、checkpoint 往返等），全过写 `closed_book_pass.json`。

## 15. Byte-level BPE（`bpe_lab.py`）

**规格要点**：初始词表 `vocab[i]=bytes([i])`（i=0..255）；`vocab_size < 256` 抛 `ValueError`，`== 256` 不做合并返回空 merges；最多做 `vocab_size - 256` 次合并（无相邻对则提前停）。先用预分词正则 ` ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+`（`findall` 顺序）切 pre-token，相同 pre-token 按出现频率加权；只在 pre-token **内部**统计相邻 token 对。每轮选频次最高的对，并列取字典序最大（`max(items, key=lambda kv: (kv[1], kv[0]))`，bytes 按字节值、元组先比 a 再比 b）；对每个 pre-token 从左到右做**不重叠**合并；新 id = `256 + len(merges)`，`vocab[new_id] = a + b`。

**编码/解码**：`encode` 同样预分词，每个 pre-token 按 merges **创建顺序**依次应用（不是贪心最长匹配！例如 merges `[(b"b",b"c"), (b"a",b"b")]` 下 `"abc" -> [a, bc]`），最后用 `bytes -> id` 反查拼接；空串返回 `[]`。`decode` 按 ids 顺序拼接 `vocab[id]` 的 bytes，再一次性 `.decode("utf-8", errors="replace")`；任意 Unicode 都先转 UTF-8 字节，无 OOV（Out-of-Vocabulary，词表外），非法字节如 `[0xFF]` 得 U+FFFD。

**实测对比（打包 mini 语料，1472 字符 / 1472 UTF-8 字节 / 唯一字符 25；vocab_size=320 = 256 + 64 merges）**：

| tokenizer | V | tokens | tok/char | `ln(V)` | `ln(V)*tok/char`（nats/char 随机基线） |
| --- | --- | --- | --- | --- | --- |
| bytes | 256 | 1472 | 1.000 | 5.5452 | 5.5452 |
| char | 25 | 1472 | 1.000 | 3.2189 | 3.2189 |
| BPE | 320 | 492 | 0.334 | 5.7683 | 1.9280 |

- 语料压缩 492/1472 = 0.334x（2.99 字符/token），held-out ASCII 49/133 = 0.368x；最长 token `' chases'`（7 字节，不超过最长 pre-token 7 字节）。`ln(V_BPE)-ln(V_char)=+2.5494`，`ln(V_BPE)-ln(V_bytes)=+0.2231` nats/token——**每 token loss 不能跨 tokenizer 直接比**：V 不同所以每 token 基线不同，token 数也不同；要对齐到每字符（`CE_token * tokens/char`）或 bits/char，或报告相对 `ln(V)` 的比例并注明 tokenizer。

## 16. 墙钟预算挑战榜（`challenge.py`）

- **固定公平性**：模型同 `train.py` smoke（3 层/4 头/96 维/block 64/权重绑定，342,048 参数）；语料 `build_corpus(None, 60000, 0)`；验证 batch 固定为 12 个 `(24,64)`，`val_rng = np.random.default_rng(2)`（与训练 `--seed` / `--batch-size` 无关），评估时 `model.eval()` + `torch.no_grad()`，所以各次尝试 val CE 可比。
- **两种模式**：`--seconds S`（默认 50 s）用 `time.monotonic()` 计时，训练循环**每步前**检查 `elapsed >= S` 即停，然后评估；因此实际训练耗时略超 S（一步粒度）。`--max-steps N` 为确定性替代（同 seed/参数逐位一致），二者互斥。`--seconds` 的学习率先线性 warmup 40 步，再按实际墙钟进度（从 warmup 结束时刻到预算终点）做 cosine 衰减到 `0.1 * peak_lr`；`--max-steps` 按步数做同样的 warmup + cosine（warmup 取 `min(40, max(1, N//10))`，若 `warmup >= N` 则置 0）。
- **奖牌阈值**（固定 val 集 val CE，越低越好；随机基线 `ln(29)=3.3673`）：gold ≤ 0.40（约 0.12x 基线）、silver ≤ 0.47（约 0.14x）、bronze ≤ 0.60（约 0.18x）。本机校准：450 步确定性 0.3885（17.54 s）；1000 步确定性 0.3763（40.05 s）；20 s 快时 453 步 0.3866 / 慢时 275 步 0.4400；50 s 慢时 719 步 0.3787（总耗时 52.88 s）。阈值留了余量，正常 450+ 步都能拿 gold；20 s 成绩会随 CPU 负载在 gold/silver 间波动，属于墙钟预算的固有现象，确定对照用 `--max-steps`。
- **落盘**：`workspace/projects/p0_nanogpt_bridge/challenge_leaderboard.json` 保存 `thresholds`、`baseline`、`best`（最低 val CE 的运行）与 `runs` 历史（最多保留 200 条）；`--leaderboard PATH` 可改路径。调参者可在 `build_model()` 改结构或调 `--lr` / `--batch-size` / `--weight-decay`，但不要改固定验证 batch。附加练习与书面题（`QUESTIONS.md`、`WRITEUP_RUBRIC.md`）独立于 L1–L4，`milestones.py` 未改动。

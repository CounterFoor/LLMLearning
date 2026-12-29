# P0 书面题评分量规（WRITEUP_RUBRIC）

> 配套 [`QUESTIONS.md`](QUESTIONS.md) 使用。**先闭卷作答，再看本文件**；本文件用于自评与互评，不改变 L1–L4 里程碑，也不产生自动通过 JSON（自动徽章见 [`closed_book.py`](closed_book.py)、[`bpe_lab.py`](bpe_lab.py)、[`challenge.py`](challenge.py)）。
> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 BPE = Byte Pair Encoding，字节对编码；CE = Cross-Entropy，交叉熵；OOV = Out-of-Vocabulary，词表外；AdamW = Adam with decoupled Weight decay，解耦权重衰减的 Adam；Pre-LN = Pre-Layer Normalization，前置层归一化；Post-LN = Post-Layer Normalization，后置层归一化；LN = Layer Normalization，层归一化；RMSNorm = Root Mean Square Layer Normalization，均方根层归一化）。

## 总评规则

- 每题 0–3 分，5 题共 15 分。自评时先遮住“关键答案要点”独立作答，再逐条对照打分；答错的关键点不要给自己“辛苦分”。
- 建议等级：13–15 分 = 可以给同学讲清楚并指出常见误区；10–12 分 = 主线正确、个别细节需回看 `KNOWLEDGE.md`；7–9 分 = 能背结论但公式/数字/因果不牢，先重读对应章节再重答；0–6 分 = 先完成 `closed_book.py` 与 `bpe_lab.py` 的闭卷实现，再回来作答。
- 计入证据：公式正确、实测数字引用准确、能说出反例/常见 bug、能把结论和本仓库代码/命令对应起来。只写口号不给分。

## 每题通用 0–3 分档

| 分数 | 描述 |
| --- | --- |
| 0 | 未作答、跑题或关键结论错误（例如把 L2 与 AdamW 解耦混为一谈且无自洽解释）。 |
| 1 | 只答出术语或零散结论，缺少公式、数字或因果链；有明显概念混淆。 |
| 2 | 主线正确，公式/关键机制基本说清，但漏掉一个关键细节（如偏差修正、端点条件、OOV 的字节级理由）或数字有小错。 |
| 3 | 结论正确且完整：公式/数字准确，能解释“为什么”，给出反例或常见误区，并联系本仓库的实现/实验。 |

## Q1. BPE vs 字符级 tokenizer（0–3 分）

**关键答案要点**

- byte-level BPE 初始词表是 256 个单字节；任意 Unicode 字符串都能先编码成 UTF-8 字节序列，字节 0..255 全在词表里，所以**没有 OOV**。合并只在 pre-token 内部进行，不跨预分词边界。
- `decode` 必须把所有 token id 对应的 bytes 按顺序拼接成一个完整字节串，再一次性 `.decode("utf-8", errors="replace")`；单个 token 可能只是多字节 UTF-8 字符的一半（例如中文 3 字节被拆开），逐 token 解码会得到乱码/替换符。非法字节序列（如 `[0xFF]`）应得到 U+FFFD。
- 实测对比（打包语料）：bytes V=256、tokens=1472、`ln(256)=5.5452`；char V=25、tokens=1472、`ln(25)=3.2189`；BPE V=320（64 merges）、tokens=492、`ln(320)=5.7683`。BPE 语料压缩比 492/1472=0.334（2.99 字符/token），held-out ASCII 49/133=0.368。
- 取舍：BPE 序列更短（固定 `block_size` 覆盖更多字符、同样步数看更多字符），但 V 更大 → `wte`/`lm_head` 参数更多（以 C=96 计：char V=25 → 25×96=2,400；BPE V=320 → 30,720；P0 smoke 字符表 V=29 → 2,784），且需要训练/保存 merges；char 词表小、实现简单、可离线零依赖，但序列更长、每 token 信息更少。
- **loss 不可直接跨 tokenizer 比**：每 token CE 的随机基线是 `ln(V)`，V 不同则单位不同；同一文本切成的 token 数也不同。公平比较应换算到每字符（或每字节）：`per_char_loss = per_token_CE × tokens/char`；随机基线对比：char `ln(25)×1=3.2189` nats/char，BPE `ln(320)×(492/1472)=5.7683×0.3343≈1.9280` nats/char（BPE 的随机每字符基线更低，说明每字符分配的概率质量更大）。也可以报 bits/char 或相对基线的比例并注明 tokenizer。
- 预分词/合并顺序反例：`encode("abc")` 在 merges 为 `[(b"b",b"c"), (b"a",b"b")]` 时应得 `[a, bc] = [97, 257]`（按创建顺序），不是贪心最长匹配 `[ab, c]`；前导空格属于下一个 pre-token（如 `" the"`），跨 pre-token 的合并（如 `(b"b", b" ")` 作用于 `"ab cd"`）不应发生；重叠合并从左到右非重叠（`"aaa"` 应用 `(a,a)` → `[aa, a]`）。

**常见错误**：说 BPE “不会 OOV 因为所有单词都在词表里”（错：是字节兜底）；认为 `ln(320) > ln(25)` 所以 BPE 的 loss 一定更差/更好（没有按 token 数换算）；逐 token 解码 UTF-8；以为 `encode` 做贪心最长匹配。

## Q2. Pre-LN 与残差流（0–3 分）

**关键答案要点**

- Post-LN：`x <- LN(x + Sublayer(x))`；Pre-LN：`x <- x + Sublayer(LN(x))`（attn 与 MLP 各一个子层）。LN 对最后一维 C（特征维）统计均值和方差，对每个 `(b,t)` 独立，不跨 batch/时间混合。
- 残差流：残差连接让主干 `x` 成为加法“高速公路”，每层只学习对当前表示的增量；反向传播中 `∂x_out/∂x_in` 含恒等项 `I`，梯度可沿捷径直接回传到浅层。Pre-LN 的子层输入先归一化，但残差主路未被归一化，梯度不必每层都穿过 LN 雅可比，深层更稳定、对 warmup 和初始化更不敏感；Post-LN 的梯度需连续穿过每层 LN（及其雅可比），深层容易梯度消失/爆炸，训练更依赖 warmup 与小 lr。
- Pre-LN 输出时残差流尺度随层数累积（没有最终归一化约束），所以最后要 `ln_f` 把送到 `lm_head` 的表示归一化到稳定尺度；若把 LN 移到残差之后就是 Post-LN 风格，深度训练更不稳；若删掉残差，梯度要穿过所有子层，深层难训且各层必须从零重学恒等映射。
- RMSNorm：`y = x / sqrt(mean(x^2) + eps) * weight`（在最后一维），不减均值、无偏置；只保留缩放不变性，计算更省、实践效果接近 LN（Llama/Qwen/DeepSeek 等采用）。`closed_book` 的 `eps=1e-6` 防止零向量除零。

**常见错误**：把 LN 统计维度说成 batch/序列维；认为 Pre-LN 不需要 final LN；把 `x + Sublayer(LN(x))` 写成 `LN(x) + Sublayer(x)`；说 RMSNorm 只是“减掉均值”。

## Q3. AdamW 解耦权重衰减 vs L2（0–3 分）

**关键答案要点**

- AdamW 一步：`m_t = β1 m_{t-1} + (1-β1) g_t`；`v_t = β2 v_{t-1} + (1-β2) g_t^2`；`m_hat = m_t / (1-β1^t)`；`v_hat = v_t / (1-β2^t)`；`θ_t = θ_{t-1} - lr * (m_hat / (sqrt(v_hat) + eps) + wd * θ_{t-1})`。注意 decay 用更新前的 `θ`，等价于先乘 `(1 - lr*wd)` 再减自适应项；`grad is None` 的参数跳过；`m/v/θ` 就地更新。
- 若把 L2 写成 `g'_t = g_t + λ θ_{t-1}` 再喂给 Adam：L2 项进入 `m_t` 和 `v_t`，除以 `sqrt(v_hat)+eps` 后被自适应缩放；梯度尺度大的参数 `sqrt(v_hat)` 大，正则项被相对缩小，而梯度小的参数正则相对被放大，衰减强度与梯度尺度耦合，且历史梯度会污染权重衰减方向。解耦写法直接对参数做统一比例 `(1 - lr*wd)` 的收缩，不经过梯度/动量归一化，各参数/各步的收缩一致，`weight_decay` 可以作为独立的超参调节（smoke 用 0.05）。
- 零梯度边界：`g=0, m=v=0` 时 `m_hat=0, v_hat=0`，自适应项为 `0/(0+eps)=0`，只剩解耦衰减 `θ <- θ - lr*wd*θ = θ*(1 - lr*wd)`（任意 step 都成立；`closed_book` 测试用 `step=3, p=[2,-4], lr=0.1, wd=0.5` 验证为 `[1.9, -3.8]`，且 `m/v` 保持 0）。说明 weight decay 不依赖梯度。
- 实现错误：先用新 `p` 做 decay 会多乘一次 `(1 - lr*wd)` 或顺序错；忘偏差修正会让第 1 步步长约缩小 `(1-β1)` / `(1-β2)` 倍（`m_hat`/`v_hat` 偏差，早期步长过小/比例失衡）；把 `grad is None` 当 0 处理会错误衰减冻结参数；不就地更新会让调用方拿不到新 `p/m/v`（按 spec 须原地）。

**常见错误**：把 AdamW 写成 `p -= lr * (m_hat/(sqrt(v_hat)+eps) + λ*p)` 但 decay 用了更新后的 p（结果略有不同）；说 L2 和 decoupled 在 Adam 下完全等价（只在 SGD（Stochastic Gradient Descent，随机梯度下降）下等价）；忘记 `eps` 在 `sqrt(v_hat)` 外面而不是里面。

## Q4. Warmup、cosine 与梯度裁剪（0–3 分）

**关键答案要点**

- `cosine_lr(step, total_steps, warmup_steps, max_lr, min_lr)`（0-based step）：`warmup_steps > 0` 且 `step < warmup_steps` 时 `max_lr * (step+1)/warmup_steps`；`step >= total_steps - 1` 时 `min_lr`；否则 `progress = clamp((step - warmup_steps)/max(1, total_steps - 1 - warmup_steps), 0, 1)`，`lr = min_lr + 0.5*(max_lr-min_lr)*(1 + cos(pi*progress))`。smoke（total=450，warmup=40，max=3e-3，min=3e-4）：step 0 → `3e-3 * 1/40 = 7.5e-5`；step 39 → `3e-3 * 40/40 = 3e-3`；step 40 → progress=0 → `3e-3`（余弦起点与峰值衔接）；step 449 → `min_lr=3e-4`。（若 `total_steps=1` 或 `warmup >= total_steps` 等边界按 docstring 处理；`warmup=0` 时从余弦峰值开始。）
- Warmup 的原因：Adam 的二阶动量 `v_t` 由历史 `g^2` 的指数平均估计，初期样本少、估计噪声大且 `v_hat` 可能偏小，若一开始就用大 `lr`，归一化后的更新可能过大导致发散/spike；线性升温让早期步长小、动量统计稳定后再到峰值。Warmup 太短/峰值 lr 太大会 loss 震荡、spike 甚至 NaN；太长则浪费预算、前期收敛慢。
- Cosine 衰减：后期降低 lr 减少参数在极小值附近的抖动、细化收敛，末端 `0.1×peak` 保留少量更新能力；相比固定 lr，通常末期 val loss 更低/更稳；代价是要预设 `total_steps`（预算）且过低 lr 时后期进展慢；与 step decay 相比更平滑、超参少。
- 梯度裁剪：`total = sqrt(sum_p ||p.grad||^2)` 对所有参数梯度拼成的向量取全局 L2 范数；若 `total > max_norm`，`scale = max_norm / (total + 1e-6)`，对所有 `p.grad` 就地 `mul_(scale)`，返回裁剪前的 `total`（`closed_book` 语义）。全局裁剪保持整体梯度方向不变、只缩步长；逐张量裁剪会各自改方向/相对权重，且某张量爆炸时不能按全局预算统一处理。裁剪只防“单步过大”，不能修正梯度符号错误、坏数据、错误 loss 或本身过大的 lr（裁剪后仍可能震荡）。
- 预测示例：warmup 降到 0 可能在第 1 步就出现较大更新/早期 loss 抖动；关闭裁剪可能偶发 spike，但此小模型/小 lr 下未必明显。验证时必须固定 seed、数据顺序与评估 batch，一次只改一个变量。

**常见错误**：cosine 写成 `(1 - cos)/2` 反了方向或忘了 `min_lr` 偏置；说 warmup 是为了“防止梯度爆炸”而不提 Adam 二阶矩估计；裁剪返回裁剪后范数（spec 是裁剪前）；把裁剪说成能解决所有训练不稳定。

## Q5. 权重绑定、train/val 差距与 temperature 采样（0–3 分）

**关键答案要点**

- 权重绑定：`lm_head.weight = wte.weight`（`(V,C)`）；输入 embedding 查表与输出分类投影共享同一矩阵，梯度是两处使用的梯度之和。smoke `V=29, C=96`：tied 342,048 参数，untied 多 `V*C=2784` → 344,832；大词表时节省巨大（如 `V=32000, C=768` 省 24.6M）。共享把“token 语义向量”和“输出分类方向”耦合，起到正则/参数共享作用，小语料上更省数据、更易学；风险是输入/输出需要不同几何时受约束，且手动管理参数/优化器 state 时不要重复注册或漏掉共享张量（`torch.optim` 与 `model.parameters()` 对共享参数自动去重，自己维护列表时要检查 `weight is`）。
- train/val 差距：smoke 450 步时 train 0.3853 vs val 0.3898，差约 0.0045（很小）。原因：mini-English 是模板化小语料，train/val 同分布；模型仅 342k 参数、训练 691k 字符（约 2 token/参数），容量远不足以记住全部随机细节；dropout=0 但正则需求低；val batch 固定且仅 12 个 batch，数值噪声也小。单 batch 过拟合到 0.0084 说明模型有能力记住单批数据（L4 证明容量足够），但正常训练中泛化差距小说明任务规律可学、没有严重过拟合。
- 诊断：train 低 val 高 = 过拟合/分布差异（加数据、dropout/weight decay、早停、简化模型）；train/val 都高 = 欠拟合或优化/实现问题（加步数/容量、调 lr、查 bug）；val 先降后升 = 过拟合开始（早停/正则）。固定验证 batch 和 `model.eval()/no_grad()` 是可靠比较前提。
- 采样：`p_i = exp(z_i/τ) / sum_{j in TopK(z,k)} exp(z_j/τ)`（仅在 logits 前 k 大集合上归一化；k=1 或 τ→0 为 argmax）。τ<1 分布更尖、更保守/更易重复；τ>1 更平、输出更多样也更易语法错误/乱码；τ→0（贪心）每步取最大概率，容易进入重复循环。对比时必须固定 checkpoint、prompt、max_new_tokens、top_k 与随机 seed（以及 device/精度），否则差异不能归因；高 τ 产生乱码是采样分布变平的预期结果，不能单凭它说模型没学会，应看 val CE/低 τ 输出或训练 loss。

**常见错误**：说绑定后 `lm_head` 仍有独立参数；把 train/val 差距小直接说成“不可能过拟合”（单 batch 过拟合已证明容量可记忆）；认为 temperature 会改变模型参数/训练；说贪心“一定更好”；对比采样时换了 seed 或 top_k。

## 自评记录模板

```text
Q1: __/3  主要漏点：
Q2: __/3  主要漏点：
Q3: __/3  主要漏点：
Q4: __/3  主要漏点：
Q5: __/3  主要漏点：
总分: __/15  下一步重读/重做：
```

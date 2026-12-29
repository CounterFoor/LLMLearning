# P0 · nanoGPT 从零训练（Month 02 → Month 03 桥接）

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 GPT = Generative Pre-trained Transformer，生成式预训练 Transformer；MHA = Multi-Head Attention，多头注意力）。
> 配套材料：[`README.md`](README.md)（快速开始与命令）、[`KNOWLEDGE.md`](KNOWLEDGE.md)（原理详解）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 项目 | P0 · nanoGPT 从零训练（mini-project 轨道，必修） |
| 插入位置 | Month 02 之后、Month 03 之前（必修桥接） |
| 建议时长 | 1 周 / 4–5 个 2h 块（约 8–10h） |
| 前置 | Month 02：MHA（Multi-Head Attention，多头注意力）forward/backward、对齐测试、单 batch 过拟合 |
| 下接 | Month 03：注意力变体与 KV（Key-Value，键值）cache；之后进入下一个 mini-project（P1，见 [`../`](../)） |
| 能力重心 | 把 MHA 拼成完整 decoder-only GPT（Generative Pre-trained Transformer，生成式预训练 Transformer）、亲手训练到 loss 里程碑、采样观察 |
| 对应 JD 目标/面试考点 | 手写 MHA；解释 decoder-only 训练目标与交叉熵（CE，Cross-Entropy，交叉熵）、因果掩码、Pre-LN（Pre-Layer Normalization，前置层归一化）、残差、权重绑定、AdamW（Adam with decoupled Weight decay，解耦权重衰减的 Adam）/warmup/梯度裁剪、temperature/top-k；小模型 loss 不降时的诊断 |
| 附加徽章（可选，CS336 Assignment 1 风格） | 闭卷徽章（from-scratch 组件 + AST（Abstract Syntax Tree，抽象语法树）禁 `torch.nn`/`torch.optim`）、BPE（Byte Pair Encoding，字节对编码）练习、预算榜单与 5 道书面题；**独立于 L1–L4**，不改原有阈值与 `milestones.py` |

## 2. 能力目标

- 不看资料推导字符级 GPT 的完整前向形状链与参数量，能解释 `logits (B,T,V)`、next-token CE 与随机基线 `ln(vocab_size)`、困惑度（PPL，Perplexity，困惑度）`= exp(loss)`。
- 能手写或改造 `CausalSelfAttention`（缩放、分头/合头、因果掩码）与 `Block`/`GPT` 组装，并与参考实现对齐。
- 能使用 AdamW + warmup/cosine 余弦调度 + 梯度裁剪训练 smoke 预设，达到 L3 里程碑：验证 loss 明显低于随机基线，且采样文本词形可读。
- 能完成 L4 挑战：单 batch 过拟合 loss < 0.10，或完成一次单变量超参对照（先预测、后实验、再判定偏差）。
- 能预测并验证 `temperature` / `top_k` 对采样文本的影响，区分“模型没学会”和“采样参数不合适”。
- 能说出把当前模型升级到 Month 03 的 GQA（Grouped-Query Attention，分组查询注意力）/MQA（Multi-Query Attention，多查询注意力）+ RoPE（Rotary Position Embedding，旋转位置编码）+ KV cache 需要改哪几处。
- 附加（可选）：先闭卷（关闭 AI（Artificial Intelligence，人工智能）自动补全）手写 RMSNorm（Root Mean Square Layer Normalization，均方根层归一化）、SwiGLU（Swish-Gated Linear Unit，Swish 门控线性单元）、数值稳定的交叉熵、warmup/cosine 调度、全局梯度裁剪、AdamW 与 checkpoint，实现 byte-level BPE，并完成 `QUESTIONS.md` 的 5 道书面题（`WRITEUP_RUBRIC.md` 自评）。

## 3. 分关安排

| 关 | 目标 | 动手 | 先预测后运行 | 验收 |
| --- | --- | --- | --- | --- |
| 第 1 关 · 跑通参考实现 | 建立参照系：看懂文件分工，完整跑一遍自检与训练 | 读 `model.py`、`data.py`、`train.py`；运行 `selfcheck.py` 与默认 `train.py`；打开 `artifacts/progress.json` 对照输出 | 先写下：随机基线 `ln(29)` 约多少；初始化 val_loss 大约多少；450 步后 val_loss 会落在哪个区间（如 0.3–0.6 / 1.0 / 2.0）？再运行对照 | `selfcheck.py` 7 项 PASS、退出码 0（L1）；`train.py` 默认 smoke 打印 L1–L3 计分板与 L4 下一关提示 |
| 第 2 关 · 亲手写/改 attention + GPT | 把参考实现变成自己的：闭卷写出注意力与 GPT 组装 | 在 `workspace/projects/p0_nanogpt_bridge/` 新建 `model_my.py`：重写 `CausalSelfAttention.forward`（缩放/分头/mask/softmax/合头）、`MLP`、`Block`、`GPT.forward`；再改一个结构开关（去因果掩码 / mask 放 softmax 后 / 去 `1/√hd` / `tie_weights=False` / SwiGLU（Swish-Gated Linear Unit，Swish 门控线性单元） / 加 `n_kv_heads`） | 先写 3 条可证伪预测：去掉 causal mask 后 train loss 与采样怎么变；mask 放 softmax 后 loss 怎样；去掉 `1/√hd` 会怎样。逐个跑对照并填“实际/偏差” | 自己的实现与参考在相同权重下 logits 对齐（`atol=1e-4`）或通过等价自检；单 batch 过拟合 loss 明显下降；3 条预测均有 observed |
| 第 3 关 · 训练到 loss 里程碑 | 理解训练循环，把 val_loss 压到 L3 线以下并解释曲线 | 用 `--steps`、`--lr`、`--seed`（可选 `--data`）跑 2–3 组对照；记录每 25 步 train/val loss；在 workspace 写曲线表或图 | 先预测：val_loss 第几步跨过 L2 线（0.50×基线）与 L3 线（0.25×基线）；改小/改大 lr 后曲线形状如何变 | smoke（seed=0）达到 L3：`val_loss ≤ 0.25 × ln(V)` 且采样词形合法率 ≥ 0.80；能解释 warmup、cosine、梯度裁剪与 train/val 差距 |
| 第 4 关 · 采样与挑战关 | 会调采样参数观察模型；完成 L4，形成假设—实验—结论闭环 | `sample.py` 对比 `τ=0.5/top_k=5`、`τ=0.8/top_k=20`、`τ=1.2/top_k=0`、贪心 `τ=0`；二选一拿 L4：`train.py --challenge overfit`，或改一个超参（lr / n_layer / dropout / tie_weights）做单变量对照并 `--ablation "结论"` | 先预测：不同 τ/top_k 的多样性与出错率如何变；贪心是否容易循环；单 batch 过拟合多少步内 loss < 0.10 | 4 组采样对比表 + 解释；L4 解锁（计分板 4/4），或至少完成一次可复现的对照实验记录 |
| 附加关 · 闭卷与榜单（可选，独立于 L1–L4） | 用 CS336 A1 式 from-scratch 练习检验真正掌握，体验墙钟预算训练 | `closed_book.py --init` 后闭卷补全 `closed_book_impl.py` 再 `--check`；`bpe_lab.py --init/--check` 实现 byte-level BPE；`challenge.py --seconds 50` 与 `--max-steps 450` 跑榜单；完成 `QUESTIONS.md` 并对照 `WRITEUP_RUBRIC.md` 自评 | 先预测：闭卷组件哪些边界易错（零向量/eps/调度端点/零梯度/就地）；BPE 压缩比与 `ln(V)` 如何变；20 s / 50 s 预算能跑多少步 | 闭卷 16/16、BPE 11/11 PASS 并写 `closed_book_pass.json`/`bpe_pass.json`；榜单落 `challenge_leaderboard.json`；书面题自评记录 |

## 4. 交付物（落盘 `workspace/projects/p0_nanogpt_bridge/`）

1. `model_my.py`（或 `attention_my.py`）：自己写的 `CausalSelfAttention` / GPT 关键代码 + 对齐或自检输出。
2. `train_log.md`：`python train.py` 的最终计分板与关键日志、`artifacts/progress.json` 副本（含参数量、loss、耗时、seed、step）。
3. `sampling.md`：至少 4 组采样（temperature / top_k / 贪心）输出与 3–5 行解释。
4. `challenge_l4.md`：单 batch 过拟合曲线或单变量超参对照表（预测 → 实际 → 偏差判定），附 L4 证据（`challenge_overfit.json` 或 `--ablation` 记录）。
5. `reflection.md`：1 页复盘——loss 曲线拐点、与 Month 02/03 概念的对应、仍不懂的 2–3 个问题。
6. （附加，可选）闭卷与榜单证据：`closed_book_impl.py`、`bpe_impl.py`、`closed_book_pass.json`、`bpe_pass.json`、`challenge_leaderboard.json`，以及 `questions_answers.md` 与自评记录。

## 5. 脚手架与命令

- 目录：`learning_env/projects/p0_nanogpt_bridge/`（自包含，不 import 其他脚手架；产出只写 `workspace/projects/p0_nanogpt_bridge/`）
- 文件：`model.py`（GPTConfig/CausalSelfAttention/MLP/Block/GPT/pick_device）、`data.py`（离线确定性 mini-English 语料 + 字符 tokenizer）、`train.py`（smoke/mac 预设 + 训练循环 + 进度落盘）、`sample.py`、`milestones.py`、`selfcheck.py`、`closed_book.py`（闭卷组件骨架/检查）、`bpe_lab.py`（byte-level BPE 练习）、`challenge.py`（预算榜单）、`QUESTIONS.md` / `WRITEUP_RUBRIC.md`（书面题与评分量规）、`README.md`、`KNOWLEDGE.md`。
- 命令（仓根执行；或 `cd learning_env/projects/p0_nanogpt_bridge` 后去掉前缀）：

```bash
python learning_env/projects/p0_nanogpt_bridge/selfcheck.py
python learning_env/projects/p0_nanogpt_bridge/train.py
python learning_env/projects/p0_nanogpt_bridge/sample.py --prompt "the " --max_new_tokens 100
python learning_env/projects/p0_nanogpt_bridge/train.py --challenge overfit
python learning_env/projects/p0_nanogpt_bridge/train.py --preset mac          # 48GB Apple Silicon
python learning_env/projects/p0_nanogpt_bridge/milestones.py                 # 重新打印计分板
# 附加（可选）：先闭卷写，再看参考实现；关闭 AI 自动补全
python learning_env/projects/p0_nanogpt_bridge/closed_book.py --init
python learning_env/projects/p0_nanogpt_bridge/closed_book.py --check
python learning_env/projects/p0_nanogpt_bridge/bpe_lab.py --init
python learning_env/projects/p0_nanogpt_bridge/bpe_lab.py --check
python learning_env/projects/p0_nanogpt_bridge/challenge.py --seconds 50 --device auto
python learning_env/projects/p0_nanogpt_bridge/challenge.py --max-steps 450   # 确定性替代
```

- 常用参数：`--steps N`、`--lr`、`--device auto|mps|cuda|cpu`、`--seed`、`--data path.txt`（任意本地文本）、`--out DIR`、`--ablation "一句话结论"`；闭卷/BPE 脚本支持 `--impl PATH`、`--json PATH`（自测用）；`challenge.py` 支持 `--seconds`、`--max-steps`、`--leaderboard PATH` 与超参旋钮（默认固定验证 batch）。
- 落盘：`artifacts/model.pt`（权重 + config + 词表 + 指标）、`artifacts/progress.json`（指标 + 计分板）、`artifacts/selfcheck.json`（L1 标记）、`artifacts/challenge_overfit.json`（L4 标记）；`artifacts/` 已在本目录 `.gitignore` 中忽略。附加产出在 `workspace/projects/p0_nanogpt_bridge/`：`closed_book_impl.py`、`bpe_impl.py`、`closed_book_pass.json`、`bpe_pass.json`、`challenge_leaderboard.json`。

## 6. 正反馈里程碑与徽章

阈值都相对随机基线 `ln(vocab_size)`；smoke 预设 `vocab=29`，基线 `ln(29) = 3.3673`。换 `--data` 时基线随字符表自动缩放，词形合法率按语料词表统计。

| 级别 | 徽章 | 数值阈值（smoke 预设置） | 怎么拿 | 即时反馈 |
| --- | --- | --- | --- | --- |
| L1 | 自检徽章 | `selfcheck.py` 7/7 PASS，退出码 0 | 运行 `python selfcheck.py` | 7 行 `[PASS]` + `All checks PASS`，写 `artifacts/selfcheck.json` |
| L2 | 破基线徽章 | `val_loss ≤ 0.50 × ln(V)`（smoke ≤ **1.6836**） | 默认 `train.py`（约第 50 步） | 训练中打印 `[MILESTONE] L2 achieved at step ...` |
| L3 | 可读徽章 | `val_loss ≤ 0.25 × ln(V)`（≤ **0.8418**）且采样**词形合法率 ≥ 0.80**（至少 8 个词、词在语料词表中） | 继续训练（约第 175 步解锁；实测最终 val_loss 0.3898、词形合法率 46/47=0.98） | 打印 `[MILESTONE] L3 achieved ...` |
| L4 | 挑战徽章 | 单 batch 过拟合 loss < **0.10**，或完成一次单变量超参对照并记录 `--ablation` | `train.py --challenge overfit`（默认 200 步约 3 s，实测 loss 3.43 → 0.0084）；或做对照实验 | 打印 `[MILESTONE] L4 achieved ...`；计分板 4/4 |

- 训练中跨线即时打印 `[MILESTONE]`；结束时 `train.py` 打印完整计分板（已解锁/未解锁 + 下一关具体动作）。`milestones.py` 可随时从 `artifacts/progress.json` 重新打印。
- 计分板里的“随机基线”是均匀猜测下一字符的交叉熵；L3 的“词形合法率”= 采样文本中能在语料词表里查到的英文单词数 / 全部英文单词数。

### 附加徽章：闭卷徽章 / BPE 练习 / 榜单（不影响 L1–L4）

- **学习规则**：**先闭卷写，再看参考实现；写的时候关闭 AI 自动补全**。`closed_book.py --init` 只生成签名与 docstring 骨架（不覆盖已有文件），补全 8 个函数（`rmsnorm`、`swiglu`、`cross_entropy`、`cosine_lr`、`clip_grad_norm_`、`adamw_step`、`save_checkpoint`、`load_checkpoint`）后 `--check`：1 项 AST 静态检查（禁止 `torch.nn` / `torch.nn.functional` / `torch.optim`，只允许 torch 张量运算、math、标准库；`torch.save`/`torch.load` 允许）+ 15 项隐藏边界测试（共 16 项）；全过写 `workspace/projects/p0_nanogpt_bridge/closed_book_pass.json`（「闭卷徽章」）。
- `bpe_lab.py --init/--check`：从零实现 byte-level BPE 的 `train_bpe` / `encode` / `decode`，在打包 mini 语料上训练 V=320（256 基础字节 + 64 次合并）；11 项测试覆盖词表大小、合并一致性、tie-break、UTF-8 往返、合并顺序、压缩比与最长 token，全过写 `workspace/projects/p0_nanogpt_bridge/bpe_pass.json`（「BPE 练习」），并打印 bytes / char / BPE 对比与 `ln(V)` 差值。
- `challenge.py`：固定 smoke 模型与固定验证 batch（mini-English seed=0，12 × (24,64)，val seed=2），按 `--seconds` 墙钟预算（默认 50 s；`time.monotonic()` 到点即停，再评估）或 `--max-steps`（确定性替代）训练，报告步数、tokens、val CE、随机基线 `ln(29)=3.3673` 与奖牌，并追加到 `workspace/projects/p0_nanogpt_bridge/challenge_leaderboard.json`。本机校准阈值：**gold ≤ 0.40、silver ≤ 0.47、bronze ≤ 0.60**（默认 50 s 实测 val CE 0.3787（719 步，负载较慢时）/ 1000 步确定性 0.3763 / 450 步确定性 0.3885；20 s 实测 0.3866（453 步）到 0.4400（275 步，负载较慢时）——留了余量，CPU 负载会影响 20 s 内步数；要逐位可复现请用 `--max-steps`）。
- **边界**：`milestones.py` 未改动，L1–L4 的阈值、计分板、`artifacts/` 落盘与 `selfcheck.py` 行为保持原样；上述 pass/leaderboard JSON 只作附加徽章/榜单记录，**不参与 L1–L4 判定**。书面题见 `QUESTIONS.md`，评分量规见 `WRITEUP_RUBRIC.md`（每题 0–3 分，共 15 分，自评）。

## 7. 门禁（通过才进入 Month 03 新主题）

- [ ] `selfcheck.py` 退出码 0（L1）。
- [ ] 默认 smoke 训练达到 L3：`val_loss ≤ 0.25 × ln(V)` 且采样词形合法率 ≥ 0.80。
- [ ] 白板 5 分钟画出 GPT 形状链：`idx(B,T)` → `wte + wpe` → N×（Pre-LN → MHA → 残差；Pre-LN → MLP → 残差）→ `ln_f` → `lm_head` → `logits(B,T,V)` / loss。
- [ ] 能解释 causal mask（softmax 前）、`1/√head_dim`、权重绑定、Pre-LN、warmup/cosine、梯度裁剪、temperature/top-k。
- [ ] 完成 L4：单 batch 过拟合 loss < 0.10，或完成一次单变量超参对照实验记录。
- [ ] 交付物 5 项落盘 `workspace/projects/p0_nanogpt_bridge/`。

不过门禁不进入 Month 03 新主题：先补第 1–2 关（跑通参考实现 + 自己重写 attention/GPT）。

## 8. 常见失败模式

- 分头/合头忘记 `transpose(1, 2)`，或把 `(B,T,H,hd)` 当 `(B,H,T,hd)`。
- causal mask 放在 softmax 之后，或 `diagonal=0` 把自己也屏蔽。
- 忘记 `1/√head_dim`，或缩放用了 `d_model`。
- 数据错位两次（`get_batch` 已 shift 一次），或 `logits.reshape(-1,V)` 与 `targets.reshape(-1)` 不对齐。
- 只看 train loss、不看 val loss；验证 batch 每次重抽；评估忘记 `model.eval()` / `torch.no_grad()`。
- 权重绑定后重复 Count/重复交给优化器（确认 `model.lm_head.weight is model.wte.weight`）。
- lr 太大导致 NaN/spike、没开 warmup；把 CPU（Central Processing Unit，中央处理器）上的 float64 习惯代码直接搬到 MPS（Metal Performance Shaders，Apple 的 GPU（Graphics Processing Unit，图形处理器）计算后端）。
- 采样 temperature 太高或 top_k 太大，把乱码当“模型没学会”；比较不同 checkpoint 时不固定 prompt/temperature/top_k/seed。
- `--data` 文本太短，val 切分不足一个 block；换词表后仍用旧 checkpoint 采新文本的 prompt。
- 把字符级 loss 直接和 GPT-2/DeepSeek 的子词 loss 比较（词表与基线不同）。
- 闭卷练习直接看参考实现或开着 AI 自动补全；BPE 忽略预分词边界、并列时 tie-break 选错、`encode` 用贪心最长匹配而不是按 merges 创建顺序；`challenge.py` 比较不同尝试时改了验证 batch，或把不同 seed/负载下的墙钟成绩差异当成算法差异（用 `--max-steps` 做确定性对照）。

## 9. 前沿模型连接

- **nanoGPT 的定位**：Karpathy 的开源极简 GPT 训练项目，按 GPT-2 的结构与配方（可学习位置嵌入、Pre-LN、GELU（Gaussian Error Linear Unit，高斯误差线性单元）、无 bias 线性层、权重绑定）实现训练/采样，char-level 莎士比亚常作入门语料。本项目 `model.py` 是自包含的教学重写（不是官方代码拷贝），目的就是让 Month 02 的 MHA 与 Month 03 的变体都能落到同一份可运行模型上。`SOURCES.md` §3 记录同作者的 llm.c 复现 GPT-2 124M / 10B FineWeb tokens：8×A100 约 90 分钟、8×H100 约 45 分钟。
- **decoder-only 谱系**：GPT-2 / GPT-3 式 decoder-only（因果自注意力 + next-token CE）是当前主流大模型的共同主干。Llama 3 8B/70B/405B 与 DeepSeek-V3 仍然沿用这一主干，变化的是组件与规模（以下事实均见 `SOURCES.md` §1–§3）：
  - Llama 3 8B/70B/405B：GQA 8 个 KV 头（对应 32/64/128 个 query 头）、RoPE $\theta=500{,}000$；Llama 3 8B 训练 15T tokens；405B 训练用 16,384 张 H100、38–43% BF16（Brain Floating Point 16，16 位脑浮点）MFU（Model FLOPs Utilization，模型算力利用率）、30.84M H100-hours。
  - DeepSeek-V3：671B 总参数 / 37B 激活，MLA（Multi-head Latent Attention，多头潜在注意力）+ DeepSeekMoE（Mixture-of-Experts，混合专家）+ MTP（Multi-Token Prediction，多 token 预测）+ FP8（8 位浮点），14.8T tokens，约 2.664M H800 GPU-hours（报告含上下文扩展/后训练为 2.788M）。
  - Kimi K2：1T 总参数 / 32B 激活，DeepSeek-V3 风格 MLA，15.5T tokens；DeepSeek-V2：MLA 每 token 每层 576 个元素（512 latent + 64 解耦 RoPE），KV cache 相对 DeepSeek 67B 减少 93.3%。
  - 通用组件事实：Pre-LN 让 BERT 预训练约快 40%；SwiGLU（Swish-Gated Linear Unit，Swish 门控线性单元）同算力下质量更好；RMSNorm（Root Mean Square Layer Normalization，均方根层归一化）被 Llama/Qwen/DeepSeek/Gemma/Mistral 采用；GQA 用约 5% 预训练算力 uptrain 可达 MHA 质量。数据侧：FineWeb 英文语料 15T tokens（含 1.3T FineWeb-Edu）。
- **真实模型规模对照**（只作规模感，不声称 P0 配方可直接放大）：

| 模型 | 参数 | 训练 token 规模 | 来源 |
| --- | --- | --- | --- |
| P0 smoke（本项目） | 342,048 | 691,200 字符（450 步，约 2 token/参数） | 本机实测 |
| GPT-2 124M（llm.c 复现） | 124M | 10B FineWeb tokens | SOURCES.md §3 |
| Llama 3 8B | 8B | 15T tokens（约 1,875 token/参数） | SOURCES.md §3 |
| DeepSeek-V3 | 671B 总 / 37B 激活 | 14.8T tokens | SOURCES.md §1 |
| Kimi K2 | 1T 总 / 32B 激活 | 15.5T tokens | SOURCES.md §2 |

- **怎么读这张表**：结构骨架相同（decoder-only + 因果注意力 + 残差/LN + MLP + next-token CE），差异在位置编码（RoPE vs 可学习位置表）、归一化（RMSNorm vs LayerNorm）、激活（SwiGLU vs GELU（Gaussian Error Linear Unit，高斯误差线性单元））、注意力变体（GQA/MLA vs MHA）、稀疏化（MoE）、精度（FP8/BF16 vs float32）与规模（token 数、参数量、集群）。Chinchilla 给出约 20.2 tokens/param 的算力最优参考（70B/1.4T），而 Llama 3 8B 用了 15T tokens（约 1,875 token/参数）——这些取舍属于 Month 08—15 的预训练研究内容；P0 先把“同一副骨架”在 34 万参数上跑通。

## 10. 与前后的关系

- 前置 [Month 02 · Transformer 与 MHA](../../monthly_tasks/month_02_transformer_mha.md)：`CausalSelfAttention` 就是 Month 02 的 MHA forward + causal mask；`Block` 的 Pre-LN 对应 Month 02 的 Pre/Post-LN 梯度差异；单 batch 过拟合是 Month 02 的门禁，也是本项目的 L4 路径之一。
- 下接 [Month 03 · 注意力变体与 KV cache](../../monthly_tasks/month_03_attention_variants.md)：把 `CausalSelfAttention` 的 Q/K/V 投影改成 `n_kv_heads` 参数化（MQA/GQA）、把 `wpe` 换成 RoPE、给 `generate()` 加 KV cache；阅读 [`month_03 脚手架 README`](../../scaffold/month_03_attention_variants/README.md) 后回看 `model.py` 会更顺。
- 后续 mini-project：P1（见 [`../`](../) 项目轨道，位于 Month 03 之后；当前目录尚未创建时链接指向项目轨道根目录）。
- 更远：Month 08 的 [`month_08_pretrain_ablation`](../../scaffold/month_08_pretrain_ablation/README.md) 用 RMSNorm + SwiGLU + RoPE + GQA 的同构骨架做预训练消融；P0 用 GPT-2 风格组件先建立训练闭环，两者可以逐模块对照。
- 贯穿：每次实验前写可证伪预测；产出只落 `workspace/`；本项目的 `artifacts/` 已被 `.gitignore` 忽略。

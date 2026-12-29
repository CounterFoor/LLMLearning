# P3 · 微型 MoE-GPT：路由、共享专家、aux-loss-free（Month 05 练手项目）

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MoE = Mixture of Experts，混合专家；FFN = Feed-Forward Network，前馈网络；aux = auxiliary，辅助；EP = Expert Parallelism，专家并行；GPT = Generative Pre-trained Transformer，生成式预训练 Transformer）。
> 配套材料：[`README.md`](README.md)（快速开始与命令）、[`KNOWLEDGE.md`](KNOWLEDGE.md)（原理详解）。
> 书面练习：[`QUESTIONS.md`](QUESTIONS.md) · 评分细则：[`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)（学习规则：关闭 AI 自动补全，先闭卷写再看参考实现/答案要点）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 项目 | P3 · 微型 MoE-GPT：路由、共享专家、aux-loss-free（mini-project 轨道，必修） |
| 插入位置 | Month 05 之后、Month 06 之前（Month 05 的动手桥接） |
| 建议时长 | 1 周 / 4–5 个 2h 块（约 8–10h） |
| 前置 | Month 05：MoE（Mixture of Experts，混合专家）top-k 路由、aux（auxiliary，辅助）loss、aux-loss-free bias、EP（Expert Parallelism，专家并行）all-to-all 估算；P0（[`../p0_nanogpt_bridge/TASK.md`](../p0_nanogpt_bridge/TASK.md)）：decoder-only GPT（Generative Pre-trained Transformer，生成式预训练 Transformer）训练闭环 |
| 下接 | Month 06：分布式训练与显存；之后进入下一个 mini-project（P4，见 [`../`](../) 项目轨道） |
| 能力重心 | 把 top-k 路由、共享专家、aux loss 与 aux-loss-free 负载均衡做成可训练的 tiny MoE 语言模型，用专家计数/利用率/熵/不均衡因子做诊断，并把前沿 MoE 配置与 EP 通信估算落到同一张表 |
| 对应 JD 目标/面试考点 | 手写/解释 top-k 路由与 gate 归一化；总参数 vs 激活参数与 FLOPs（Floating Point Operations，浮点运算次数）；aux loss vs aux-loss-free（bias 只进 selection、过载降 bias、不参与梯度）；shared expert 与细粒度专家；专家利用率/熵/不均衡诊断；EP all-to-all 字节与理想时间估算；前沿模型（DeepSeek-V3 / Qwen3 / Kimi K2 / GLM-4.5 / Mixtral / Switch / Llama 4 / gpt-oss）配置差异 |

## 2. 能力目标

- 能写出 top-k 路由的完整公式与形状链，并说清 P3 的 two-step 语义：`probs + bias` 只用于选 top-k 专家，gate 权重取自**未加 bias** 的 `probs` 再在选中 k 个上重归一化（输出尺度不随 k 漂移）。
- 能区分总参数与激活参数：给定 `n_layer / n_embd / d_ff / n_experts / top_k / shared_experts`，手算 smoke 的 `total=202,560 / active=137,024`（67.6%），并说明显存按总参数算、FLOPs 按激活参数算。
- 能写出 Switch aux loss `L_aux = E * Σ_i f_i P_i`（`f_i` 用 top-1 assignment、`P_i` 为平均路由概率；均匀时约 1.0），并解释它如何通过梯度与语言建模目标竞争。
- 能写出并实现 aux-loss-free bias 更新：过载（`count > mean`）`b -= γ`、欠载（`count < mean`）`b += γ`；`b` 是 buffer、不走梯度、只影响选择不影响 gate 权重；能说出它和 Month 05 `moe.py` 玩具版的差异（toy 把 bias 加在 softmax 之前）。
- 能跑 smoke 训练并读懂诊断：专家计数、利用率（和为 1）、熵（nats）、归一化熵 `H / ln E`、不均衡因子 `max(counts) / mean(counts)`；能对比 `--balance none / aux / bias` 的 loss 与均衡权衡。
- 能复现前沿 MoE 配置表（routed/shared/top-k/均衡策略；`SOURCES.md` 未给的写 `?`、不凭记忆补数字）、激活占比与 EP all-to-all 估算（dispatch + combine 双倍、top-k 与带宽敏感性）。
- 能说出把 tiny MoE 放大到真实 EP 训练还缺什么：capacity factor / token drop、all-to-all 通信实现、路由偏斜下的负载不均、router z-loss / sequence-wise balance loss、FP8/BF16 与 MTP 等。

## 3. 分关安排

| 关 | 目标 | 动手 | 先预测后运行 | 验收 |
| --- | --- | --- | --- | --- |
| 第 1 关 · 跑通 tiny MoE 前向/路由 | 建立参照系：看懂路由、共享专家与参数口径 | 读 `model.py`、`data.py`；运行 `selfcheck.py`；运行 `python model.py` 看 `smoke`/`mac` 的 total/active 参数；可选 `python data.py` 看语料 | 先算 smoke 每层 FFN 参数：单专家 `2 × 64 × 128 = 16,384`，4 专家 top-2 + 1 shared 每层激活多少、总多少？再猜 active 占比落在 50% / 70% / 90% 哪档，然后运行对照 | `selfcheck.py` 11/11 PASS、退出码 0（L1）；能解释 `route_topk` 的 selection 与 gate 权重来源、shared expert 的参数增量 |
| 第 2 关 · 训练并观察专家利用率 | 跑通一次 MoE 训练，建立 `none` 基线，读懂利用率诊断 | `python train.py --preset smoke --balance none`；打开 `artifacts/progress.json` 对照 counts / utilization / entropy / imbalance / loss_history；可再试 `--n_experts 8 --top_k 2` 或 `--shared 0` | 先写下：300 步后 val CE 会从约 3.34 降到 0.4 / 0.7 / 1.0 哪档？4 个专家的利用率会绝对均匀（1.00x）还是轻度偏斜（1.1–1.3x）？熵会接近 `ln 4 = 1.386` 吗？再运行对照 | 默认 smoke 跑完（CPU 约 14–18 s），L2 PASS；能解释 `counts` 总和 `= steps × batch_size × block_size × top_k × MoE 层数`、utilization 和为 1、entropy/log E 与 imbalance 的关系 |
| 第 3 关 · aux loss vs aux-loss-free bias | 对比 `none` / `aux` / `bias` 三种均衡方式，盯不均衡指标与 loss 权衡 | 依次运行 `--balance aux` 与 `--balance bias`；可选扫 `--gamma 0.002/0.01/0.05`、`--aux_coef 0.03/0.1/0.3`、`--steps 500`；把三次 run 的 counts、utilization、entropy、imbalance、val CE、wall time 写进 workspace 表（预测 → 实际 → 偏差） | 先预测：`aux` 与 `bias` 谁的不均衡更低？`aux` 加了一项与语言建模“抢梯度”的正则项，val CE 会比 `none` 高还是低？`bias` 向量最后哪些专家为正、哪些为负？再运行对照 | L3 PASS：同签名 `none` vs `bias` 满足 `bias.imbalance ≤ 1.05x`、`≤ 0.90 × none.imbalance`、`bias.val_ce ≤ none.val_ce + 0.25`；能解释实测 aux 的 val CE 为何略高（0.736 vs 0.698）、bias 向量符号与过载/欠载的对应 |
| 第 4 关 · 前沿配置表与 all-to-all | 把 tiny MoE 与前沿模型配置、EP 通信估算连起来 | 运行 `python analysis.py`；读配置表、激活占比、all-to-all 三张表；手算 DeepSeek-V3 top-8 在 8192 tokens / hidden 4096 / fp16 / 400 Gbps 下的 dispatch、combine 与时间；可选 `python train.py --preset smoke --balance bias --compare-dense` | 先算：DeepSeek-V3 671B 总 / 37B 激活的激活占比？top-8 的通信是 top-2 的几倍？400 Gbps 下 1 GiB 的 dispatch+combine 理想时间是多少 ms？再运行核对 | L4 PASS（`analysis.py` 10/10 checks）；能解释激活占比只由 total/active 直接相除、`SOURCES.md` 未给字段写 `?`、`tokens=8192 / hidden=4096 / 400 Gbps` 是教学假设；能解读 dense vs MoE 对照（dense d_ff=384：total=active=136,512、val CE 0.7500；MoE：total=202,560、active=137,024、val CE 0.6873） |

## 4. 交付物（落盘 `workspace/projects/p3_tiny_moe/`）

1. `routing_notes.md`：手写 top-k 路由公式（含 selection-only bias）与形状链；smoke 参数量拆解（total=202,560 / active=137,024 / 67.6%）。
2. `balance_table.md`：同签名 `none` / `aux` / `bias` 三次 run 的 counts、utilization、entropy、norm entropy、imbalance、val CE、wall time 对比表（预测 → 实际 → 偏差判定），附 `artifacts/progress.json` 摘要或副本。
3. `frontier_table.md`：`python analysis.py` 的配置表、激活占比与 all-to-all 估算（至少 3 个配置手算验证并注明教学假设与 `?` 字段）。
4. `compare_dense.md`（推荐）：`--balance bias --compare-dense` 的 dense vs MoE 对照（参数量、激活占比、val CE、wall time）与 3–5 行解释。
5. `reflection.md`：1 页复盘——aux loss 与 aux-loss-free 的梯度/路由差异、bias 更新方向、不均衡指标与 O(E) 通信；仍不懂的 2–3 个问题（如 capacity factor / token drop、sequence-wise balance loss、EP 跨节点）。
6. `writeup.md`：闭卷完成 [`QUESTIONS.md`](QUESTIONS.md) 的 5 道书面题（先不看参考实现/答案要点，写清公式、数字、假设与启示），完成后对照 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 自评 0–3 分并标注缺口。

## 5. 脚手架与命令

- 目录：`learning_env/projects/p3_tiny_moe/`（自包含，不 import 其他脚手架；产出只写 `workspace/projects/p3_tiny_moe/`）
- 文件：`model.py`（`MoEGPTConfig`、`pick_device`、`PRESETS`、`build_config`、`route_topk`、`aux_loss_free_bias_update`、`usage_metrics`、`DenseFFN`、`MoEFFN`、`CausalSelfAttention`、`Block`、`TinyMoEGPT`、`parameter_report`）、`data.py`（离线确定性语法语料 + `CharTokenizer` + `CharDataset` + `make_datasets`）、`train.py`（smoke/mac 预设 + 训练循环 + 进度落盘 + 计分板）、`analysis.py`（前沿配置表 + 激活占比 + all-to-all 估算 + 自检）、`milestones.py`（里程碑判定与计分板）、`selfcheck.py`（11 项快速自检）、`README.md`、`KNOWLEDGE.md`、`QUESTIONS.md`、`WRITEUP_RUBRIC.md`。
- 命令（仓根执行；或 `cd learning_env/projects/p3_tiny_moe` 后去掉前缀）：

```bash
python learning_env/projects/p3_tiny_moe/selfcheck.py
python learning_env/projects/p3_tiny_moe/train.py --preset smoke --balance none
python learning_env/projects/p3_tiny_moe/train.py --preset smoke --balance bias
python learning_env/projects/p3_tiny_moe/train.py --preset smoke --balance aux
python learning_env/projects/p3_tiny_moe/train.py --preset smoke --balance bias --compare-dense
python learning_env/projects/p3_tiny_moe/train.py --preset mac --steps 1000 --balance bias   # 48GB Apple Silicon
python learning_env/projects/p3_tiny_moe/analysis.py
python learning_env/projects/p3_tiny_moe/milestones.py
```

- 常用参数：`--preset smoke|mac`、`--balance none|aux|bias`、`--n_experts`、`--top_k`、`--shared`、`--steps`、`--lr`、`--batch_size`、`--gamma`、`--aux_coef`、`--log_every`、`--device auto|mps|cuda|cpu`、`--seed`、`--compare-dense`、`--out DIR`。
- 落盘：`artifacts/progress.json`（各 run 记录 + 计分板输入）、`artifacts/selfcheck.json`（L1 标记）、`artifacts/frontier.json`（L4 标记）；`artifacts/` 已在本目录 `.gitignore` 中忽略。

## 6. 正反馈里程碑与徽章

计分板由 `milestones.py` 统一判定（读 `artifacts/selfcheck.json`、`progress.json`、`frontier.json`），`train.py` 与 `analysis.py` 结束时会自动打印；`milestones.py` 可随时重放。阈值都显式写在代码里，可以争论。

| 级别 | 徽章 | 数值阈值（smoke 预设置） | 怎么拿 | 即时反馈 |
| --- | --- | --- | --- | --- |
| L1 | 自检徽章 | `selfcheck.py` 11/11 PASS，退出码 0 | 运行 `python selfcheck.py`（约 3–5 s） | 11 行 `[PASS]` + `All checks PASS`，写 `artifacts/selfcheck.json` |
| L2 | 跑通徽章 | 至少一次 MoE run：val CE 下降，且记录完整 utilization（和=1）、entropy、norm_entropy、imbalance | 运行 `python train.py --preset smoke --balance none`（CPU 约 14–18 s） | 训练中打印 `step / ce / total / aux / lr / elapsed`；结束时打印 counts、utilization、entropy、imbalance 与计分板 `[PASS] L2` |
| L3 | 均衡徽章 | 同签名 `none` vs `bias`：`bias.imbalance ≤ 1.05x` 且 `≤ 0.90 × none.imbalance`，且 `bias.val_ce ≤ none.val_ce + 0.25` nats | 运行 `python train.py --preset smoke --balance bias`，与同配置 `--balance none` 配对（实测 none 1.181x → bias 1.008x，ratio 0.85，val CE 0.698 → 0.687） | 计分板 `[PASS] L3` + 下一关提示 |
| L4 | 前沿徽章 | `analysis.py` 10/10 checks PASS（配置表、激活占比、all-to-all 算术） | 运行 `python analysis.py`（< 1 s） | 10 行 `[PASS]` + `All checks PASS`，写 `artifacts/frontier.json`，计分板 4/4 |

- L2 的 `counts` 是整次训练累计（每步 batch 的 top-k assignment 相加），`utilization_i = counts_i / Σ counts` 和为 1；`entropy = -Σ u_i ln u_i`（nats），`norm_entropy = entropy / ln(E)`，`imbalance = max(counts) / mean(counts)`。
- L3 的“同签名”指 `milestones.SIGNATURE_KEYS` 全部一致（preset / seed / steps / batch_size / lr / 模型形状 / vocab_size）。改了 `--n_experts`、`--top_k`、`--shared`、`--steps`、`--seed` 等就要重跑同配置的 `none` 基线。
- L3 的 loss 余量（`+0.25` nats）用于挡住“把专家压均匀但语言建模崩掉”；实测 bias 的 val CE 略低于 none（0.687 vs 0.698）。
- `--balance aux` 不直接给分（不计入 L3），但第 3 关交付物要求对比；实测 aux imbalance 1.079x、val CE 0.736（比 none 略高，一般解释为 aux 项通过梯度与语言建模目标竞争）。
- `--preset mac`（8 experts top-2 + 1 shared，1000 步）面向 48GB Apple Silicon（MPS，Metal Performance Shaders，Apple 的 GPU（Graphics Processing Unit，图形处理器）计算后端）；本机（Windows CPU（Central Processing Unit，中央处理器））只做了 10 步冒烟（4.19 s，val CE 3.363→2.162，imbalance 1.301x）。
- 想看完整 4/4 计分板：按顺序跑 `selfcheck.py` → `train.py --balance none` → `train.py --balance bias` → `analysis.py`；`aux` 与 `--compare-dense` 是加餐。

## 7. 门禁（通过才进入 Month 06 新主题）

- [ ] `selfcheck.py` 退出码 0（L1，11/11 PASS）。
- [ ] 默认 smoke 训练完成，记录 loss 与专家利用率/熵/不均衡因子（L2）。
- [ ] L3 PASS：同签名 `none` vs `bias`，bias 明显降低不均衡且 val CE 保持合理（`ratio ≤ 0.90`、`bias_imb ≤ 1.05`、`delta_ce ≤ +0.25`）。
- [ ] 白板 5 分钟画出 MoE 层形状链：`x (B,T,C)` → flatten `(N,C)` → `gate` logits `(N,E)` → softmax `(N,E)` → top-k（用 `probs + bias` 选 idx，用 `probs` gather 并重归一化得 gates）→ 逐专家加权求和 + shared expert → 残差。
- [ ] 能解释总参数 vs 激活参数、aux loss 的 `f_i`/`P_i`、aux-loss-free 的更新方向与“为什么不用梯度”、all-to-all 的 dispatch+combine 双倍。
- [ ] `analysis.py` 10/10 PASS（L4），能解释配置表里的 `?`、模型名取数与教学假设。
- [ ] 交付物 6 项落盘 `workspace/projects/p3_tiny_moe/`（含闭卷书面题 `writeup.md`）。
- [ ] 关闭 AI 自动补全，先闭卷完成 [`QUESTIONS.md`](QUESTIONS.md) 并落盘 `writeup.md`，再按 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 自评 0–3 分。

不过门禁不进入 Month 06 新主题：先补第 1–3 关（跑通路由/参数量 + 完成 none/bias 对照）。

## 8. 常见失败模式

- top-k gate 不归一化，输出尺度随 k 变化；或把 softmax 做在已加 bias 的 logits 上（bias 污染 gate 权重）。
- bias 更新方向反了（过载专家应降 bias，不是升）；把 bias 当 `nn.Parameter` 交给优化器更新而不是 buffer。
- 用 aux loss 时把 `f_i` 用 top-k 全部 assignment 算，和只用 top-1 的定义混用；或把多层 aux loss 求和却按“均匀 ≈ 1.0”对账（P3 取各 MoE 层平均，均匀 ≈ 1.0）。
- `n_experts <= 1` 没有归一成 dense；`top_k > n_experts` 没校验；`shared` 为负。
- `nn.Linear` 权重形状记反：`gate.weight` 是 `(n_experts, d_model)`，每行一个专家；测试里改 `weight[:, 0]`（输入列）会把所有专家 logits 设成一样。
- 参数量口径：`tie_weights=True` 时把 `lm_head` 重复计数；漏算 shared expert 或 router 也算 active。
- 只看最后 1 步的 imbalance 不看累计计数；或只看 loss 不看 counts（专家坍缩时 loss 也可能正常）。
- 用总参数算 FLOPs / 用激活参数估显存。
- 只算 all-to-all 的 dispatch 不算 combine；把教学假设（8192 tokens、hidden 4096、400 Gbps）当官方配置；对 `SOURCES.md` 未给的字段凭记忆补数字。
- 直接把 tiny 字符级 val CE 与子词/大模型 loss 比较；把单 seed、300 步的专家计数量级当收敛结论。

## 9. 前沿模型连接

以下事实均取自 [`../../SOURCES.md`](../../SOURCES.md) §1–§2；`SOURCES.md` 未给的字段在 `analysis.py` 中留空并打印为 `?`。

- **DeepSeekMoE**（arXiv:2401.06066）：细粒度专家 + shared expert；16B 模型用约 40% 算力匹配 LLaMA2 7B。P3 的 `MoEFFN` 就是“top-k routed experts + 1 个 always-on shared expert”的最小骨架（`--shared 1/0` 可切换）。
- **aux-loss-free balancing**（arXiv:2408.15664）：给路由分数加 load-adjusted bias、不用 aux loss；验证到 3B/200B tokens，DeepSeek-V3 采用。P3 的 `--balance bias` 实现 selection-only 简化版（selection 用 `probs + bias`，gate 权重取未加 bias 的 `probs`），按论文符号：过载 `b -= γ`、欠载 `b += γ`。
- **主流 MoE 配置**（来源 `../../SOURCES.md` §1–§2）：

| 模型 | 总/激活参数 | 路由/专家配置 | 均衡策略 / 备注 |
| --- | --- | --- | --- |
| Switch Transformer | 1.6T / `?` | 2,048 experts，top-1 | aux load-balancing loss；最高 7× 预训练加速（arXiv:2101.03961） |
| Mixtral 8x7B | 46.7B / 12.9B | 8 experts，top-2 | Switch aux loss + router z-loss（arXiv:2401.04088） |
| DeepSeek-V3 | 671B / 37B | 256 routed + 1 shared，top-8 | aux-loss-free；EP=64（arXiv:2412.19437 / arXiv:2408.15664） |
| Qwen3 MoE | `?` / `?` | 128 experts，top-8，无 shared | 全系 QK-Norm（arXiv:2505.09388） |
| Qwen3-Next-80B-A3B | 80B / 3B（模型名） | 512 experts（10 routed + 1 shared） | 3:1 Gated DeltaNet/Gated Attention 混合（qwenlm.github.io，2025-09） |
| Kimi K2 | 1T / 32B | 384 routed + 1 shared，top-8 | MLA（Multi-head Latent Attention，多头潜在注意力）；15.5T tokens（arXiv:2507.20534） |
| GLM-4.5 | 355B / 32B | 160 experts，top-8+1 | loss-free balancing + 1 层 MTP（Multi-Token Prediction，多 token 预测）（arXiv:2508.06471） |
| Llama 4 Scout / Maverick | 109B / 17B、400B / 17B | top-1 MoE + shared expert；routed 专家数 `?` | HF blog llama4-release（2025-04-05） |
| gpt-oss-120b / 20b | 120B（模型名）/ `?`、20B（模型名）/ `?` | 128 / 32 experts，top-4；shared `?` | OpenAI gpt-oss model card（2025-08-05） |

- **激活占比与 all-to-all（`analysis.py` 实测）**：只把 `SOURCES.md` 的总/激活数字直接相除：DeepSeek-V3 5.51%（18.1×）、Kimi K2 3.20%（31.2×）、GLM-4.5 9.01%（11.1×）、Mixtral 8x7B 27.62%（3.6×）、Llama 4 Scout 15.60%、Maverick 4.25%、Qwen3-Next-80B-A3B 3.75%（`*` 总/激活取自模型名）。教学假设 `tokens=8192、hidden=4096、fp16=2B、带宽=400 Gbps` 下：top-8 的 dispatch 512 MiB、dispatch+combine 1024 MiB、理想 21.47 ms；top-2 为 128/256 MiB、5.37 ms；top-1 为 64/128 MiB、2.68 ms；top-4 为 256/512 MiB、10.74 ms；top-10 为 640/1280 MiB、26.84 ms；top-8 在 100 / 400 / 900 Gbps 下分别为 85.90 / 21.47 / 9.54 ms。DeepSeek-V3 真实训练用 EP=64 与自定义 all-to-all（IB ~50 GB/s、NVLink ~160 GB/s、每 token 最多发 4 节点，见 `SOURCES.md` §1/§3）——那是真实系统口径，不要和本表教学假设混着引用。
- **怎么读这张表**：P3 的 smoke 是 4 个 16K 专家（每层 top-2 + 1 shared，共 202,560 总参数 / 137,024 激活），把“路由 → 均衡 → 负载诊断”缩到 CPU 十几秒；真实前沿模型的差异在专家数（8 → 2,048）、top-k（1 → 10）、shared（0/1）、均衡策略（aux loss / aux-loss-free）与系统规模（EP=64）。`analysis.py` 故意把 `SOURCES.md` 未给的字段留 `?`（如 Llama 4 的 routed 专家数、gpt-oss 的激活参数），不凭记忆补数字，是研究岗的基本纪律。

## 10. 与前后的关系

- 前置 [Month 05 · MoE 与稀疏模型](../../monthly_tasks/month_05_moe.md)：`moe.py` 的 top-k 路由、aux loss、bias 更新是本项目 `model.py` 的 NumPy 版对应；`comm_cost.py` 的字节/时间公式被 `analysis.py` 直接复用。差异：P3 把 bias 改成 selection-only（不加进 softmax 的 logits），并让专家真正参与语言建模训练（详见 `KNOWLEDGE.md` 第 10 节）。
- 前置 P0（[`../p0_nanogpt_bridge/TASK.md`](../p0_nanogpt_bridge/TASK.md)）：`TinyMoEGPT` 沿用 P0 的 decoder-only 骨架（token/pos embedding、Pre-LN（Pre-Layer Normalization，前置层归一化）、因果 MHA（Multi-Head Attention，多头注意力）、权重绑定、AdamW（Adam with decoupled Weight decay，解耦权重衰减的 Adam）+ warmup/cosine + 梯度裁剪），只把 `DenseFFN` 换成可选 `MoEFFN`。
- 下接 [Month 06 · 分布式训练与显存](../../monthly_tasks/month_06_systems.md)：激活参数与总参数的差额就是显存/通信张力的来源；`analysis.py` 的 all-to-all 估算是 EP 并行进入 Month 06 分布式显存预算的入口。
- 后续 mini-project：P4（`p4_inference_lab`，位于 Month 06 之后，见 [`../`](../) 项目轨道）。
- 更远：Month 08 的 [`month_08_pretrain_ablation`](../../scaffold/month_08_pretrain_ablation/README.md) 预训练骨架可把 `DenseFFN` 换成本项目 `MoEFFN` 做 MoE vs dense 消融；Month 17 的 [`month_17_deepseek_deepdive`](../../monthly_tasks/month_17_deepseek_deepdive.md) 会追问 DeepSeekMoE / aux-loss-free 的细粒度专家、shared expert、bias 更新与通信。
- 贯穿：每次实验前写可证伪预测；产出只落 `workspace/`；本项目的 `artifacts/` 已被 `.gitignore` 忽略。

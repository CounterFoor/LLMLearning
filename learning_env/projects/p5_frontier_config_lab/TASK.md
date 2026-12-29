# P5 · 前沿开源模型 config 对照与微型消融（Month 07 → Month 08 桥接）

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 GQA = Grouped-Query Attention，分组查询注意力；MLA = Multi-head Latent Attention，多头潜在注意力；MoE = Mixture of Experts，混合专家；KV = Key-Value，键-值）。
> 配套材料：[`README.md`](README.md)（快速开始与命令）、[`KNOWLEDGE.md`](KNOWLEDGE.md)（原理详解）。
> 事实来源：本项目所有前沿模型数字以 [`../../SOURCES.md`](../../SOURCES.md)（核查日期 2026-12-06）为准；标注「教学近似」的字段不是官方数字，引用前以官方 config 为准。
> 书面练习：[`QUESTIONS.md`](QUESTIONS.md) · 评分细则：[`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)（学习规则：关闭 AI 自动补全，先闭卷写再看参考实现/答案要点）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 项目 | P5 · 前沿开源模型 config 对照与微型消融（mini-project 轨道，建议必修桥接） |
| 插入位置 | Month 07 之后、Month 08 之前 |
| 建议时长 | 1 周 / 3–4 个 2h 块（约 6–8h） |
| 前置 | Month 06（显存/FLOPs 估算）+ Month 07（综合与预训练提案）；P0–P4 可选（做过 P1 注意力变体 / P3 微型 MoE 更顺） |
| 下接 | Month 08 预训练基线立项 |
| 能力重心 | 把真实开源模型 config 拆成可计算的参数量 / 激活参数 / KV cache / FLOPs / MoE 负载；在统一微型 GPT 上用控制变量法做 qk_norm / iRoPE / GQA / sliding window 微型消融，先预测后验证 |
| 对应 JD 考点 | 读 config 算总参数与激活参数（dense 与 MoE）、KV cache 显存、6ND 与 attention FLOPs、MoE all-to-all 下界；GQA/MLA/稀疏注意力/混合架构取舍；消融实验设计（控制变量、固定 token 预算、seed、预注册预测）；能说清「哪个数字是核实的、哪个是估算的」 |

## 2. 能力目标

- 看到一份官方 config，能指出每个字段影响哪一项：`n_layers`、`n_heads`、`n_kv_heads`、`head_dim`、`d_ff`、`vocab`、`n_experts`、`top_k`、`n_shared_experts`。
- 能手算总参数 / 激活参数（embedding + attention + SwiGLU MLP/MoE），并在 5% 容差内命中官方值：本项目 7 项命中（Llama 3 8B/70B/405B 总参数、Mixtral 总/激活参数、DeepSeek-V2 MLA 576 元素/token/layer、Llama-3-8B 128 KiB/token）。
- 能手算 GQA/MHA/MQA 与 MLA 的 KV cache：`2·L·H_kv·d_head·bytes` 对 `(d_c+d_rope)·L·bytes`，并说出 FP8 KV cache 每元素 1 B（per-token 减半）。
- 能用 `6ND` 估训练 FLOPs、用 `12·L·d·s` 估 attention 额外项/token；能解释 DeepSeek-V3 671B 总参 / 37B 激活为什么训练算力按 37B 算；能算 MoE 的 `expert_touch%` 与 all-to-all 下界。
- 能区分 SOURCES 已核实字段与 `approx_fields`（教学近似），不把估算写成官方数字；SOURCES 没给的字段留「—」。
- 能在统一 tiny GPT（同 seed、同数据顺序、同步数/token 预算）上做消融并先预测后判定：`qk_norm`、iRoPE 式 3:1 RoPE/NoPE、GQA/MHA/MQA（loss 与 cache 倍数）、`sliding_window`（有效感受野 `1+L·(w−1)` 解释 copy-the-code 为什么学不会）。
- 能写 1 页「前沿架构选型」笔记：给定场景（长上下文推理、低成本 MoE 训练、线性注意力混合、稀疏注意力）选架构并给出数字依据与局限性。

## 3. 分关安排

| 关 | 目标 | 动手 | 先预测后运行 | 验收 |
| --- | --- | --- | --- | --- |
| 第 1 关 · 读 SOURCES 建 config 表 | 把前沿模型卡片变成结构化、可校验的数据 | 读 `../../SOURCES.md` §1–§3 与 `configs.py` 的 20 条条目；跑 `python configs.py`、`python estimate.py --table`；对照 `fields` 与 `approx_fields` 的边界 | 先写下：哪些模型 SOURCES 只给总数、不给层数/头数（会进 `approx_fields`）？哪些模型连 total 都不给（应显示「—」）？哪些字段版本敏感？ | `configs.py` 输出 PASS（0 issues）；能按 `confidence` 给 20 条分级；`selfcheck.py` 16/16 PASS（L1） |
| 第 2 关 · 手算并命中官方数字 | 把公式变成手感：先手算，再让脚本打分 | 手算 4 例：Llama-3-8B cache = 128 KiB/token；DeepSeek-V2 MLA 576 = 512+64；Mixtral 总 46.7B / 激活 12.9B；`6ND`：0.1B×20B tokens = 1.2e19 FLOPs。写完再跑 `python estimate.py`（或 `--hits`），对照 KV KiB/tok、6N GF/tok、expert_touch% | 先预测：哪 7 项会命中？误差来自 embedding、SwiGLU 还是四舍五入？`6N` 对 MoE 应该用 total 还是 active，差几倍？ | `官方数字命中 7/7`（阈值 ≥ 6/7）；`estimates.md` 有手算过程；L2 解锁 |
| 第 3 关 · 统一 config 跑微型消融 | 学会控制变量：同一微型 GPT、同一语料与预算，只改一个结构开关 | 读 `micro_gpt.py` 的四个开关（`n_kv_heads`、`qk_norm`、`rope_mode=all\|irope`、`sliding_window`）；对每个 arm 先写预测，再跑 `python micro_ablation.py --preset smoke`（5 arms × 180 步，本机 CPU 约 60–90 s）；看对照表与「预测 vs 观察」判定；MoE 部分先在 `estimate.py` 里读 `expert_touch%`/all-to-all，想动手可自写 tiny MoE MLP 扩展 | 先写 4 条可证伪预测：`qk_norm` 与 `irope` 的 loss 应与 baseline 接近吗？`mha` 的 cache 是 GQA 的几倍？`sliding`（窗口 3、4 层、`code_len=12`）有效感受野多少，loss 会到哪（提示：随机基线 `ln(16)=2.773`）？再运行对照 | `artifacts/ablation_smoke.json` 落盘（≥2 arms、含 `baseline`、每 arm 有 `prediction`+`verdict`）；`ablation_log.md` 记录预测→实际→判定（基本吻合/偏乐观/偏悲观/方向错误）；L3 解锁 |
| 第 4 关 · 1 页「前沿架构选型」笔记 | 把数字变成选型判断，形成“假设—证据—结论”闭环 | 在 `workspace/projects/p5_frontier_config_lab/selection_memo.md` 写 1 页（≥300 字符）：选 3–4 个模型，按场景对照注意力（GQA/MLA/DSA/线性混合）、MoE（总/激活、top-k、shared）、上下文（原生/扩展）、成本（KV、6N）；标出哪些数字是 SOURCES 核实、哪些是教学近似、哪些版本敏感；跑 `python milestones.py`（或 `--self-report-l4` 自报） | 先预测：给「长上下文高并发推理」「低成本 1T 级训练」「线性注意力混合」各选 1 个模型，写下你会先查哪 3 个数字来验证选择 | `selection_memo.md` 落盘且 ≥300 字符；计分板 4/4 |

## 4. 交付物（落盘 `workspace/projects/p5_frontier_config_lab/`）

1. `config_table.md`：20 条前沿模型 config 一页表（模型、family、params/active、MoE、context、tokens、confidence、来源），可附 `python estimate.py --table` 输出，并标明哪些字段属于教学近似（`approx_fields`）。
2. `estimates.md`：手算过程至少 4 例（Llama-3-8B GQA cache、DeepSeek-V2 MLA 576、Mixtral total/active、6ND 0.1B×20B）+ MoE `expert_touch%` 与 all-to-all 下界各 1 例；附 `python estimate.py` 的命中表（7/7）与关键数字（KV KiB/tok、6N GF/tok、attn@4K%）。
3. `ablation_log.md` + `ablation_smoke.json`：每个 arm 的预注册预测、实际 train/eval loss、Δ（相对 baseline）、判定与原因；`ablation_smoke.json` 从 `learning_env/projects/p5_frontier_config_lab/artifacts/ablation_smoke.json` 复制一份（计分板两处都会找）。
4. `selection_memo.md`：1 页「前沿架构选型」笔记（≥300 字符，L4 判定依据）：场景 → 架构 → 数字依据（KV cache / 激活参数 / 6N / 上下文）→ 局限与待核实字段。
5. `reflection.md`：1 页复盘——哪些数字是 SOURCES 核实、哪些是教学近似；哪个 arm 的结果最意外；仍不懂的 2–3 个问题。
6. `writeup.md`：闭卷完成 [`QUESTIONS.md`](QUESTIONS.md) 的 5 道书面题（dense/MoE 参数公式、KV cache 与 6ND/attention FLOPs、MoE all-to-all 下界、四个结构开关的取舍、受控消融与官方数字命中边界），先不查参考实现/答案要点，写清推导、数字、假设与局限；完成后按 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 自评 0–3 分。

## 5. 脚手架与命令

- 目录：`learning_env/projects/p5_frontier_config_lab/`（自包含，不 import 其他脚手架；交付物写 `workspace/projects/p5_frontier_config_lab/`，运行时 artifact 写本目录 `artifacts/`）。
- 文件：`configs.py`（20 条前沿 config + `validate_configs()`）、`estimate.py`（参数/KV/FLOPs/MoE 估算 + 官方数字命中表）、`micro_gpt.py`（可配置微型 decoder-only GPT + `TinyCorpus`）、`micro_ablation.py`（公平对照训练 + 预测 vs 观察判定）、`milestones.py`（L1–L4 计分板）、`selfcheck.py`（16 项自检）、`README.md`、`KNOWLEDGE.md`、`TASK.md`、`QUESTIONS.md`、`WRITEUP_RUBRIC.md`。
- 命令（仓根执行；或 `cd learning_env/projects/p5_frontier_config_lab` 后去掉前缀）：

```bash
python learning_env/projects/p5_frontier_config_lab/selfcheck.py
python learning_env/projects/p5_frontier_config_lab/configs.py
python learning_env/projects/p5_frontier_config_lab/estimate.py
python learning_env/projects/p5_frontier_config_lab/estimate.py --table
python learning_env/projects/p5_frontier_config_lab/estimate.py --hits
python learning_env/projects/p5_frontier_config_lab/estimate.py --dtype-bytes 1 --seq 32768
python learning_env/projects/p5_frontier_config_lab/micro_gpt.py
python learning_env/projects/p5_frontier_config_lab/micro_ablation.py --preset smoke
python learning_env/projects/p5_frontier_config_lab/micro_ablation.py --preset full
python learning_env/projects/p5_frontier_config_lab/micro_ablation.py --arms baseline,qk_norm,sliding --steps 120 --lr 0.005 --no-save
python learning_env/projects/p5_frontier_config_lab/milestones.py
```

- 常用参数：`estimate.py`：`--table`、`--hits`、`--seq`（默认 4096）、`--dtype-bytes`（2=fp16/bf16，1=fp8）；`micro_ablation.py`：`--preset smoke|full`、`--arms`、`--steps`、`--batch-size`、`--seq-len`、`--code-len`、`--alphabet`、`--lr`、`--seed`、`--margin`、`--eval-batches`、`--device`、`--out`、`--no-save`、`--no-scoreboard`；`milestones.py`：`--artifact`、`--memo`、`--self-report-l4`。
- 落盘：`artifacts/ablation_<preset>.json`（含每个 arm 的 config、overrides、loss 曲线、eval_loss、params、cache_bytes_per_token、verdict）；`artifacts/` 已在本目录 `.gitignore` 中忽略。

## 6. 正反馈里程碑与徽章

| 级别 | 徽章 | 数值阈值 | 怎么拿 | 即时反馈 |
| --- | --- | --- | --- | --- |
| L1 | config 表校对员 | `configs.py` 校验 0 issues（20 条）；`selfcheck.py` 16/16 PASS；计分板公式锚点 3/3 | 运行 `python configs.py` 与 `python selfcheck.py` | 16 行 `  [PASS] ...` + `All checks PASS`；计分板 `[x] L1` |
| L2 | 官方数字命中 | `官方数字命中 x/y`，阈值 `x ≥ 6`，默认 7/7（容差：参数 5%、MLA 元素 1e-6 相对误差、cache 锚点 1%） | 运行 `python estimate.py`（或 `--hits`） | 命中表（7 行 `[HIT]` 含误差）+ `[徽章: 官方数字命中 7/7]`；计分板 `[x] L2` |
| L3 | 消融预言家 | `ablation_*.json` 含 ≥2 arms、`baseline`、每 arm 有 `prediction` 与 `verdict`；smoke 默认 5 arms × 180 步（每 arm 约 184,320 train tokens，本机 CPU 约 60–90 s） | 运行 `python micro_ablation.py --preset smoke` | 对照表（train/eval loss、Δ、params、cache B/tok、steps/s）+ 预测 vs 观察判定 + 计分板 `[x] L3` |
| L4 | 架构选型官 | `workspace/projects/p5_frontier_config_lab/selection_memo.md` ≥ 300 字符，或 `python milestones.py --self-report-l4` | 写 1 页笔记后运行 `python milestones.py` | 计分板 `[x] L4`，进度 4/4，下一挑战指向 Month 08 |

- 计分板由 `milestones.py` 统一判定；`micro_ablation.py` 结束会自动打印一次，`python milestones.py` 可随时重放。
- 判定词表：`基本吻合`（|Δ| ≤ margin 或方向与幅度都对）、`偏乐观`（预期接近/更低但实际更差）、`偏悲观`（预期接近但实际更好）、`方向错误`（预期更高但实际更低）。默认 `margin=0.15`；单 seed 小模型的差异小于 margin 不应当成结论。
- 本机参考结果（Windows CPU，seed=0，smoke，180 步，lr 0.005）：baseline train 0.495 / eval 0.496；qk_norm 0.520（+0.025，基本吻合）；irope 0.503（+0.008，基本吻合）；mha 0.489（−0.007，基本吻合，cache x2.00 命中）；sliding 2.777（+2.281，基本吻合；随机基线 `ln(16)=2.773`）。5 arms 合计约 62 s。
- 计分板里的「官方数字命中」是拿派生公式去对 SOURCES 已报告的数字：DeepSeek-V2 MLA 576 元素用核实字段（sourced，精确命中）；Llama 3 三个规模的总参数、Mixtral 总/激活、Llama-3-8B cache 锚点依赖 `approx_fields`（教学近似，5% 容差内命中）。

## 7. 门禁（通过才进入 Month 08 新主题）

- [ ] `python selfcheck.py` 退出码 0（16/16 PASS）。
- [ ] `python configs.py` 输出 PASS（20 条 config，0 issues）。
- [ ] `python estimate.py` 显示 `官方数字命中 7/7`；能手算 Llama-3-8B cache 128 KiB/token、DeepSeek-V2 MLA 576 元素/token/layer、Mixtral 46.7B/12.9B、`6ND` 0.1B×20B=1.2e19。
- [ ] 能解释 GQA cache 与 MLA cache 公式、6N 为何用激活参数、MoE `expert_touch%` 与 all-to-all 下界。
- [ ] 完成 `python micro_ablation.py --preset smoke`，artifact 落盘；能解释每个 arm 的判定与 `sliding` 感受野 `1+4·(3−1)=9 < code_len 12`。
- [ ] L4：`selection_memo.md` 落盘（≥300 字符），计分板 4/4。
- [ ] 交付物 6 项落盘 `workspace/projects/p5_frontier_config_lab/`（含闭卷书面题 `writeup.md`）。
- [ ] 关闭 AI 自动补全，先闭卷完成 [`QUESTIONS.md`](QUESTIONS.md) 并落盘 `writeup.md`，再按 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 自评 0–3 分。

不过门禁不进入 Month 08 新主题：先补第 1–2 关（config 表 + 手算命中）。

## 8. 常见失败模式

- 把 `approx_fields`（SOURCES 未列出的层数/头数/维度）当官方事实引用；例如把 DeepSeek-V2 的 60 层 / 128 头 / d_model 5120 写成 SOURCES 核实（它们是 month_03 沿用的教学近似）。
- 用 total params 算 MoE 训练 FLOPs：`6ND` 要用激活参数（DeepSeek-V3 671B vs 37B 差约 18×）；稠密模型 active = total。
- 参数公式漏项：embedding/LM head（untied 时 `2·V·d`）、SwiGLU 的 3 个矩阵、attention 的 Q/O 与 K/V 维度不同（GQA）。
- GQA cache 忘了 ×2（K 和 V），或用 `n_heads` 代替 `n_kv_heads`；MLA 误用 `2·H·d_head` 而不是 `d_c + d_rope = 576`。
- KV cache 的 dtype 跟权重 dtype 混为一谈；FP8 KV cache 每元素 1 B，per-token 减半（`estimate.py --dtype-bytes 1`）。
- 把不同模型的 loss 直接比较：本项目消融是字符级 16 字母表、随机基线 `ln(16)=2.773`，只做同一 corpus 内相对比较。
- 消融不公平：不同 arm 换 seed、换数据顺序、换步数/批大小。本项目强制 `baseline` 第一个跑、同 seed、同 `TinyCorpus` 顺序、同步数，验证集用独立 RNG 流（`seed + 100_003`）。
- 单 seed 小差异当结论：|Δ| ≤ 0.15 只说「基本吻合」，不等于架构等价；要下强结论需多 seed 重复并看方差。
- `sliding_window` 理解错：窗口 `w` 保留 `j ∈ [i−w+1, i]`，4 层有效感受野 `1+L·(w−1)=9`，不是 `L·w=12`；而 `code_len=12` 时必须看到 12 个位置之前。
- 把本项目的 iRoPE 当成 Llama 4 完整 iRoPE：只实现了 3 RoPE + 1 NoPE 的层间交错，chunked attention（chunk 8192）未建模。
- 给 SOURCES 没给数的模型硬凑 total/active（DeepSeek-V3.2-Exp/V3.2、Qwen3 MoE 在本表是「—」），或引用 DeepSeek-V4 字段而不标「版本敏感」。
- 在 MPS 上混入 float64、CUDA-only API 或 `torch.compile`。

## 9. 前沿模型连接

本项目就是前沿连接：下面只摘 [`../../SOURCES.md`](../../SOURCES.md)（核查日期 2026-12-06）里能给出处的事实；SOURCES 未列出的层数/头数/维度一律不写成核实数字，统一写「以官方 config 为准」。

| 模型 | SOURCES 核实事实（出处） | config 要点 | 待核实 / 以官方 config 为准 |
| --- | --- | --- | --- |
| DeepSeek-V2 | 236B 总 / 21B 激活；MLA 缓存 512 维 latent + 64 维解耦 RoPE（576/token/layer）；相对 DeepSeek 67B 的 KV cache 减少 93.3%；128K 上下文；8.1T 训练 token（arXiv:2405.04434） | `mla_latent_dim=512, mla_rope_dim=64, mla_cache_elements=576` | 层数/头数/d_model/head_dim（`configs.py` 用作教学近似） |
| DeepSeek-V3 | 671B / 37B 激活；MLA + DeepSeekMoE（256 routed + 1 shared，top-8）+ MTP + FP8；14.8T tokens；2048 H800；约 2.664M H800 GPU-hours；PP=16、EP=64、ZeRO-1、无 TP（arXiv:2412.19437） | MoE 256 routed/1 shared/top-8；`fp8=True`、`mtp=True` | 层数/头数/d_model 与 MLA 512+64 属公开 config 常见值（教学近似） |
| DeepSeek-V3.2-Exp | DSA（DeepSeek Sparse Attention，DeepSeek 稀疏注意力）用 lightning indexer 选 top-k=2048 个 KV token，复杂度 O(L²)→O(L·k)；1,000 步 dense warmup + 15,000 步稀疏训练（约 943.7B tokens）（V3.2-Exp 技术报告，GitHub deepseek-ai/DeepSeek-V3.2-Exp） | `attention='dsa', dsa_topk=2048` | 总/激活参数量与层数 SOURCES 未给出，本表留「—」 |
| DeepSeek-V3.2 | 架构与 V3.2-Exp 相同，DSA 是相对 V3.1-Terminus 的唯一架构变化（arXiv:2512.02556） | 沿用 `deepseek-v3.2-exp` 的 DSA 字段 | 同上，以官方 config 为准 |
| DeepSeek-V4（Pro / Flash） | 公开 config/docs 显示滑窗 + CSA + HCA 交错、mHC 多残差流、1M 上下文；V4-Pro 1.6T/49B，V4-Flash 284B/13B（HF Transformers DeepSeekV4 docs / model card；**版本敏感，引用前回查**） | `confidence='version_sensitive'`；`mhc=True`、1M 上下文 | 层数/头数/专家数等字段版本敏感，以官方 config 为准 |
| Llama 3（8B / 70B / 405B） | GQA 8 个 KV head（对应 32 / 64 / 128 个 query head），RoPE theta 500,000；3.1 扩到 128K（arXiv:2407.21783）；Llama 3 8B 训练 15T tokens（SOURCES §3 引用 Llama 3 报告） | `n_heads=32/64/128, n_kv_heads=8, rope_theta=500000` | 层数/head_dim/d_model/FFN/vocab 属公开 config 常见值（教学近似，已知 128K vocab 使总参数命中偏差 0.2%–0.8%） |
| Llama 4（Scout / Maverick） | top-1 MoE + shared expert；iRoPE = 3 层 chunked RoPE（chunk 8192）+ 1 层 NoPE 全注意力；Scout 109B/17B、Maverick 400B/17B（HF blog llama4-release，2025-04-05） | `top_k=1, n_shared_experts=1, irope=True, irope_chunk=8192` | 层数、头数、routed 专家数、上下文 SOURCES 未给出，留「—」 |
| Qwen3 MoE | 128 experts top-8、无 shared；全系 QK-Norm；32K 原生，YaRN + Dual Chunk Attention（DCA，双块注意力）到 131K（arXiv:2505.09388） | `n_experts=128, top_k=8, n_shared_experts=0, qk_norm=True, yarn=True, dual_chunk_attention=True` | SOURCES 未给具体型号的参数量（如 MoE 型号），本表留「—」 |
| Qwen3-Next-80B-A3B | 3:1 Gated DeltaNet / Gated Attention 混合，48 层；512 experts（10 routed + 1 shared）；262K 原生，YaRN 到 1M；MTP（qwenlm.github.io/blog/qwen3_next，2025-09） | `n_layers=48, n_experts=512, top_k=10, n_shared_experts=1, context 262K→1M, mtp=True` | 80B/3B 来自型号名（80B-A3B）；其余层宽/头数以官方 config 为准 |
| Kimi K2 | 1T / 32B；384 routed + 1 shared，top-8；DeepSeek-V3 风格 MLA；15.5T tokens（arXiv:2507.20534） | `total_params_b=1000, active_params_b=32, n_experts=384, top_k=8, n_shared_experts=1, attention='mla'` | 层数/头数/MLA 维度属公开 config 常见值（教学近似） |
| GLM-4.5 | 355B / 32B；160 experts top-8 + 1 shared；GQA 96 / 8 + QK-Norm；loss-free balancing + 1 层 MTP（arXiv:2508.06471） | `n_experts=160, top_k=8, n_shared_experts=1, n_heads=96, n_kv_heads=8, qk_norm=True, mtp_layers=1` | 层数/head_dim/d_model 属公开 config 常见值（教学近似） |
| MiniMax-01 | 456B / 45.9B；32 experts top-2；7/8 lightning linear attention + 1/8 softmax；1M 训练 / 4M 推理（arXiv:2501.08313） | `n_experts=32, top_k=2, hybrid='7/8 linear + 1/8 softmax', context 1M→4M` | 线性注意力层不保存随序列增长的 KV cache，本表不估算统一 KV 字节数；层宽以官方 config 为准 |
| gpt-oss（120b / 20b） | GQA；128 / 32 experts top-4；滑窗与全注意力交替；attention sinks；YaRN×32 到 128K（OpenAI gpt-oss model card，2025-08-05） | `n_experts=128/32, top_k=4, sliding_full_alternating=True, attention_sinks=True, yarn_factor=32` | 激活参数量、层数、头数、窗口大小 SOURCES 未给出，留「—」 |
| Mixtral 8x7B | 8 experts top-2；46.7B / 12.9B；Switch aux loss + router z-loss（arXiv:2401.04088） | `n_experts=8, top_k=2, aux_loss=True, router_z_loss=True` | 层数/头数（含 GQA 8 KV head）/维度属公开 config 常见值（教学近似） |
| Mamba-2 | SSM（State Space Model，状态空间模型）与结构化 masked attention 的对偶；比 Mamba-1 快 2–8×（arXiv:2405.21060） | 线性序列模型主干，不适用标准 KV cache 公式 | 未进 config 表数值估算，只在选型笔记里作混合架构对照 |
| Jamba | 1 层 Transformer + 7 层 Mamba 交错；52B / 12B；16 experts top-2；256K（arXiv:2403.19887） | `n_experts=16, top_k=2, hybrid='1 Transformer + 7 Mamba', context=262144` | 层宽/头数 SOURCES 未给出；附加条目用于混合架构对照 |
| Nemotron-H | 约 92% 层换 Mamba-2，保留约 8% attention；最高 3× 推理加速（arXiv:2504.03624） | 混合架构：Mamba-2 为主 + 少量 attention | 未进 config 表数值估算，只在选型笔记里作混合架构对照 |

- **怎么用这张表**：先用 `python estimate.py --table` 看「已核实字段」一栏（不掺教学近似），再用默认 `python estimate.py` 看「能算出什么」——带 `*` 的派生数字一定用到了 `approx_fields`，引用时必须说明是教学近似。
- **三类 confidence**：`verified`（SOURCES 明确列出，含 paper/报告出处）、`official`（官方 blog/model card，SOURCES 收录）、`version_sensitive`（DeepSeek-V4，版本更新快，引用前回查）。
- **SOURCES §5 教学近似**：DeepSeek-V2 的 60 层、128 头、d_c=512、d_rope=64 是 `month_03_attention_variants` 沿用的教学算术；本表沿用并在 `note` 里标注，不冒充官方数字。
- **与本项目消融的关系**：iRoPE 对应 Llama 4 的 3:1 RoPE/NoPE 交错；`sliding_window` 对应 gpt-oss 交替滑窗、DeepSeek-V4 滑窗交错约简；GQA/MQA 对应 Llama 3 的服务端 cache 节省；QK-Norm 对应 Qwen3 全系与 GLM-4.5；DSA 与 Qwen3-Next/MiniMax-01 的线性注意力混合说明「长上下文」有稀疏路由与线性化两条路线——本项目的微型消融只建模了其中最简单、可在 CPU 上 1 分钟内复现的四个开关。

## 10. 与前后的关系

- 前置 [Month 06 · 系统与显存](../../monthly_tasks/month_06_systems.md)：`estimate.py` 沿用 Month 06 的 `6ND`、`12·L·d·s`、KV cache `2·L·H_kv·d_head·bytes` 与显存/算力预算口径；`configs.py` 的 `approx_fields` 对应 Month 06 的估算字段习惯。
- 前置 [Month 07 · 综合与预训练提案](../../monthly_tasks/month_07_synthesis.md)：Month 07 让你写预训练提案（数据/算力/架构选择）；P5 把提案里最容易空泛的「为什么选 GQA/MLA/MoE/长上下文」落成可核对数字和一次微型消融，带着 `estimates.md` 和 `selection_memo.md` 进 Month 08。
- 下接 [Month 08 · 预训练基线](../../monthly_tasks/month_08_pretrain_baseline.md)：[`month_08_pretrain_ablation`](../../scaffold/month_08_pretrain_ablation/README.md) 的骨架（RMSNorm + SwiGLU + RoPE + GQA）就是本项目 `micro_gpt.py` 去掉滑窗/交错开关后的样子；Month 08 的 `small_100m`（100.09M 总参 / 75.52M 非嵌入）与 `medium_300m`（297.45M）可以用 `estimate.py` 的公式反推校验。P5 的「先预测—同预算对照—判定」流程会直接复用到 Month 08 的预训练消融。
- 兄弟项目：P1 [`p1_attention_variants_gpt`](../p1_attention_variants_gpt/)（GQA/RoPE/KV cache/MLA 的代码对照，本项目的 `n_kv_heads`、`rope_mode`、`sliding_window` 是它在微型预训练上的再演）；P3 [`p3_tiny_moe`](../p3_tiny_moe/)（MoE 路由/负载均衡/通信，本项目在 `estimate.py` 里只用解析式估 `expert_touch%` 与 all-to-all 下界，动手实现 MoE 留给 P3 或扩展练习）。

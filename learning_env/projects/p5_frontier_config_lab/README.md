# P5 · 前沿开源模型 config 对照与微型消融（Frontier Config Lab）

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 GQA = Grouped-Query Attention，分组查询注意力；MLA = Multi-head Latent Attention，多头潜在注意力；MoE = Mixture of Experts，混合专家；KV = Key-Value，键-值）。
> 本项目把 [`../../SOURCES.md`](../../SOURCES.md)（核查日期 2026-12-06）里的前沿开源模型 config 做成可计算、可校验的表格，再在统一微型 GPT（Generative Pre-trained Transformer，生成式预训练 Transformer）上做受控消融（`qk_norm`、iRoPE 式 RoPE/NoPE 交错、GQA/MHA/MQA、`sliding_window`），为 Month 08 预训练消融建立「先预测—同预算对照—判定」的流程。
> 任务卡：[`TASK.md`](TASK.md) · 原理详解：[`KNOWLEDGE.md`](KNOWLEDGE.md)
> 书面练习：[`QUESTIONS.md`](QUESTIONS.md) · 评分细则：[`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)（学习规则：关闭 AI 自动补全，先闭卷写再看参考实现/答案要点）。

## 快速开始

无需下载、无需新依赖（只用 `torch` / `numpy` / 标准库）。默认 `device=auto`，按 MPS（Metal Performance Shaders，Apple 的 GPU（Graphics Processing Unit，图形处理器）计算后端）> CUDA（Compute Unified Device Architecture，NVIDIA 的 GPU 计算平台）> CPU（Central Processing Unit，中央处理器）探测；本机为 CPU-only。在仓库根目录执行：

```bash
# 1) 自检（L1，约 4 s，退出码 0 表示 16/16 PASS）
python learning_env/projects/p5_frontier_config_lab/selfcheck.py

# 2) config 表校验 + 前沿模型估算（L2：官方数字命中 7/7）
python learning_env/projects/p5_frontier_config_lab/configs.py
python learning_env/projects/p5_frontier_config_lab/estimate.py

# 3) 查看 config 对照表（只有 SOURCES 核实字段，不含教学近似）
python learning_env/projects/p5_frontier_config_lab/estimate.py --table

# 4) 微型 GPT 冒烟（打印 config、参数量、cache、设备、logits 形状）
python learning_env/projects/p5_frontier_config_lab/micro_gpt.py

# 5) 微型消融 smoke（L3，5 arms × 180 步，本机 CPU 约 60–90 s；写 artifacts/ablation_smoke.json）
python learning_env/projects/p5_frontier_config_lab/micro_ablation.py --preset smoke

# 6) 重新打印里程碑计分板（L1–L4）
python learning_env/projects/p5_frontier_config_lab/milestones.py
```

也可以先 `cd learning_env/projects/p5_frontier_config_lab`，然后直接用 `python selfcheck.py` 等短命令（下同，省略目录前缀）。在 Mac 上把上面的 `python` 换成 `python3` 即可。

## 文件表

| 文件 | 作用 |
| --- | --- |
| `configs.py` | 20 条前沿开源模型 config 数据表（`CONFIGS`）、锚点（`ANCHORS`）、`REQUIRED_MODELS`、`get_config`、`validate_configs()`；每条拆 `fields`（SOURCES 核实）与 `approx_fields`（教学近似），带 `source`/`confidence`/`note`；直接运行打印校验 PASS/FAIL |
| `estimate.py` | 解析式估算 CLI：`training_flops`（6ND）、`attention_train_flops_per_token`（`12·L·d·S`）、`kv_cache_bytes_per_token`（GQA/MHA/MQA 与 MLA）、`derive_params`（dense/MoE total/active）、`moe_stats`（`expert_touch%`、all-to-all 下界）、`compute_hits`（官方数字命中表）、`build_report`、`format_config_table`；纯 Python |
| `micro_gpt.py` | 自包含微型 decoder-only GPT：`MicroConfig`（`n_layer/n_head/n_kv_heads/n_embd/qk_norm/rope_mode/sliding_window/tie_weights`）、`RMSNorm`、`QKNorm`、`precompute_rope`/`apply_rope`、`build_attn_mask`、`CausalSelfAttention`、`MLP`（SwiGLU）、`Block`、`MicroGPT`、`TinyCorpus`（离线确定性 copy-the-code 语料）、`get_device`、`kv_cache_bytes_per_token`、`rope_layer_flags` |
| `micro_ablation.py` | 公平对照训练脚本：`ARMS`（`baseline/qk_norm/irope/mha/mqa/irope_qk_norm/sliding`）、`PRESETS`（`smoke`/`full`）、`train_arm`、`run_ablation`、`judge`、`format_results`；保存 JSON artifact 并调用 `milestones` 打印计分板 |
| `milestones.py` | L1–L4 里程碑判定与 ASCII 计分板：`check_milestones`、`format_report`（含下一挑战，无 emoji）；可单独运行重放 |
| `selfcheck.py` | 16 项快速自检（configs 校验与近似分离、GQA/MLA cache 公式、6ND、Mixtral 参数推导、命中表、报告渲染、前向形状、因果掩码、滑窗感受野、iRoPE flags、QK-Norm、GQA 变体、TinyCorpus 确定性、里程碑），打印 `  [PASS]`/`  [FAIL]`，退出码 0/1 |
| `QUESTIONS.md` | 5 道书面推导/解释题（参数公式、KV cache 与 6ND/attention FLOPs、MoE all-to-all 下界、结构开关取舍、受控消融与官方命中边界；不含答案） |
| `WRITEUP_RUBRIC.md` | 每题 0–3 分评分细则与关键答案要点/公式（对照 `estimate.py`、`configs.py`、`micro_gpt.py`、`micro_ablation.py` 与 `KNOWLEDGE.md`） |
| `.gitignore` | 忽略 `artifacts/` 与 `__pycache__/` |
| `TASK.md` / `README.md` / `KNOWLEDGE.md` | 任务卡 / 本文件 / 原理讲义 |

`artifacts/`（运行时生成、不提交）：`ablation_smoke.json` / `ablation_full.json`（每个 arm 的 config、overrides、train/eval loss、loss 曲线、params、cache_bytes_per_token、steps/s、prediction、verdict、verdict_detail、cache_ratio）。

## 命令

```bash
# 自检（L1）
python learning_env/projects/p5_frontier_config_lab/selfcheck.py

# config 表校验（20 条；输出 PASS）
python learning_env/projects/p5_frontier_config_lab/configs.py

# 估算表：默认完整报告（命中表 + 参数/稀疏 + 显存/计算 + MoE 负载）
python learning_env/projects/p5_frontier_config_lab/estimate.py
python learning_env/projects/p5_frontier_config_lab/estimate.py --hits         # 只看官方数字命中表
python learning_env/projects/p5_frontier_config_lab/estimate.py --table        # config 对照表（核实字段）
python learning_env/projects/p5_frontier_config_lab/estimate.py --dtype-bytes 1 --seq 32768   # FP8 KV cache，32K 上下文
python learning_env/projects/p5_frontier_config_lab/estimate.py --seq 131072   # 长上下文 attention 项占比

# 微型 GPT 冒烟
python learning_env/projects/p5_frontier_config_lab/micro_gpt.py

# 微型消融
python learning_env/projects/p5_frontier_config_lab/micro_ablation.py --preset smoke   # 默认 5 arms × 180 步
python learning_env/projects/p5_frontier_config_lab/micro_ablation.py --preset full    # 7 arms × 240 步（本机 CPU 约 93 s）
python learning_env/projects/p5_frontier_config_lab/micro_ablation.py --arms baseline,qk_norm,sliding --steps 120 --lr 0.005 --no-save
python learning_env/projects/p5_frontier_config_lab/micro_ablation.py --seed 1 --margin 0.15 --device cpu

# 里程碑
python learning_env/projects/p5_frontier_config_lab/milestones.py
python learning_env/projects/p5_frontier_config_lab/milestones.py --artifact path/to/ablation_smoke.json --memo path/to/selection_memo.md
python learning_env/projects/p5_frontier_config_lab/milestones.py --self-report-l4
```

常用参数：`estimate.py`：`--table`、`--hits`、`--seq`（默认 4096）、`--dtype-bytes`（默认 2；1=fp8）；`micro_ablation.py`：`--preset smoke|full`、`--arms`、`--steps`、`--batch-size`、`--seq-len`、`--code-len`（默认 12）、`--alphabet`（默认 16）、`--lr`、`--seed`（默认 0）、`--margin`（默认 0.15）、`--eval-batches`（默认 4）、`--device`、`--out`、`--no-save`、`--no-scoreboard`；`milestones.py`：`--artifact`、`--memo`、`--self-report-l4`。

## 本机实测结果（Windows，CPU，Python 3.13.17，torch 2.15.0+cpu）

| 项目 | 结果 |
| --- | --- |
| `selfcheck.py` | 16/16 PASS，退出码 0，耗时约 4 s |
| `configs.py` | 20 条 config，0 issues，PASS（19 个必需模型齐全） |
| `estimate.py` 命中表 | **官方数字命中 7/7**：DeepSeek-V2 MLA 576（0.000%）；Llama-3-8B 总参数 8.03B vs 8.00B（0.375%）；Llama-3-70B 70.55B vs 70.00B（0.789%）；Llama-3-405B 405.85B vs 405.00B（0.210%）；Mixtral 总参数 46.70B vs 46.70B（0.003%）；Mixtral 激活 12.88B vs 12.90B（0.166%）；Llama-3-8B KV cache 128.00 vs 128.00 KiB/token（0.000%） |
| 关键派生数字（KV @fp16） | DeepSeek-V2 67.50\*、DeepSeek-V3 68.62\*、Llama-3-8B 128.00\*、70B 320.00\*、405B 504.00\*、Kimi K2 68.62\*、GLM-4.5 368.00\*、Mixtral 128.00\* KiB/token |
| 关键派生数字（6N @激活参数） | Llama-3-8B 48、70B 420、405B 2430；DeepSeek-V2 126、V3 222、V4-Pro 294、V4-Flash 78；Qwen3-Next 18、Kimi K2 192、GLM-4.5 192、MiniMax-01 275.4、Mixtral 77.4、Jamba 72 GF/token |
| `micro_gpt.py` 默认配置 | `L4 H4 KV2(GQA) d64 rope=all qk_norm=False window=full`；params **188,992**（非嵌入 184,896）；KV cache **512 bytes/token**（fp16）；logits (2, 64, 64) |
| `micro_ablation.py --preset smoke` | seed=0，180 步，batch 16，seq 64，lr 0.005，184,320 train tokens/arm，5 arms 合计约 **62 s** CPU（12–21 steps/s/arm） |
| smoke 对照表 | baseline train 0.495 / eval 0.496（512 B/tok）；qk_norm 0.520 / 0.518（+0.025，基本吻合）；irope 0.503 / 0.502（+0.008，基本吻合）；mha 0.489 / 0.491（−0.007，基本吻合，cache ×2.00 命中）；sliding 2.777 / 2.772（+2.281，基本吻合；随机基线 `ln(16)=2.773`） |
| `micro_ablation.py --preset full` | seed=0，7 arms × 240 步（245,760 train tokens/arm），约 **93 s** CPU：baseline 0.485；qk_norm 0.489（+0.005）；irope 0.487（+0.003）；mha 0.484（−0.001，cache ×2.00 命中）；mqa 0.485（+0.000，cache ×0.50 命中）；irope_qk_norm 0.490（+0.005）；sliding 2.778（+2.294）；全部「基本吻合」 |
| 计分板（仅运行代码后） | 2/4 或 3/4：L1、L2 自动解锁；L3 在 smoke artifact 落盘后解锁；L4 待写 `selection_memo.md` |

smoke 表里的 `sliding` 正好落在随机基线：4 层、窗口 3 的有效感受野 $1+4\cdot(3-1)=9<12$（`code_len`），模型无论如何都看不到要复制的位置；`mha` 的 loss 与 GQA 接近，但 cache 字节翻倍（1,024 vs 512 B/tok）。单 seed、margin 0.15，差异小于 margin 只说明「基本吻合」，不能当作架构等价的结论。

## Mac 48GB / MPS 说明

- **设备自动选择**：`micro_gpt.get_device("auto")` 按 `mps > cuda > cpu` 顺序探测；本机（CPU-only）落到 `cpu`。`--device mps|cuda|cpu` 可显式指定；`selfcheck.py`、`micro_ablation.py` 使用同一个 helper。
- **MPS 兼容性**：全程 `float32`，不使用 `float64`（MPS 不支持）；不使用任何 CUDA 专属 API，也不使用 `torch.compile`；所有算子（`embedding`、`linear`、`repeat_interleave`、`matmul`、`softmax`、`masked_fill`、`silu`、`cross_entropy`、`triu/tril`）都是 MPS 常规支持算子。掩码每次在 `x.device` 上构造；若某些 torch 版本上个别算子缺 MPS kernel，可在命令前加 `PYTORCH_ENABLE_MPS_FALLBACK=1`（macOS / zsh 示例：`PYTORCH_ENABLE_MPS_FALLBACK=1 python3 micro_ablation.py --preset smoke`），缺的算子会自动回落到 CPU，可能变慢。
- **显存/内存（48GB 统一内存绰绰有余）**：默认模型 188,992 参数，float32 权重约 0.76 MB，权重+梯度+AdamW 两阶矩约 3 MB；激活（batch 16、seq 64、4 层、64 维）不到 1 MB。`--preset full` 也是同一模型规模，只是 arm 更多。整个项目不需要 GPU 显存预算，48GB Mac 上瓶颈只是 kernel 启动开销。
- **性能与数值**：MPS 上每步通常快于 CPU（kernel 启动与同步开销占比高，`--device cpu` 可做对照）；不同后端浮点归约顺序不同，同 seed 的 loss 可能与 CPU 有小差异（`selfcheck.py` 的容差已按此放宽到 1e-5/1e-6 级）。本项目未在 Apple Silicon 上实测数值，首次在 Mac 上运行建议先 `selfcheck.py`，再 `micro_ablation.py --arms baseline,sliding --steps 30 --no-save` 验证 `mps` 路径。
- **可复现**：每 arm `torch.manual_seed(seed)`；训练数据 `TinyCorpus(seed=seed)`；验证 batch 用独立 `TinyCorpus(seed + 100_003)`；同一设备上同一 seed 两次运行结果一致。

## 里程碑说明

计分板由 `milestones.py` 统一判定（`check_milestones` → `format_report`，ASCII 无 emoji），`micro_ablation.py` 结束自动打印一次，`python milestones.py` 可随时重放。

| 级别 | 名称 | 阈值/证据 | 怎么拿 |
| --- | --- | --- | --- |
| L1 | config 表校对员 | `configs.py` 校验 0 issues + 3 个公式锚点（Llama-3-8B 128 KiB、DeepSeek-V2 576×60×2 B、6ND 0.1B×20B=1.2e19）；完整自检 `selfcheck.py` 16/16 PASS | 运行 `python configs.py` 与 `python selfcheck.py` |
| L2 | 官方数字命中 | `compute_hits()` 命中数 ≥ 6（默认 **7/7**） | 运行 `python estimate.py`（或 `--hits`） |
| L3 | 消融预言家 | `ablation_*.json` 含 ≥2 arms、`baseline`、每 arm 有有限 loss 与 `prediction`/`verdict` | 运行 `python micro_ablation.py --preset smoke`（默认写 `artifacts/ablation_smoke.json`） |
| L4 | 架构选型官 | `workspace/projects/p5_frontier_config_lab/selection_memo.md` ≥ 300 字符，或 `--self-report-l4` | 写 1 页笔记后运行 `python milestones.py` |

- **artifact 查找顺序**：`workspace/projects/p5_frontier_config_lab/ablation_smoke.json` → `.../ablation_full.json` → 本目录 `artifacts/ablation_smoke.json` → `artifacts/ablation_full.json` → `artifacts/ablation_*.json`；可用 `--artifact PATH` 指定。
- **L3 判定词表**（预测 vs 观察）：`基本吻合`（`|Δ| ≤ margin` 或方向与幅度都对）、`偏乐观`（预期接近/更高，但实际更差）、`偏悲观`（预期接近，但实际更好）、`方向错误`（预期更高，但实际更低）。`baseline` 显示「基线」。`margin` 默认 0.15，可调。
- **L4**：判定只检查文件存在且字符数 ≥ 300；`--self-report-l4` 用于不想落盘文件的快速自测。写 `selection_memo.md` 时记得区分 SOURCES 核实、教学近似与版本敏感字段。
- **下一挑战**：计分板底部自动指向第一个未解锁关卡的具体命令/动作；4/4 后提示进入 Month 08。

## 练习（对应 TASK.md 第 3–4 关）

1. **FP8 KV cache**：跑 `estimate.py --dtype-bytes 1`，确认每模型 KV KiB/token 正好减半；再跑 `--seq 131072`，看 Llama-3-8B 的 attention 项占比从 11.8% 变成多少（提示：约 81%）。
2. **手算命中**：不看 `estimate.py`，先手算 DeepSeek-V2 67.50 KiB/token、Mixtral 46.70B/12.88B、Llama-3-70B 320 KiB/token，再对照输出；误差出在哪一项？
3. **加一条 config**：选 `SOURCES.md` 里没进表的模型（如 Nemotron-H），或在 `configs.py` 新增一条；只填有出处的字段，其余进 `approx_fields` 并写 `note`；确保 `python configs.py` 仍 PASS。
4. **感受野预测**：`micro_ablation.py --arms baseline,sliding --steps 180 --lr 0.005 --code-len 12 --no-save` 验证窗口 3 必败；再自己加 arm：`sliding_window=6`（感受野 $1+4\cdot5=21\ge12$）或把 `--code-len` 改成 4（感受野 9 ≥ 4），先预测再跑，看 sliding 能否学会。
5. **MQA / 叠加开关**：跑 `--preset full` 看 `mqa`（cache ×0.50、期望 loss 接近）与 `irope_qk_norm`（两开关叠加）；`mha`/`mqa` 的参数量差多少，和手算公式对得上吗？
6. **多 seed 重复**：对 `baseline,qk_norm,irope` 跑 `--seed 0/1/2`（`--no-save --no-scoreboard`），记录三个 seed 的 loss 差，判断差异是否落在 seed 波动内。
7. **优化不足陷阱**：用 `--steps 120 --lr 0.003` 跑一次 smoke，观察 `qk_norm` 的 loss；再用 `--steps 180 --lr 0.005` 对比，解释为什么「没训够」会伪装成「架构更差」。
8. **自写 tiny MoE**（扩展，P3 预演）：给 `MicroGPT` 的 `MLP` 加 `n_experts`/`top_k`/`n_shared_experts` 选项（每 token 取 top-k 专家 + 1 个 shared），在相同激活参数/步数下与 dense baseline 对照，预测 top-2 与 top-1 的 loss 差异。
9. **iRoPE 扩展**：把 `rope_mode="irope"` 扩到 8 层（`[T,T,T,F]*2`）或给 RoPE 层加 chunked attention（chunk = 16），复现 Llama 4 的完整思路，并更新 `rope_layer_flags` 自检。
10. **写选型笔记**：完成 `selection_memo.md`（≥300 字符），跑 `python milestones.py` 看着计分板变 4/4。
11. **书面题（闭卷）**：关闭 AI 自动补全，先闭卷完成 [`QUESTIONS.md`](QUESTIONS.md) 的 5 题并把答案落盘 `workspace/projects/p5_frontier_config_lab/writeup.md`，再回看参考实现与 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 自评 0–3 分。

## 说明与限制

- **数据诚实性**：`configs.py` 只把 SOURCES 可核对的字段放进 `fields`；`approx_fields` 是教学近似（公开 config 常见值），派生数字带 `*`；SOURCES 没给数的模型（DeepSeek-V3.2-Exp/V3.2、Qwen3 MoE 的参数量，Llama 4 层数/头数，gpt-oss 激活参数）留「—」，不猜。DeepSeek-V4 字段版本敏感，引用前回查 model card。`SOURCES.md` §5 已注明：DeepSeek-V2 的 60 层/128 头/d_c=512/d_rope=64 是 `month_03` 沿用的教学算术。
- **只有 7 项官方数字可对**：因为 SOURCES 只给了这些模型的参数量与少量结构字段；其余模型展示的是「官方报告值表」而非命中表，避免拿近似字段自证。
- **微型模型不是大模型**：`MicroGPT` 是 4 层 64 维 19 万参数的字符级模型，语料是程序生成的 copy-the-code（16 字母表）；它只用于建立机制直觉与实验设计闭环，loss 数值不能与子词/真实语料模型比较，单 seed 结论也不能外推到大规模预训练。
- **iRoPE 只实现了层间交错**：3 RoPE + 1 NoPE，不含 Llama 4 的 chunked attention（chunk 8192）与滑动窗口组合；`sliding_window` 也不与 `irope` 叠加成官方组合。
- **MoE 只在解析式里估算**：`micro_gpt.py` 没有 MoE 开关（按任务设计保持简单）；MoE 的 `expert_touch%` 与 all-to-all 下界在 `estimate.py` 里算，动手实现见 P3 或练习 8。
- **all-to-all 只是下界**：`2·top_k·d_model·bytes` 忽略路由不均衡、协议开销、节点带宽与本地专家比例，精确模型见 `learning_env/scaffold/month_05_moe/comm_cost.py`。
- **设备**：本机只在 Windows CPU 上实测；MPS/CUDA 路径按通用算子编写但未在真机验证。
- 相关文档：[`TASK.md`](TASK.md)、[`KNOWLEDGE.md`](KNOWLEDGE.md)、[`../../SOURCES.md`](../../SOURCES.md)、[`../../GLOSSARY.md`](../../GLOSSARY.md)。

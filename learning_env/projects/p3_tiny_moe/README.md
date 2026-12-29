# P3 · 微型 MoE-GPT（tiny MoE）

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)。本项目用一份自包含的字符级 GPT（Generative Pre-trained Transformer，生成式预训练 Transformer）实现，把 Month 05 的 MoE（Mixture of Experts，混合专家）路由、共享专家与 aux-loss-free（aux = auxiliary，辅助）负载均衡做成可训练模型，并配有专家利用率诊断与前沿配置/EP（Expert Parallelism，专家并行）all-to-all 估算。
> 任务卡：[`TASK.md`](TASK.md) · 原理详解：[`KNOWLEDGE.md`](KNOWLEDGE.md)
> 书面练习：[`QUESTIONS.md`](QUESTIONS.md) · 评分细则：[`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)（学习规则：关闭 AI 自动补全，先闭卷写再看参考实现/答案要点）。

## 快速开始

无需下载、无需新依赖（只用 `torch` / `numpy` / 标准库）。默认 `device=auto`，按 MPS（Metal Performance Shaders，Apple 的 GPU（Graphics Processing Unit，图形处理器）计算后端）> CUDA（Compute Unified Device Architecture，NVIDIA 的 GPU 计算平台）> CPU（Central Processing Unit，中央处理器）探测；本机为 CPU-only。在仓库根目录执行：

```bash
# 1) 自检（L1，约 3–5 s，退出码 0 表示 11/11 PASS）
python learning_env/projects/p3_tiny_moe/selfcheck.py

# 2) smoke 平衡实验三连（CPU 各约 12–18 s；写 artifacts/progress.json）
python learning_env/projects/p3_tiny_moe/train.py --preset smoke --balance none
python learning_env/projects/p3_tiny_moe/train.py --preset smoke --balance bias
python learning_env/projects/p3_tiny_moe/train.py --preset smoke --balance aux

# 3) dense vs MoE 对照（可选，进程约 22 s）
python learning_env/projects/p3_tiny_moe/train.py --preset smoke --balance bias --compare-dense

# 4) 前沿配置表 + 激活占比 + all-to-all（L4，< 1 s）
python learning_env/projects/p3_tiny_moe/analysis.py
```

也可以先 `cd learning_env/projects/p3_tiny_moe`，然后直接用 `python selfcheck.py` 等短命令（下同，省略目录前缀）。在 Mac 上把上面的 `python` 换成 `python3` 即可。

## 文件表

| 文件 | 作用 |
| --- | --- |
| `model.py` | `MoEGPTConfig`、`pick_device`、`PRESETS`（`smoke`/`mac`）、`build_config`、`route_topk`（selection-only bias）、`aux_loss_free_bias_update`、`usage_metrics`（利用率/熵/归一化熵/不均衡因子）、`DenseFFN`、`MoEFFN`（router + routed experts + 可选 shared expert + `routing_bias` buffer）、`CausalSelfAttention`、`Block`、`TinyMoEGPT`、`parameter_report`（total/active/分项）；纯 PyTorch、float32、不依赖 flash-attn / `torch.compile` |
| `data.py` | 离线确定性语法语料 `make_corpus`、`CharTokenizer`（字符级 tokenizer）、`CharDataset`、`DataBundle`、`make_datasets`；27 字符词表（`'\n .abcdefghiklmnopqrstuvwxy'`） |
| `train.py` | 预设 `smoke`（默认）/`mac`；`--balance none|aux|bias`；AdamW（Adam with decoupled Weight decay，解耦权重衰减的 Adam）+ warmup/cosine + 梯度裁剪；打印 `step / ce / total / aux / lr / elapsed`，结束打印 counts、utilization、entropy、imbalance、bias 向量与计分板；`--compare-dense`；写 `artifacts/progress.json` |
| `analysis.py` | 前沿 MoE 配置表（11 行，grounded in `../../SOURCES.md`）、激活参数占比、EP all-to-all 估算（按 top-k 列表 + 带宽敏感性）、10 项自检；写 `artifacts/frontier.json` |
| `milestones.py` | 4 关里程碑判定与计分板：`LEVELS`、`evaluate`、`next_challenge`、`format_report`、`report_from_artifacts`；可单独运行重放计分板 |
| `selfcheck.py` | 11 项快速自检（top-k gate 归一化与 selection、bias 更新方向、偏斜路由器玩具、shared expert 参数、active/total 参数、MoE 前向/反向、aux loss 公式、单 batch 过拟合、确定性、analysis 算术、计分板逻辑），打印 `[PASS]`/`[FAIL]`，退出码 0/1，写 `artifacts/selfcheck.json`（L1 标记） |
| `QUESTIONS.md` | 5 道书面推导/解释题（只给背景、交付要求与 KNOWLEDGE 提示，不含答案；答案落盘 `workspace/projects/p3_tiny_moe/writeup.md`） |
| `WRITEUP_RUBRIC.md` | 每题 0–3 分评分细则与关键答案要点/公式（对照 `model.py`、`train.py`、`analysis.py` 与 `KNOWLEDGE.md`） |
| `.gitignore` | 忽略 `artifacts/` 与 `__pycache__/` |
| `TASK.md` / `README.md` / `KNOWLEDGE.md` | 任务卡 / 本文件 / 原理讲义 |

`artifacts/`（运行时生成、不提交）：`selfcheck.json`（L1 标记）、`progress.json`（各 run 的 config/metrics/loss_history + 计分板输入）、`frontier.json`（L4 标记）。

## 命令

```bash
# 自检（L1）
python learning_env/projects/p3_tiny_moe/selfcheck.py

# smoke 三模式（默认 300 步、seed=0、4 experts top-2 + 1 shared）
python learning_env/projects/p3_tiny_moe/train.py --preset smoke --balance none
python learning_env/projects/p3_tiny_moe/train.py --preset smoke --balance bias
python learning_env/projects/p3_tiny_moe/train.py --preset smoke --balance aux
python learning_env/projects/p3_tiny_moe/train.py --preset smoke --balance bias --gamma 0.05
python learning_env/projects/p3_tiny_moe/train.py --preset smoke --balance aux --aux_coef 0.3

# 改结构 / 改步数 / 换设备（auto | mps | cuda | cpu）
python learning_env/projects/p3_tiny_moe/train.py --n_experts 8 --top_k 2 --steps 300
python learning_env/projects/p3_tiny_moe/train.py --shared 0 --steps 300
python learning_env/projects/p3_tiny_moe/train.py --n_experts 0 --steps 100          # 纯 dense FFN
python learning_env/projects/p3_tiny_moe/train.py --device cpu

# dense vs MoE（dense 的 d_ff 匹配 MoE 激活 FFN 宽度 = d_ff*(top_k+shared)）
python learning_env/projects/p3_tiny_moe/train.py --preset smoke --balance bias --compare-dense

# Mac 48GB / Apple Silicon 较大预设（MPS 自动选择；可加 --steps 50 冒烟）
python learning_env/projects/p3_tiny_moe/train.py --preset mac --balance bias --device auto

# 前沿配置表 / 激活占比 / all-to-all（L4）
python learning_env/projects/p3_tiny_moe/analysis.py

# 重新打印计分板（读 artifacts/*.json）
python learning_env/projects/p3_tiny_moe/milestones.py

# 查看预设参数量
python learning_env/projects/p3_tiny_moe/model.py
```

常用参数（`train.py`）：`--preset smoke|mac`、`--balance none|aux|bias`、`--n_experts`、`--top_k`、`--shared`、`--steps`、`--lr`、`--batch_size`、`--gamma`、`--aux_coef`、`--log_every`、`--device auto|mps|cuda|cpu`、`--seed`、`--compare-dense`、`--out`（默认 `./artifacts`）。

## 本机实测结果（Windows，CPU，Python 3.13.17，torch 2.15.0+cpu）

| 项目 | 结果 |
| --- | --- |
| `selfcheck.py` | 11/11 PASS，退出码 0；自检内部计时约 2.5–2.8 s，进程总耗时约 5 s |
| smoke 参数量 | **total 202,560 / active 137,024**（67.6%）；dense 对照（`d_ff=384`）total = active = 136,512 |
| smoke 训练耗时 | 训练循环 wall：`none` 13.68 s、`bias` 11.99 s、`aux` 13.82 s（进程约 16–18 s，随机器负载波动）；300 步，seed=0；`--compare-dense` 进程 21.76 s（dense 5.74 s + MoE 12.02 s） |
| loss 轨迹 | `none`：train CE 3.335 → 0.7083，val CE 3.339 → 0.6981；`bias`：train CE 3.335 → 0.6821，val CE 3.339 → 0.6873；`aux`：train CE（含 aux 项）3.436 → 0.7318，val CE 3.339 → 0.7364，mean aux loss 1.0047 |
| counts / utilization | `none` `[194169, 243835, 211512, 272084]` / `[0.211, 0.265, 0.230, 0.295]`；`bias` `[228746, 232169, 229704, 230981]` / `[0.248, 0.252, 0.249, 0.251]`；`aux` `[221900, 212927, 248522, 238251]` / `[0.241, 0.231, 0.270, 0.259]` |
| entropy / imbalance | `none` 1.378 nats（norm 0.994），**1.181x**；`bias` 1.386 nats（norm 1.000），**1.008x**；`aux` 1.384 nats（norm 0.999），**1.079x** |
| bias 向量 | `bias` 两层最终 `[[0.1, 0.1, 0.05, -0.01], [0.1, 0.05, 0.12, 0.01]]`（γ=0.01 的整数倍） |
| dense vs MoE | dense `d_ff=384`：total=active=136,512，val CE 0.7500，wall 5.74 s；MoE `d_ff=128 ×4 top-2 shared=1`：total 202,560 / active 137,024（67.6%），val CE 0.6873，imbalance 1.008x，wall 12.02 s |
| `analysis.py` | 10/10 PASS，进程耗时约 0.12 s；激活占比 DeepSeek-V3 5.51%（18.1×）、Kimi K2 3.20%（31.2×）、GLM-4.5 9.01%（11.1×）、Mixtral 8x7B 27.62%（3.6×）、Llama 4 Scout 15.60%、Maverick 4.25%、Qwen3-Next-80B-A3B* 3.75%；top-8 → dispatch 512 MiB / disp+comb 1024 MiB / 21.47 ms @ 400 Gbps；top-2 5.37 ms、top-1 2.68 ms、top-4 10.74 ms、top-10 26.84 ms；top-8 在 100/400/900 Gbps 下 85.90 / 21.47 / 9.54 ms |
| 计分板 | 按顺序跑 `selfcheck.py` → `none` → `bias` → `analysis.py` 后 L1–L4 全 `[PASS]`，Next challenge 提示全部达成；`aux` 与 `--compare-dense` 供第 3 关对比 |
| `--preset mac` 冒烟 | 只跑了 10 步（CPU，4.19 s）：total 2,643,584 / active 1,070,720（40.5%，8 experts top-2 + 1 shared），val CE 3.363 → 2.162，imbalance 1.301x；完整 1000 步留给 48GB Apple Silicon |

**怎么读这些数字（诚实版）**：300 步、单 seed、4 个专家的 `none` 基线只是**轻度偏斜**（1.181x，最热专家 29.5% vs 最冷 21.1%），并非严重坍缩；`bias`（γ=0.01）把它压到 1.008x，norm entropy 1.000，val CE 还略低（0.687 vs 0.698）；`aux`（α=0.10）也降到 1.079x，但 val CE 最高（0.736），符合“aux 项通过梯度与语言建模目标竞争”的直觉。差异都不大，值得用 `--steps 500`、`--seed 1/2` 或 `--preset mac` 复核后再写结论；不要把这组 tiny 数字说成“aux 一定比 bias 差”。

## Mac 48GB / MPS 说明

- **设备自动选择**：`model.pick_device("auto")` 按 `mps > cuda > cpu` 顺序探测；本机（CPU-only）会落到 `cpu`。`--device mps` / `cuda` / `cpu` 可显式指定；`selfcheck.py`、`train.py`、`analysis.py` 共用这个 helper。
- **MPS（Metal Performance Shaders，Apple 的 GPU 计算后端）兼容性**：全程 `float32`、不使用 `float64`；不使用任何 CUDA 专属 API（无 `torch.cuda.amp`、无 flash-attn / triton / bitsandbytes、无 `torch.compile`）。`counts` 与 `f_hard` 的 `torch.bincount` 在 CPU 上计算（`idx.detach().cpu()`）再按需搬回设备，避免 MPS 不支持的算子；其余操作（`embedding`、`linear`、`softmax`、`masked_fill`、`triu`、`layer_norm`、`gelu`、`cross_entropy`、`topk`、`gather`、`index_add`）均为 MPS 常规支持算子。
- **可选兜底**：若某些 torch 版本上个别算子缺 MPS kernel，可在命令前加环境变量 `PYTORCH_ENABLE_MPS_FALLBACK=1`（macOS / zsh 示例：`PYTORCH_ENABLE_MPS_FALLBACK=1 python3 train.py --preset mac`），缺的算子会自动回落到 CPU，但可能变慢。
- **显存/内存占用（48GB 统一内存绰绰有余）**：
  - `smoke`：202,560 参数，float32 权重约 0.8 MB；权重 + 梯度 + AdamW 两阶矩约 3–4 MB；激活（batch 16、序列 48、2 层）更小。
  - `mac` 预设：`n_layer=4, n_head=4, n_embd=128, block_size=96, d_ff=256, n_experts=8, top_k=2, shared_experts=1`，共 **2,643,584** 参数（active 1,070,720，40.5%），float32 权重约 10.6 MB，权重 + 梯度 + AdamW 状态约 42 MB；batch 24 × 序列 96 × 128 维的激活与 8 个固定验证 batch 合计远小于 1 GB，离 48 GB 预算差两个数量级。
  - 训练吞吐受 MPS 后端与 kernel 覆盖影响；本项目不依赖速度门禁。`mac` 预设默认 1000 步、`batch_size=24`，只想冒烟验证可加 `--steps 50`，或加 `--device cpu` 做对照（本机 10 步 CPU 约 4.2 s）。
- `mac` 预设的完整 1000 步未在本机（无 Apple Silicon）实测；参数量与配置构造已在 CPU 上校验，10 步冒烟已跑通。首次在 Mac 上运行时建议先跑 `selfcheck.py`，再用 `--preset mac --steps 50` 验证 `mps` 路径。

## 里程碑说明

计分板由 `milestones.py` 统一判定（读 `artifacts/selfcheck.json`、`progress.json`、`frontier.json`），`train.py` 每次运行结束与 `analysis.py` 结束都会打印；`[PASS]`/`[TODO]` 后跟 `Next challenge` 具体动作。`milestones.py` 可随时重放。

| 级别 | 名称 | 数值阈值（smoke 预设置） | 证据/落盘 |
| --- | --- | --- | --- |
| L1 | 自检徽章 | `selfcheck.py` 11/11 PASS，退出码 0 | `artifacts/selfcheck.json` |
| L2 | 跑通徽章 | 至少一次 MoE run：val CE 下降，且记录 utilization（和=1）、entropy、norm_entropy、imbalance | `artifacts/progress.json` |
| L3 | 均衡徽章 | 同签名 `none` vs `bias`：`bias.imbalance ≤ 1.05x` 且 `≤ 0.90 × none.imbalance`，且 `bias.val_ce ≤ none.val_ce + 0.25` nats | `progress.json` 中同签名 run 对 |
| L4 | 前沿徽章 | `analysis.py` 10/10 checks PASS（配置表、激活占比、all-to-all 算术） | `artifacts/frontier.json` |

- **L1**：`selfcheck.py` 覆盖 top-k gate 归一化与 selection-only bias、bias 更新方向、偏斜路由器玩具（bias 把 2.0x 压到约 1.06x）、shared expert 参数增量、active/total 参数、MoE 前向/反向、aux loss 公式（均匀 = 1.0、偏斜 > 1.5）、单 batch 过拟合、确定性、analysis 算术与计分板逻辑。
- **L2**：`counts` 是整次训练累计；`utilization_i = counts_i / Σ counts` 和为 1；`entropy = -Σ u_i ln u_i`（nats），`norm_entropy = entropy / ln(E)`；`imbalance = max(counts) / mean(counts)`。smoke 300 步（`top_k=2`，2 个 MoE 层）`counts` 总和 = 300×16×48×2×2 = 921,600。
- **L3**：“同签名”指 `milestones.SIGNATURE_KEYS` 全部一致（preset、seed、steps、batch_size、learning_rate、模型形状、`n_experts`、`top_k`、`shared_experts`、`tie_weights`、vocab_size）。改了 `--steps`、`--seed`、`--n_experts` 等必须重跑同配置的 `none` 基线。阈值显式写在 `milestones.py`（`L3_IMBALANCE_RATIO=0.90`、`L3_IMBALANCE_MAX=1.05`、`L3_LOSS_MARGIN=0.25`），loss 余量用来挡住“专家均匀但语言建模崩掉”。`--balance aux` 不计入 L3（它属于第 3 关对比交付物）。
- **L4**：`analysis.py` 的 10 项检查包括 8192 tokens / hidden 4096 / top-2 / fp16 = 128 MiB dispatch、dispatch+combine = 256 MiB、100 Gbps 下 21.4748 ms、DeepSeek-V3 top-8 = 1 GiB @ 400 Gbps = 21.4748 ms、DeepSeek-V3 激活占比 37/671、`SOURCES.md` 关键数字匹配、必含模型齐全、all-to-all 至少 3 行且 combine 为 dispatch 两倍等。
- **可复现**：模型初始化与训练用 `torch.manual_seed(seed)`，数据切分与 batch 用 `numpy.random.default_rng(seed)` / `seed+10007`；默认 smoke 两次运行 loss 完全一致。
- **保持计分板干净**：做探索实验时可用 `--out` 指到别的目录，避免把奇怪的 run 混进 `artifacts/progress.json`（L1/L4 标记在 `--out` 目录里也需要重新生成）。

## 练习（对应 TASK.md 第 3 关）

1. **结构消融**：`--shared 0` vs `--shared 1`，同 seed/steps 对比参数量（预期差 32,768 total/active）、val CE 与 imbalance。
2. **专家数与 top-k**：`--n_experts 8 --top_k 2`（或 `--top_k 1`、`--n_experts 4 --top_k 1`），预测并观察 counts 分布、激活占比、wall time。
3. **bias 强度**：`--gamma 0.002 / 0.01 / 0.05`，记录 imbalance、bias 向量幅度与 val CE；gamma 太大是否震荡或变差？
4. **aux 强度**：`--aux_coef 0.03 / 0.1 / 0.3`，记录 aux loss（均匀 ≈ 1.0）、val CE、imbalance 的权衡。
5. **步数与种子**：`--steps 500` 或 `--seed 1/2`，检验 none vs bias 差异是否稳健（不要凭单次 300 步下结论）。
6. **bias 方向 bug 实验**：把 `MoEFFN.update_routing_bias` 里的 `-=`/`+=` 故意反过来（或临时改 `aux_loss_free_bias_update`），先预测 imbalance 会不会更差，再跑 300 步验证（做完改回）。
7. **闭卷重写路由**：不看代码重写 `route_topk`，用 `selfcheck.py` 的 `test_top_k_gate_and_selection` 思路自测。
8. **all-to-all 扫描**：自己写脚本或改 `analysis.py` 的参数，扫 tokens ∈ {2048, 8192, 32768}、bandwidth ∈ {100, 400, 900} Gbps、top-k ∈ {1, 2, 4, 8}，列敏感性表并解释。
9. **核对 SOURCES**：在 `../../SOURCES.md` 找到 `analysis.py` 每个数字的来源行，检查 `?` / `—` 是否合理，若有遗漏或口径错误写出修正建议。
10. **Mac 预设**：在 Apple Silicon 上跑 `--preset mac --balance none` 与 `--preset mac --balance bias`（各 1000 步），对比 loss、imbalance 与 wall time。
11. **书面题（闭卷）**：关闭 AI 自动补全，先闭卷完成 [`QUESTIONS.md`](QUESTIONS.md) 的 5 题并把答案落盘 `workspace/projects/p3_tiny_moe/writeup.md`，再回看参考实现与 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 自评 0–3 分。

## 说明与限制

- **字符级 tiny LM，loss 不可跨语料/词表比较**：27 字符词表、单 seed、300 步；val CE 只能在同一数据/配置内做相对比较，不能与子词模型或大模型 loss 对比。
- **MoE 是教学简化**：没有 capacity factor 与 token drop、没有 router z-loss / sequence-wise balance loss、没有多卡 EP 或 all-to-all 实现；`route_topk` 用 softmax 概率做 selection-only bias（论文在亲和度分数上加 bias；Month 05 玩具把 bias 加在 softmax 之前）；只在 CPU 上以 float32 训练，未用 BF16/FP8。
- **bias 更新**：每步更新、无衰减/裁剪；`aux` 取各 MoE 层平均，`f_i` 用 top-1（与 Month 05 `aux_load_balance_loss` 一致）。
- **`analysis.py` 口径**：`tokens=8192`、`hidden=4096`、`fp16=2B`、`bandwidth=400 Gbps` 是教学假设，不是官方配置；all-to-all 是理想下界，忽略延迟、拥塞、路由偏斜与拓扑；`SOURCES.md` 未给的字段写 `?`（如 Llama 4 routed 专家数、gpt-oss 激活参数与 shared），Qwen3-Next-80B-A3B / gpt-oss 的总参数取自模型名；Qwen3-MoE 的总/激活在 `SOURCES.md` 中没有。
- **未在本机验证**：`mac` 预设完整 1000 步与 MPS 路径（本机 CPU-only，仅跑了 10 步冒烟）。
- 相关文档：Month 05 `../../monthly_tasks/month_05_moe.md`、Month 06 `../../monthly_tasks/month_06_systems.md`、Month 17 `../../monthly_tasks/month_17_deepseek_deepdive.md`、前沿事实来源 `../../SOURCES.md`、Month 05 脚手架 `../../scaffold/month_05_moe/README.md`。

# Python 环境搭建指南（SETUP）

> 缩写全称见 [`GLOSSARY.md`](GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 服务对象：Month 01—18 路线（`ROADMAP_18M.md`）的全部脚手架、任务卡与
> `projects/p0—p5` 小项目。
> 配套：`requirements.txt`（按月分组注释）、`scaffold/month_01..18`（每月脚手架）、
> `projects/p0..p5`（穿插小项目）。
> 本指南中的"本机实测"记录于 2026-11-22；新增脚手架验证于 2026-12-06；
> 小项目与 MPS 适配验证于 2026-12-28。环境变化后
> 请以 `python -c "import sys; print(sys.executable)"` 实测为准。

## 0. 本机实测结果（2026-11-22；2026-12-28 复测）

| 项 | 实测值 | 说明 |
| --- | --- | --- |
| 系统 Python | **Python 3.14.6**，位于 `D:\Python\python.exe` | `where python` 的第一个结果；WindowsApps 目录另有一个商店版 stub，注意别用错 |
| numpy | 2.4.6 | 满足 ≥1.26 |
| torch | **2.11.0+cu128**（已装 CUDA 版） | 满足 ≥2.1，可跑 Month 02 对齐测试与 Month 08—15 的 tiny 训练 |
| matplotlib | 3.11.1 | 满足 ≥3.8 |
| tqdm | 4.69.1 | 满足 ≥4.66 |
| conda | **未安装**（`where conda` 无结果） | 建议直接用 venv，conda 步骤见 §2.2 备用 |
| transformer_lens / nnsight / circuitkit | 本机未安装 | 可选，按 §4 安装（建议独立虚拟环境） |

2026-12-28 在另一台 Windows CPU-only 机器复测：Python 3.13.17、torch 2.15.0+cpu、
numpy 2.5.5；18 个脚手架与 6 个小项目全部 selfcheck 通过。Apple Silicon
（MPS，48GB 统一内存）是本轮小项目的目标平台，但本仓库验证机没有 Apple 硬件，
MPS 路径只做了代码检查与 `--device cpu` 对照，未在真机跑满步数（见 `VERIFICATION.md`）。

结论：**Month 01—18 的脚手架与小项目 P0—P5 在本机可运行**（numpy/torch 齐全；需要 GPU 的真实训练除外）。全部脚手架的运行验证结果见 `learning_env/scaffold/*/README.md`、`learning_env/projects/*/README.md` 与 `learning_env/VERIFICATION.md`。

## 1. 推荐环境策略

- 全局解释器（3.14.6）已能满足 Month 01—18 的 Python 依赖。**可选的机制工具建议用独立虚拟环境**，因为 CircuitKIT（transformers 5 + transformer-lens 3.8.0）可能与主环境冲突。
- 总体布局建议：`llm-study`（主环境）＋ `llm-study-mech`（可选机制工具，独立）。

## 2. 创建虚拟环境

### 2.1 venv（推荐，本机已具备）

```bat
:: 在工作区根目录外或任意位置（建议 D:\SelfStudying\LLMLearning\.venvs\）
mkdir D:\SelfStudying\LLMLearning\.venvs
cd /d D:\SelfStudying\LLMLearning\.venvs

:: 主环境（Month 01—18 通用依赖）
D:\Python\python.exe -m venv llm-study

:: 可选机制工具环境
D:\Python\python.exe -m venv llm-study-mech
```

激活（每次新开终端）：

```bat
D:\SelfStudying\LLMLearning\.venvs\llm-study\Scripts\activate.bat
```

验证（激活后）：

```bat
python -c "import sys; print(sys.executable, sys.version)"
pip --version
```

### 2.2 conda（备用，本机未装 conda）

```bat
conda create -n llm-study python=3.11 -y
conda activate llm-study
```

- 版本建议：主环境 Python 3.10+（本机 3.14.6 已实测通过）；可选的 CircuitKIT 需要 Python 3.10—3.12，建议单独建 `llm-study-mech`。
- 若 conda 环境需要 CUDA 版 torch，按 https://pytorch.org 官方命令安装（§5 常见坑 1）。

## 3. Month 01—18 脚手架与验证

依赖：Month 01—05、09—18 主要用 `numpy` + 标准库；Month 02/06/07 可用 `torch`；Month 08—15 的真实训练需要 `torch` + GPU；小项目 P0—P5 需要 `torch`（CPU 即可，Apple Silicon 自动走 MPS）。按 `requirements.txt` 安装即可。

| 月 | 命令（在仓库根目录运行） |
| --- | --- |
| 01 | `python learning_env/scaffold/month_01_backprop_numpy/selfcheck.py`；`gradient_check.py`；`train.py --reference` |
| 02 | `python learning_env/scaffold/month_02_transformer_mha/selfcheck.py`；`test_attention_alignment.py --self-test`；`backward_lab.py --check` |
| 03 | `python learning_env/scaffold/month_03_attention_variants/selfcheck.py`；`demo.py`；`mla_lab.py --check` |
| 04 | `python learning_env/scaffold/month_04_post_training/selfcheck.py`；`toy_demo.py` |
| 05 | `python learning_env/scaffold/month_05_moe/selfcheck.py`；`demo.py` |
| 06 | `python learning_env/scaffold/month_06_systems/selfcheck.py`；`demo.py`；`simulations/ring_allreduce.py`；`simulations/pipeline_1f1b.py`；`simulations/zero_fsdp.py` |
| 07 | `python learning_env/scaffold/month_07_synthesis/selfcheck.py`；`flash_attention.py --demo` |
| 08 | `python learning_env/scaffold/month_08_pretrain_ablation/selfcheck.py`；`train.py --preset tiny --steps 100`；`eval.py --batches 5` |
| 09 | `python learning_env/scaffold/month_09_data_pipeline/selfcheck.py`；`pipeline.py --demo` |
| 10 | `python learning_env/scaffold/month_10_ablation_round1/run_ablation.py --demo` |
| 11 | `python learning_env/scaffold/month_11_checkpoint_analysis/selfcheck.py`；`analyze.py --demo` |
| 12 | `python learning_env/scaffold/month_12_ablation_round2/selfcheck.py`；`compare.py --config configs.json` |
| 13 | `python learning_env/scaffold/month_13_failure_attribution/selfcheck.py`；`failure_log.py --demo` |
| 14 | `python learning_env/scaffold/month_14_scaling/selfcheck.py`；`fit_scaling.py --demo` |
| 15 | `python learning_env/scaffold/month_15_memo_interview/selfcheck.py`；`memo_builder.py --demo` |
| 16 | `python learning_env/scaffold/month_16_interview_drills/selfcheck.py`；`drill.py --check`；`drill.py --category systems --n 5` |
| 17 | `python learning_env/scaffold/month_17_deepseek_deepdive/selfcheck.py`；`quiz.py --check`；`quiz.py --layer 3 --topic MLA --answer` |
| 18 | `python learning_env/scaffold/month_18_mock_interview/selfcheck.py`；`mock.py --check`；`mock.py --score 4 4 4 3 3` |

说明：

- Month 02/06/07 的 torch 路径可选；无 torch 时 Month 02 会退回 NumPy 参考。
- Month 08 的 `tiny` 预设是合成周期任务，只验证训练循环；真实 0.05B—0.5B 训练需要 uint16 `.bin` 数据 + GPU，见 `ROADMAP_18M.md` §5。
- Month 09 的 demo 产出 `artifacts/train.bin` / `val.bin` / `data_card.json`，可接 Month 08 的 `--data`。
- Month 10/12 的 demo 会调用 Month 08 训练 tiny 模型，CPU/GPU 秒级。
- 旧 12 个月研究材料已删除；机制可解释性仅作可选外部工具，不在主线。

### 3.1 小项目 p0—p5 命令（在仓库根目录运行）

按 `Month 02 → P0 → Month 03 → P1 → Month 04 → P2 → Month 05 → P3 → Month 06 → P4 → Month 07 → P5 → Month 08` 的顺序执行；每项约 1 周，入口见各项目 `TASK.md`，总览见 `projects/README.md`。

| 项目 | 命令（先 selfcheck 拿 L1，再看计分板） |
| --- | --- |
| P0 `p0_nanogpt_bridge` | `python learning_env/projects/p0_nanogpt_bridge/selfcheck.py`；`train.py`（450 步 smoke，约 20–30 s）；`sample.py --prompt "the " --max_new_tokens 100`；`milestones.py` |
| P1 `p1_attention_variants_gpt` | `python learning_env/projects/p1_attention_variants_gpt/selfcheck.py`；`mla_lab.py --check`；`train.py --preset smoke --steps 200`；`bench.py` |
| P2 `p2_post_training_tiny` | `python learning_env/projects/p2_post_training_tiny/selfcheck.py`；`train.py --stage sft`；`train.py --stage dpo`；`train.py --stage grpo`；`train.py --stage grpo --group_size 2`；`milestones.py` |
| P3 `p3_tiny_moe` | `python learning_env/projects/p3_tiny_moe/selfcheck.py`；`train.py --preset smoke --balance none`；`train.py --preset smoke --balance bias`；`train.py --preset smoke --balance aux`；`analysis.py`；`milestones.py` |
| P4 `p4_inference_lab` | `python learning_env/projects/p4_inference_lab/selfcheck.py`；`bench.py`；`speculative.py`；`prefix_cache.py --demo`；`milestones.py` |
| P5 `p5_frontier_config_lab` | `python learning_env/projects/p5_frontier_config_lab/selfcheck.py`；`configs.py`；`estimate.py`；`micro_ablation.py --preset smoke`（约 60–90 s）；`milestones.py` |

说明：

- 所有项目默认 `--device auto`，按 `mps > cuda > cpu` 探测，全部 float32；自检与里程碑数字不依赖 wall-clock（只有 tok/s、加速比随机器变）。
- 运行产物写在各项目 `artifacts/`（已被 `.gitignore` 忽略）；你的交付物写 `workspace/projects/pX_.../`。
- P0 与 Month 02 共用 `scaffold/month_02_transformer_mha` 的 MHA 知识但不 import 其他脚手架；P1 的 `bench.py` 数字与 Month 03 的 cache 账一致。

### 3.2 Mac / Apple Silicon（48GB 统一内存）说明

- 安装：Apple Silicon 上 `pip install torch` 默认包即包含 MPS 后端；不需要 CUDA 版，也不需要 flash-attn / triton / bitsandbytes（本项目不用这些）。
- 设备：所有小项目与 Month 08 的 `train.py`/`eval.py` 会自动选 `mps`；也可显式 `--device cpu` 对比。若个别算子报 MPS 不支持，设置环境变量 `PYTORCH_ENABLE_MPS_FALLBACK=1`，或先 `--device cpu` 定位。
- 内存：默认 `smoke` 预设在 CPU 上几十秒；各项目 `mac` 预设最大约 2.6M 参数（P3）与 P0 的 10.7M 参数，float32 权重 + AdamW 状态 + 激活 + KV cache 远小于 8GB，在 48GB 统一内存上很宽裕。真实大模型训练仍需租卡（见 `ROADMAP_18M.md` §5）。
- 数值：项目全程 float32，不使用 MPS 上不支持/易错的 float64；自检只断言确定性结果（形状、误差、等价、字节数），不对 tok/s 做门槛。

## 4. 可选：机制可解释性工具

机制可解释性不在 Month 01—18 主线内；如果要做一次可选演示，用外部工具即可：

- TransformerLens：`pip install transformer-lens`（logit lens / activation patching）
- nnsight：`pip install nnsight`（本地 gpt2 不需要 key）
- CircuitKIT：`pip install circuitkit`（建议独立环境 Python 3.10—3.12）

这些工具不提供本仓库脚手架；Month 17 的 DeepSeek 设计卡已覆盖 MLA/MoE/FP8/GRPO
等主线知识点。

## 5. 常见坑

1. **torch 与 CUDA 版本不匹配**：不要直接 `pip install torch`；按 https://pytorch.org 选择与本机 CUDA 匹配的官方命令。本机已装 2.11.0+cu128，无需重装。CPU 版 torch 同样能完成 Month 02/06/07 的对齐/模拟任务（只是慢）。
2. **Windows 长路径**：脚手架目录名较长（如 `month_01_backprop_numpy`），git 克隆 nanoGPT 等仓库时若报路径过长，启用 `git config --system core.longpaths true`。
3. **两个 python 在 PATH 上**：本机 `D:\Python\python.exe`（3.14.6）与 WindowsApps 商店 stub 并存；创建 venv 时务必用完整路径 `D:\Python\python.exe -m venv ...`。
4. **CircuitKIT 依赖冲突**：transformers 5 / transformer-lens 3.8.0 的组合不要与 nanoGPT 官方仓库环境混用（见 §1）。
5. **nanoGPT 官方仓库训练时间**：CPU 上跑完整 shakespeare_char 很慢；官方仓库用于"真实可执行的更大规模训练"（步骤真实，但不要求本地跑通大训练）。本仓库的 **P0 `p0_nanogpt_bridge`** 是从零手写的字符级 GPT 小型桥接（约 34 万参数、离线语料、smoke 约 20–30 s），用于把 Month 02 的 MHA 拼成可训练/可采样模型；不要求克隆或完整跑通官方 nanoGPT。
6. **nnsight 远程模型**：NDIF 远程推理（LLaMA/Mistral 等）需要 NDIF API key（https://nnsight.net 申请）；本地 gpt2 不需要 key。
7. **Python 3.14 与机制工具**：CircuitKIT 官方支持 3.10—3.12；如用可选机制工具，请用独立环境。
8. **Apple Silicon / MPS**：不要在 MPS 上用 float64、`torch.compile`、flash-attn 或 CUDA-only 算子；本仓库项目已避开。若某个自写算子报 “not implemented for MPS”，先 `--device cpu` 验证逻辑，再用 `PYTORCH_ENABLE_MPS_FALLBACK=1`。`torch.load` 加载 checkpoint 时用 `map_location="cpu"` 再 `.to(device)`，避免跨设备报错。
9. **项目 `artifacts/` 不是提交内容**：小项目运行产生的 `artifacts/` 已由根 `.gitignore` 忽略；要提交的是 `workspace/projects/pX_.../` 里的复盘、消融表与笔记。

## 6. 从零重装演练路径（Month 08—15 复现）

Month 08—15 的复现要求是"另一个人可以在不询问你的情况下重跑核心结果"。用下面的路径在干净目录演练：

1. 新目录 `D:\SelfStudying\LLMLearning\.venvs` 下用 §2.1 重建环境；
2. `pip install -r learning_env/requirements.txt`（按分组注释，跳过与实验无关的组）；
3. 依次跑 §3 中与你实验相关的验证命令；
4. 用 `month_09_data_pipeline/pipeline.py` 的 `data_card.json` 与 `month_08` 的配置/checkpoint 记录复现路径；
5. 不可复现项如实写入 `workspace/month_15/` 的 memo 边界栏，并从 claim 中移除依赖。

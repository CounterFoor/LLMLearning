# Python 环境搭建指南（SETUP）

> 缩写全称见 [`GLOSSARY.md`](GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 服务对象：Month 01—18 路线（`ROADMAP_18M.md`）的全部脚手架与任务卡。
> 配套：`requirements.txt`（按月分组注释）、`scaffold/month_01..18`（每月脚手架）。
> 本指南中的"本机实测"记录于 2026-11-22；新增脚手架验证于 2026-12-06。环境变化后
> 请以 `python -c "import sys; print(sys.executable)"` 实测为准。

## 0. 本机实测结果（2026-11-22）

| 项 | 实测值 | 说明 |
| --- | --- | --- |
| 系统 Python | **Python 3.14.6**，位于 `D:\Python\python.exe` | `where python` 的第一个结果；WindowsApps 目录另有一个商店版 stub，注意别用错 |
| numpy | 2.4.6 | 满足 ≥1.26 |
| torch | **2.11.0+cu128**（已装 CUDA 版） | 满足 ≥2.1，可跑 Month 02 对齐测试与 Month 08—15 的 tiny 训练 |
| matplotlib | 3.11.1 | 满足 ≥3.8 |
| tqdm | 4.69.1 | 满足 ≥4.66 |
| conda | **未安装**（`where conda` 无结果） | 建议直接用 venv，conda 步骤见 §2.2 备用 |
| transformer_lens / nnsight / circuitkit | 本机未安装 | 可选，按 §4 安装（建议独立虚拟环境） |

结论：**Month 01—18 的脚手架在本机可运行**（numpy/torch/matplotlib/tqdm 齐全；需要 GPU 的真实训练除外）。全部脚手架的运行验证结果见 `learning_env/scaffold/*/README.md` 与 `learning_env/VERIFICATION.md`。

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

依赖：Month 01—05、09—18 主要用 `numpy` + 标准库；Month 02/06/07 可用 `torch`；Month 08—15 的真实训练需要 `torch` + GPU。按 `requirements.txt` 安装即可。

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
5. **nanoGPT 官方仓库训练时间**：CPU 上跑完整 shakespeare_char 很慢；真实预训练用
   `month_08_pretrain_ablation` 的小配置/租卡，官方仓库用于"真实可执行的更大规模训练"
   （步骤真实，但不要求本地跑通大训练）。
6. **nnsight 远程模型**：NDIF 远程推理（LLaMA/Mistral 等）需要 NDIF API key（https://nnsight.net 申请）；本地 gpt2 不需要 key。
7. **Python 3.14 与机制工具**：CircuitKIT 官方支持 3.10—3.12；如用可选机制工具，请用独立环境。

## 6. 从零重装演练路径（Month 08—15 复现）

Month 08—15 的复现要求是"另一个人可以在不询问你的情况下重跑核心结果"。用下面的路径在干净目录演练：

1. 新目录 `D:\SelfStudying\LLMLearning\.venvs` 下用 §2.1 重建环境；
2. `pip install -r learning_env/requirements.txt`（按分组注释，跳过与实验无关的组）；
3. 依次跑 §3 中与你实验相关的验证命令；
4. 用 `month_09_data_pipeline/pipeline.py` 的 `data_card.json` 与 `month_08` 的配置/checkpoint 记录复现路径；
5. 不可复现项如实写入 `workspace/month_15/` 的 memo 边界栏，并从 claim 中移除依赖。

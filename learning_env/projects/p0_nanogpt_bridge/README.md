# P0 · nanoGPT 从零训练（nanoGPT bridge）

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)。本项目用一份自包含的字符级 GPT（Generative Pre-trained Transformer，生成式预训练 Transformer）实现，把 Month 02 的 MHA（Multi-Head Attention，多头注意力）拼成可训练、可采样的完整模型，为 Month 03 的注意力变体与 KV（Key-Value，键值）cache 做准备。
> 任务卡：[`TASK.md`](TASK.md) · 原理详解：[`KNOWLEDGE.md`](KNOWLEDGE.md)

## 快速开始

无需下载、无需新依赖（只用 `torch` / `numpy` / 标准库）。默认 `device=auto`，按 MPS（Metal Performance Shaders，Apple 的 GPU（Graphics Processing Unit，图形处理器）计算后端）> CUDA（Compute Unified Device Architecture，NVIDIA 的 GPU 计算平台）> CPU（Central Processing Unit，中央处理器）探测；本机为 CPU-only。在仓库根目录执行：

```bash
# 1) 自检（L1，约 2–4 s，退出码 0 表示 7/7 PASS）
python learning_env/projects/p0_nanogpt_bridge/selfcheck.py

# 2) 训练默认 smoke 预设（CPU，约 20–30 s；产出 artifacts/model.pt + progress.json）
python learning_env/projects/p0_nanogpt_bridge/train.py

# 3) 用训练好的 checkpoint 采样
python learning_env/projects/p0_nanogpt_bridge/sample.py --prompt "the " --max_new_tokens 100
```

也可以先 `cd learning_env/projects/p0_nanogpt_bridge`，然后直接用 `python selfcheck.py` 等短命令（下同，省略目录前缀）。在 Mac 上把上面的 `python` 换成 `python3` 即可。

## 文件表

| 文件 | 作用 |
| --- | --- |
| `model.py` | `GPTConfig`、`pick_device`、`CausalSelfAttention`、`MLP`、`Block`、`GPT`（decoder-only、可学习位置嵌入、Pre-LN（Pre-Layer Normalization，前置层归一化）、显式因果掩码、权重绑定、`forward(idx, targets=None)`、`generate(...)`、`num_params()`）；纯 matmul 注意力，不依赖 flash-attn / `torch.compile` |
| `data.py` | 离线确定性 mini-English 语料生成器、`CharTokenizer`（字符级 tokenizer）、`Corpus`、`build_corpus(data_path=None)`、`encode_corpus`、`get_batch`；支持 `--data path.txt` 换成任意本地文本 |
| `train.py` | 预设 `smoke`（默认）与 `mac`；AdamW（Adam with decoupled Weight decay，解耦权重衰减的 Adam）+ warmup/cosine + 梯度裁剪；定期打印 loss、跨线即时打印里程碑、输出最终采样与计分板；写 `artifacts/progress.json` 与 `artifacts/model.pt` |
| `sample.py` | 加载 `artifacts/model.pt` 采样：`--prompt`、`--max_new_tokens`、`--temperature`、`--top_k`、`--seed`、`--device` |
| `milestones.py` | 里程碑判定与计分板：`random_baseline`、`word_like_fraction`、`evaluate`、`format_report`；也可单独运行重放计分板 |
| `selfcheck.py` | 7 项快速自检（tokenizer 往返、前向形状、因果掩码、loss/反向、单 batch 过拟合、里程碑辅助函数、设备选择），打印 `[PASS]`/`[FAIL]`，退出码 0/1，写 `artifacts/selfcheck.json`（L1 标记） |
| `.gitignore` | 忽略 `artifacts/` 与 `__pycache__/` |
| `TASK.md` / `README.md` / `KNOWLEDGE.md` | 任务卡 / 本文件 / 原理讲义 |

`artifacts/`（运行时生成、不提交）：`model.pt`（权重 + config + 字符表 + 词表 + 指标）、`progress.json`（指标 + 计分板 + 下一关）、`selfcheck.json`、`challenge_overfit.json`。

## 命令

```bash
# 自检（L1）
python learning_env/projects/p0_nanogpt_bridge/selfcheck.py

# 训练 smoke（默认 seed=0，450 步）
python learning_env/projects/p0_nanogpt_bridge/train.py
python learning_env/projects/p0_nanogpt_bridge/train.py --steps 200 --seed 1 --lr 1e-3
python learning_env/projects/p0_nanogpt_bridge/train.py --device cpu      # auto | mps | cuda | cpu

# 采样
python learning_env/projects/p0_nanogpt_bridge/sample.py --prompt "the " --max_new_tokens 100
python learning_env/projects/p0_nanogpt_bridge/sample.py --temperature 0.5 --top_k 5
python learning_env/projects/p0_nanogpt_bridge/sample.py --temperature 0.0            # 贪心
python learning_env/projects/p0_nanogpt_bridge/sample.py --temperature 1.2 --top_k 0  # 关闭 top-k

# L4 挑战：单 batch 过拟合 loss < 0.10（约 3 s）
python learning_env/projects/p0_nanogpt_bridge/train.py --challenge overfit

# 或 L4 路径 B：记录一次单变量超参对照后正常训练
python learning_env/projects/p0_nanogpt_bridge/train.py --ablation "tie_weights=False: val 0.39->0.41"

# Mac 48GB / Apple Silicon 较大预设（MPS 自动选择；也可 --device cpu 对比）
python learning_env/projects/p0_nanogpt_bridge/train.py --preset mac

# 自定义本地文本（任意 UTF-8 文件，至少几百字符；词表/基线/词形判定自动适配）
python learning_env/projects/p0_nanogpt_bridge/train.py --data path/to/text.txt --out path/to/out_dir

# 重新打印计分板（读取 artifacts/progress.json）
python learning_env/projects/p0_nanogpt_bridge/milestones.py
```

常用参数（`train.py`）：`--preset smoke|mac`、`--steps`、`--lr`、`--device auto|mps|cuda|cpu`、`--seed`、`--data`、`--out`（默认 `./artifacts`）、`--ablation "..."`、`--challenge overfit`、`--overfit-steps`、`--overfit-lr`、`--overfit-batch-size`。

## 本机实测结果（Windows，CPU，Python 3.13.17，torch 2.15.0+cpu）

| 项目 | 结果 |
| --- | --- |
| `selfcheck.py` | 7/7 PASS，退出码 0，耗时约 2–4 s |
| smoke 参数量 | **342,048**（非嵌入 333,120；`wte` 2,784 + `wpe` 6,144 + 3 层 Block 332,928 + `ln_f` 192；`lm_head` 与 `wte` 权重绑定） |
| smoke 训练耗时 | 训练循环 **18.8–26.6 s**（两次实测，随机器负载波动；进程总耗时约 25–35 s），450 步，seed=0；两次运行 loss 完全一致 |
| val_loss 轨迹 | 初始化 3.4129（随机基线 ln(29)=3.3673）→ 1.2567@50 → 0.9301@100 → 0.5995@175 → 0.4546@250 → **0.3898@450**（基线的 11.6%） |
| 最终 train_loss | 0.3853（最后 20 步均值） |
| L2 解锁 | step 50：val_loss 1.2567 ≤ 1.6836（0.50×基线） |
| L3 解锁 | step 175：val_loss 0.5995 ≤ 0.8418（0.25×基线）且探针采样词形合法率 28/35 = 0.80；最终 46/47 = 0.98 |
| L4 挑战 | `--challenge overfit`：200 步约 2.9 s，loss 3.4326 → **0.0084** < 0.10 |
| 计分板 | 默认训练结束 3/4：L1–L3 已解锁，下一关 L4 |

最终采样示例（`--prompt "the " --max_new_tokens 100`，默认 temperature=0.8、top_k=20、seed=0）：

```text
the sun.
a frog is soft and big.
the frog likes the big frog.
a fish sees a dog.
again the frog is old a
```

模型只用 34 万参数、看的是模板生成的小型 mini-English 语料（29 字符词表），能到这一步靠的是把 next-token 交叉熵、因果掩码、残差/Pre-LN、AdamW 这几件事做对；它不是在“理解英语”。

## Mac 48GB / MPS 说明

- **设备自动选择**：`model.pick_device("auto")` 按 `mps > cuda > cpu` 顺序探测；本机（CPU-only）会落到 `cpu`。`--device mps` / `cuda` / `cpu` 可显式指定，不可用时给出清晰报错而不是静默回退；`sample.py`、`selfcheck.py` 同样使用这个 helper。
- **MPS（Metal Performance Shaders，Apple 的 GPU 计算后端，Apple Silicon 上的 GPU 加速后端）兼容性**：默认 `float32`，全程不使用 `float64`（MPS 不支持）；不使用任何 CUDA 专属 API（无 `torch.cuda.amp`、无 flash-attn / triton / bitsandbytes、无 `torch.compile`）；因果掩码在 CPU 上构造为 `bool` buffer（`persistent=False`）再随模型搬到设备，避免在 MPS 上调用 `triu` 等不必要算子；其余操作（`embedding`、`linear`、`softmax`、`masked_fill`、`layer_norm`、`gelu`、`cross_entropy`）均为 MPS 常规支持算子。
- **可选兜底**：若某些 torch 版本上个别算子缺 MPS kernel，可在命令前加环境变量 `PYTORCH_ENABLE_MPS_FALLBACK=1`（macOS / zsh 示例：`PYTORCH_ENABLE_MPS_FALLBACK=1 python3 train.py --preset mac`），缺的算子会自动回落到 CPU，但可能变慢。
- **显存/内存占用（48GB 统一内存绰绰有余）**：
  - `smoke`：342K 参数，float32 权重约 1.4 MB，权重+梯度+AdamW 两阶矩约 4–6 MB；与算力无关。
  - `mac` 预设：`n_layer=6, n_head=6, n_embd=384, block_size=256`，共 **10,736,256** 参数（非嵌入 10,626,816，head_dim=64），权重约 43 MB，权重+梯度+AdamW 状态约 0.17 GB；激活（batch 32、序列 256、每层注意力分数约 50 MB）与 16 个固定验证 batch 合计远小于数 GB，离 48 GB 预算差两个数量级。
  - 训练吞吐受 MPS 后端与 kernel 覆盖影响，可能比同级 CPU 快数倍到十几倍，但本项目不依赖速度门禁；`mac` 预设默认 3000 步、40 万字符语料，若只想冒烟验证可加 `--steps 50`，或加 `--device cpu` 做对照。
- `mac` 预设未在本机（无 Apple Silicon）实测过数值，参数量与配置构造已在 CPU 上校验；首次在 Mac 上运行时建议先跑 `selfcheck.py` 再用 `--steps 50` 验证 `mps` 路径。

## 里程碑说明

阈值相对随机基线 `ln(vocab_size)`（均匀猜下一字符的交叉熵）；smoke 预设 `vocab=29`，基线 3.3673。计分板由 `milestones.py` 统一判定，训练中跨线即时打印 `[MILESTONE]`，结束时打印 4 行完整计分板（`[ACHIEVED]` / `[LOCKED]` + 下一关动作）。

| 级别 | 名称 | 数值阈值（smoke） | 证据/落盘 |
| --- | --- | --- | --- |
| L1 | 自检徽章 | `selfcheck.py` 7/7 PASS，退出码 0 | `artifacts/selfcheck.json` |
| L2 | 破基线徽章 | `val_loss ≤ 0.50 × ln(V)`（≤ 1.6836） | `train.py` 跨线打印 + `progress.json` |
| L3 | 可读徽章 | `val_loss ≤ 0.25 × ln(V)`（≤ 0.8418）且采样词形合法率 ≥ 0.80（≥ 8 个词） | 训练中探针采样 + 最终 `progress.json` |
| L4 | 挑战徽章 | 单 batch 过拟合 loss < 0.10，或记录一次 `--ablation` 单变量对照 | `--out` 目录下 `challenge_overfit.json` 或 `progress.json` 的 `ablation` |

- **L1**：先跑 `selfcheck.py`，`train.py` 会读取 `artifacts/selfcheck.json`（或 `--out` 目录下的）来判定 L1。
- **L2/L3**：`train.py` 用固定验证 batch 评估，确保各步可比较；L3 除了 val_loss 还要求探针采样“读起来像词”——`milestones.word_like_fraction` 把采样文本切成英文单词，统计命中小型语料词表的比例。
- **L4**：路径 A `train.py --challenge overfit` 在 `--out`（默认 `artifacts/`）写 `challenge_overfit.json`，之后运行 `train.py` 会自动把 L4 计入计分板；路径 B 在正常训练时传 `--ablation "一句话结论"`。想保持计分板干净可用 `--out` 指到别的目录。
- **换 `--data`**：基线随新字符表自动变为 `ln(vocab_size)`，L3 词形合法率按新语料的词表统计；阈值比例不变。
- **可复现**：模型与采样用 `torch.manual_seed(seed)`，训练/验证 batch 用 `numpy.random.default_rng(seed+1/seed+2)`；默认 smoke 两次运行 loss 完全一致。

## 练习（对应 TASK.md 第 3 关）

1. **结构消融**：把 `CausalSelfAttention` 的因果掩码去掉（或移到 softmax 之后），先写下对 train loss 与采样的预测，再跑 100–450 步对比。
2. **缩放消融**：把 `1/√head_dim` 去掉或改成 `1/√n_embd`，观察 loss 曲线与梯度范数。
3. **权重绑定**：`GPTConfig(tie_weights=False)`，对比参数量、初始化 loss、最终 val_loss。
4. **MLP 变体**：把 GELU MLP 改成 SwiGLU（Swish-Gated Linear Unit，Swish 门控线性单元，三投影 + 门控），对齐 Month 03/08 的组件升级。
5. **升级为 GQA（Grouped-Query Attention，分组查询注意力）**：给 `CausalSelfAttention` 加 `n_kv_heads`（可被 `n_head` 整除，Q 头按组重复 K/V），验证 `n_kv_heads == n_head` 时与原实现等价。
6. **RoPE（Rotary Position Embedding，旋转位置编码）**：去掉 `wpe`，在 Q/K 上施加旋转，对比收敛速度。
7. **KV cache**：给 `generate` 加 KV cache，只让新 token 过注意力，对比采样速度与输出一致性（注意 cache 只在前缀稳定时有效）。
8. **采样对比**：固定 checkpoint，跑 `temperature=0.5/top_k=5`、`0.8/20`、`1.2/无 top_k`、贪心，记录多样性、重复与错误率，写进 `workspace/projects/p0_nanogpt_bridge/sampling.md`。
9. **超参对照**：`--lr 1e-3 / 3e-3 / 1e-2`、`--steps 150 / 450` 或换 `--data` 语料，写“预测—实际—结论”。

## 说明与限制

- **字符级 loss 不能和子词模型直接比**：GPT-2/DeepSeek 的 loss 是子词词表上的交叉熵；本项目用相对基线 `ln(vocab_size)` 的比例做里程碑，换词表自动缩放。
- **教学简化**：没有 KV cache（`generate` 每步重跑完整前缀）、没有 top-p、没有 dropout 调度/EMA/混合精度，注意力是纯 matmul 实现；这些正好留给 Month 03 和后续练习。
- **`sample.py` 输出由 checkpoint 决定**：不同 `--preset`、`--data`、`--steps` 的 checkpoint 词表可能不同，用 `--prompt` 时字符必须在词表内（否则会列出允许字符并退出）。
- 相关文档：Month 02 `../../monthly_tasks/month_02_transformer_mha.md`、Month 03 `../../monthly_tasks/month_03_attention_variants.md`、前沿模型事实来源 `../../SOURCES.md`。

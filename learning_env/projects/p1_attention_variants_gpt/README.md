# P1 · 把小 GPT 改装成 GQA/MQA/MLA + RoPE + KV cache

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。
> 任务卡：[`TASK.md`](TASK.md)（关卡、门禁、前沿连接）；知识详解：[`KNOWLEDGE.md`](KNOWLEDGE.md)；闭卷书面题：[`QUESTIONS.md`](QUESTIONS.md) + [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)。
> 插入位置：Month 03 之后、Month 04 之前；前置：Month 03（注意力变体）+ P0 nanoGPT（PyTorch 训练循环）。
> **学习规则（闭卷）**：先闭卷写再看参考实现；关闭 AI 自动补全。`closed_book.py` 与 `QUESTIONS.md` 按此执行，L1—L4 里程碑不变。

把 Month 03 的 NumPy 概念变成一个**可训练、可生成、可缓存解码**的微型 PyTorch GPT：同一份代码只改配置就能切换 MHA/GQA/MQA、RoPE（Rotary Position Embedding，旋转位置编码）开关、QK-Norm（Query-Key Normalization，查询-键归一化）与 sliding window（滑窗注意力），并用等价性测试和基准测试拿 4 枚徽章。

## 文件

| 文件 | 作用 |
| --- | --- |
| `model.py` | 微型 decoder-only GPT：`n_kv_head`（MHA/GQA/MQA）、`use_rope`、`qk_norm`、`window_size`；`forward(idx, targets=None, past_kv=None, position_offset=0, return_kv=False)`、`generate(use_cache=True/False)`、`cached_decode_logits`、`pick_device` |
| `mla_lab.py` | 简化 MLA（Multi-head Latent Attention，多头潜在注意力）：latent `d_c` + 解耦 RoPE key `d_rope` + cached decode；`cache_accounting` / `kv_cache_bytes` / `MODEL_CONFIGS` |
| `data.py` | 确定性离线模板语料 + 字符 tokenizer（23 个字符，约 7.0 万训练字符 / 0.8 万验证字符） |
| `train.py` | 微型训练循环；开关 `--n_kv_heads --use_rope --qk_norm --window_size`、`--preset smoke\|mac`、`--steps --device --seed`；打印 loss、greedy sample 与里程碑 |
| `bench.py` | Part 1：MHA/GQA/MQA/MLA cache 记账表；Part 2：tiny GPT decode 吞吐（cached vs no-cache，MHA/GQA/MQA）与记分板 |
| `milestones.py` | 4 关（L1—L4）定义与 `format_report(...)` 记分板（纯 ASCII，无 emoji） |
| `selfcheck.py` | 10 项自检：RoPE、repeat_kv、GQA/MQA 前向、GQA=MHA、cached decode 等价、滑窗、QK-Norm、MLA、cache 数字、训练一步 |
| `closed_book.py` | 闭卷固定接口 harness：`--init` 在 `workspace/` 生成 9 函数骨架（不覆盖）；`--check` AST（Abstract Syntax Tree，抽象语法树）禁用检查 + 13 项隐藏边界测试 + 写 `closed_book_pass.json` |
| `challenge.py` | 榜单式挑战：`--mode train` 预算封顶训练（val CE 奖牌）、`--mode decode` cached vs uncached 解码速度（加速比奖牌 + 个人最佳），写 `challenge_leaderboard.json` |
| `QUESTIONS.md` / `WRITEUP_RUBRIC.md` | 5 道闭卷书面题（RoPE、GQA/MQA、QK-Norm/滑窗、cached decode、MLA）与 0—3 分评分量规 + 关键得分点 |
| `TASK.md` | 任务卡（元信息、4 关安排、交付物、门禁、前沿连接） |
| `KNOWLEDGE.md` | 知识详解（RoPE、GQA/MQA、cached decode、mask、QK-Norm、滑窗、MLA、常见错误、自检） |

运行后会自动生成 `__pycache__/`，可随时删除。

## 快速验证

```bash
cd learning_env/projects/p1_attention_variants_gpt      # 从仓库根目录执行
python selfcheck.py                                     # 期望：10/10 PASS，记分板 2/4
python mla_lab.py --check                               # 期望：MLA 形状/cache/cached decode 全 PASS
python train.py --preset smoke --steps 200              # 默认 GQA 4Q/2KV，约 5 s CPU
python train.py --preset smoke --steps 200 --n_kv_heads 4   # MHA
python bench.py                                         # cache 表 + decode 吞吐，记分板 3/4
python closed_book.py --init                            # 生成 workspace 闭卷骨架（不覆盖）
python closed_book.py --check                           # 闭卷 13 项 + AST 禁用检查
python challenge.py --seconds 15                        # 训练挑战（15 s 预算）
python challenge.py --mode decode --seconds 15          # 解码速度挑战（15 s 预算）
```

本机实测（2026-12-28 至 2026-12-29，Windows 11，Python 3.13.17，torch 2.15.0+cpu，device=cpu；计时随机器负载波动，下表为一次干净复跑）：

- `selfcheck.py`：10/10 PASS，退出码 0，约 5—10 s；cached decode 与全序列 `max|diff| = 2.4e-07`。
- `mla_lab.py --check`：8 项全 PASS；`mla_lab.py --demo`：教学 MLA 24 元素/token/层 vs MHA 128（5.3×）。
- `train.py --preset smoke --steps 200`（GQA 4Q/2KV，93,952 参数）：train loss 3.2556 → 0.3295，val loss 3.2585 → 0.3235，4.2 s（20.8 ms/step）；sample：`'the red cat sees the corn . / the gold cat sees a '`；cached 与 uncached 贪心 token 一致。
- `bench.py`：cache 表与 Month 03 一致（Llama-3-8B GQA 128 KiB/token、8K=1.000 GiB；MLA 576 元素/token/层）；tiny 模型 cached decode 中位加速 1.95×（MHA 2.07×、GQA 1.95×、MQA 1.90×）；`max|logit diff| = 5.96e-07`；整脚本约 12 s（含 torch 导入）。
- `closed_book.py --check --impl <参考实现>`：13/13 PASS，AST 干净，约 0.1 s（测试本身；不含 torch 导入）；未实现的骨架 0/13、退出码 1，缺文件会打印 `--init` 指引。
- `challenge.py --seconds 15`：校准 5 步 21.5 ms/step → 计划 684 步；实际训练 639 步、14.7 s（43.4 steps/s，`stop=wall-clock`），val CE 3.2585 → 最佳 0.2993（随机基线 3.1355），GOLD，整脚本 19.8 s。`--mode decode --seconds 15`：5 次重复 13.8 s，中位加速 2.09×（MHA 2.19×、GQA 2.09×、MQA 1.97×；cached 483.8 tok/s、uncached 214.9 tok/s），GOLD，整脚本 16.9 s；共享机器上其他复跑为 1.94×—2.12×（仍 GOLD，步数随负载在 550—640 步间波动，val CE 稳定在 0.30 左右）。

## 闭卷自测与挑战赛（CS336 风格加练）

**闭卷规则**：先关闭 AI 自动补全，自己写；写不出来再看 `model.py` / `KNOWLEDGE.md`。闭卷通过或订正后才对照参考实现。

```bash
python closed_book.py --init          # 创建 workspace/projects/p1_attention_variants_gpt/closed_book_impl.py（已存在则跳过）
python closed_book.py --check         # AST 检查 + 13 项隐藏边界测试；全过写 closed_book_pass.json
python closed_book.py --check --impl PATH   # 评测另一份实现文件
python challenge.py --seconds 45      # 训练挑战（默认 45 s，整脚本约 50 s）
python challenge.py --mode decode     # 解码速度挑战（默认 30 s 预算，整脚本约 35 s 以内）
```

- **固定接口**：`closed_book_impl.py` 需实现 9 个函数（签名与精确约定见 `--init` 生成的 docstring）：`rmsnorm(x, weight, eps=1e-6)`、`build_rope_tables(seq_len, head_dim, base=10000.0)`（split-half，返回 `(T, d/2)` 的 `cos/sin`）、`apply_rope(x, cos, sin)`、`repeat_kv(x, n_rep)`、`scaled_dot_product_attention(q, k, v, causal=True)`（手写 softmax、缩放 `1/sqrt(d)`、非方阵 causal 右对齐）、`gqa_attention(q, k, v, n_kv_heads, causal=True)`、`causal_mask(seq_len_q, seq_len_k, sliding_window=None)`（bool 掩码，True=可见）、`qk_norm(q, k, weight_q, weight_k, eps=1e-6)`、`cached_decode_step(q, k, v, past_kv=None, position_offset=0, sliding_window=None)`（返回 `(out, (K_full, V_full))`，cache 存 `repeat_kv` 之前、K 已旋转、完整 cache 要求 `T_past == position_offset`）。
- **AST 禁用**：`torch.nn`、`torch.nn.functional`、`torch.optim` 的 import/属性使用；任何 `.softmax` / `.log_softmax` 属性快捷方式（必须手写 max 减法 + exp + 归一化）；import 参考模块（`model`、`mla_lab` 等）。允许 `torch` 张量算子与 `math`。
- **隐藏测试**：13 项覆盖偶数/奇数头数、奇数 head_dim 只在定义处（attention 可奇数维度，RoPE 必须偶数并抛 `ValueError`）、`seq_len=1`、masking 量级（未来 key 设为 1000 也不泄漏）、RoPE 相对点积恒等、GQA == 重复 KV 的 MHA、cached chunk/滑窗等价、与 `model.Attention` 逐位约定对齐（`max|diff| ≈ 1e-7`）等。参考实现验证 13/13 PASS；未实现骨架 0/13。
- **训练挑战**（`--mode train`）：在 `--seconds` 预算内用 smoke 预设训练 GQA GPT（`batch=16, block=64, lr=3e-3`），每 25% 与结束评估 val CE，取最佳；奖牌阈值（越低越好）：铜 ≤ 0.75、银 ≤ 0.45、金 ≤ 0.33；随机基线 `ln(23) = 3.1355`。校准的步数只依赖首次 5 步实测 ms/step，墙钟到点即停。
- **解码挑战**（`--mode decode`）：与 `bench.py` Part 2 同款 tiny MHA/GQA/MQA，先验证 cached vs uncached 贪心 token 一致，再交替重复测 cached/uncached 耗时；奖牌按跨变体中位加速比（越高越好）：铜 ≥ 1.20×、银 ≥ 1.45×、金 ≥ 1.70×；同时记录 cached/uncached tokens/sec。CPU 共享机器上计时噪声大，因此用配对每次重复的比值取中位、阈值宽松；绝对 tok/s 随设备变化，奖牌以加速比为准。
- **榜单**：结果写入 `workspace/projects/p1_attention_variants_gpt/challenge_leaderboard.json`（`train` / `decode` 各自的 `last`、`personal_best`、`runs`）。`--leaderboard PATH` 可改路径。
- **加练徽章**（不影响 L1—L4 记分板）：`[CB] 闭卷实现`、`[LB] 训练挑战`、`[LB] 解码挑战`、`[W] 闭卷书面题`（`QUESTIONS.md` 自评 ≥ 12/15）。

## 训练开关与消融

| 开关 | 默认 | 作用 | 预期观察（smoke 200 步实测见下表） |
| --- | --- | --- | --- |
| `--n_kv_heads` | preset（smoke 2 / mac 2） | `4`=MHA、`2`=GQA、`1`=MQA（必须整除 `n_head`） | 参数量与 cache 随 KV 头数减少；小语料上三者的 val loss 很接近 |
| `--use_rope 0` | `1` | 关闭 RoPE | 仍能学局部词形，但失去位置对齐，val loss 明显更高 |
| `--qk_norm 1` | `0` | 每头 RMSNorm（均方根层归一化）on Q/K，在 RoPE 之前 | 每层 +2·head_dim 参数；小模型 val loss 接近基线，主要防大模型 logits 爆炸 |
| `--window_size 4` | `0` | 滑窗 causal：位置 t 只看 `[t-3, t]` | 局部词形仍可学；跨长距离模板结构受影响，val loss 略高 |
| `--preset` | `smoke` | `smoke`（2 层 / 64 维 / block 64 / batch 16）或 `mac`（4 层 / 192 维 / block 128 / batch 32） | smoke < 60 s CPU；mac 给 48 GB Mac/GPU 用 |
| `--device` | `auto` | `auto` 顺序：MPS > CUDA > CPU | 输出里打印实际设备 |
| `--seed` | `0` | 模型初始化种子（语料与 batch 顺序固定 seed=0，保证不同开关看到同一批数据） | 同 seed 同开关可复现 |

smoke 200 步对照（CPU，seed=0，同一语料与 batch 顺序；训练耗时受机器负载影响，只作量级参考）：

| 命令（`train.py --preset smoke --steps 200 ...`） | 类型 | 参数量 | 训练时间 | val loss |
| --- | --- | --- | --- | --- |
| 默认 | GQA 4Q/2KV + RoPE | 93,952 | 4.2 s | 3.2585 → 0.3235 |
| `--n_kv_heads 4` | MHA | 102,144 | 4.2 s | 3.2160 → 0.3302 |
| `--n_kv_heads 1` | MQA | 89,856 | 4.1 s | 3.2139 → 0.3252 |
| `--use_rope 0` | 无位置编码 | 93,952 | 3.7 s | 3.2584 → 0.6210 |
| `--qk_norm 1` | GQA + QK-Norm | 94,016 | 5.2 s | 3.2527 → 0.3211 |
| `--window_size 4` | GQA + 滑窗 4 | 93,952 | 5.9 s | 3.2553 → 0.3486 |

用法示例：

```bash
python train.py --preset mac --steps 400            # 稍大配置（MPS / CUDA 可选）
python train.py --preset smoke --steps 400 --n_kv_heads 1 --seed 1
python train.py --preset smoke --steps 200 --window_size 4 --qk_norm 1
```

## 输出怎么读

`selfcheck.py` 末尾（节选）：

```text
All checks PASS

P1 里程碑记分板 (attention variants GPT)
  [x] L1 跑通参考：GQA/MQA/RoPE 前向、QK-Norm、MLA lab、训练一步 (10 checks PASS)
  [x] L2 Cache 等价：cached decode 与全序列 logits 一致 (< 1e-5) (max|diff|=2.4e-07)
  [ ] L3 用数字说话：cache 缩减倍数 + decode 加速倍数
  [ ] L4 前沿改装：QK-Norm / sliding window / RoPE / MLA cache 实验并记录
得分: 2/4
下一关: L3 — 运行 python bench.py，记下 cache B/token 表与 cached vs no-cache 的 ms/token。
```

`bench.py` Part 1 的核心表（fp16，batch=1）：

```text
config                           L  heads  kv   dk  elem/layer  elem/token  B/token  KiB/token   8K GiB  32K GiB
MHA  (8B-style)                 32     32  32  128        8192      262144    524288      512.0    4.000    16.00
GQA  (Llama-3-8B)               32     32   8  128        2048       65536    131072      128.0    1.000     4.00
MQA  (8B-style)                 32     32   1  128         256        8192     16384       16.0    0.125     0.50
MLA  (DeepSeek-V2 teaching)     60    128   -  128         576       34560     69120       67.5    0.527     2.11
Ratios: MHA / GQA = 4.0x    MHA / MQA = 32.0x
```

MLA 行是教学配置：DeepSeek-V2 论文（arXiv:2405.04434）给出 512 维 latent + 64 维解耦 RoPE = 576 元素/token/层，相对 DeepSeek 67B 的 KV cache 减少 93.3%；60 层是教学近似，不是官方层数。`MHA / GQA`、`MHA / MQA` 是同一 8B-style 配置只改 KV 头数的精确算术比。

## Mac（Apple Silicon 48 GB / MPS）说明

- **设备选择**：`pick_device("auto")` 顺序为 MPS（Metal Performance Shaders，Apple GPU 后端）→ CUDA → CPU；`train.py` / `bench.py` 都打印实际设备名（`device=mps/cuda/cpu`）。可用 `--device cpu` 强制回 CPU 对照。
- **精度**：全程 float32 默认；不使用 float64（MPS 不支持 float64），位置索引与 mask 用 float32 / bool 张量，不依赖 int64 算术。
- **算子**：只用标准 ATen 算子（线性层、RMSNorm、`masked_fill`、`softmax`、`repeat_interleave`、`torch.multinomial` 等）；不用 `torch.compile`、FlashAttention、Triton、bitsandbytes 或任何 CUDA-only API，也没有 float64 / 自定义 kernel。
- **内存**：smoke 约 9.4 万参数、mac 约 158 万参数（权重只有几 MB，激活 batch≤32 × seq≤128，bench 的 tiny 模型 block=512），峰值内存远小于 48 GB 统一内存；不需要任何 offload 或量化。
- **速度预期**：Mac 上 MPS 的 `bench.py` 加速倍数会与 CPU 不同（打印时会带 `device=mps`）；小模型在 MPS 上可能受 kernel 启动开销影响，加速比可能低于 CPU 或高于 CPU 都正常——以本机输出为准，不要跨设备比较绝对值。若某个算子在旧版 PyTorch MPS 上报错，先用 `--device cpu` 验证逻辑，再回 MPS 复测。
- **微软/Windows 本机**：本仓库在此 Windows CPU 机器上验证（见上面的实测数字）。

## 里程碑与徽章（4 关）

| 关卡 | 徽章 | 如何拿到 | 在哪个脚本出现 |
| --- | --- | --- | --- |
| L1 | 跑通参考 | `python selfcheck.py` 10/10 PASS；或 `train.py` 冒烟 val loss 明显下降 | `selfcheck.py` / `train.py` |
| L2 | Cache 等价 | `selfcheck.py` 第 5 项：6 种配置 × chunk=1/3 的 `max\|diff\| < 1e-5`，greedy 生成逐 token 一致 | `selfcheck.py`（`bench.py` 也复核） |
| L3 | 用数字说话 | `python bench.py`：精确 cache 缩减（GQA 4.0×、MQA 32.0×、MLA 576）+ 本机 cached decode 中位加速 ≥ 1.25× | `bench.py` |
| L4 | 前沿改装 | `train.py --qk_norm 1` 或 `--window_size 4` 的对照并有 5—10 行观察（先预测后实测） | `train.py` 记分板会打勾；也可 `python milestones.py --l4` 手动标记 |

`selfcheck.py` 只做正确性/数值断言，**不做任何计时断言**（避免机器抖动造成假失败）；吞吐只在 `bench.py` 里以 warmup + 多次中位数报告，阈值宽松（≥1.25×）。`bench.py` 的 L3 若因设备过慢没达到 1.25× 会返回退出码 1 并提示增大 `--new_tokens` 或用 `--device cpu` 复测。

**加练榜单（不改变上面 L1—L4）**：`closed_book.py --check` 全过得 `[CB] 闭卷实现`；`challenge.py` 训练/解码挑战按奖牌与个人最佳写入 `challenge_leaderboard.json`（`[LB]`）；`QUESTIONS.md` + `WRITEUP_RUBRIC.md` 闭卷自评 ≥ 12/15 得 `[W]`。详见 `TASK.md` §6.1。

## 练习

1. **先预测后运行**：不跑代码，手算 `bench.py` 的 4 行 cache 表（Llama-3-8B GQA = 128 KiB/token，8K = 1 GiB；MLA 576 元素/layer），再运行对照。
2. **亲手实现 cached decode**：不看 `cached_decode_logits`，用 `forward(idx, past_kv=..., position_offset=..., return_kv=True)` 自己写 prefill + 逐 token decode，验证与全序列 `max|diff| < 1e-5`；再试一次喂 4 个 token（chunk decode）。
3. **故意引入 bug**：把 `position_offset` 改成 0、把 cache 存成 `repeat_kv` 之后、或把 concat 改成 `dim=1`，确认等价性测试能抓住它们并记录 `max|diff|` 变化。
4. **滑窗与 cache 截断**：跑 `python bench.py --prompt_len 64 --new_tokens 256` 观察 cached vs no-cache 加速比随上下文变化；推算若 `window_size=32` 且 cache 只保留最近 32 个 token，cache/token 从 O(T) 变成多少 bytes。
5. **MLA latent 宽度**：把 `mla_lab.py` 的 `MLAConfig.d_c` 从 16 改成 4/32，记录参数量、`cache_per_token_elements` 与 cached decode 等价性；写一段“为什么 DeepSeek-V2 取 512+64”的假设。
6. **RoPE 对照**：`--use_rope 0` vs 默认，先写可证伪预测（如“无 RoPE 仍能学局部词形，但 val loss 明显更高”），跑 200 步验证并解释。
7. **前沿连接**：读 `TASK.md` §9，挑 QK-Norm、sliding window、iRoPE 三个设计，各写 3 条与 `model.py` 开关的对应关系和来源。
8. **闭卷挑战**：关闭 AI 自动补全，`python closed_book.py --init` 后从零写 `closed_book_impl.py`，直到 `--check` 13/13 PASS；再跑 `python challenge.py --seconds 45` 与 `--mode decode` 刷新个人最佳；最后闭卷写 `QUESTIONS.md` 并用 `WRITEUP_RUBRIC.md` 自评。

## 常见错误

- 把 `n_kv_head` 当 `n_head`；cache 存 `repeat_kv` 之后；decode 的 `position_offset` 传 0；沿 head 维拼 cache。
- cache 场景沿用 `T×T` 上三角 mask；滑窗窗口下界用 cache 内相对下标。
- RoPE 加到 V 上；Q 也进 cache；对 cache 的 K 再做一次 RoPE。
- 用单次计时或计时断言判断吞吐；MPS/CPU 数字互相比。
- 更多见 `KNOWLEDGE.md` §8。

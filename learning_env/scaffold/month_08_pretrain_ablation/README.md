# Month 08 脚手架 · 小规模预训练与消融闭环

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 本月知识详解见 [`KNOWLEDGE.md`](KNOWLEDGE.md)：可证伪假设、baseline 复现、GPT 结构、eval 冻结、token 预算、可复现性。
> 前沿模型连接见 [`KNOWLEDGE.md`](KNOWLEDGE.md) 的 `前沿模型连接`（DeepSeek-V3/Llama 3/Kimi K2/Qwen3 配方锚点、DCLM 与 llm.c 小规模锚点）。

> 对应任务卡：`../../monthly_tasks/month_08_pretrain_baseline.md`（Month 08—15 共用本脚手架）。
> 邻近小项目：P5 [`../../projects/p5_frontier_config_lab/TASK.md`](../../projects/p5_frontier_config_lab/TASK.md)（Month 07→08 桥接）。
> 这是**完整可运行的参考实现**，不是 TODO 桩：tiny 配置在 CPU/单卡秒级跑通，
> 100M 配置给你一个真实训练的起点。你要做的是设计消融、控制变量、解释结果。

## 文件

| 文件 | 作用 |
| --- | --- |
| `model.py` | decoder-only Transformer：Pre-RMSNorm、SwiGLU、RoPE、GQA、权重绑定 |
| `config.py` | 四个预设：tiny 0.1M / debug_1m 0.76M / small_100m 100M / medium_300m 297M |
| `data.py` | 合成周期数据（CPU 冒烟）+ uint16 memmap（nanoGPT 风格 .bin） |
| `train.py` | AdamW + warmup/cosine + 梯度累积 + 梯度裁剪 + BF16（CUDA）+ CSV 日志 + checkpoint |
| `eval.py` | 载入 checkpoint，算 mean CE / perplexity |
| `selfcheck.py` | 形状、RoPE 相对性、梯度有限、单 batch 过拟合、参数量 |

## 快速验证

```bash
python config.py                 # 看四个预设的参数量
python selfcheck.py              # 期望：All checks PASS
python train.py --preset tiny --steps 100
python eval.py --batches 5       # 期望：mean_ce 明显低于 log(64)≈4.16
```

本机实测（2026-12，CUDA）：tiny 100 步，loss 4.205 → 0.039；eval mean_ce 0.038。
这说明训练循环本身是通的；它不代表真实语料上的效果。

## Mac 48GB / MPS

`train.py` 与 `eval.py` 自动选择设备：CUDA → MPS（Metal Performance Shaders，Apple GPU 加速后端）→ CPU；也可用 `--device` 显式覆盖。Mac 上用 `--preset tiny` 或 `debug_1m` 做 smoke 并记录峰值内存与吞吐；`small_100m`/`medium_300m` 的真实训练仍需租用 NVIDIA GPU。autocast 仅 CUDA 开启，CPU/MPS 保持 float32；`eval.py` 先在 CPU 载入 checkpoint 再拷到目标设备（跨 CUDA/MPS/CPU checkpoint 安全）。

```bash
python train.py --preset tiny --steps 20        # Mac 自动走 MPS，无 MPS 则 CPU
```

## 真实预训练：从 tiny 到 0.1B

### 1. 准备 token 数据

用 nanoGPT 的 `prepare.py` 或其他 tokenizer 生成 `train.bin` / `val.bin`
（uint16 token id）。没有数据时先用合成数据跑通管线。

```bash
python train.py --preset small_100m --data path/to/train.bin \
    --seq_len 1024 --batch_size 8 --grad_accum 8 --tokens 20000000000 \
    --save_every 1000
python eval.py --ckpt artifacts/model.pt --data path/to/val.bin --batches 50
```

`--save_every N` 会在 `artifacts/checkpoints/step_XXXXXX.pt` 保存中间 checkpoint，
供 Month 11 的轨迹分析使用；默认 0 只保存最终模型。

`--tokens` 会按 `batch_size × seq_len × grad_accum` 反推 step 数；固定 token
预算是消融公平比较的关键（不要固定 step）。

### 2. 预算估算（先手算，再用 `month_06_systems` 核对）

$$
\begin{aligned}
0.1\text{B}/20\text{B tokens}:&\quad
6\times0.1\times10^9\times20\times10^9=1.2\times10^{19}\ \text{FLOPs}\\
\text{attention }(\text{seq }1024):&\quad
\approx1.1\times10^{18}\ \Rightarrow\ \approx1.3\times10^{19}\\
400\ \text{TFLOPS/GPU}\times\text{MFU }0.4
&\Rightarrow\approx22.6\ \text{GPU}\cdot\text{h/run}\\
10\ \text{runs }(3\text{ arms}\times3\text{ seeds})&\approx226\ \text{GPU}\cdot\text{h}
\end{aligned}
$$

加上评估、失败重跑和存储，落在 200–500 GPUh 区间。若预算更紧，用 0.05B /
10B tokens（约 7 GPUh/run）先跑通消融设计。

### 3. 消融流程（对应 Month 08–15）

1. **Month 08 立项**：一个变量、一个可证伪假设、baseline、预算、停止条件；
2. **Month 09 数据/管线**：tokenizer、配比、去重、固定评估 harness；先跑 100 step；
3. **Month 10 第一轮**：3 组配比/变量，固定 seed 和 token 预算，记录 loss/梯度范数；
4. **Month 11 checkpoint 分析**：多个 checkpoint 的能力轨迹，检验替代解释；
5. **Month 12 第二轮**：优化器/调度或 MoE 变量，公平对照；
6. **Month 13 失败归因**：没 work 的实验，低成本验证，更新假设；
7. **Month 14 scaling 外推**：拟合小曲线，设计 10× 方案，标出风险；
8. **Month 15 memo**：2–3 页 + 20 个追问。

固定的 eval harness 要用 Month 11 的 [`../month_11_checkpoint_analysis/EVAL_CHECKLIST.md`](../month_11_checkpoint_analysis/EVAL_CHECKLIST.md) 做评测审计（工具 [`../month_11_checkpoint_analysis/eval_audit.py`](../month_11_checkpoint_analysis/eval_audit.py)：`--check` 12/12 PASS + `--demo`）：评测集版本/指纹与留存、domain 切片覆盖、训练语料 n-gram 污染、pass@k（Pass at k，k 次采样中至少一次通过）、grader 一致性、多种子 95% CI（Confidence Interval，置信区间）、holdout 纪律。baseline 冻结时就把 harness 一起冻结。

## 练习

1. 把 `n_kv_head` 从 2 改成 4（MHA）或 1（MQA），比较参数量/显存/吞吐。
2. 去掉 RoPE，观察合成周期任务是否还能学（位置信息是否必要）。
3. 把 `tie_weights=False`，比较参数量和 loss。
4. 加梯度累积，验证等效 batch 是否改变收敛。
5. 用 `train_log.csv` 画 loss 曲线，标出 warmup/cosine 的影响。
6. 故意把学习率调大 10 倍，记录 loss spike/NaN，写一条诊断。

## 常见错误

- 固定 step 而不是 token 预算：不同配置看到的 token 数不同，比较不公平。
- 数据没有 train/val 按内容哈希划分：近重复泄漏会制造假提升。
- 只跑一个 seed：小差异无法区分噪声。
- 忘记固定评估 prompt/解码参数：分数不可比。
- 评测数字没审计（评测集改过没记版本、切片太薄、训练语料泄漏、只跑一个 seed）：先过 Month 11 的 `EVAL_CHECKLIST.md`。
- 用 vendor 稀疏/FP8 峰值算 dense BF16 吞吐：预算会严重低估。

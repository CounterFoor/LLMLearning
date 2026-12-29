# P4 · 推理加速实验室（Month 06 练手项目）

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 KV = Key-Value，键值；MHA = Multi-Head Attention，多头注意力）。
>
> 对应任务卡：[`TASK.md`](TASK.md)；知识详解：[`KNOWLEDGE.md`](KNOWLEDGE.md)。
> 书面练习：[`QUESTIONS.md`](QUESTIONS.md) · 评分细则：[`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)（学习规则：关闭 AI 自动补全，先闭卷写再看参考实现/答案要点）。
> 插入位置：Month 06 之后、Month 07 之前；建议 1 周。离线自包含，只依赖 torch / numpy / 标准库，不下载数据。

## 快速开始

在仓库根目录运行：

```bash
python learning_env/projects/p4_inference_lab/selfcheck.py
python learning_env/projects/p4_inference_lab/milestones.py
```

看到 `All checks PASS` 与 `levels achieved: 4/4` 后再逐个跑下面的 demo / bench，记录本机数字。

## 文件表

| 文件 | 作用 |
| --- | --- |
| `quant.py` | 对称 int8（per-token / per-channel）、group int4、6-bit 打包 / 解包、量化误差、存储字节公式；NumPy / PyTorch 双后端 |
| `tiny_gpt.py` | 最小 GPT（GQA + KV cache 增量解码），`device_auto()` 自动选 mps > cuda > cpu；bench 与投机解码共用 |
| `speculative.py` | 显式 Markov 分布与周期任务 tiny GPT 的投机解码：greedy 等价验证、rejection sampling 分布保持、接受率与 tokens/target call |
| `prefix_cache.py` | token 级前缀缓存复用模拟（trie）+ 固定 block paged allocator 碎片模拟；`--demo` 打印表格 |
| `bench.py` | prefill / decode 计时、有无 KV cache 加速比、MHA/GQA/MQA cache 字节、int8 / 6-bit / int4 量化 logit 误差与徽章 |
| `milestones.py` | L1–L4 里程碑评估、记分板与下一挑战；`--quick`、`--verbose-checks` |
| `selfcheck.py` | 12 项自检（exit 0/1），覆盖打包、量化误差、投机解码、前缀缓存、KV cache 与 logits 一致性 |
| `TASK.md` | 任务卡：10 节，含分关、交付物、门禁、失败模式、前沿模型连接 |
| `KNOWLEDGE.md` | 知识详解：prefill/decode 瓶颈、KV 公式、量化、6-bit 打包、投机解码、prefix cache、PagedAttention、PD 分离 |
| `QUESTIONS.md` | 5 道书面推导/解释题（KV 量化与 6-bit 打包、投机解码、prefix cache、PagedAttention 碎片、prefill/decode 与 PD 分离；不含答案） |
| `WRITEUP_RUBRIC.md` | 每题 0–3 分评分细则与关键答案要点/公式（对照 `quant.py`、`speculative.py`、`prefix_cache.py`、`bench.py` 与 `KNOWLEDGE.md`） |

## 命令

| 命令 | 说明 | 本机耗时（Windows CPU） |
| --- | --- | --- |
| `python learning_env/projects/p4_inference_lab/selfcheck.py` | 12 项自检 | ~7–11 s |
| `python learning_env/projects/p4_inference_lab/quant.py` | 量化快速测试（int8 / int4 / 6-bit rel_l2） | < 1 s |
| `python learning_env/projects/p4_inference_lab/speculative.py` | 投机解码三节 demo（Markov + 周期 tiny GPT） | ~6–10 s |
| `python learning_env/projects/p4_inference_lab/prefix_cache.py --demo` | 前缀复用表 + paged 碎片表 | < 1 s |
| `python learning_env/projects/p4_inference_lab/bench.py` | prefill/decode/cache/量化基准，打印 `BADGES:` | ~4–8 s |
| `python learning_env/projects/p4_inference_lab/milestones.py` | 记分板与下一挑战 | ~8–14 s |

`bench.py` 支持 `--device cpu|mps|cuda`、`--repeats N`；默认自动选设备。所有随机过程固定种子，字节数、压缩倍数、exact match、logit diff 完全确定；只有 tok/s 和加速比随机器波动。

## 设备说明（Mac 48GB / MPS 与 Windows CPU）

- 设备自动选择：`mps > cuda > cpu`（`tiny_gpt.device_auto()`），全部计算 float32，不在设备上用 float64，不用 CUDA-only API，不用 `torch.compile`。
- 内存极小：最大模型 `BENCH_CFG` 约 1.75M 参数（float32 约 7 MB），KV cache 几百 KiB，48GB 统一内存毫无压力。
- Apple Silicon 上无需改代码，`bench.py` 自动跑在 mps 上；`quant.py` 的量化计算在 CPU NumPy 上完成后再搬回输入设备，避免 MPS 不支持的 dtype/算子。
- **计时数字依设备而变**：CPU 上小模型 decode 受 Python / 框架 launch 开销主导；MPS 上 kernel launch 与小算子的开销比例不同，加速倍数（本机约 2.2–2.8×）不能当作大模型的硬件常数。`selfcheck.py` 不对 wall-clock 做任何断言，只检查确定性结果。
- 本机参考（Windows 11，torch 2.15.0+cpu，float32，2026-12，多次运行中的代表值；同一台机器不同次运行也会波动）：
  - `selfcheck.py`：12/12 PASS，`All checks PASS`，约 7–11 s。
  - `bench.py`：prefill 128 token ≈ 9.9k–22.1k tok/s；decode + KV cache 32 token ≈ 136–371 tok/s；decode 无 cache ≈ 48–164 tok/s；cache speedup ≈ 2.2–2.8×；有 / 无 cache 贪心输出完全一致。
  - cache bytes（`T=160`，`B=1`，fp16）：MHA `H_kv=4` 480.0 KiB，GQA `H_kv=2` 240.0 KiB（2.00×），MQA `H_kv=1` 120.0 KiB（4.00×）。
  - 量化 cache（GQA，122,880 元素，group 16）：fp32 491,520 B；fp16 245,760 B；int8 per-token（fp32 scale）133,120 B = 1.85× vs fp16；6-bit group-16（fp16 scale）107,520 B = 2.29× vs fp16；int4 group-16（fp16 scale）76,800 B = 3.20× vs fp16。
  - next-token logit 最大绝对误差：int8 0.0004，6-bit group-16 0.0016，int4 group-16 0.0084（argmax 均不变）。
  - prefix cache：复用 121 / 171 token，节省 70.8%；paged 碎片 18.8% vs naive 预留 69.5%。
  - 投机解码：Markov greedy exact match；同分布草稿接受率 1.000，4.92 tokens/call；周期 tiny GPT 接受率 1.000，4.80 tokens/call（5 vs 24 次 target call）；rejection sampling 解析误差 0，经验 TV 0.0096（8000 样本）。

## 里程碑说明

| 级别 | 名称 | 达成标志 |
| --- | --- | --- |
| L1 | self-check | `selfcheck.py` 12 行 `[PASS]` + `All checks PASS` |
| L2 | quant | 6-bit pack 精确往返；int8 / int4 / 6-bit 误差与字节账通过 |
| L3 | spec decode | greedy 等价、rejection 分布保持、tiny GPT 接受率 ≥ 0.6 且 tokens/call > 2 |
| L4 | bench + prefix | `bench.py` exact-match PASS 与 `BADGES:` 行；prefix 复用与碎片数字记录 |

`bench.py` 末尾打印徽章行，例如：

```text
BADGES: exact-match PASS | cache speedup 2.23x | GQA 2.00x smaller | int8 1.85x vs fp16 | 6-bit 2.29x vs fp16
```

`milestones.py` 打印 4 行记分板（`[x]` / `[ ]`）和 `levels achieved: N/4`，以及下一条建议挑战。把分数和徽章抄进 `workspace/projects/p4_inference_lab/` 的报告。

## 练习

1. **先预测再运行**：动手前在 `predictions.md` 写 4 个数字（GQA/MQA 相对 MHA 的 cache 倍数、int8 / 6-bit 相对 fp16 压缩比、有/无 cache 的 decode 加速倍数、周期任务接受率），跑完后填 `observed` 与偏差五档。
2. **改一个旋钮**：6-bit `group_size` 16 vs 64 对比字节与 `rel_l2`；投机 `k` 2 vs 8 对比 tokens/target call 与 target 调用次数；paged `block_size` 8 / 16 / 32 对比碎片。
3. **int4 打包或混合精度 6-bit**：实现 2 码 → 1 字节（`lo | hi << 4`），或一半 4-bit 一半 8-bit 平均 6 bit 的方案，对比字节与误差。
4. **给 PrefixCache 加 LRU 驱逐**：设置容量上限，统计淘汰后复用节省下降多少。
5. **MHA / GQA / MQA decode 计时对比**：用 `TinyConfig(n_kv_head=4/2/1)` 各跑一次 `bench.py`，解释为什么小模型上时间差可能不明显（框架开销主导）。
6. **MLA 吸收手推**：写出 `q_C^T W_UK^T c_kv` 把 `W_UK` 吸收进查询投影后的形式，说明 RoPE（Rotary Position Embedding，旋转位置编码）key 为什么需要单独保留（推理实现惯例，细节以官方实现为准）。
7. **面试复述**：2 分钟讲清 prefill / decode 瓶颈、KV 量化、投机解码分布保持、PagedAttention / continuous batching / PD 分离各解决什么问题。
8. **书面题（闭卷）**：关闭 AI 自动补全，先闭卷完成 [`QUESTIONS.md`](QUESTIONS.md) 的 5 题并落盘 `workspace/projects/p4_inference_lab/writeup.md`，再回看参考实现与 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 自评 0–3 分。

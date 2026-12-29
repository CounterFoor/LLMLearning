# P4 · 推理加速实验室：KV 量化、6-bit 打包、投机解码与缓存复用（Month 06 练手项目）

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 KV = Key-Value，键值；MHA = Multi-Head Attention，多头注意力）。

> 本项目插在 Month 06（系统：显存/FLOPs/吞吐）之后、Month 07 之前，用 1 周时间把推理加速的四个核心概念——KV cache 量化、6-bit 打包、投机解码、前缀缓存复用——做成可运行、可测量、可复现的微型实验。
> 代码：`learning_env/projects/p4_inference_lab/`；你的产出落 `workspace/projects/p4_inference_lab/`。
> 书面练习：[`QUESTIONS.md`](QUESTIONS.md) · 评分细则：[`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)（学习规则：关闭 AI 自动补全，先闭卷写再看参考实现/答案要点）。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 插入位置 | Month 06 之后、Month 07 之前 |
| 建议时长 | 1 周（约 6–10h，可与 Month 06 第 4 周复盘合并） |
| 前置 | Month 06（显存 / KV cache / FLOPs 估算）+ P1（小型 GPT 与注意力变体） |
| 下接 | Month 07：综合压力与项目提案 |
| 能力重心 | 推理系统估算 + 微型实验 + 可复现数字 |
| 对应 JD 考点 | 推理加速（KV cache 量化、投机解码、PagedAttention、continuous batching、PD 分离）、DeepSeek-V3 FP8 与 MLA、DeepSeek-V3.2 DSA；面试里“给定模型手算 cache、说清瓶颈与加速来源” |

## 2. 能力目标

- 能手算 prefill 与 decode 的不同瓶颈（算力 vs 显存带宽），并写出 KV cache（Key-Value cache，键值缓存）字节公式。
- 能实现并验证对称量化（int8 per-token / per-channel、int4 group scale）与 6-bit 打包（4 码 → 3 字节，小端位序），说清 scale 元数据与有效位数。
- 能实现投机解码的 greedy 验证（与目标模型贪心输出逐 token 一致）和 rejection sampling 验证（输出分布不变），并报告接受率与每次 target 调用的产出 token 数。
- 能测量并解释：有/无 KV cache 的 decode 吞吐差、MHA（Multi-Head Attention，多头注意力）→ GQA（Grouped-Query Attention，分组查询注意力）→ MQA（Multi-Query Attention，多查询注意力）的 cache 倍数、int8 / 6-bit KV 量化对 logits 的最大误差。
- 能解释 prefix cache（前缀缓存 / radix 复用）、PagedAttention（分页注意力）、continuous batching（连续批处理）、PD（Prefill-Decode，预填充-解码）分离、MLA（Multi-head Latent Attention，多头潜在注意力）吸收、DSA（DeepSeek Sparse Attention，DeepSeek 稀疏注意力）各自解决什么问题。
- 能把实验数字与 `SOURCES.md` 中的前沿模型事实对齐，区分“论文实测数字”和“教学模拟数字”。

## 3. 分关安排

| 关 | 主题 | 做什么 | 验证 / 里程碑 |
| --- | --- | --- | --- |
| 关 1 | KV cache 量化 + 6-bit 打包 | 跑 `quant.py`；手推 576 元素 → 432 字节；量 int8 per-token/per-channel、int4 group、6-bit group 的误差与存储字节 | `selfcheck.py` 前 4 项 PASS；L1–L2 |
| 关 2 | 投机解码验证与接受率 | 跑 `speculative.py`；对照目标贪心输出验证 greedy 等价；验证 rejection sampling 的分布保持；在周期任务 tiny GPT 上测接受率 | L3：greedy exact match、接受率、tokens/target call |
| 关 3 | prefill/decode 与缓存大小基准 | 跑 `bench.py`；记录 prefill/decode tok/s、有无 KV cache 的加速比、MHA/GQA/MQA cache 字节、int8/6-bit 量化后的字节与 logit max diff | L4：bench 数字 + exact-match PASS + 徽章 |
| 关 4 | 前缀缓存 / MLA 吸收等前沿实验 | 跑 `prefix_cache.py --demo`；手算复用节省与碎片；阅读第 9 节，写 1 页“前沿模型连接”笔记；选做一个扩展练习 | L4 + 加分：prefix 复用/badge 与连接笔记 |

关 4 的选做扩展（任选其一，写出 5 行结论）：

- **MLA 吸收小推导**：写出内容项 `q_C·k_C = q_C^T W_UK^T c_kv` 把 `W_UK` 吸收进查询投影后的公式，并说明 RoPE（Rotary Position Embedding，旋转位置编码）key 为什么需要单独保留（推理实现惯例，细节以官方实现为准）。
- **混合精度 6-bit**：用一半 4-bit、一半 8-bit 平均 6 bit 的方案绕过非对齐位打包，对比字节与误差。
- **LRU 驱逐**：给 `PrefixCache` 加容量上限和 LRU（Least Recently Used，最近最少使用）淘汰，统计复用率下降。

## 4. 交付物（落盘 `workspace/projects/p4_inference_lab/`）

1. `predictions.md`：实验前的可证伪预测（至少 3 条：有无 KV cache 的 decode 加速倍数；GQA/MQA 相对 MHA 的 cache 倍数与 int8/6-bit 压缩后字节；周期 tiny GPT 的接受率与 target 调用次数），实验后补 `observed` 和偏差五档。
2. `quant_report.md`：int8 / int4 / 6-bit 的误差表与存储字节表，含 576 元素 → 432 字节的手推和 scale 元数据开销。
3. `spec_report.md`：greedy 等价验证结果、rejection sampling 分布检验（解析误差 + 经验 TV 距离）、周期 tiny GPT 的接受率与 tokens/target call。
4. `bench_report.md`：本机（Mac MPS 或 Windows CPU）的 prefill/decode tok/s、cache speedup、cache bytes 表（MHA/GQA/MQA；fp32/fp16/int8/6-bit）、量化 logit max diff。
5. `prefix_cache_report.md`：复用表与 121/171 = 70.8% 节省的手算；paged allocator 碎片对比；1 页“前沿模型连接”笔记（FP8 KV、DeepSeek-V3 FP8、PagedAttention、RadixAttention、投机解码、PD 分离、DSA、MLA 吸收）。
6. `knob_experiment.md`：至少改一个旋钮（group size、draft K、block size 三选一）的小实验与 5 行结论。
7. `writeup.md`：闭卷完成 [`QUESTIONS.md`](QUESTIONS.md) 的 5 道书面题（KV 量化与 6-bit 打包、投机解码、prefix cache、PagedAttention 碎片、prefill/decode 与 PD 分离），先不查参考实现/答案要点，写清推导、数字、假设与局限；完成后按 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 自评 0–3 分。

## 5. 脚手架与命令

- 目录：`learning_env/projects/p4_inference_lab/`
- 文件：`quant.py`、`tiny_gpt.py`、`speculative.py`、`prefix_cache.py`、`bench.py`、`milestones.py`、`selfcheck.py`、`README.md`、`KNOWLEDGE.md`、`QUESTIONS.md`、`WRITEUP_RUBRIC.md`
- 命令（在仓库根目录运行）：

```bash
python learning_env/projects/p4_inference_lab/selfcheck.py
python learning_env/projects/p4_inference_lab/quant.py
python learning_env/projects/p4_inference_lab/speculative.py
python learning_env/projects/p4_inference_lab/prefix_cache.py --demo
python learning_env/projects/p4_inference_lab/bench.py
python learning_env/projects/p4_inference_lab/milestones.py
```

- 离线自包含：只依赖 torch / numpy / 标准库，不下载数据；设备自动选择 mps > cuda > cpu，float32。

## 6. 正反馈里程碑与徽章

| 级别 | 名称 | 达成条件 | 徽章 / 输出 |
| --- | --- | --- | --- |
| L1 | self-check | `selfcheck.py` 全部 PASS | 每行 `[PASS] ...` + 末尾 `All checks PASS` |
| L2 | quant | 6-bit pack 精确往返；int8 / int4 / 6-bit 误差预算与字节账通过 | `pack roundtrip PASS`、`int8/int4/6-bit rel_l2` |
| L3 | spec decode | greedy 验证与目标贪心完全一致；rejection sampling 分布保持；tiny GPT 接受率达标 | `greedy exact PASS`、`acceptance rate`、`tokens/target call` |
| L4 | bench + prefix | bench 与 prefix cache 数字记录完整，exact-match PASS | `BADGES:` 行；记分板 4/4 levels achieved |

`milestones.py` 会打印记分板，例如本机 CPU 参考输出（你的 Mac 数字会不同）：

```text
P4 inference lab scoreboard (Month 06 mini-project)
  [x] L1 self-check ....... 12/12 checks PASS
  [x] L2 quant ............ int8 rel_l2=0.0061 | int4 rel_l2=0.0883 | 6-bit rel_l2=0.0199 | pack roundtrip PASS
  [x] L3 spec decode ...... greedy exact PASS | tiny accept=1.000 | 4.80 tokens/target call (5 vs 24 calls) | rejection TV=0.0096
  [x] L4 bench + prefix ... cache speedup=2.26x | GQA 2.00x | int8 1.85x vs fp16 | 6-bit 2.29x vs fp16 | prefix reuse=70.8%
     bench detail: device=cpu prefill=15074 tok/s | decode+Kv=370.7 tok/s | decode no-cache=164.1 tok/s | int8 max|dlogit|=0.0004 | 6-bit max|dlogit|=0.0016
     prefix detail: reused 121/171 prompt tokens | paged frag=18.8% vs naive 69.5%
  levels achieved: 4/4
```

## 7. 门禁

- [ ] `selfcheck.py` 12/12 PASS（exit 0）。
- [ ] `python bench.py` 跑通并记录本机数字：有/无 cache 贪心 token 完全一致（exact-match PASS），GQA 2× / MQA 4× cache 缩减，int8 / 6-bit cache 字节与 logit max diff。
- [ ] `python speculative.py`（或 `milestones.py`）：greedy 验证与目标贪心完全一致；rejection sampling 解析误差 ~0、经验 TV < 0.03；周期 tiny GPT 接受率 ≥ 0.6 且 tokens/target call > 2。
- [ ] `python prefix_cache.py --demo`：手算 121/171 = 70.8% 复用节省与 paged 碎片对比能对上。
- [ ] `python milestones.py` 输出 4/4 levels achieved，并把数字与徽章写进 `workspace/projects/p4_inference_lab/` 报告。
- [ ] 能闭卷回答：prefill vs decode 瓶颈；6-bit 4 码 → 3 字节位运算；rejection sampling 为什么分布不变；PagedAttention / continuous batching / PD 分离各解决什么；MLA 吸收省了什么。
- [ ] 关闭 AI 自动补全，先闭卷完成 [`QUESTIONS.md`](QUESTIONS.md) 的 5 题并落盘 `workspace/projects/p4_inference_lab/writeup.md`，再对照参考实现与 [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md) 自评 0–3 分。

## 8. 常见失败模式

- 6-bit 打包按大端或字节内顺序反了；没检查每行码数是 4 的倍数；signed 码忘记 `+32` 偏移。
- int8 轴搞错：per-token 沿特征维（每行一个 scale），per-channel 沿 token 维（每列一个 scale）；scale 存 float32 却按 2 字节算存储。
- 量化公式漏掉 clamp，或全零行 `scale = 0` 导致除零 / NaN。
- cache 字节公式漏 `2`（K 和 V）、漏 `n_layers`，或用 `n_heads` 代替 `n_kv_heads`；fp16 的 2 字节与 fp32 的 4 字节混用。
- 投机解码验证时多喂一个 token 导致位置错位；拒绝后忘记从归一化 `max(0, p − q)` 重采样，而是直接取 draft 或 target argmax；把 bonus token 重复计入“接受数”。
- 把 `tokens/target call` 当成端到端加速比：真实加速还要除以草稿开销与验证成本。
- 把 bench 的 wall-clock 加速倍数当硬件常数；CPU / MPS 上小模型由框架开销主导，数字依设备而变。
- prefix cache 只比较字符串前缀而忽略 token 边界；paged 碎片只算内部碎片而忽略共享前缀块。

## 9. 前沿模型连接

> 以下事实均来自 [`../../SOURCES.md`](../../SOURCES.md)（核查日期 2026-12-06）；论文数字是系统实测，不是本项目 tiny 模拟的数字。

| 事实 | 来源 | 与本项目哪一部分相连 |
| --- | --- | --- |
| FP8 KV cache 把 per-token KV 减半 | vLLM quantized KV docs / SOURCES §3 | `quant.py` 与 `bench.py` 的 int8 / 6-bit 字节账；FP8（8-bit Floating Point，8 位浮点）E4M3（4 位指数 + 3 位尾数）不是整数 8-bit 量化，但“每元素 1 字节 + scale”思路一致 |
| INT4 权重 GPTQ / AWQ 主要加速带宽受限的 decode | GPTQ / AWQ / SOURCES §3 | `bench.py` 有/无 KV cache 的 decode 对比说明 decode 读权重与 KV 的带宽瓶颈；权重 4-bit 与 KV 量化是两条独立路径 |
| DeepSeek-V3 训练用 FP8 E4M3 GEMM，激活按 1×128 tile scaling、权重按 128×128 block scaling，相对 BF16（Brain Floating Point 16，16 位脑浮点） loss 误差 <0.25% | arXiv:2412.19437（SOURCES §1） | group scale 的粒度与元数据开销：group 越小误差越低但 scale 字节越多，见 `quant.py` 与 KNOWLEDGE §3 |
| PagedAttention：固定 block + 页表，碎片 <4%，同延迟 2–4× 吞吐 | vLLM，arXiv:2309.06180（SOURCES §3） | `prefix_cache.py` 的 `simulate_paged_allocation`：教学配置下碎片 18.8% vs naive 预留 69.5%；真实系统还靠前缀共享与调度做到 <4% |
| Continuous batching：迭代级调度，每 step 动态进出请求；Orca 报告 36.9× 吞吐 | USENIX OSDI 2022（Orca，SOURCES §3） | 概念见 KNOWLEDGE §8；与 paged KV、prefix cache 组合是 vLLM / SGLang 高吞吐来源 |
| SGLang RadixAttention：radix tree 复用前缀 KV，LRU / 引用计数；报告最高 5×（v1）/ 6.4×（NeurIPS） | arXiv:2312.07104（SOURCES §3） | `prefix_cache.py` 的 `PrefixCache` 是 token 级 trie 玩具版；demo 复用节省 70.8%，真实收益取决于共享前缀占比 |
| 投机解码：draft 提议 K token，目标模型并行验证 + 拒绝采样，分布不变；T5-XXL 2–3× | arXiv:2211.17192（SOURCES §3） | `speculative.py` 验证 greedy 等价与 rejection sampling 分布不变，并在周期 tiny GPT 上测接受率（教学任务接受率 1.000 不代表真实模型） |
| PD 分离：DistServe 报告 7.4× 更多请求或 12.6× 更紧 SLO | arXiv:2401.09670（SOURCES §3） | `bench.py` 分别测 prefill 与 decode 吞吐，体现 prefill 偏算力、decode 偏带宽/延迟 |
| DeepSeek-V3.2-Exp DSA：lightning indexer 选 top-k=2048 KV token，注意力 O(L²) → O(L·k)；1,000 步 dense warmup + 15,000 步稀疏训练（约 943.7B tokens） | DeepSeek-V3.2-Exp 技术报告（SOURCES §1） | 与本项目“减少每步要读的 KV”同一条思路：量化减每 token 字节，稀疏减读取 token 数 |
| MLA 吸收：把 W_UK 吸收进查询投影，使 decode 可在缓存 latent `c_kv`（+ 解耦 RoPE key）上做 attention，不必先上投影出每头 K/V；V 侧可把 W_UV 移到 latent 加权和之后 | 推理实现惯例，**待核实细节以官方实现为准**（MLA 结构与 cache 数字见 arXiv:2405.04434，Month 03 QA Q9–Q11） | `quant.py` 的 576 元素 → 432 字节与 `prefix_cache.py` 的缓存大小直觉；真实 MLA 的 cache 存 latent 而非每头 K/V |

> 教学近似声明：本项目的全部数字来自随机初始化或周期任务的 tiny 模型（< 2M 参数），只用于验证公式、代码正确性和相对趋势，不代表任何官方模型性能。引用论文数字前回查官方来源。

## 10. 与前后的关系

- **Month 06**：提供 KV cache 公式 `2·B·T·L·H_kv·d_head·bytes`、显存账本与 FLOPs / MFU 估算；本项目把公式变成可运行实验，并加上量化、投机解码、前缀复用三条推理加速线。
- **P1**：小型 GPT 与注意力变体（MHA / GQA / MQA / MLA、RoPE）是读懂 `tiny_gpt.py` 的前置；本项目的 `tiny_gpt.py` 是带 KV cache 增量解码的最小实现，`bench.py` 直接复用 GQA 配置与 cache 记账。
- **Month 07**：综合压力与项目提案；本项目的预测—观测—偏差记录、bench 数字与前沿连接笔记可直接作为 Month 07 提案或面试“推理加速”追问的素材。

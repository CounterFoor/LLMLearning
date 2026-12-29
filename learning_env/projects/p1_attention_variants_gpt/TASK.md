# P1 · 把小 GPT 改装成 GQA/MQA/MLA + RoPE + KV cache

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。
> 知识详解：[`KNOWLEDGE.md`](KNOWLEDGE.md)；快速上手：[`README.md`](README.md)；闭卷书面题：[`QUESTIONS.md`](QUESTIONS.md) + [`WRITEUP_RUBRIC.md`](WRITEUP_RUBRIC.md)。
> 前置项目：[P0 · nanoGPT 桥接](../p0_nanogpt_bridge/)；对应月份：Month 03（注意力变体与 KV cache）。
> **学习规则（闭卷）**：先闭卷写再看参考实现；关闭 AI 自动补全。闭卷 harness（`closed_book.py`）、书面题与挑战赛按此执行；原有 L1—L4 里程碑与门禁不变。

## 1. 元信息

| 项 | 内容 |
| --- | --- |
| 项目编号 | P1（`learning_env/projects/` 练手项目轨道） |
| 插入位置 | Month 03 之后、Month 04 之前 |
| 建议时长 | 1 周（约 6—10 小时，按每周 5 条的节奏穿插） |
| 前置 | Month 03（MHA/MQA/GQA/MLA、RoPE、KV cache 公式）＋ P0 nanoGPT（PyTorch 训练循环与采样） |
| 下接 | Month 04（后训练与强化学习） |
| 能力重心 | PyTorch 动手实现 + 数值等价验证 + 基准测试 + 前沿架构改装 |
| 对应 JD 考点 | 手写 MHA/GQA 注意力；KV cache 公式与显存估算；prefill/decode 与推理加速；RoPE/QK-Norm/sliding window/MLA 等前沿设计 |

## 2. 能力目标

完成本项目后，你应该能：

- 在 PyTorch 里用同一个 `ModelConfig` 切换 MHA（Multi-Head Attention，多头注意力）/ GQA（Grouped-Query Attention，分组查询注意力）/ MQA（Multi-Query Attention，多查询注意力），说清 `n_kv_head`、`n_rep = n_head / n_kv_head` 与 `repeat_kv` 的分组映射。
- 亲手讲清并验证带 KV（Key-Value，键值）cache 的 prefill + decode 流程：cache 存 `repeat_kv` 之前的 K/V，K 已做 RoPE（Rotary Position Embedding，旋转位置编码），decode 用 `position_offset` 取绝对位置，结果与全序列前向在 float32 下误差 < 1e-5。
- 解释并改动 QK-Norm（Query-Key Normalization，查询-键归一化）、sliding window（滑窗注意力）与 RoPE 开关，观察 loss、参数量与 cache 的变化。
- 写出 MLA（Multi-head Latent Attention，多头潜在注意力）的简化 forward 与 cache 账本：DeepSeek-V2 的 512 维 latent 加 64 维解耦 RoPE key，合计 576 元素/token/层。
- 用 `bench.py` 的数字（cache B/token、ms/token、加速倍数）解释 decode 为什么在意 cache 与 GQA/MQA，并把这些开关与 Qwen3、GLM-4.5、Llama 4、gpt-oss、NSA、DeepSeek-V3.2、Qwen3-Next 等前沿设计对应起来。

## 3. 分关安排

| 关 | 目标 | 做什么 | 拿到什么 |
| --- | --- | --- | --- |
| L1 跑通参考 | 跑通 GQA/MQA/RoPE 参考实现 | 读 `model.py`、`mla_lab.py`；跑 `selfcheck.py` 与 `train.py --preset smoke --steps 200`；先手算再对照 `bench.py` 的 cache 表 | 徽章 `[L1] 跑通参考`；能白板画出 GQA 的 head 分组映射 |
| L2 亲手实现 cache | 亲手实现/改写 cached decode 并验证等价 | 读 `Attention.forward` 的 cache 拼接与 mask；自己写脚本（不看 `cached_decode_logits`）实现 prefill + 逐 token decode，验证 MHA 与 GQA 的 `max\|diff\| < 1e-5`；再试一次喂多个 token（chunk decode） | 徽章 `[L2] Cache 等价`；能解释 cache 形状、拼接维与位置偏移 |
| L3 基准测试 | 测 cache/吞吐并用数字拿到徽章 | 跑 `bench.py`；记录 MHA/GQA/MQA/MLA cache 表、cached vs no-cache 的 ms/token 与加速倍数；改 `--prompt_len/--new_tokens` 看加速比随上下文怎么变 | 徽章 `[L3] 用数字说话`；一张自己的 cache/吞吐表与解释 |
| L4 前沿改装 | 把前沿设计落到微型 GPT，并读 MLA 与 DSA/iRoPE 等 | 用 `train.py --qk_norm 1`、`--window_size 4`、`--use_rope 0`、`--n_kv_heads 4/1` 做对照；跑 `mla_lab.py --check/--demo`；读 §9 的前沿连接；写 5—10 行观察 | 徽章 `[L4] 前沿改装`；能回答“每个开关改了什么、代价是什么” |

第 4 关是开放关：至少完成一个改装对照（QK-Norm 或 sliding window 训练，或 MLA cached decode 实验），并在交付物里写清“预测 → 实测 → 结论”。

## 4. 交付物（落盘 `workspace/projects/p1_attention_variants_gpt/`）

1. `selfcheck.txt`：`python selfcheck.py` 的完整输出（10 条 PASS + 记分板）。
2. `cache_equiv.md`（或 `.py` + 输出）：L2 的等价验证——你的 prefill + decode 脚本、MHA/GQA 的 `max|diff|`、以及故意改错 `position_offset` 时的现象。
3. `bench_table.md`：L3 的 cache 表与吞吐表（含设备名、prompt/new_tokens、重复次数与中位数），以及 3—5 行解释：cache 省多少、为什么 tiny CPU 上 MHA/GQA/MQA 吞吐差很小。
4. `ablation.md`：至少 2 组对照（如 GQA vs MHA、RoPE on/off、QK-Norm on/off、window 0 vs 4）的 val loss、参数量、训练时间与 sample；每组先写可证伪预测，再写实测与判定。
5. `frontier_notes.md`：从 §9 选 3 个前沿设计，各写 3—5 条要点（含来源）＋ 1 个动手实验记录（例如 `--window_size 4` 或 `--qk_norm 1` 的 loss 与 cache 变化）。
6. `closed_book_impl.py`（`workspace/`）：`python closed_book.py --init` 生成固定接口骨架，闭卷实现 `rmsnorm`、`build_rope_tables`、`apply_rope`、`repeat_kv`、`scaled_dot_product_attention`、`gqa_attention`、`causal_mask`、`qk_norm`、`cached_decode_step` 共 9 个函数；`python closed_book.py --check` 打印逐条 `[PASS]` 并写 `closed_book_pass.json`（13 项隐藏边界测试 + AST（Abstract Syntax Tree，抽象语法树）禁用检查）。
7. `challenge_leaderboard.json`：`python challenge.py --seconds 45`（预算封顶训练）与 `python challenge.py --mode decode --seconds 30`（cached decode 速度）的奖牌与个人最佳记录；书面题闭卷作答与自评（`QUESTIONS.md` → `WRITEUP_RUBRIC.md`）。

## 5. 脚手架与命令

- 目录：`learning_env/projects/p1_attention_variants_gpt/`
- 文件：`model.py`（可配置注意力 GPT）、`mla_lab.py`（MLA + cache 记账）、`data.py`（确定性模板语料 + 字符 tokenizer）、`train.py`（微型训练 + 开关）、`bench.py`（cache 表 + decode 吞吐）、`closed_book.py`（闭卷固定接口 harness）、`challenge.py`（预算封顶训练 / 解码速度挑战）、`QUESTIONS.md` + `WRITEUP_RUBRIC.md`（书面题与评分量规）、`milestones.py`（4 关记分板）、`selfcheck.py`（10 项自检）、`README.md`、`KNOWLEDGE.md`、`TASK.md`。
- 命令（项目目录内执行；从仓库根加前缀 `learning_env/projects/p1_attention_variants_gpt/` 也可以）：

```bash
python selfcheck.py                              # 期望：10/10 PASS，记分板 2/4
python mla_lab.py --check                        # 期望：MLA 形状/cache/cached decode 全 PASS
python mla_lab.py --demo                         # 看 MLA cache 记账表
python train.py --preset smoke --steps 200       # 默认 GQA 4Q/2KV
python train.py --preset smoke --steps 200 --n_kv_heads 4    # MHA
python train.py --preset smoke --steps 200 --n_kv_heads 1    # MQA
python train.py --preset smoke --steps 200 --use_rope 0      # 关 RoPE
python train.py --preset smoke --steps 200 --qk_norm 1       # 开 QK-Norm
python train.py --preset smoke --steps 200 --window_size 4   # 滑窗
python bench.py                                  # cache 表 + decode 吞吐，记分板 3/4
python train.py --preset mac --steps 400         # 稍大配置（Mac/GPU 可选）
python milestones.py                             # 只看记分板
python closed_book.py --init                     # 生成 workspace 闭卷骨架（不覆盖已有）
python closed_book.py --check                    # 闭卷 13 项 + AST 禁用检查（也可 --impl PATH）
python challenge.py --seconds 45                 # 预算封顶训练挑战（默认约 50 s）
python challenge.py --mode decode --seconds 30   # cached vs uncached 解码速度挑战
```

## 6. 正反馈里程碑与徽章

| 关卡 | 徽章 | 判定标准（宽松、确定性） | 哪里看到 |
| --- | --- | --- | --- |
| L1 | `[L1] 跑通参考` | `selfcheck.py` 退出码 0（10 项 PASS）；或 `train.py` 冒烟后 val loss 明显下降 | `selfcheck.py` / `train.py` 末尾记分板 |
| L2 | `[L2] Cache 等价` | MHA/GQA/MQA 在 chunk=1 与 chunk=3 下 cached decode 与全序列 logits `max\|diff\| < 1e-5`，greedy 生成逐 token 一致 | `selfcheck.py` 第 5 项 + 记分板；`bench.py` 也复核 |
| L3 | `[L3] 用数字说话` | `bench.py` 测出精确 cache 缩减（8B-style：GQA 4.0×、MQA 32.0×、MLA 576 元素/layer）且本机 cached decode 中位加速 ≥ 1.25× | `bench.py` 末尾记分板（打印设备名与倍数） |
| L4 | `[L4] 前沿改装` | 用 `train.py --qk_norm 1` 或 `--window_size 4` 完成一次对照并写下观察（先预测后实测） | `train.py` 记分板会把对应关卡打勾；`milestones.py --l4` 可手动标记 |

每个脚本末尾都会打印同一块 4 行记分板（`format_report`，纯 ASCII `[x]`/`[ ]`，无 emoji）和“下一关”提示。`selfcheck.py` **不做任何计时断言**，避免不同机器上抖动导致假失败；吞吐只在 `bench.py` 里用中位数报告。

### 6.1 加练徽章与榜单（CS336 风格，不影响 L1—L4）

| 加练 | 徽章 | 判定标准（宽松、确定性优先） | 哪里看到 |
| --- | --- | --- | --- |
| CB 闭卷实现 | `[CB] 闭卷实现` | `workspace/projects/p1_attention_variants_gpt/closed_book_impl.py` 通过 `python closed_book.py --check`：13/13 隐藏边界测试 PASS，且 AST 检查未使用 `torch.nn` / `torch.nn.functional` / `torch.optim` / `.softmax` 快捷方式、未 import 参考模块 | `closed_book.py`（写 `closed_book_pass.json`） |
| LB 训练挑战 | `[LB] 训练挑战`（铜/银/金） | `python challenge.py --seconds 45`（或 `--seconds 15`）在预算内训练 smoke，最佳 val CE（Cross-Entropy，交叉熵）≤ 0.75 铜 / 0.45 银 / 0.33 金（随机基线 `ln 23 = 3.1355`） | `challenge.py`（写 `challenge_leaderboard.json`） |
| LB 解码挑战 | `[LB] 解码挑战`（铜/银/金） | `python challenge.py --mode decode`：cached vs uncached 贪心 token 完全一致后，3 个变体中位加速 ≥ 1.20× 铜 / 1.45× 银 / 1.70× 金；同时记录 cached tokens/sec 与个人最佳 | `challenge.py`（同一 JSON） |
| W 闭卷书面题 | `[W] 闭卷书面题` | 关闭 AI 自动补全，闭卷完成 `QUESTIONS.md` 5 题，再按 `WRITEUP_RUBRIC.md` 自评 ≥ 12/15 | `QUESTIONS.md` + `WRITEUP_RUBRIC.md` |

挑战赛是加分榜单，不卡主线；时间封顶导致步数随机器负载波动，阈值按本机 CPU 宽松校准。

## 7. 门禁

- [ ] `python selfcheck.py` 输出 `All checks PASS` 且退出码 0。
- [ ] 不看代码，白板写出：cache 每层形状 `(B, n_kv_head, T, head_dim)`；为什么存 `repeat_kv` 之前；K 为什么在写入 cache 前就要做 RoPE。
- [ ] 手算 Llama-3-8B GQA（32 层、32 query heads、8 KV heads、head_dim 128、fp16）cache = 128 KiB/token，8K 上下文 = 1 GiB，误差为 0；写出 MLA 576 元素/token/层的来源（512 latent + 64 解耦 RoPE）。
- [ ] 能解释 prefill 与 decode 的差异、`position_offset` 的作用，以及 cache 场景下 causal mask 怎么从 `T×T` 变成 `T_new×(T_past+T_new)`。
- [ ] `bench.py` 拿到 L3 徽章（记分板 3/4），并在 `workspace/` 写下自己的 cache/吞吐表与解释。
- [ ] L4 至少完成一个改装对照，并能说出 QK-Norm、sliding window、MLA、DSA、iRoPE 各解决什么问题（各带一个 `SOURCES.md` 来源）。

加练（可选，不替代以上门禁）：

- [ ] 闭卷通过 `python closed_book.py --check`（13/13 PASS、AST 干净），再对照 `model.py` 订正。
- [ ] 在 `challenge.py` 训练或解码挑战拿到至少铜牌并写入 `challenge_leaderboard.json`；书面题闭卷自评 ≥ 12/15。

## 8. 常见失败模式

- 把 `n_kv_head` 当 `n_head`：`k_proj/v_proj` 输出维度写成 `n_head * head_dim`，cache 形状和显存账本全错。
- cache 存了 `repeat_kv` 之后的 K/V：显存变成 `n_head` 份，GQA 等于白做；本 lab 只存 `n_kv_head` 份，计算时才 `repeat_kv`。
- decode 时 `position_offset` 传 0（或总是用当前 chunk 内偏移）：logits 看着正常、loss 也在降，但和全序列不一致——只有等价性测试能抓住。
- 沿 head 维而不是时间维拼接（`dim=1` vs `dim=2`），或把 batch/head 顺序搞混。
- cache 场景继续用全序列的 `T×T` 上三角 mask：正确形状是 `(T_new, T_past + T_new)`，要按**绝对位置**判断 `k_pos <= q_pos`；开滑窗时再加下界 `k_pos >= q_pos - w + 1`。
- 把 RoPE 加到 V 上；或者把 Q 也写进 cache（Q 从不被后续 token 读取）。
- QK-Norm 权重形状做成 `n_embd` 而不是 `head_dim`；用 LayerNorm 而文档声称是 RMSNorm；顺序（RoPE 前/后）和归一化类型会影响逐位数值，本 lab 采用 Qwen3 风格：每头 RMSNorm，在 RoPE 之前。
- 滑窗只截断 cache 却仍按“cache 长度 = position_offset”使用：本 lab 的 `forward` 要求完整 cache；真截断需要同步维护 cache 起始绝对位置。
- 用单次 `time.time()` 测 decode 吞吐：CPU 噪声大，至少 warmup + 多次取中位数，并记录设备名。
- 把 MLA 说成“去掉 Q”或“更极端的 MQA”；把 DeepSeek-V2 的 93.3% 缩减当成 576 与 `2·H·dk` 的比值（论文比较对象是 DeepSeek 67B，不是同一配置的 MHA）。

## 9. 前沿模型连接

以下每条事实均来自 [`../../SOURCES.md`](../../SOURCES.md)（核查日期 2026-12-06），未列出的数字不编造。

| 设计 | 代表模型/工作 | 事实（来源） | 在本项目里对应什么 |
| --- | --- | --- | --- |
| QK-Norm | Qwen3 全系；GLM-4.5；Gemma 3 | Qwen3 全系使用 QK-Norm（arXiv:2505.09388）；GLM-4.5 为 355B/32B、GQA 96/8 + QK-Norm（arXiv:2508.06471）；Gemma 3 改用 QK-Norm（arXiv:2503.19786）。QK-Norm 的动机：22B ViT 中 attention logits 超过 50,000、约 8B 训练发散，Q/K LayerNorm 稳定训练（arXiv:2302.05442）；Gemma 2 用 soft-cap 50 限制 attention logits（arXiv:2408.00118） | `--qk_norm 1`：每头 RMSNorm on Q/K（RoPE 前），每层仅 +2·head_dim 参数，压住 logits 量级 |
| GQA 分组 | Llama 3 8B/70B/405B；GLM-4.5 | Llama 3 8B/70B/405B 都是 GQA 8 KV heads（对应 32/64/128 query heads），RoPE theta 500,000（arXiv:2407.21783）；GQA 论文报告用约 5% 预训练算力 uptrain 可达 MHA 质量、MQA 速度（arXiv:2305.13245）；MQA 在 TPUv2 上把增量解码从 46 μs/token 降到 3.8 μs/token，BLEU 26.5 vs 26.7（arXiv:1911.02150） | `--n_kv_heads 4/2/1`；bench 的 MHA/GQA/MQA cache 与吞吐表 |
| iRoPE（交错 RoPE/NoPE） | Llama 4 Scout / Maverick | iRoPE = 3 层 chunked RoPE（chunk 8192）+ 1 层 NoPE（No Positional Encoding，无位置编码）全注意力；Scout 109B/17B、Maverick 400B/17B（HF blog llama4-release，2025-04-05） | `--use_rope 0` 近似“无位置编码层”的退化；思考 chunked RoPE 如何限制相对位置范围、NoPE 全注意力层负责什么 |
| 滑窗与全注意力交替 + attention sinks + YaRN | gpt-oss-120b / 20b | GQA；128/32 experts top-4；滑窗与全注意力交替；attention sinks；YaRN（Yet another RoPE extensioN）×32 到 128K（OpenAI gpt-oss model card，2025-08-05） | `--window_size 4` 做局部注意力训练对照；bench 讨论若 cache 只保留窗口，显存如何从 O(T) 变 O(w) |
| 三段稀疏注意力 | NSA（Native Sparse Attention，原生稀疏注意力） | 压缩块 + 选中块 + 滑动窗口 + 学习 gate；27B/3B 激活在 64K 解码最高 11.6× 加速（arXiv:2502.11089） | 把本 lab 的 sliding window 看作 NSA 三支路之一；另两支路需要可学习的选择 |
| DSA（lightning indexer） | DeepSeek-V3.2-Exp / V3.2 | DSA（DeepSeek Sparse Attention，DeepSeek 稀疏注意力）用 lightning indexer 选 top-k=2048 KV token，复杂度 O(L²)→O(L·k)；1,000 步 dense warmup + 15,000 步稀疏训练（约 943.7B tokens）（DeepSeek-V3.2-Exp 技术报告，GitHub deepseek-ai/DeepSeek-V3.2-Exp）；DeepSeek-V3.2 架构与 V3.2-Exp 相同，DSA 是相对 V3.1-Terminus 的唯一架构变化（arXiv:2512.02556） | 对照本 lab 的 full causal mask：DSA 把“看哪些 key”从固定下三角换成 top-k 索引；cache 不再被全量读取 |
| 3:1 线性/注意力混合 | Qwen3-Next-80B-A3B | 3:1 Gated DeltaNet/Gated Attention 混合，48 层；512 experts（10 routed + 1 shared）；262K 原生，YaRN 到 1M；MTP（qwenlm.github.io/blog/qwen3_next，2025-09） | 只有 1/4 层是 softmax 注意力需要 KV cache；用 bench 的公式按层数比例估算 cache 节省 |
| MLA（本项目的 `mla_lab.py`） | DeepSeek-V2 / DeepSeek-V3 / Kimi K2 | DeepSeek-V2：236B 总参数/21B 激活，MLA 缓存 512 维 latent + 64 维解耦 RoPE（576/token/层），相对 DeepSeek 67B 的 KV cache 减少 93.3%，128K 上下文，8.1T 训练 token（arXiv:2405.04434）；DeepSeek-V3：671B/37B，MLA + DeepSeekMoE（256 routed + 1 shared，top-8）+ MTP + FP8，14.8T tokens（arXiv:2412.19437）；Kimi K2：1T/32B，DeepSeek-V3 风格 MLA，15.5T tokens（arXiv:2507.20534） | `mla_lab.py` 的 latent + 解耦 RoPE forward、cached decode 与 576 元素/token/层的 cache 账本 |
| 滑窗 + 稀疏混合（版本敏感） | DeepSeek-V4（2026） | 公开 config/docs 显示滑窗 + CSA + HCA 交错、mHC 多残差流、1M 上下文；V4-Pro 1.6T/49B，V4-Flash 284B/13B（HF Transformers DeepSeekV4 docs / model card；引用前回查） | 作为“local + sparse + global 混合”的前沿例子了解即可，不要求实现 |

**动手实验（至少选 1 个，先写预测再跑，写 5—10 行观察）**

1. **滑窗 / QK-Norm 训练对照**：分别跑
   `python train.py --preset smoke --steps 200 --window_size 4` 与
   `python train.py --preset smoke --steps 200 --qk_norm 1`，与默认 GQA 基线（`--steps 200`）对比 val loss、参数量、训练时间与 sample；再结合 bench 的 cache/token 说明：滑窗如果配合 cache 截断能省多少显存，QK-Norm 为什么几乎不增加 cache。
2. **RoPE 开关对照**：跑 `--use_rope 0` 与默认对照，预测“无位置编码的模型仍能学到局部词形，但无法稳定对齐跨位置结构，val loss 明显更高”，再验证并解释为什么 RoPE 不需要额外参数却提供位置信息。
3. **MLA latent 宽度实验**：把 `mla_lab.py` 里 `MLAConfig.d_c` 从 16 改成 4 与 32，记录参数量、`cache_per_token_elements` 与 cached decode 等价比；写一段“为什么 DeepSeek-V2 取 512 latent + 64 RoPE”的假设（提示：表达能力 vs cache）。

## 10. 与前后的关系

- **Month 03（前置）**：本月用 NumPy 推导了 MHA/MQA/GQA、KV cache 公式、MLA 与 RoPE；P1 把这些公式搬进可训练、可生成、可缓存解码的 PyTorch 小 GPT，并用 `selfcheck.py` 的等价性测试和 `bench.py` 的数字把“知道”变成“做到”。
- **P0 nanoGPT（前置）**：P0 让你从零搭一个能训练的 tiny GPT（数据、优化器、采样）；P1 不再重复搭 GPT，而是在 GPT 上“换注意力零件”，并第一次系统验证推理路径（prefill/decode/cache）。
- **Month 04 后训练（后续）**：Month 04 的 DPO/GRPO/PPO 需要一个可采样、可算 logprob 的语言模型底座；P1 的 `GPT.generate` 与 cached decode 正是后续 P2 项目的推理基础。先保证 logits 与 cache 等价，再谈用偏好/奖励改策略。
- **更后面**：Month 05 MoE 会复用本项目的 GPT 结构（换 FFN）；Month 06 系统估算会复用 `cache_accounting` 与 decode 计时方法；Month 16—18 面试里的“手写 GQA + KV cache + MLA cache 账本”可以直接用本项目的白板结论回答。

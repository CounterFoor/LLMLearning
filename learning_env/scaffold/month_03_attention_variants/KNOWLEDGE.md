# Month 03 知识详解 · 注意力变体与 KV cache

> 对应任务卡：[`../../monthly_tasks/month_03_attention_variants.md`](../../monthly_tasks/month_03_attention_variants.md)
> 本月代码：[`README.md`](README.md)、[`QA.md`](QA.md)
> 本文讲解本月任务涉及的**知识**，不是任务清单；实现步骤与门禁见任务卡。

## 0. 知识地图

| # | 知识点 | 对应代码 | 掌握标准 |
| --- | --- | --- | --- |
| 1 | MHA / MQA / GQA 与 `n_kv_heads` | `variants.py` | 能白板画出三种 KV 共享方式 |
| 2 | KV cache 公式 | `cache_bytes_per_token` | 给定配置手算误差为 0 |
| 3 | MLA：低秩 latent + 解耦 RoPE | `mla_lab.py` | 能解释 576 个元素与 93.3% |
| 4 | RoPE 与相对位置 | `apply_rope` | 能推旋转公式与相对性 |
| 5 | 长上下文外推：PI / NTK / YaRN | 任务卡第 2 周 | 能说出适用条件与失效边界 |
| 6 | 稀疏 / 滑窗 / 线性注意力 | 任务卡第 3 周 | 能做选型表 |
| 7 | cache/吞吐 sweep | `demo.py` | 能解释曲线形状 |

## 1. MHA / MQA / GQA

三者只差 **K/V 的头数 `n_kv_heads`**：

```text
MHA: n_kv_heads = n_heads      # 每个 query head 一组 K/V
MQA: n_kv_heads = 1            # 所有 query head 共享一组 K/V
GQA: 1 < n_kv_heads < n_heads  # query 头分组，组内共享
```

- **Q 的头数始终是 `n_heads`**，变化只在 K/V。
- `Wk/Wv` 的输出维度是 `n_kv_heads * dk`，不是 `n_heads * dk`；`Wq` 仍是 `n_heads * dk`。
- 计算时用 `repeat_kv` 把 K/V 扩展到 `n_heads`：query head `h` 读 KV head `h // (n_heads/n_kv_heads)`。这是**逻辑共享**；真实推理框架让多个 query head 直接读同一块 cache，不复制。

**为什么这么设计**：decode 是 memory-bandwidth bound，每生成一个 token 都要读全部历史 K/V。减少 KV 头数直接降低 cache 和带宽。

- GQA 论文报告：用约 5% 预训练算力 uptrain 可接近 MHA 质量、接近 MQA 速度。
- MQA 更省，但所有 query 共享一组 K/V，表达能力下降更明显。
- 工程上 `n_heads / n_kv_heads` 要整除；Llama-3-8B 是 `32/8 = 4×` 省 cache。

## 2. KV cache 公式

推理时只缓存会被后续 token 重复读取的 K/V：

```text
cache_per_token_bytes = 2 * n_kv_heads * head_dim * n_layers * dtype_bytes
```

- `2`：K 和 V 两份；
- `n_kv_heads * head_dim`：每层每 token 的 K（或 V）元素数；
- `n_layers`：每层都有 cache；
- `dtype_bytes`：fp16=2，fp8=1，bf16=2。

手算 Llama-3-8B（`n_kv_heads=8, head_dim=128, n_layers=32, fp16`）：

```text
2 * 8 * 128 = 2048 elements/layer/token
2048 * 32 * 2 = 131072 bytes = 128 KiB/token
8192 tokens * 128 KiB = 1 GiB
```

**Q 不缓存**：第 t 步只需要当前 token 的 Q，过去位置的 Q 不会再被读；K/V 会被之后每个 token 重复读取。详见 [`QA.md`](QA.md) Q5。

## 3. MLA：低秩压缩 + 解耦 RoPE

MLA 不保存完整 K/V，而是保存一个共享 latent 加一个解耦位置 key：

```text
c_kv  = X W_DKV          # (d_model -> d_c)，所有头共享，缓存它
K_C   = c_kv W_UK        # (d_c -> H*dk)，再按头切
V_C   = c_kv W_UV        # (d_c -> H*dk)
K_R   = RoPE(X W_KR)     # (d_model -> d_rope)，所有头共享
Q_C/Q_R 由低秩 query 上投影得到
```

cache 公式：

```text
cache_per_token_bytes = (d_c + d_rope) * n_layers * dtype_bytes
```

DeepSeek-V2：`d_c=512`、`d_rope=64`，每 token 每层 576 个元素；官方报告相对 DeepSeek 67B 的 KV cache 减少 93.3%。

**为什么不是“更极端的 MQA”**：

| 维度 | MQA | MLA |
| --- | --- | --- |
| 共享粒度 | 所有 query 共享同一组完整 K/V | 共享低秩 latent，再上投影出每头 K/V |
| 每头表达能力 | 只剩共享的一组，损失大 | latent 可重建每头不同的 K/V |
| 位置信息 | 混在 K 里 | 解耦的 `K_R` 单独保留 |
| 代价 | 实现最简单 | 多一组 down/up 投影，kernel 更复杂 |

MLA 的“省”来自缓存 `c_kv + K_R`，不是去掉 Q；Q 只是也做了一次低秩投影，目的是省训练激活/计算。`d_cq` 可以比 `d_c` 大（DeepSeek-V2 用 1536 vs 512），因为 Q 需要更多表达能力。

## 4. RoPE 与相对位置

RoPE 把每个位置的 Q/K 按位置角旋转，使点积只依赖相对距离：

```text
对 dk 维向量按相邻对 (x_{2i}, x_{2i+1}) 旋转：
[x']   [cos(mθ_i)  -sin(mθ_i)] [x]
[y'] = [sin(mθ_i)   cos(mθ_i)] [y]
θ_i = base^(-2i/dk)
```

关键性质：

```text
q_m · k_n = f(m - n)
```

即注意力分数只取决于相对位置 `m-n`，与绝对位置无关。这带来长度外推的潜力，但训练长度之外仍会退化。

- RoPE **只作用于 Q/K**，不作用于 V。
- 实现有 split-half 与 interleaved 两种约定，差一个固定置换；本脚手架用 split-half。
- `base` 越大，低频分量变化越慢，长上下文外推越好；Llama-3 用 `base=500000`。

## 5. 长上下文外推：PI / NTK / YaRN

| 方法 | 做法 | 优点 | 边界 |
| --- | --- | --- | --- |
| PI（位置插值） | 把位置 `m` 压缩成 `m * L_train/L_new` | 实现简单 | 高频信息被压缩，短上下文可能变差 |
| NTK-aware | 调大 `base`，低频外推、高频保持 | 不改结构 | 需要按目标长度调参 |
| YaRN | NTK-by-parts + 注意力温度缩放 + 分段频率 | 长上下文效果较好 | 仍有训练长度外的分布外风险 |

要点：这些方法都是**在不重新训练或少量微调的前提下扩展位置编码**；它们不改变注意力的 `O(T²)` 复杂度，长上下文的显存/速度问题仍需滑窗、稀疏或线性注意力解决。

## 6. 稀疏 / 滑窗 / 线性注意力

| 方案 | 复杂度 | 核心思想 | 代表 |
| --- | --- | --- | --- |
| 全注意力 | `O(T²)` | 每个 token 看所有 token | 标准 Transformer |
| 滑窗注意力 | `O(T·w)` | 只看最近 `w` 个 token | Mistral 的 SWA |
| 稀疏注意力 | 亚二次 | 只连部分位置（局部+全局/随机） | Longformer, BigBird |
| 线性注意力 | `O(T)` | 用核函数重写 softmax，先聚合 K/V | Performer, Linear Transformer |
| 状态空间模型 | `O(T)` | 用递推状态代替注意力 | Mamba |

选型不是“越省越好”：滑窗会丢长程依赖，线性注意力是近似，可能掉点。任务卡要求做 seq len 2K/8K/32K 的 cache/吞吐 sweep，用数据说话。

## 7. cache / 吞吐 sweep 怎么读

- cache 随 `seq_len` 线性增长；不同变体的斜率比等于 `n_kv_heads` 之比。
- decode 吞吐在长上下文下通常被 cache 读取带宽限制：cache 越大，每 token 越慢。
- prefill 吞吐受 `T²` 计算限制，decode 受带宽限制；两者瓶颈不同，不能混为一谈。

## 8. 常见错误清单

- 把 `n_heads` 当 `n_kv_heads`，`Wk/Wv` 输出维度错。
- RoPE 加到 V 上；只有 Q/K 需要旋转。
- cache 公式漏乘 `n_layers` 或 `dtype_bytes`。
- 把 `2 * n_kv_heads * head_dim` 里的 2 漏掉（K 和 V 各一份）。
- 只背“MLA 省 93.3%”，说不出 576 个元素和低秩瓶颈。
- 把 MLA 说成“去掉 Q”或“极端 MQA”。
- 用理论 cache 直接当显存预算，忽略 allocator 碎片和临时 buffer。

## 9. 自检

- [ ] 白板画出 MHA / MQA / GQA 的 KV 共享关系。
- [ ] 推导 `cache_per_token = 2·n_kv_heads·head_dim·n_layers·bytes`。
- [ ] 手算 32Q/8KV/128/32层/fp16 的 cache，误差为 0。
- [ ] 推导 MLA cache `= (d_c + d_rope)·n_layers·bytes`，解释每一项。
- [ ] 解释 MLA 为什么不是极端 MQA，质量/cache/复杂度三个维度。
- [ ] 写出 RoPE 的旋转公式，证明 `q_m·k_n` 只依赖 `m-n`。
- [ ] 说出 PI / NTK / YaRN 各解决什么问题、何时失效。
- [ ] 给定场景（长文档、低延迟、单卡）选择注意力方案并说明理由。

## 10. 延伸

- 基础 MHA 的 forward/backward 见 Month 02 的 [`KNOWLEDGE.md`](../month_02_transformer_mha/KNOWLEDGE.md)。
- FlashAttention 与 IO-aware 分块见 Month 07 的 [`KNOWLEDGE.md`](../month_07_synthesis/KNOWLEDGE.md)。

# Month 02 脚手架 · Transformer / MHA 逐行拆解与组件必要性消融

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

对应任务卡：`../../monthly_tasks/month_02_transformer_mha.md`。

> 动手强化见 P0（小项目）：[`../../projects/p0_nanogpt_bridge/TASK.md`](../../projects/p0_nanogpt_bridge/TASK.md)（nanoGPT 从零实现，衔接 Month 02 → Month 03）。

> 本月知识详解见 [`KNOWLEDGE.md`](KNOWLEDGE.md)：缩放点积注意力、多头、causal mask、位置编码、Pre/Post-LN、MHA backward、显存估算。

## 文件说明

| 文件 | 角色 | 你需要做什么 |
| --- | --- | --- |
| `attention_scratch.py` | 多头注意力骨架 | **手写 `forward` 的 TODO**（仅 NumPy；不看资料） |
| `reference_attention.py` | 内置 NumPy 正确参考实现 | 不改（自检用） |
| `test_attention_alignment.py` | 对齐测试 | 直接跑；`--self-test` 验证测试工具本身 |
| `backward_lab.py` | MHA backward 参考实现 + 数值梯度检查 | 先手推 backward，再跑 `--check` 对照 |
| `ablation_switches.py` | 三类消融实验 | 先写假设（JSON/模板），再跑 |
| `artifacts/ablation_hypotheses.json` | 消融前机制假设模板 | 消融前填写 |
| `selfcheck.py` | 本目录自检 | `python selfcheck.py` |

> 记录字段（同仓库 README“记录约定”）：每个 entry 是一个消融的观测对象，不是不同数据集/重复实验；消融前填 `hypothesis/reason`，消融后填 `observed/verdict`。

## 使用顺序（对应任务卡时间盒）

```bash
cd learning_env/scaffold/month_02_transformer_mha

# 1. 先看测试工具本身长什么样（--self-test 用参考实现当"你"）
python test_attention_alignment.py --self-test   # 期望全 PASS（torch 路径）

# 2. 不看资料，手写 attention_scratch.py 的 forward

# 3. 对齐测试（本机有 torch：与 F.scaled_dot_product_attention 对齐）
python test_attention_alignment.py               # 期望: YOUR IMPLEMENTATION PASSES

# 3.5 手推 MHA backward，然后用数值梯度检查
python backward_lab.py --check                   # 期望: dWq/dWk/dWv/dWo 全 PASS

# 4. 消融前：读 ablation_switches.py 的 synthetic_mechanism()，
#    理解"head 0 = 取最后一个 token 的头"这个种植机制，
#    然后填 artifacts/ablation_hypotheses.json（每个消融一句机制假设）

# 5. 跑消融
python ablation_switches.py

# 6. 对照假设填 observed / verdict（成立 | 不成立 | 部分成立）
```

## torch 缺失时的行为

`test_attention_alignment.py` 检测 torch：**缺失时自动退回内置 NumPy 参考实现**并打印清晰提示（"alignment target 现在是 NumPy reference"）。`ablation_switches.py` 只用 NumPy，torch 缺失不影响。

Mac 48GB / MPS：本脚手架与消融实验用 NumPy，可直接在 Apple Silicon 上跑；`test_attention_alignment.py` 的 torch 对齐可在 CPU 或 MPS（Metal Performance Shaders，Apple 的 GPU 计算后端）上跑。

## 三个消融的种植机制（写假设前必读）

模型是**人工构造**的，机制已知（ground truth 写在 `synthetic_mechanism()` docstring）：

- 输入 X 的通道 0 恒为 1.0（人工 CLS 通道）；
- Wq 把通道 0 路由到 head 0 的 query → 每个 query 都指向 e0 方向（"marker 在哪？"）；
- Wk=0，键全部来自位置表：只有**最后一个 token** 的位置行在 head 0 切片带 8·e0 标记；
- V=X；Wo 把 head 0（dims 0:4）全权重路由到输出、其余三个头（dims 4:16）0.05 权重；
- ⇒ out[t, 0:4] ≈ X[T-1, 0:4]，指标 = 前 4 维上的均方误差（越低越好）。

由此，**每次移除一个组件**、其余不动，效果可预期——这正是"组件必要性"：不是"看看结果"，而是假设先行、结果检验。三组消融的地面真值预期（本机实测：baseline≈0.013；去位置编码→≈0.13；加因果掩码→≈0.18；去掉 head 0→≈0.37）写在 `synthetic_mechanism()` docstring 与 `ablation_results.json` 中，供对照。

## 验证状态

本脚手架的验证记录见 `../../VERIFICATION.md`（--self-test torch 对齐、ablation_switches 在本机已实跑）。
`backward_lab.py --check` 的四组参数相对误差约 1e-9–1e-10（本机实测）。

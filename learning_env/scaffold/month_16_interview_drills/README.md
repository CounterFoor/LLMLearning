# Month 16 脚手架 · 面试题库与限时演练

> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 本月知识详解见 [`KNOWLEDGE.md`](KNOWLEDGE.md)：限时目标、答题结构、高频易错点、演练方法。

> 对应任务卡：`../../monthly_tasks/month_16_interview_drills.md`（Month 16—18 共用题库）。本目录没有代码 TODO：
> 题库是完整的，`drill.py` 是完整的抽题器；你需要做的是**限时回答、录音复盘、
> 补不会的题**，而不是补实现。

## 文件

| 文件 | 作用 |
| --- | --- |
| `questions.json` | 60 道题，9 个类别（8 个基础类别 + `frontier`），含简短答案；可自行扩充 |
| `drill.py` | 抽题器：按类别/数量/种子抽题，Enter 后显示答案 |
| `mock_interview.md` | 4 小时全真模拟面的流程、评分表与复盘模板 |
| `selfcheck.py` | 题库数量/类别检查 |

> 前沿题（`frontier`，q046–q060）事实以 `learning_env/SOURCES.md` 为准；版本敏感项（V3.2/V4）已在答案中标明边界，详见 `KNOWLEDGE.md` 的 `前沿模型连接`。

## 快速使用

```bash
python drill.py --check                      # 校验题库完整性
python drill.py --list                       # 看类别与题量
python drill.py --category systems --n 5     # 交互式抽题（Enter 显示答案）
python drill.py --category posttrain --n 3 --reveal   # 直接打印答案
```

Windows 控制台若出现中文乱码，先执行 `chcp 65001`，或设置
`PYTHONIOENCODING=utf-8`。

## 题库类别

| 类别 | 内容 |
| --- | --- |
| `fundamentals` | 反向传播、梯度检查、归一化 |
| `transformer` | 自注意力、多头、残差、Pre/Post-LN |
| `attention` | MQA/GQA/MLA、RoPE、FlashAttention、稀疏/线性 |
| `posttrain` | SFT、DPO、PPO、GRPO、RLVR、reward hacking |
| `moe` | 路由、aux loss、aux-loss-free、all-to-all |
| `systems` | 显存、ZeRO、TP/PP、KV cache、PagedAttention、投机解码 |
| `scaling` | 6ND、MFU、Chinchilla、外推风险 |
| `research` | 消融设计、方差、可复现、评估污染 |
| `frontier` | 前沿开源模型：GQA vs MLA cache、QK-Norm、iRoPE、DSA、aux-loss-free、FP8 scaling、DualPipe、R1-Zero/DAPO/Dr. GRPO、PD 分离、MTP、Qwen3-Next、Kimi K2/GLM-4.5、NSA |

## 怎么用才有效

1. **先回忆，再看答案**：每题先说出“公式 + 假设 + 常见错误”，再按 Enter。
2. **录音**：用手机录 2 分钟口述，回听时找“卡住/含糊/跳过假设”的地方。
3. **错题本**：不会的题记到 `workspace/month_XX/` 或 `question_list.md`，
   第二天再抽一次，直到能不看答案讲清。
4. **按类别刷**：阶段一重点 `fundamentals/transformer/attention/systems`；
   阶段二补 `posttrain/moe/scaling/research`；阶段三（Month 16—18）加练 `frontier`。
5. **限时**：简单题 2 分钟，推导/估算题 8–10 分钟；超时就先给假设和思路。

## 扩充题库

在 `questions.json` 的 `questions` 数组里追加：

```json
{
  "id": "q046",
  "category": "systems",
  "difficulty": 2,
  "question": "...",
  "answer": "..."
}
```

`id` 必须唯一；`difficulty` 取 1/2/3；类别用上表的名字。`python drill.py --check`
会校验字段、重复 id 和每类至少 3 题。

## 验收

```bash
python drill.py --check   # 期望：OK: 60 questions across 9 categories
```

之后用 `mock_interview.md` 做一次 4 小时模拟，按评分表自评；目标 ≥3.5/5，
单维度 ≥3。

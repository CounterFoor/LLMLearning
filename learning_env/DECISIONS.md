# DECISIONS.md — 路线决策与事实核查记录

> 缩写全称见 [`GLOSSARY.md`](GLOSSARY.md)（如 MHA = Multi-Head Attention，多头注意力）。

> 本文件记录路线设计决策、网上查证结论、以及验证过程中
> 发现的必须知晓的教训。

## 1. 历史说明

旧 12 个月方案的模板命名映射已随旧材料删除，不再保留。当前模板见
`templates/`（7 个），命名与 Month 01—18 任务卡一致。

## 2. 工具事实核查（2026-11-22 网上查证）

- **IRTK：未查证到。** 三轮检索均未找到符合旧方案描述（170+ 分析模块、
  logit lens / activation patching / circuit discovery / SAE / 表征工程）的
  LLM 机制可解释性工具；公开生态中 "IRTK" 指 Image Registration Toolkit
  （医学影像配准）。month_04 文档与任务卡均已如实标注，并给出等效指引
  （TransformerLens / nnsight）。学员若日后找到真实项目，按
  `scaffold/month_04_mech_tools/README.md` 的对照表替换即可。
- **CircuitKIT：真实存在。** github.com/Lexsi-Labs/CircuitKIT（Lexsi Labs），
  文档 circuitkit.lexsi.ai；`pip install circuitkit`；依赖 transformer-lens
  3.8.0 + transformers 5；官方支持 Python 3.10–3.12；许可 LSAL v1.2
  （学术研究与教学免费）。六维忠实性评分与旧方案描述吻合。
  → 因此环境策略定为**双环境**（见 SETUP.md §1）：`llm-study`（Python 3.14，
  跑第 1–3 月脚手架）+ `llm-study-mech`（Python 3.10–3.12，装 CircuitKIT）。

## 3. 脚手架设计决策与调参教训

- **month_01 数据/超参**：初版两簇高斯 scale=0.9、lr=0.5、2000 步 →
  test_acc 0.9375（贝叶斯最优 ≈94%，低于 0.95 收敛阈值，判定不收敛）。
  改 scale=0.7、lr=0.8、3000 步 → CONVERGED test_acc=0.9625。教训：
  教学数据集的难度必须让"正确实现"能过阈值、"错误实现"过不了。
- **month_01/02 退出码约定**：0=工具自检通过（含"学员未实现→打印指引"），
  1=工具自身缺陷，2=学员实现未通过。判定只看退出码与 stdout 行，方便脚本化。
- **month_02 指标**：初版用全 16 维余弦相似度 → 常数 CLS 通道与未建模维度
  污染指标（baseline 仅 0.582，消融分离度差）。改为 dims 0:4 的 MSE
  （种植机制所在子空间）→ 分离度 10–28 倍。教训：对齐指标要限定在机制
  所在的子空间，否则"正确实现"和"参考实现"都一起被污染。
- **month_03 三个真实 bug（char_gpt.py 数值梯度调试）**：
  ① 权重绑定链：`lnf.backward` 必须接收 `dlogits @ emb`（不是裸 dlogits）；
  ② `dWo = out_pre.T @ dy`（cache 必须带 out_pre）；
  ③ **残差梯度缺失（主 bug）**：`dx1 = dx1_mlp + dxf`（对应 x2=x1+m）、
  `dx0 = dx0_attn + dx1`（对应 x1=x0+a）。教训：各模块单独梯度测试全 PASS
  但组合仍错——残差属于组合层，模块级测试覆盖不到。
- **month_03 玩具语料的诚实结论**（已写入其 README，不粉饰）：
  * long_sequence 构造器在纯周期语料上无退化（ratio 0.05）——周期语料
    位置无关，未训练的位置行不携带信息；
  * long_dependency 构造器无 >1.5× 退化点——尾字符违反周期-5 与距离无关。
    结论：需要自然语言语料（nanoGPT 莎士比亚字符级）才有真实的这两类
    失效信号。这是教学点，不是脚手架缺陷。
- **month_04 intervention_hook.py**：TransformerLens 不可用时**优雅降级**
  （exit 4 + 打印安装指引），而不是崩溃——本机 Python 3.14 环境实测即走
  此路径，行为已验证。
- **month_05 判别度指标**：`discriminability = 1 - |corrcoef(A,B)|`。
  初版用归一化余弦，会把"线性增长 vs 饱和"（相关 0.99）判为不可区分
  （disc 0.011，判决 inconclusive）——其实是 demo 假设选得不好。换为
  "线性增长 vs 有界振荡"后 disc 0.879、判决干净。
- **month_07 pipeline 模拟**：不做逐槽 1F1B 排程（易错且无教学增量），
  改为从 (P, M) 解析计算 bubble ratio 与峰值激活内存，诚实指出 **1F1B 的
  真正收益是内存（M→P），不是 bubble**（两者渐近相同）。
- **month_09 确定性细节**：split manifest 存**相对路径**（绝对路径会破坏
  跨目录复现的 manifest 一致性）；config_freeze 的 verify 是 tripwire
  （配置被改而未重新冻结 → exit 2）。

## 4. 18 个月统一重构（2026-12-06）

- **主路线**：`ROADMAP_18M.md`（Month 01—18、阶段门禁、算力与资产映射）。
  原 12 个月研究材料已整体删除，不再作为主线。
- **命名统一**：任务卡 `monthly_tasks/month_XX_能力.md`，脚手架
  `scaffold/month_XX_能力/`；不再使用 `jd_` 前缀，按 Month 01—18 顺序执行。
- **18 个脚手架全部落地**：Month 01—18 各一个目录；Month 02/07/09—15/17/18
  为本轮新增。均为“完整参考实现 + 练习/模板”，不是 TODO 桩；selfcheck 见
  `VERIFICATION.md`。
- **planner KV 修复**：`month_06_systems/planner.py` 原先在 TP>1 时把 KV cache
  除了两次 TP（8× 低估）；已修复并加 `test_tp_kv_not_double_divided` 回归。
- **Month 02 升级**：新增 `backward_lab.py`（MHA backward + 数值梯度）和
  `selfcheck.py`；修了 `test_attention_alignment.py --self-test` 仍检查学员
  实现的 bug（现在 self-test 用参考实现）。
- **HTML 手册**：`llm_knowledge_map.html` 单文件、无 CDN、14 阶段；公式用
  HTML/CSS（无 MathJax），含自检与来源页。
- **事实核查**：`SOURCES.md` 记录 2026-12-06 可核实来源；教学近似
  （MLA 层数、400T FLOPs 口径等）单独标注。引用具体模型数字前回查官方。
- **算力口径**：H100 dense BF16 用 989 TFLOPS，MFU 30–40%；不得用 1,979
  稀疏峰值算 dense 训练。0.1B/20B tokens 十 run ≈ 80–110 H100 GPUh。

## 5. 边界声明

- `learning_env/` 提供任务卡、脚手架、模板；每月门禁写在任务卡里（通过线、
  产出清单、常见失败模式）。
- 旧 `assessments/` 与 56 点能力矩阵已删除；当前考核用 Month 16 题库 +
  Month 18 五维评分（推导/估算/项目/表达/品味）。
- 学员的一切产出只应落在 `workspace/`（按月或 global）。

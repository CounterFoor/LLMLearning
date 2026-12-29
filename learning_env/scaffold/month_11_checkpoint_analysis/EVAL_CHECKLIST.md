# Month 11 评测审计清单（EVAL_CHECKLIST）

> 对应工具：[`eval_audit.py`](eval_audit.py)；对应任务卡：[`../../monthly_tasks/month_11_checkpoint_analysis.md`](../../monthly_tasks/month_11_checkpoint_analysis.md)
> 缩写全称见 [`../../GLOSSARY.md`](../../GLOSSARY.md)（如 CI = Confidence Interval，置信区间）。
> 风格参考 Stanford CS336 Spring 2026 lecture 12 / Assignment 4 的评测实践：固定评测集、domain 切片、
> 污染检查、pass@k（Pass at k，k 次采样中至少一次通过）、grader（评分器）一致性、多种子 + CI、holdout 纪律。

## 怎么用

```bash
cd learning_env/scaffold/month_11_checkpoint_analysis
python eval_audit.py --check                                    # 12 项确定性自检，期望 All 12 checks PASS
python eval_audit.py --demo --out artifacts/eval_audit_demo.json
# 默认 --out 就是 artifacts/eval_audit_demo.json；验证时可用临时路径避免写入仓库
```

`--check` 只验证审计逻辑本身（哈希稳定性、切片报告、pass@k 公式、kappa、CI、demo 可复现等 12 项），
纯 Python/NumPy、确定性、CPU（Central Processing Unit，中央处理器）上 <1 s。
`--demo` 用**合成**评测集跑完整审计并输出 JSON（顶层键：`eval_set`、`contamination`、`pass_at_k`、
`grader`、`seed_variance`、`summary`、`meta`），同时打印一页简报。

**真实使用时**：把合成输入换成真实数据，直接 import `eval_audit.py` 里的函数——
`fingerprint_items(items)`、`coverage_report(items, domains, min_items_per_domain)`、
`retention_report(old_items, new_items)`、`contamination_report(eval_items, train_documents, n)`、
`pass_at_k(n, c, k)` / `pass_at_k_report(suite, samples)`、`cohen_kappa(labels_a, labels_b)`、
`mean_ci_95(values)`、`welch_delta_ci(treatment, baseline)`。数据形状：
item 为 `{"id", "domain", "prompt", "answer", "version"}`；`samples` 为 `{item_id: [bool, ...]}`；
grader 标签为 0/1 列表；多种子指标为每 seed 一个数值。

## 清单（逐项勾选）

### A. 固定评测集与版本

- [ ] **A1 评测集冻结，内容寻址**：评测集一旦用于比较就不能暗中改动；用内容哈希
  （`fingerprint_items`：按 `id` 排序的规范化 JSON（JavaScript Object Notation，JavaScript 对象表示法）
  做 SHA-256（Secure Hash Algorithm 256-bit，安全哈希算法 256 位），`canonical_json` 保证键顺序/分隔符稳定）
  标记版本。重建同一评测集应得到同一指纹（demo：`rebuilt_fingerprint_matches=True`；
  v1 指纹 `818deae4fa40...`，改动后 v2 指纹 `30ee60c376c0...` 不同）。理由：没有指纹就无法证明
  “baseline 和 treatment 用的是同一张卷子”。
- [ ] **A2 任何改动都升版本并报告留存率**：改题（删/加/改）后生成新版本号，并用
  `retention_report` 报告 `retained/n_v1`、`removed_ids`、`added_ids`、`fingerprint_changed`；
  默认阈值 `min_retention=0.9`。理由：悄悄换题会让一切对比失效；留存率让换题透明化
  （demo v2：59/60 = 98.3%，删除 `dialogue-011`，新增 `dialogue-012`）。
- [ ] **A3 评测集只读**：脚本与测试不得写回评测集文件；评测集放在版本控制下，读入后先算指纹并写进报告。

### B. 切片（domain / document）

- [ ] **B1 声明切片并检查覆盖**：事先声明 domain 列表（模仿 C4（Colossal Clean Crawled Corpus，大型清洗网页语料）
  的约 100 个 domain 切片；本 demo 简化为 web/code/math/wiki/dialogue），用
  `coverage_report(items, declared_domains, min_items_per_domain)` 检查每个切片的最小样本数、
  缺失/过薄/未声明切片、`coverage_fraction` 与 `pass`。理由：只看总分会被头部切片掩盖（demo 中
  web 的 pass@1 0.617 vs math 0.342，总分 0.453）。
- [ ] **B2 总体与切片同时报告**：`pass_at_k_report` 同时给 `overall` 和 `by_domain` 的 pass@k
  （以及 `mean_success_rate`、`n_items`）；多种子差异也按切片报告（`seed_variance.by_domain`）。
  理由：改进可能只在部分切片成立，切片级 CI 能暴露“总体显著但某切片不显著”（demo 中 math 的
  delta +0.004，CI [−0.011, +0.019] 包含 0）。
- [ ] **B3 切片规模写清楚**：每切片 `min_items_per_domain` 决定统计功效；demo 是 12 题/切片（共 60），
  只适合演示报告结构，真实结论需要足够样本（切片太薄时 CI 必然很宽）。

### C. 污染（contamination）检查

- [ ] **C1 训练语料 vs 评测集 n-gram 重叠**：对训练文档与评测 item（prompt + answer）做小写化、
  `[a-z0-9_]+` 分词，取 n=4 的连续 n-gram（n 个相邻 token 的片段）集合求交；
  `contamination_report` 给出 `contaminated_items`、`contamination_rate`、`matched_ngram_fraction`、
  `flagged_ids`、逐条 `per_item` 命中片段（demo：2/60 = 3.3%，flagged `code-004`、`math-002`，
  n-gram 命中率 0.0179）。
- [ ] **C2 有命中就告警并排查**：`audit_demo` 在 `contaminated_items > 0` 时写入 `summary.warnings`；
  人工复核命中的 n-gram 是真实泄漏（评测题/答案进入训练语料）还是常见短语误报，真实泄漏必须去污染
  或换题并升版本。理由：污染会让分数虚高且不可复现。
- [ ] **C3 检查覆盖面**：n-gram 检查只抓逐字重叠；真实审计还应考虑子词/字节级 n-gram、近似去重
  （MinHash/SimHash 类）、多语言与编码变换、以及 benchmark 名称/题目模板匹配。demo 的 2 条命中是
  `make_train_documents(..., leak_ids=...)` 故意注入的泄漏，用来验证检查能抓到。

### D. pass@k 采样评测

- [ ] **D1 用无偏组合估计量**：每题采 n 个独立样本、其中 c 个通过，
  `pass@k = 1 − C(n−c, k) / C(n, k)`（Chen et al., 2021），`n−c < k` 时为 1；不直接用
  “1−(1−c/n)^k” 的 plug-in 近似（有偏）。实现：`pass_at_k(n, c, k)` 用 `math.comb` 精确计算。
  demo：n=10 样本/题，pass@1=0.453、pass@5=0.937、pass@10=1.000；按切片 pass@1：
  web 0.617、dialogue 0.492、wiki 0.458、code 0.358、math 0.342。
- [ ] **D2 约束检查**：`k ≤ n`、`n ≥ 1`、整数类型、`0 ≤ c ≤ n`；`pass_at_k_report` 在
  `n_samples < max(ks)` 时报错，避免悄悄算出无意义的值。
- [ ] **D3 采样协议固定**：温度/top-p/max_tokens、样本数 n、判定规则（单测/答案匹配/grader）写入报告；
  多次采样要真正独立（不同随机种子/采样种子），否则 pass@k 无偏性不成立。**pass@1 才是“一次通过率”，
  pass@k 随 k 单调增大是数学性质，不是模型变强**。

### E. 评分器（grader）与一致性

- [ ] **E1 评分标准先于打分**：先写 rubric（评分细则，判定为 0/1 的明确条件），再让两个 grader（或人 + 自动
  评分器）对同一批 item 独立打分。demo 中 A 是阈值 5/10 的确定性规则，B 引入哈希加盐翻转模拟噪声。
- [ ] **E2 报告一致率与随机一致修正**：`cohen_kappa(labels_a, labels_b)` 返回 `agreement`（观测
  一致率）、`expected_agreement`（按边际分布随机一致的概率）、`kappa = (p_o − p_e)/(1 − p_e)`。
  demo：A-vs-B agreement 0.933、kappa 0.865（好）；`audit_demo` 在 kappa < 0.6 时告警“检查 rubric”。
  理由：一致率高但边际分布极偏时 kappa 会低，必须同时看两者。
- [ ] **E3 重复标注检查稳定性**：同一 grader 对同一批 item 重复标注两次（demo：B-r1 vs B-r2，
  agreement 0.867、kappa 0.733），低于 0.9 触发告警（`rater noise is high`）。理由：区分
  “两个 grader 不同”与“同一 grader 自己就不稳定”，后者说明 rubric 模糊或采样噪声大。
- [ ] **E4 评分器本身要审计**：抽检 grader 的误判（假阳/假阴）；自动 grader 要固定版本与 prompt；
  人工标注要有仲裁规则。demo 的 0.933/0.867 是模拟噪声水平，**不是任何真实评分器的质量**。

### F. 多种子与置信区间（CI）

- [ ] **F1 多 seed 重跑，不只报单次**：同一配置换 ≥2（demo 用 5）个训练/数据顺序种子重跑，得到每个
  种子的指标向量；`mean_ci_95(values)` 给出 `mean`、样本标准差 `std`（ddof=1）、`se = std/√n`、
  `t_critical`（双侧 95%，自由度 n−1）与区间 `mean ± t·se`。demo：baseline 0.415 ± 0.010、
  treatment 0.454 ± 0.002。
- [ ] **F2 差异用 Welch 区间**：`welch_delta_ci(treatment, baseline)` 计算 delta = mean_t − mean_b，
  `se = sqrt(s_t²/n_t + s_b²/n_b)`，Welch–Satterthwaite 自由度
  `df = se⁴ / [(s_t²/n_t)²/(n_t−1) + (s_b²/n_b)²/(n_b−1)]`，区间 `delta ± t·se`；同时给出
  `excludes_zero`。demo：delta +0.040，95% CI [+0.030, +0.049]，不包含 0。
- [ ] **F3 切片级同样报告**：`seed_variance.by_domain` 对每个切片给 baseline/treatment/delta 的 CI；
  `summary.nonsignificant_domain_deltas` 列出 CI 包含 0 的切片（demo：`["math"]`）。理由：总体显著
  不等于每个切片都显著，避免把噪声切片当成收益宣传。
- [ ] **F4 小样本别装精确**：n=5 时 t 临界值 2.776（远大于 1.96）；`t_critical_95` 用表到 df=30，
  之后用 1.96 近似。CI 是“在假设下”的区间：种子间近似独立、指标均值近似正态；非正态或种子太少时
  把它当作粗略不确定性尺度，并如实写出 n_seeds。

### G. 报告差异与不确定性

- [ ] **G1 任何 delta 都带 CI**：报告 baseline、treatment、delta、CI、n_seeds、`excludes_zero`；
  不写“提升了 4 个点”而不给区间。demo 输出：`delta=+0.040 95% CI [+0.030, +0.049]`。
- [ ] **G2 区分显著与重要**：CI 排除 0 只说明“不太像纯噪声”，还要看效应大小是否有实际意义；
  多切片同时比较时要意识到多重比较（demo 5 个切片里 4 个显著，未做多重比较校正）。
- [ ] **G3 告警集中呈现**：`summary.warnings` 汇总污染、kappa、一致性、覆盖/留存、总体 CI 包含 0
  等问题（demo：2 条告警——污染 2 条、grader B 重复一致率 0.867 < 0.9），把“能发论文的干净结果”
  与“需要复查的结果”分开。
- [ ] **G4 JSON 落盘可复现**：`--out` 写 `indent=2, sort_keys=True` 的 JSON；`meta` 记录工具名、
  版本、`synthetic: true`、seed 与说明；同一 seed 重跑结果逐字节一致（`test_demo_deterministic_and_bounded`）。

### H. Holdout 纪律

- [ ] **H1 测试集只用于最终报告**：不拿评测集调超参/选 checkpoint/挑 prompt；模型选择用验证集，
  评测集只在最后跑一次（或明确记录跑了多少次、看了多少次结果）。
- [ ] **H2 不针对评测集调 prompt/rubric**：看到某题失败就改 grader 规则，等于把评测集变成训练集；
  如必须改，记录原因与次数，并把改动视为新版本（见 A2）。
- [ ] **H3 保留真正未见的 holdout（留出集）**：如条件允许，留一小份从未用过的 holdout 做一次性确认；
  报告时说明哪些数据参与了开发决策。
- [ ] **H4 版本与种子可追溯**：报告里写评测集指纹、checkpoint 的 step/hash、评测代码与参数；
  否则“同一配置换种子”的数字无法对齐。

### I. 复现与环境

- [ ] **I1 逻辑自检**：`python eval_audit.py --check` 12/12 PASS（指纹稳定/敏感、切片与 pass@k 报告、
  覆盖/留存、n-gram 污染、pass@k 已知值与无偏恒等式、kappa、grader 一致性、均值 CI、Welch delta CI、
  demo 确定性与有界性）。
- [ ] **I2 运行成本**：纯 Python/NumPy、无网络、无 GPU（Graphics Processing Unit，图形处理器）；demo 实测约 0.35 s，`--check` 约 0.3 s；
  适合在每次评测跑完后作为固定步骤。
- [ ] **I3 与 checkpoint 分析衔接**：Month 11 的 `analyze.py` 回答“训练曲线何时转折/能力如何增长”，
  本清单回答“评测数字本身可不可信”；两者一起构成对 checkpoint 结论的审计。

## Demo 指标速览（seed=0，合成数据）

| 项 | 数值 |
| --- | --- |
| 评测集 | v1 60 题（5 切片 × 12），指纹 `818deae4fa40...`，重建匹配 True，v2 指纹 `30ee60c376c0...` |
| 覆盖 | 100% 声明切片，每切片 12 题 |
| 留存 v1→v2 | 59/60（98.3%），删 `dialogue-011`，加 `dialogue-012` |
| 污染 | 2/60（3.3%），n=4 词 n-gram，flagged `code-004`, `math-002`，n-gram 命中率 0.0179 |
| pass@k（n=10） | pass@1 0.453，pass@5 0.937，pass@10 1.000 |
| pass@1 按切片 | web 0.617，dialogue 0.492，wiki 0.458，code 0.358，math 0.342 |
| grader | A vs B agreement 0.933 / kappa 0.865；B 重复 agreement 0.867 / kappa 0.733 |
| 多种子（n=5） | baseline 0.415 ± 0.010，treatment 0.454 ± 0.002，delta +0.040 CI [+0.030, +0.049]（排除 0） |
| 切片 delta（95% CI） | web +0.037[+0.026,+0.048]*；code +0.052[+0.033,+0.072]*；math +0.004[−0.011,+0.019]；wiki +0.029[+0.009,+0.049]*；dialogue +0.015[+0.002,+0.028]*（* = 排除 0） |
| 告警 | 2：污染 2 条；grader B 重复一致率 <0.9 |

## 诚实的边界（必须写进报告）

- **全部 demo 数据都是合成的**：`simulate_samples`、`simulate_grader_labels`、`seed_variance_report`
  用固定参数的正态/伯努利抽样；上面的数字只证明审计流程能跑通、能产出结构化报告，**不能作为任何
  真实模型能力的证据**。真实审计要换成真实评测题、真实训练语料、真实 grader 标签与真实多种子运行。
- **12 项 `--check` 只验证实现逻辑**（哈希性质、已知值、公式恒等式、确定性），不验证评测集本身
  是否好、是否公平、是否覆盖你关心的能力。
- **污染检查是词级精确 n-gram 匹配**：抓不到改写、翻译、编码变换、跨语言、子词边界泄漏，也会对常见
  短语误报；n=4 是经验折中，真实审计建议多 n 值（如 8/13-gram 子串、子词 n-gram）叠加近似去重。
- **pass@k 依赖采样独立且同分布**：温度过高/过低、样本不独立、grader 误判都会破坏无偏性；
  n 必须 ≥ k，且 n 越大估计越稳。
- **kappa 只衡量两个评分者的一致性**：不衡量评分是否正确；二元标签会损失信息；重复标注只模拟了
  一个评分器的噪声（通过哈希加盐翻转）。
- **t 区间依赖近似正态与独立种子**：n_seeds=5 时 t 临界值 2.776，区间较宽；同一种子下的多个指标
  相关，不能当独立证据叠加；Welch 只处理方差不齐，不处理非正态；df>30 用 1.96 是近似。
- **`eval_audit.py` 不是评测框架**：它不调用模型、不跑推理、不存结果数据库；它只是审计函数库 +
  合成 demo + 自检，真实使用时需要自己接数据管线。
- 与 `selfcheck.py`（4/4 PASS）互不依赖：`selfcheck.py` 检查 `analyze.py` 的曲线分析逻辑，
  `eval_audit.py --check` 检查评测审计逻辑；两者都不改变 `artifacts/checkpoints_demo.csv`
  （CSV，Comma-Separated Values，逗号分隔值）。

# 冲突登记 · 1/3

## 冲突登记

[该记录历史版本](../shared/SOURCES.md#s084)

> **2026-11-15 最新修订：** 历史矛盾/反例原文和适用边界继续保留；新增C052–C057承接11/09–11/11的跨报告差异。当前总体结论见[Global Summary](../shared/SOURCES.md#s085)、[Evidence Ledger](../shared/SOURCES.md#s086)。不要将矛盾登记解释为所有相关研究方向已被否定。

> **2026-10-26 增量入口：** C001–C034是截至10-18的历史矛盾；新补C035–C042。各组须区分**同一估计对象真正矛盾**与**不同数据人口、训练目标、测试角色、比较臂或时钟的表面冲突**，并以 [当前跨轮综合](../shared/SOURCES.md#s087) 核对。不能为追求一致而覆盖原始负结果。



> **2026-10-18：** C001–C023 保留 10-09 历史冲突/反例；本文件新加 C024–C034。区分 **真正相同实验定义的数值冲突** 与 **协议/人口/时钟/选点/统计门不同产生的表面冲突**；同分支后续最终状态覆盖早期进度快照。入口：[跨分支整合](../shared/SOURCES.md#s088)。


记录跨报告中的方向差异、后期修正或口径不一致。只有同一条件、同一指标、同一 checkpoint 才构成直接矛盾；不同阶段的结果大多是范围边界，不应强行合并。状态截至 2026-10-09。

#### C001 — comp1 的大幅历史收益 vs S0 匹配 uniform EMA

- **Evidence A:** P0-5/P6 在旧配置中观察到 comp1 正收益，见 E005。
- **Evidence B:** S0 comp1−selected uniform EMA macro AUC −0.003033 ± 0.000815，4/4 seed 均由 uniform EMA 胜出，见 E008。
- **Difference in setting:** 旧 P0/P6 与 S0 的 objective、exposure、训练流程和 control selection 不完全相同；S0 的 uniform EMA 是新匹配控制。
- **Can the contradiction currently be explained?** Partially。
- **Current interpretation:** 旧性能观察保留；comp1 的域条件化机制特异性被 S0 限定。不得把旧的 comp1-vs-baseline 数字与 S0 当作同一配对效应。

#### C002 — comp1 residual 曾被解释为小域机制 vs S0 未支持域条件化独特性

- **Evidence A:** P0-5 Sample+comp1 residual +0.005407 ± 0.000620，曾被解释为小域残余收益。
- **Evidence B:** S0 uniform EMA 在汇总 rotation 后优于 comp1；P1 SNR 也未显示稳定小域低 SNR，见 E001/E005/E008。
- **Difference in setting:** P0-5 是 comp1 × objective factorial；S0 针对 momentum identity 作匹配控制。
- **Can the contradiction currently be explained?** Partially。
- **Current interpretation:** Residual 现象不是同义于 domain-conditioned momentum 机制；统一平滑、选点与训练设置是竞争解释。

#### C003 — 大域角色退化 vs “domain size 是主因”

- **Evidence A:** P0 fixed-N role-rotation 报告中 L-role 有负 transfer，见 E003。
- **Evidence B:** S2/S4/S5/S6 结果受 objective、domain/task identity 和 checkpoint 影响；size 未被独立操纵，MovieLens d1 才是最小域，见 E010/E014/E020。
- **Difference in setting:** 早期 role rotation 改变域样本结构；后期 KuaiRand natural 与固定 target 没有 size intervention。
- **Can the contradiction currently be explained?** Partially。
- **Current interpretation:** 大域角色相关性存在于早期 fixed-N 条件；size-only 解释仍未识别。

#### C004 — Equal 下 selected loss vs Sample 下未见稳定 practical NT

- **Evidence A:** S2 Equal 在特定 Large cells（尤其 KuaiRand tab1）出现稳定 selected loss。
- **Evidence B:** Sample−SD 在 S2 为 0/24 practical losses，S1 为 0/72 stable practical NT，见 E009/E010。
- **Difference in setting:** objective、reference、target cell、dataset 与 checkpoint 口径不同。
- **Can the contradiction currently be explained?** Yes, by the objective and scope differences supported by the designs; no single mechanism is identified。
- **Current interpretation:** 不把 Equal 结果外推到 Sample，也不把 Sample 结果用于否认 Equal 下的局部 loss。

#### C005 — S3 的 Sample access 差异接近零 vs Equal 下强 rescue

- **Evidence A:** KuaiRand Equal target-only−FULL 为 +0.038876/+0.039576，4/4。
- **Evidence B:** 同一 S3 配对结构下 Sample access contrast 约 +0.0003/+0.0001。
- **Difference in setting:** Objective 不同；Equal/Sample 有效域权重不同。
- **Can the contradiction currently be explained?** Partially; objective dependence is directly observed, mediator is not fully identified。
- **Current interpretation:** Shared-access effect is objective contingent in the measured configuration; Equal mechanism must not be assumed under Sample。

#### C006 — T rescue vs norm-matched N/U no rescue

- **Evidence A:** S3/S4 T−F target AUC 约 +0.039、4/4 同向。
- **Evidence B:** S4 N−F 与 U−F 未复现正向 practical rescue，见 E013。
- **Difference in setting:** Same Equal target setting; control arms match different magnitude summaries while current-gradient composition/history remain different。
- **Can the contradiction currently be explained?** Yes, in the limited sense that the matched magnitude controls do not reproduce T; the remaining mechanism was later narrowed by S5。
- **Current interpretation:** raw-gradient norm and applied-step norm alone are insufficient explanations.

#### C007 — S5 KuaiRand DH≈F vs S5-ML MovieLens DH has a nonzero contribution

- **Evidence A:** S5 KuaiRand Equal d1 DH−F about +0.0009/+0.0008; HT follows T.
- **Evidence B:** S5-ML MovieLens Equal d2 DH−F selected +0.005859/+0.003583, with late common gains larger,见 E015/E017。
- **Difference in setting:** Dataset/domain composition, target physical domain, imbalance severity, task structure, and training-stage behavior differ。
- **Can the contradiction currently be explained?** Partially; these setting changes are documented, but the causal moderator is not isolated。
- **Current interpretation:** S5 history-dominant pattern only partially generalizes; DH≈F is not universal。

#### C008 — S6 Phase A STOP vs Phase B MovieLens late DH target gains

- **Evidence A:** S6 Phase A Sample F/T selected target effects are below +0.003 in both datasets,见 E018。
- **Evidence B:** S6 Phase B MovieLens DH−F target AUC at common e49 is about +0.0105/+0.0081; KuaiRand lacks the same late pattern,见 E020。
- **Difference in setting:** Phase A is F/T target-only contrast at selected/common endpoints; Phase B adds history/current policies and late checkpoints。
- **Can the contradiction currently be explained?** Yes as endpoint and arm differences; the late MovieLens effect does not overturn the Phase A selected gate。
- **Current interpretation:** Phase A STOP remains valid; Phase B provides a stage-specific optimizer-policy observation, not a practical selected rescue。

#### C009 — MovieLens final macro gain vs target-domain AUC/LogLoss and F overfit

- **Evidence A:** S6 final T−F six-cell macro AUC is positive in MovieLens.
- **Evidence B:** Target-domain selected T−F is below practical threshold; F target AUC and LogLoss deteriorate severely late,见 E018/E020。
- **Difference in setting:** Macro combines target and non-target; final/common checkpoints are far beyond F validation-selected epoch。
- **Can the contradiction currently be explained?** Yes, metric composition and checkpoint stage explain why aggregate and target outcomes differ descriptively。
- **Current interpretation:** Final macro gain is not target rescue and not a normal selected-model improvement。

#### C010 — S6 DH trajectory reanalysis reports long non-target runs vs S8 no better selected best

- **Evidence A:** S6 reanalysis finds MovieLens K=5 common checkpoints with non-target gain over threshold; selected non-target mean near zero,见 E022。
- **Evidence B:** S8 full-state best endpoint shows all MovieLens continuation bests below original F best, with selected-anchor contrast near zero,见 E026/E027。
- **Difference in setting:** S6 compares fixed checkpoints across full training; S8 continues from anchors and compares best continuation against frozen original selected best。
- **Can the contradiction currently be explained?** Yes; later S8 is the discriminating performance endpoint and does not erase the earlier fixed-epoch values。
- **Current interpretation:** The old trajectory effect is narrowed to late overfit rescue / “less deterioration,” not improvement of the model chosen by the normal protocol。

#### C011 — MovieLens negative U_k tracks decline vs KuaiRand negative U_k without decline

- **Evidence A:** S7-A MovieLens U_k becomes negative as target validation AUC declines.
- **Evidence B:** KuaiRand has negative target U_k snapshots while target AUC continues to rise,见 E024。
- **Difference in setting:** Dataset, overfitting regime, gradient norm evolution, and trajectory differ。
- **Can the contradiction currently be explained?** Partially; it disproves sufficiency but does not fully explain the dataset interaction。
- **Current interpretation:** Negative U_k is conditionally associated with performance in late MovieLens and is not a universal cause marker。

#### C012 — S7-A late gradient structure vs S7-B same-θ validation response

- **Evidence A:** S7-A reports late MovieLens harmful utility structure aligned with overfit degradation.
- **Evidence B:** S7-B changes that gradient utility at the same θ, but target AUC/BCE does not improve within the short window,见 E024/E025。
  - **Traceability correction (2026-10-09):** S7-B report overstated MovieLens anchor39 step5 AUC seed consistency as 4/4 negative. The raw CSV gives mean −0.001226, 3/4 negative, and seed2025 +0.002359; LogLoss mean is +0.011130, 3/4 worse. The no-stable-improvement conclusion remains, but the report and E025/SF008 have been corrected and evidence strength is limited accordingly.
- **Difference in setting:** S7-A is an observational 4-batch gradient probe across training; S7-B is a brief single-actual-batch intervention with a declared private fresh-Adam approximation。
- **Can the contradiction currently be explained?** Partially; different estimands and horizon matter, but the failed validation GO condition directly weakens the proposed mechanism chain。
- **Current interpretation:** Gradient metrics respond to intervention; their immediate correction is not shown to improve validation。

#### C013 — S7-B approximate private optimizer state vs S8 complete full-state continuation

- **Evidence A:** S7-B resets private parameters to fresh-Adam after step0 and flags an approximation。
- **Evidence B:** S8 restores full optimizer state including private m/v, with same-state, replay, and validation checks passing。
- **Difference in setting:** S8 adds complete state restoration, longer continuation, and comparison to original best。
- **Can the contradiction currently be explained?** Yes; S8 is the stronger later test for long-horizon performance claims, while S7-B remains a short-window gradient diagnostic。
- **Current interpretation:** S7-B limitations cannot be generalized to the S8 full-state result; S8 still finds no selected/best performance improvement。


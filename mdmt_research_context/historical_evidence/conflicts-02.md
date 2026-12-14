# 冲突登记 · 2/3

#### C014 — S6 Phase B structural run success vs KuaiRand M1 gate failure

- **Evidence A:** Runner reported 16/16 Phase B runs structurally completed; code/update/pairing audit passed。
- **Evidence B:** Independent review found KuaiRand M1 m-conjunction passes 4/8 only; MovieLens passes 8/8,见 EXP028 source review。
- **Difference in setting:** Structural validity and mechanism-identification validity are distinct gates。
- **Can the contradiction currently be explained?** Yes.
- **Current interpretation:** Describe execution as valid and KuaiRand M1 as failed; do not say every scientific identification check passed。

#### C015 — S6 old “MovieLens d0 smallest” description vs domain counts

- **Evidence A:** Some earlier Phase A narrative called d0 the smallest-domain casualty。
- **Evidence B:** S6 full analysis checks train counts: d2=150,000, d0=34,500, d1=3,000; therefore d1 is smallest, d0 is middle。
- **Difference in setting:** Earlier text used a mistaken role label; the later analysis reconciles it against the configured counts。
- **Can the contradiction currently be explained?** Yes; this is a factual labeling error, not a new effect。
- **Current interpretation:** Current database uses d1 as MovieLens minimum and d0 as middle; old label is not reused。

#### C016 — exp_sn Phase B “not triggered” vs later completed extension

- **Evidence A:** `exp_sn.md` (dated 2026-10-06) says S6 Phase B had not triggered after both Phase A STOP gates。
- **Evidence B:** `stage_S6_phaseB_extension_scope.md`, run report, audit review, and final `stage_S6_analysis.md` document 16 new Phase B runs and analysis completed by 2026-10-08。
- **Difference in setting:** These are dated snapshots; the later extension followed Phase A STOP and was explicitly requested as a diagnostic continuation。
- **Can the contradiction currently be explained?** Yes temporally; the earlier statement was true at its date but is stale as current state。
- **Current interpretation:** Keep the Phase A STOP result; update the overall S6 record to include the later non-confirmatory diagnostic extension。

#### C017 — S8 late macro rescue vs “best performance improvement”

- **Evidence A:** MovieLens late DH−F macro final-step is +0.010732 (4/4), with middle/late gains。
- **Evidence B:** About 89% of final macro mean is carried by seeds 2024/2025; target best gain is +0.000441; no continuation best beats the frozen original F best,见 E027。
- **Difference in setting:** Macro/final-step vs target-domain/best endpoint; late anchor is severely overfit。
- **Can the contradiction currently be explained?** Yes; endpoint and seed distribution resolve the apparent conflict。
- **Current interpretation:** “Partial late-anchor rescue” is the narrow allowed statement; “better selected model” is contradicted。

#### C018 — S5-ML absent from exp_sn summary

- **Evidence A:** `exp_sn.md` summarizes S0–S6 and S6ML, but has no S5ML section or occurrence。
- **Evidence B:** `stage_S5ML_analysis.md` records a separate 16-run MovieLens Equal extension with partial Pattern A replication。
- **Difference in setting:** S5ML is a separate dataset extension, not the S6ML Sample Phase A included in exp_sn。
- **Can the contradiction currently be explained?** No conflict in results; this is a coverage omission in the prior summary。
- **Current interpretation:** S5ML is added as EXP026 and E017; do not mistake S6ML for S5ML。

#### C019 — exp_sn “Sample history effect disappears” vs later Sample late-stage evidence

- **Evidence A:** exp_sn concludes that after switching Equal→Sample, history effect disappears below practical threshold, based on Phase A selected gates。
- **Evidence B:** S6 Phase B finds MovieLens late DH effects; S8 finds late macro rescue but no selected/best improvement。
- **Difference in setting:** The older wording generalizes Phase A selected target gate to all checkpoints and all history/current effects。
- **Can the contradiction currently be explained?** Yes by narrowing the estimand; the broad wording is overextended.
- **Current interpretation:** Phase A establishes no practical selected target rescue; it does not establish zero late optimizer-policy effects。

**S6-R2 update:** The later KuaiRand R0-selected test ΔN is +0.0068 (4/4 positive) while target ΔT is −0.0004 (E028–E030). Phase A's no-practical-selected-target result remains valid, but it does not establish zero effects on every metric or evaluation layer; this later result is test-side and is not validation-visible.

#### C020 — exp_sn coverage end date vs later S6-R2/S7/S8 reports

- **Evidence A:** exp_sn summarizes through S6 and is dated 2026-10-06。
- **Evidence B:** S6-R2, S7, S7B, S8 analyses and S8 review are dated after the exp_sn cutoff and are absent from the file。
- **Difference in setting:** Later reports did not exist at the earlier summary cutoff。
- **Can the contradiction currently be explained?** Yes temporally; no claim of error at the earlier cutoff。
- **Current interpretation:** New global outputs include those later evidence and superseding conclusions; exp_sn remains the historical snapshot.

#### C021 — S6-R2 KuaiRand selected-checkpoint validation gap vs test gain

- **Evidence A:** At the same R0-selected checkpoint pairs, validation ΔN is −0.0039 (1/4 positive) and validation ΔM is −0.0027。
- **Evidence B:** On test at those same checkpoints, ΔN is +0.0068 (4/4 positive) and ΔM is +0.0044; target ΔT is −0.0004 (E028/E029)。
- **Difference in setting:** Same dataset, objective, seed pairs, and selected checkpoints; the evaluation layer differs。
- **Can the contradiction currently be explained?** No; the direction reversal is observed, but its source is unresolved。
- **Current interpretation:** The DH test-side result is not a validation-visible selected improvement; do not collapse validation and test into one performance claim。

#### C022 — S6-R2 KuaiRand selected test gain vs MovieLens negative control

- **Evidence A:** KuaiRand R0-selected test ΔN = +0.0068 and ΔM = +0.0044; A-grid R1/R3/R4 test ΔN means are positive (E028)。
- **Evidence B:** MovieLens R0-selected test ΔN is approximately zero, and available alternative-rule results do not show stable non-target gain; MovieLens canonical selected epochs are 7–13 (E030)。
- **Difference in setting:** Dataset, target domain, selected epoch range, and late-training trajectory differ, even though both use Sample/M3OE F vs DH source checkpoints。
- **Can the contradiction currently be explained?** Partially as a dataset/stage boundary; the moderator is not identified。
- **Current interpretation:** S6-R2's selected test gain is KuaiRand-specific in the tested matrix; the MovieLens null cannot be used to erase it, nor can the KuaiRand result be generalized to MovieLens。

#### C023 — Intact DH selected solution gain vs cross-partition hybrid collapse

- **Evidence A:** Intact DH has KuaiRand R0-selected test non-target gain relative to F (E028)。
- **Evidence B:** Under the manifest-based Part D swap, C/D hybrids fall to test macro ranges 0.545–0.584 / 0.520–0.579; F_hybrid remains within about 0.00011 macro of F_full (E032)。
- **Difference in setting:** Complete trained solutions are compared with evaluation-only hybrids assembled from partitions across distinct solutions; seed2025 has a near-zero DH−F denominator for retention ratios。
- **Can the contradiction currently be explained?** Partially; cross-partition co-adaptation is consistent with the collapse, but does not identify the source of the intact DH gain。
- **Current interpretation:** The tested swaps show non-composability under this partition definition, not that DH's test-side effect is absent or localized to one component。


---

#### 2026-10-18 跨分支补充的冲突、修订与处理结果

#### C024 — Stage2+ “0正式训练” vs 同分支 Stage2D “16/16完成”

- **Evidence A:** [10-16 early execution](https://github.com/Caelestis1903/My-Research-Project/blob/codex/execute-2026-10-16/research_plans/2026-10-16/execution_20261016/execution_report.md) 在阶段审计时写0新训练、四臂阻塞。
- **Evidence B:** [10-16 later Stage2D final](../shared/SOURCES.md#s089) 明确16/16、四seed×四臂、数值核验成功。
- **Classification / Current status:** **RESOLVED / TEMPORAL SNAPSHOT SUPERSEDED**。较晚最终执行优先；早期“NO训练”仅属快照，不能用于新综合报告的阶段完成数。历史 S5/C×A 等未触发范围保持不变。

#### C025 — 旧 S6-R2 KR selected test DH非目标阳性 vs 10-15 B1重建接近零

- **A/B:** 旧R0 +0.006757、4/4正；新重建 R0 +0.000579、2/4正，R1/R4 +0.011584、4/4正且LL代价。
- **Classification / Current status:** **OBSERVATIONAL DIFFERENCE / MECHANISM UNRESOLVED**，并非同init、同历史完整state、同谱系的成对重放；B1文件身份明确 RECONSTRUCTION_NOT_HISTORICAL_EXACT。保留原历史观察但不据此开发部署策略（E028–E029、E033）。

#### C026 — Stage2D fixed-J同q显著负向 vs v2 Adam selected 区间跨0

- **A/B:** Stage2D SB−SN validation宏−0.010406，四seed负；v2−0.005556，3/4负且CI跨0。
- **Difference:** Stage2D **learned fusion、双Adam**；v2 **固定fusion、单optimizer**，后者还改变源码底座/SGD校准。
- **Classification:** **PROTOCOL BOUNDARY / NOT A DIRECT CONTRADICTION**。不能将两效应做“同设置复现实验成功/失败”的配对差；E035–E036。

#### C027 — “Adam是必要条件” vs 无动量SGD也出现采样损伤

- **A/B:** 局部旧S5/Equal Adam历史carrier有作用；v2固定fusion/SGD SB−SN −0.002104（4/4负）；v3 fixedSGD早期也可四负。
- **Current interpretation:** **通用必要性 FALSIFIED**，但S5原命题是Equal/特定target的完整history source局部效应而非“所有现象要Adam”；不是同一量词。m/v分量、长期纯中介继续未识别；E015、E036–E038。

#### C028 — v3多家族四seed负向 vs N17 KR八seed选点主Holm不通过

- **A/B:** v3 calibratedAdam test selected −0.008698（四负）等；N17 common LR KR Adam −0.005203（7/8负）、t95跨0、Holm p=.171875，SGD +0.000837、Holm p=.6953125。
- **Difference:** optimizer LR/selection预算、独立seed数、确认性家族与模型/人口细项不同。v3四seed同号的双侧随机化最小p=.125，不能硬标p<.05。
- **Classification:** **EVIDENCE STRENGTH REVISED**：条件效应保留，**N17主selected未确认**；不是证明所有q效果为零。E037、E039。

#### C029 — N17 ML own-LR E100大幅正向 vs own selected负向

- **A/B:** 同 ML固定subset 8seed own对照：E100 SB−SN +0.021145、8正；各自验证选点 selected −0.010875、8负。
- **Difference:** 固定终轮vs各自validation选轮；own定义 SN lr=.001、SB lr=.0003，q与LR同时变化。
- **Classification:** **BUDGET × SELECTION × LR ESTIMAND BOUNDARY**，不是两份训练报告互相矛盾；E100 cell非劣置信下界不达−.003，不能升格成安全方法。

#### C030 — 同一组模型的宏AUC损伤 vs 按训练/测试人口加权AUC获益

- **A/B:** 历史calAdam E50同预测macro −.009074、train-p +.001016、test-p +.003108；新 ML own macro −.010875、train-p +.000744、test-p −.013586。
- **Classification:** **RESOLVED MATHEMATICAL AGGREGATION DIFFERENCE**。cell macro与cell加权的定义不同，且均不是pooled AUC；不能以切换指标冒充目标上的稳健性能；E040。


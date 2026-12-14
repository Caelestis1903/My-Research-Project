# 证据记录 E001–E078 · 3/9

#### E015 — S5 Equal KuaiRand d1 rescue follows persistent Adam history

- **Observation:** T−F selected d1 AUC +0.041426/+0.042254（4/4）；HT−F +0.041085/+0.040528（4/4，约恢复 96–99%）；DH−F +0.000875/+0.000821（约 2%）。S5 moment gate 为 15/16；seed 2024/epoch1/m/HT 有限定。
- **Source Experiments:** EXP025。
- **Source Reports:** [`stage_S5_analysis.md`](../shared/SOURCES.md#s022)、[`stage_S5_review.md`](https://github.com/Caelestis1903/My-Research-Project/blob/9df48737dd6693f892b85db2344cdee76fb05d6f/experiments/reports/stage_S5_review.md)、[`exp_sn.md`](../shared/SOURCES.md#s017)。
- **Dataset / Objective / Model:** KuaiRand-Pure natural；Equal；M3OE；target d1/tab1。
- **Seeds:** 2022–2025（4）。
- **Effect Direction / Magnitude:** HT follows T; DH remains close to F on target selected.
- **Robustness / Scope:** Strong within the tested Equal / d1 / M3OE configuration; keep moment-gate exception visible。
- **Current Status:** CONFIGURATION_SPECIFIC。
- **Current Interpretation:** 在该条件下，d1 rescue 跟随完整 persistent history carrier；不识别 m、v 或 bias-correction 的单独作用。
- **Alternative Explanations:** Objective、parameter trajectory、moment component、checkpoint rules、seed 2024 deviation。
- **Evidence Strength:** STRONG。

#### E016 — S5 Equal 的 d0 history×current interaction 与 d2 late gains 有 seed/stage dependence

- **Observation:** KuaiRand d0 T−F selected 为 −0.027338/−0.037392（0/4 正）；HT−F 均值较小但 seed 2024 仍明显为负，final HT−F 转为 +0.017840/+0.023840（4/4）。d2 HT−F selected/final 分别增加，final 4/4 正。
- **Source Experiments:** EXP025。
- **Source Reports:** [`stage_S5_analysis.md`](../shared/SOURCES.md#s022)、[`exp_sn.md`](../shared/SOURCES.md#s017)。
- **Dataset / Objective / Model:** KuaiRand natural；Equal；M3OE。
- **Seeds:** 4。
- **Effect Direction / Magnitude:** Mixed by domain and checkpoint; HT mitigates selected d0 cost on average; late d2 benefit。
- **Robustness / Scope:** Medium; the seed 2024 exception and selected/final reversal matter。
- **Current Status:** CONFIGURATION_SPECIFIC。
- **Current Interpretation:** history×current interaction is a viable description for the tested trajectory, not a general safety or size law。
- **Alternative Explanations:** seed variance、checkpoint timing、domain/task identity、objective、optimization trajectory。
- **Evidence Strength:** MEDIUM。

#### E017 — S5-ML Equal target rescue partially replicates S5, while DH is not zero

- **Observation:** MovieLens d2 target T−F selected +0.019408/+0.014270（4/4）；HT−F +0.018114/+0.014149（4/4）；DH−F +0.005859/+0.003583（2–3/4）。晚期 DH−F final/common target AUC 约 +0.0098/+0.0103（4/4），而 T rescue 衰减。
- **Source Experiments:** EXP026。
- **Source Reports:** [`stage_S5ML_analysis.md`](../shared/SOURCES.md#s023)。
- **Dataset / Objective / Model:** MovieLens d2_large；Equal；M3OE。
- **Seeds:** 4；16 canonical runs；moment gate 8/8。
- **Effect Direction / Magnitude:** Selected F→T rescue replicated; HT≈T holds; DH≈F does not fully hold and is checkpoint dependent。
- **Robustness / Scope:** Medium; mechanism factorization differs from KuaiRand and late MovieLens is overfit。
- **Current Status:** DATASET_SPECIFIC。
- **Current Interpretation:** history-dominant HT half replicates; the complete “current effect is zero under FULL history” pattern does not generalize to this dataset.
- **Alternative Explanations:** imbalance severity、task structure、late overfitting、checkpoint timing、domain identity。
- **Evidence Strength:** MEDIUM。

#### E018 — S6 Phase A Sample F/T 未达到两个预注册 target practical gates

- **Observation:** KuaiRand d1 selected T−F −0.000657/−0.000790（仅 1/4 正）；MovieLens d2 +0.001899/+0.002555（2/4 正）；四项均低于 +0.003。共同训练阶段也未出现稳定 target rescue。Sample T 对 selected non-target cells 有损伤。
- **Source Experiments:** EXP027。
- **Source Reports:** [`stage_S6_phaseA_analysis.md`](../shared/SOURCES.md#s024)、[`stage_S6_phaseA_final_analysis_20260929.md`](../shared/SOURCES.md#s025)、[`exp_sn.md`](../shared/SOURCES.md#s017)。
- **Dataset / Objective / Model:** KuaiRand natural、MovieLens d2_large；Sample；M3OE。
- **Seeds:** 每数据集 4；共 16 新 runs。
- **Effect Direction / Magnitude:** KR small negative; ML small positive; neither meets the practical gate。
- **Robustness / Scope:** Strong for the preregistered Phase A STOP decision; does not establish an exact zero effect。
- **Current Status:** SUPPORTED。
- **Current Interpretation:** S5 Equal 的 target rescue 不能外推为 Sample objective 下同样大小的 selected rescue。
- **Alternative Explanations:** Seed variance、objective coefficient、target identity、sample split、checkpoint selection。
- **Evidence Strength:** STRONG。

#### E019 — S6 Phase B Sample selected target 仍无 practical rescue；KuaiRand M1 未通过

- **Observation:** 四臂 selected target T−F、HT−F、DH−F means 在两数据集均未达到 +0.003；KuaiRand HT selected LogLoss 对 target 4/4 改善但 AUC 无 practical mean rescue。KuaiRand early m conjunction 仅 4/8 通过、v 8/8；MovieLens m/v 均 8/8。代码/执行及配置一致性审查通过，但 KuaiRand 完整 M1 identification gate 为 FAIL。
- **Source Experiments:** EXP028。
- **Source Reports:** [`stage_S6_analysis.md`](../shared/SOURCES.md#s026)、[`stage_S6_phaseB_audit_review.md`](../shared/SOURCES.md#s028)、[`stage_S6_phaseB_run_report.md`](../shared/SOURCES.md#s027)。
- **Dataset / Objective / Model:** KuaiRand natural、MovieLens d2_large；Sample；M3OE。
- **Seeds:** 4 per dataset; 16 new HT/DH runs plus Phase A F/T anchors。
- **Effect Direction / Magnitude:** Selected target mixed and below threshold; metric-specific effects remain。
- **Robustness / Scope:** Medium; KuaiRand optimizer-history interpretation is limited by M1 failure; do not treat structural validity as all gates passed。
- **Current Status:** CONFIGURATION_SPECIFIC。
- **Current Interpretation:** Sample 下 selected target practical gate 继续为 STOP；完整的 history/current mechanism 在 KuaiRand 不能作无条件 identification claim。
- **Alternative Explanations:** Arm-specific parameter paths、effective weight decay、seed variance、AUC/LogLoss difference、checkpoint selection。
- **Evidence Strength:** MEDIUM。

#### E020 — S6 Sample MovieLens late DH target gain accompanies severe F deterioration

- **Observation:** MovieLens d2 target DH−F at common epoch39/49 approximately +0.003138/+0.010500 (task0) and +0.008317/+0.008107 (task1); final target LogLoss differences −0.073890/−0.045756 (4/4). Meanwhile F target AUC falls from selected .721797/.739511 to final .693747/.710896, and its LogLoss rises substantially. KuaiRand does not show the same late target rescue.
- **Source Experiments:** EXP028; S6 DH trajectory reanalyses reuse this matrix.
- **Source Reports:** [`stage_S6_analysis.md`](../shared/SOURCES.md#s026)、[`stage_S6_ML_DH_trajectory_reanalysis.md`](../shared/SOURCES.md#s092)、[`stage_S6_KR_DH_trajectory_reanalysis.md`](../shared/SOURCES.md#s093)。
- **Dataset / Objective / Model:** MovieLens d2_large and KuaiRand d1; Sample; M3OE。
- **Seeds:** 4 per dataset。
- **Effect Direction / Magnitude:** MovieLens late DH target metric positive; selected target rescue null; KuaiRand late target pattern absent。
- **Robustness / Scope:** Medium; fixed late checkpoints, dataset specific, and F is severely overtrained at MovieLens late epochs。
- **Current Status:** DATASET_SPECIFIC。
- **Current Interpretation:** This is evidence of a late-stage trajectory effect under the tested protocol; it is not evidence that a method improves the normally selected model.
- **Alternative Explanations:** Ordinary overfitting/overtraining、checkpoint timing、history/current policy、metric/target mismatch。
- **Evidence Strength:** MEDIUM。


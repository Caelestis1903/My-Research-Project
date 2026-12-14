# 证据记录 E001–E078 · 4/9

#### E021 — Equal/Sample history effects are objective dependent, but “Sample removes every optimizer effect” is too broad

- **Observation:** Equal target T−F selected: KuaiRand +0.041426/+0.042254; MovieLens +0.019408/+0.014270. Under Sample, Phase A T−F is near zero or below threshold in both datasets. Phase B later shows MovieLens common-late DH−F target gains, while selected Sample target contrasts remain below threshold.
- **Source Experiments:** EXP025–EXP028。
- **Source Reports:** [`stage_S5_analysis.md`](../shared/SOURCES.md#s022)、[`stage_S5ML_analysis.md`](../shared/SOURCES.md#s023)、[`stage_S6_analysis.md`](../shared/SOURCES.md#s026)、[`exp_sn.md`](../shared/SOURCES.md#s017)。
- **Dataset / Objective / Model:** KuaiRand and MovieLens; Equal vs Sample; M3OE。
- **Seeds:** 4 per dataset/stage。
- **Effect Direction / Magnitude:** Equal selected rescue is large; Sample selected rescue is below practical gate; late MovieLens Sample DH pattern remains metric/stage specific。
- **Robustness / Scope:** Medium; matched objectives and dataset targets differ; S6 M1 limitation applies to KuaiRand Phase B。
- **Current Status:** SUPERSEDED（for the broad claim that all optimizer/history effects disappear under Sample）。
- **Current Interpretation:** Current safe claim is that the Equal selected target-rescue pattern does not transfer at practical magnitude to the tested Sample selected target gates; other late optimizer-policy effects are not all zero。
- **Alternative Explanations:** Objective aggregation、overfitting、domain size and identity、AUC vs LogLoss、selected vs common checkpoint。
- **Evidence Strength:** MEDIUM。

#### E022 — S6 derived trajectory analyses show non-target checkpoint effects, not independent replications

- **Observation:** MovieLens DH−F test non-target gain at selected checkpoint has 4-seed mean approximately 0, but its longest common-epoch run above +0.003 spans K=5; KuaiRand selected non-target mean is +0.0068, while its qualifying common run is K=3 and is mixed by domain.
- **Source Experiments:** EXP028 (same source runs; no new training).
- **Source Reports:** [`stage_S6_ML_DH_trajectory_reanalysis.md`](../shared/SOURCES.md#s092)、[`stage_S6_KR_DH_trajectory_reanalysis.md`](../shared/SOURCES.md#s093)。
- **Dataset / Objective / Model:** MovieLens and KuaiRand; Sample; M3OE。
- **Seeds:** 4 each; five common checkpoint epochs in trajectory reports。
- **Effect Direction / Magnitude:** Selected and common-stage views differ; MovieLens has a late non-target pattern, KuaiRand is weaker/mixed.
- **Robustness / Scope:** Medium for the descriptive trajectory; not independent replication.
- **Current Status:** SUPERSEDED (as a claim of normal-checkpoint method benefit by S8); underlying fixed-epoch observations remain in the source record。
- **Current Interpretation:** Stage-dependent test observations must be retained, but S8's best-vs-original-best test narrows their practical interpretation to overfit-trajectory rescue。
- **Alternative Explanations:** Overfit deterioration in F、different selected epochs、non-target weighting、domain-specific response。
- **Evidence Strength:** MEDIUM。

#### E023 — S7-A cosine structure follows domain, while ConflictMass is not a stable performance marker

- **Observation:** Across all probe seeds/checkpoints, same-domain cross-task cosine exceeds cross-domain pair values; cross-domain cosine changes sign across epochs. ConflictMass has no robust shared stage trend (MovieLens split; KuaiRand falls in 3/4).
- **Source Experiments:** EXP029。
- **Source Reports:** [`stage_S7_analysis.md`](../shared/SOURCES.md#s029)。
- **Dataset / Objective / Model:** KuaiRand natural、MovieLens d2_large；Sample；M3OE。
- **Seeds:** 4 per dataset; 8 probe runs。
- **Effect Direction / Magnitude:** Domain-structured cosine; no stable monotonic cross-domain conflict trend。
- **Robustness / Scope:** Medium; replicated across snapshots within these two datasets, but measurements are local gradient geometry。
- **Current Status:** SUPPORTED。
- **Current Interpretation:** Domain×Task decomposition reveals structure hidden by task aggregation; cosine/ConflictMass alone does not establish harmful performance effect。
- **Alternative Explanations:** Gradient norm scale、module reachability/dead ReLU、sample weighting、dataset-specific task structure。
- **Evidence Strength:** MEDIUM。

#### E024 — S7-A validation-gradient utility is performance-aligned in late MovieLens, not universally sufficient

- **Observation:** MovieLens F target performance deteriorates from early to late (target AUC −0.0208; 4/4); U_k becomes increasingly negative over later epochs. KuaiRand target AUC continues rising to epoch49 (4/4), even though target U_k is negative in 3/4 seeds at that snapshot.
- **Source Experiments:** EXP029。
- **Source Reports:** [`stage_S7_analysis.md`](../shared/SOURCES.md#s029)。
- **Dataset / Objective / Model:** MovieLens d2_large and KuaiRand natural；Sample；M3OE。
- **Seeds:** 4 per dataset。
- **Effect Direction / Magnitude:** MovieLens late U_k and validation deterioration co-move; KuaiRand negative U_k does not coincide with realized AUC damage。
- **Robustness / Scope:** Medium; observations are stable inside MovieLens but the KuaiRand counterexample limits causal sufficiency。
- **Current Status:** DATASET_SPECIFIC。
- **Current Interpretation:** U_k is a conditional local first-order statistic; a negative value is not sufficient for realized performance decline.
- **Alternative Explanations:** Adam preconditioning、multi-step trajectory、overfitting、gradient norm growth、metric noise。
- **Evidence Strength:** MEDIUM。

#### E025 — S7-B changes late MovieLens gradient utility without validation improvement

  - **Observation:** At same θ, MovieLens anchor39 target-current changes min-U on steps1–4 positively for all four seeds (approximately +0.0074 to +0.169); anchor9 is near zero/mixed. At anchor39 step5, target AUC mean difference is −0.001226 but only 3/4 seeds are negative (seed2025 is +0.002359); LogLoss mean is +0.011130 with 3/4 worse. KuaiRand has no stable early/late response contrast. S7-B uses fresh-Adam private parameters after step0, a declared approximation.
- **Source Experiments:** EXP030。
- **Source Reports:** [`stage_S7B_analysis.md`](../shared/SOURCES.md#s030)。
- **Dataset / Objective / Model:** MovieLens and KuaiRand; Sample; M3OE。
- **Seeds:** 4 per dataset × 2 anchors (16 runs)。
- **Effect Direction / Magnitude:** Gradient utility changed at late ML anchor; short-window validation did not improve.
- **Robustness / Scope:** Medium; at anchor39 step5 AUC is negative in 3/4 seeds and LogLoss is worse in 3/4, the window is short, and private optimizer state is approximate。
- **Current Status:** SUPPORTED（for the short-window observation）。
- **Current Interpretation:** Gradient-geometry change is not enough to infer validation benefit; the proposed immediate gradient-to-performance chain is weakened。
- **Alternative Explanations:** Short horizon、private-state approximation、Adam effective update、ordinary overfitting trajectory。
- **Evidence Strength:** MEDIUM。

#### E026 — S8 finds no practical continuation benefit at selected checkpoints

- **Observation:** S8 selected-anchor h=2-epoch continuation T−F and DH−F mean best-AUC differences are both +0.000062 on MovieLens; KuaiRand T−F −0.000445 and DH−F +0.000068. These are below +0.003; no MovieLens branch consistently sets a new best above the frozen F original best.
- **Source Experiments:** EXP031。
- **Source Reports:** [`stage_S8_analysis.md`](../shared/SOURCES.md#s031)、[`S8_REVIEW.md`](../shared/SOURCES.md#s032)。
- **Dataset / Objective / Model:** KuaiRand and MovieLens；Sample；M3OE。
- **Seeds:** 4 per dataset; 8 base runs and 24 continuations。
- **Effect Direction / Magnitude:** Selected-anchor branch contrast null / far below threshold。
- **Robustness / Scope:** Strong for the tested seeds, anchors, branches, 2-epoch horizon, and frozen-best endpoint; the run validation gates passed。
- **Current Status:** SUPPORTED。
- **Current Interpretation:** The optimizer/current-source interventions did not improve normally selected performance to a practical magnitude in this protocol。
- **Alternative Explanations:** Narrow continuation horizon、selected-state proximity to optimum、dataset-specific overfit behavior。
- **Evidence Strength:** STRONG。


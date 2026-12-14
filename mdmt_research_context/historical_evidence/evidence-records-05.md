# 证据记录 E001–E078 · 5/9

#### E027 — S8 late MovieLens gain is an overfit rescue pattern, not a better best model

- **Observation:** MovieLens late-anchor DH−F best-window macro AUC +0.006826 (4/4) and final-step +0.010732 (4/4), but about 89% of the latter mean comes from seeds 2024/2025. Target-domain gain is much smaller (+0.000441 best; +0.002566 final), and every continuation best remains below that seed's frozen F original best. KuaiRand late T is harmful (final −0.010239, 0/4 positive) and DH is near zero.
- **Source Experiments:** EXP031; reinterprets E020/E022.
- **Source Reports:** [`stage_S8_analysis.md`](../shared/SOURCES.md#s031)、[`S8_REVIEW.md`](../shared/SOURCES.md#s032)。
- **Dataset / Objective / Model:** MovieLens and KuaiRand；Sample；M3OE。
- **Seeds:** 4 per dataset。
- **Effect Direction / Magnitude:** Late MovieLens macro DH appears positive; target/best endpoint is small; no branch beats original best. KuaiRand is a negative control.
- **Robustness / Scope:** Medium; late macro effect is seed-skewed and metric dependent; execution was fully validated.
- **Current Status:** DATASET_SPECIFIC。
- **Current Interpretation:** The evidence supports partial recovery from an overtrained late anchor, not a method that improves checkpoint-selected model performance.
- **Alternative Explanations:** Ordinary overfitting/overtraining、non-target macro contribution、seed leverage、checkpoint horizon。
- **Evidence Strength:** MEDIUM。

#### E028 — KuaiRand DH has a selected-checkpoint test-side non-target gain under Sample

- **Observation:** At the canonical R0 validation-macro selected checkpoints, KuaiRand test Δ(DH−F) is N +0.0068 ± 0.0046 (4/4 positive; 3/4 ≥ +0.005), M +0.0044 ± 0.0029 (4/4 positive), and T −0.0004 ± 0.0031. Seed 2023 has target ΔT = −0.0047. On the six-point A-grid sensitivity variant, R1/R3/R4 test ΔN means are +0.0041/+0.0060/+0.0041, each 3/4 positive; their mean target deltas remain above −0.003. Exact test availability for truly reselected R1/R3/R4 is 0/4, 0/4, and 1/4 seeds respectively, so those results do not establish full-seed exact-rule robustness.
- **Source Experiments:** EXP032; underlying F/DH source checkpoints in EXP027/EXP028。
- **Source Reports:** [`stage_S6_R2_selected_solution_analysis.md`](../shared/SOURCES.md#s033)、[`s6r2_partA_gate_summary_kuairand.csv`](https://github.com/Caelestis1903/My-Research-Project/blob/9df48737dd6693f892b85db2344cdee76fb05d6f/experiments/stage_S6_R2_raw_results/kuairand/s6r2_partA_gate_summary_kuairand.csv)。
- **Dataset / Objective / Model:** KuaiRand-Pure natural; Sample; M3OE。
- **Seeds:** 4 paired seeds, 2022–2025。
- **Effect Direction / Magnitude:** Positive test non-target and macro means at canonical R0; target mean is near zero/slightly negative. Alternative-rule test robustness is A-grid sensitivity only.
- **Robustness / Scope:** Medium; R0 N is 4/4 positive, but seed 2025 is near zero, one target seed crosses −0.003, and the alternative rules rely on a restricted checkpoint grid.
- **Current Status:** DATASET_SPECIFIC。
- **Current Interpretation:** The tested KuaiRand/Sample/M3OE DH checkpoints have a test-side selected non-target advantage relative to F. This is not a validation-side advantage or evidence of a universal optimizer mechanism.
- **Alternative Explanations:** Validation-to-test generalization gap、checkpoint timing、selection rule、seed variation。
- **Evidence Strength:** MEDIUM。

#### E029 — KuaiRand selected-checkpoint advantage reverses between validation and test

- **Observation:** At the same R0-selected checkpoint pairs, KuaiRand ΔN is −0.0039 ± 0.0081 on validation (1/4 positive) and +0.0068 ± 0.0046 on test (4/4 positive); ΔM is −0.0027 on validation and +0.0044 on test. The validation decomposition has N PolicyAtF = −0.0111 and PolicyAtDH = +0.0082 (four-seed means), with TimingAlongF = −0.0120. Test cross-epoch decomposition is unavailable because canonical epochs are off the saved grid; the saved same-epoch test N difference is positive at 16/20 seed×epoch points.
- **Source Experiments:** EXP032; underlying F/DH source checkpoints in EXP027/EXP028。
- **Source Reports:** [`stage_S6_R2_selected_solution_analysis.md`](../shared/SOURCES.md#s033)、[`s6r2_partB_decomposition_kuairand.csv`](https://github.com/Caelestis1903/My-Research-Project/blob/9df48737dd6693f892b85db2344cdee76fb05d6f/experiments/stage_S6_R2_raw_results/kuairand/s6r2_partB_decomposition_kuairand.csv)、[`s6r2_partB_grid_trajectory_kuairand.csv`](https://github.com/Caelestis1903/My-Research-Project/blob/9df48737dd6693f892b85db2344cdee76fb05d6f/experiments/stage_S6_R2_raw_results/kuairand/s6r2_partB_grid_trajectory_kuairand.csv)。
- **Dataset / Objective / Model:** KuaiRand-Pure natural; Sample; M3OE。
- **Seeds:** 4 paired seeds, 2022–2025。
- **Effect Direction / Magnitude:** Validation non-target/macro means favor F; test non-target/macro means favor DH; target test mean is −0.0004.
- **Robustness / Scope:** Medium for the layer-specific observations; the causal source of the val–test reversal is unresolved, and the test decomposition is blocked by missing off-grid checkpoints.
- **Current Status:** UNRESOLVED。
- **Current Interpretation:** The direction depends on evaluation layer at the same selected checkpoints. The result does not show a validation-visible improvement or identify why the held-out test gap changes direction.
- **Alternative Explanations:** Checkpoint timing、validation/test distribution differences、seed-level heterogeneity。
- **Evidence Strength:** MEDIUM。

#### E030 — MovieLens is a selected-checkpoint negative control in S6-R2

- **Observation:** Under MovieLens R0, selected test ΔN is approximately −0.000002 ± 0.0031 (2/4 positive), ΔM is approximately 0.0000 ± 0.0029 (2/4 positive), and ΔT is +0.0001 ± 0.0026. No available exact or A-grid selection rule shows a stable test non-target gain; the saved-grid same-epoch ΔN reaches +0.0334 at epoch 19, while canonical selected epochs are 7–13.
- **Source Experiments:** EXP032; underlying F/DH source checkpoints in EXP027/EXP028。
- **Source Reports:** [`stage_S6_R2_selected_solution_analysis.md`](../shared/SOURCES.md#s033)、[`s6r2_partA_gate_summary_movielens.csv`](https://github.com/Caelestis1903/My-Research-Project/blob/9df48737dd6693f892b85db2344cdee76fb05d6f/experiments/stage_S6_R2_raw_results/movielens/s6r2_partA_gate_summary_movielens.csv)、[`s6r2_partB_grid_trajectory_movielens.csv`](https://github.com/Caelestis1903/My-Research-Project/blob/9df48737dd6693f892b85db2344cdee76fb05d6f/experiments/stage_S6_R2_raw_results/movielens/s6r2_partB_grid_trajectory_movielens.csv)。
- **Dataset / Objective / Model:** MovieLens d2_large; Sample; M3OE。
- **Seeds:** 4 paired seeds, 2022–2025。
- **Effect Direction / Magnitude:** Selected test effect is near zero; late saved-grid effects can be positive but do not coincide with selected epochs.
- **Robustness / Scope:** Medium within the four-seed negative-control setting; some alternative exact-rule test values are unavailable.
- **Current Status:** DATASET_SPECIFIC。
- **Current Interpretation:** The KuaiRand selected test result does not reproduce on MovieLens under the tested selection protocol; the dataset/stage contrast does not identify its cause.
- **Alternative Explanations:** Dataset and target identity、selected-epoch timing、training-stage differences、seed variation。
- **Evidence Strength:** MEDIUM。

#### E031 — KuaiRand DH selected validation windows are usually broader than F windows

- **Observation:** In the four-seed KuaiRand window analysis, DH has 3 moderate plateaus and 1 narrow spike; F has 1 moderate plateau and 3 narrow spikes. DH seed 2023 is itself a narrow spike, and DH seed 2024 is edge-clipped at epoch 48.
- **Source Experiments:** EXP032; underlying F/DH source checkpoints in EXP027/EXP028。
- **Source Reports:** [`stage_S6_R2_selected_solution_analysis.md`](../shared/SOURCES.md#s033)、[`s6r2_partC_window_kuairand.csv`](https://github.com/Caelestis1903/My-Research-Project/blob/9df48737dd6693f892b85db2344cdee76fb05d6f/experiments/stage_S6_R2_raw_results/kuairand/s6r2_partC_window_kuairand.csv)。
- **Dataset / Objective / Model:** KuaiRand-Pure natural; Sample; M3OE。
- **Seeds:** 4 paired seeds, 2022–2025。
- **Effect Direction / Magnitude:** Window classification favors more moderate DH than F selections (3/4 vs 1/4).
- **Robustness / Scope:** Weak; one dataset, four seeds, a categorical window rule, one DH spike, and one edge-clipped window.
- **Current Status:** TENTATIVE。
- **Current Interpretation:** A single narrow peak is not a sufficient description of all DH selections in this sample; the result does not establish generally broader or more stable DH optima.
- **Alternative Explanations:** Seed-specific peak shape、edge clipping、the pre-registered window threshold。
- **Evidence Strength:** WEAK。


# REVIEW REPORT · Comparison and cost tables

## 1. Verdict

**PASS.** The table builder is ready to generate five-seed comparisons from authorized scalar receipts. The review checked the common design, coder report, actual implementation, current runner output schema, and exported receipts.

## 2. Requirement verification

| Requirement | Verification |
| --- | --- |
| Frozen population and published historical references | The EXP068 CSV matched the pinned Git blob `a3d7aa3e2035f0b7ff55406e260fc59c880ba254` at commit `c8675ae2923c15b6965884b140b5b646690cd95e`. All 220 selected historical endpoints retained their six-cell and Macro AUC and LogLoss values. The five-seed reference sets contain M3oE, HyperGate, AutoIFS, and the matched historical variants. The builder checks support across seeds and matches new population identities against the frozen EXP068 identity. |
| LR and checkpoint selection | The accepted seed JSON files matched their completion events. Independent replay found the first strict maximum of the six equally weighted validation AUC cells for each candidate and formal fit. Selected epochs, route optimizer steps, freeze hashes, and Test authorization receipts passed. The configured candidate order gives the published LR precedence on an exact tie. |
| Coverage | The CLI snapshot contained all five MPT-Rec MovieLens endpoints and an incomplete MPT-Rec KuaiRand cohort. The KuaiRand seed 2022 passed the same receipt checks when read individually. `cohorts.csv` records its presence and the missing seeds. Its Validation and Test rows remain in the raw per-seed export and JSON. A complete new cohort contributes both splits for each of the five seeds to the derived comparison tables. |
| Aggregation and pairing | Independent calculations matched all 2,208 metric summaries, 15,120 seed-paired rows, and 6,048 paired summaries. Pairing uses the same dataset, split and seed. Domain and task summaries give equal weight to their constituent cells. Five-seed and 2023–2026 summaries use sample SD, with paired Student t intervals and win counts that respect the direction of each metric. |
| Costs and provenance | The completed MovieLens records matched the logged route parameter, optimizer and refresh totals, seed wall time, and fit totals. The promoted 2022 fit and its extra LR candidate contribute once each to total fit cost. Preprocessing, Test and accelerator costs remain visible as phase fields. A cache-reuse fixture verified the calculations for observed builds, preexisting builds, one cold build per key, and five-seed amortization. The runner receipts link commands, model and population identities, per-epoch objectives, route counts and selection records. |

## 3. Bugs or deviations

Zero blocking findings. The derived tables use complete cohorts. The raw per-seed exports provide individual endpoint coverage during collection.

## 4. Corrections

This review added the review report. All generated verification output was written under `/tmp/othermodels_1215/`.

## 5. Remaining risks

The snapshot had no completed MGOE cohort, so the graph-cost arithmetic was verified on a cache-reuse fixture. The costs measure accepted trajectories, their LR candidates, and graph cache use. The interruption ledger records abandoned attempts separately. Historical EXP068 contributes performance records and provenance, with no historical resource measurements in this export.

## 6. Readiness

The post-processing is safe to run on the existing authorized scalar receipts. Training acceptance and Test access remain governed by the existing runner reviews and gates.

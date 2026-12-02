# EXP084 independent Validation evidence review

## 1. Verdict

**PASS.** Finish EXP084 with a Validation no-go for the tested CCT family and retain `C02 / matched / fixed_ema` as the common PAIR reference. The frozen candidate, final report, canonical roster, context manifest and RAM readback agree. [Final report](FINAL_REPORT.md) · [Candidate](../../artifacts/cct_20261130_v3_revised/FINAL_CANDIDATE.json) · [Validation freeze](../../artifacts/cct_20261130_v3_revised/VALIDATION_FREEZE.json)

## 2. Requirement verification

- **Execution and stop.** The canonical roster contains 370 distinct formal slots, comprising 100 S2, 160 S3, 30 S4, 30 S5 and 50 S6 slots. Five seeds 2022–2026 cover every required group. The terminal receipts confirm completion under pinned commit `c2d8248e11757b938bec37f1815359a04f079b67`, with empty stop-control and missing-run records. The no-go followed full S6 coverage. [Canonical roster](../../artifacts/cct_20261130_v3_revised/FORMAL_ROSTER.json) · [S2](S2_RESUME_RUN_RECEIPT.json) · [S3–S4](S3_S4_RUN_RECEIPT.json) · [S5 core](S5_CORE_RUN_RECEIPT.json) · [S5 extension](S5_AUG_RUN_RECEIPT.json) · [S6](S6_CORE_RUN_RECEIPT.json)
- **Primary comparison.** The paired fixed-EMA C05−C02 AUC was +.000045 on ML and −.001351 on KR, with 2/5 seeds improving on each. Worst mean cell deltas were −.000348 and −.011877, respectively. Selected LogLoss improved by .000236 and .000984. The 2024–2026 AUC means were +.000013 and −.002442. C05−strongest published AUC was +.002893 on ML against B00 and −.003536 on KR against B01. ML fell short of the +.003 target and KR also failed six-cell protection. [Selected endpoints](SELECTED.csv) · [Five-seed pairs](PAIRED_SUMMARY.csv)
- **Fallback.** ML C02−C07, using the strongest internal decision comparator, was −.000145 AUC with 2/5 improving, −.001045 LogLoss and −.000812 in the worst cell. Legacy A21 C03 has a higher ML mean with its own sampler. C02 also stayed within the six-cell protection line against C03. On KR, C02 had the strongest internal mean AUC, .692378. This supports one simpler reference on both datasets. [Candidate](../../artifacts/cct_20261130_v3_revised/FINAL_CANDIDATE.json) · [Main endpoints](MAIN_SELECTED.csv)
- **Mechanism and stage evidence.** M06 at matched strength lost AUC on all five seeds on both datasets. Both competitive M06 and M04 selections chose zero strength. ML shuffle changed local gradients and left the selected AUC contrast near zero. KR DOMAIN improved on CELL by .000974 with 3/5 improving and a −.004089 worst cell. KR natural aggregation showed a local history gain relative to its corresponding PAIR control, with a −.002367 worst cell and lower AUC than C02. The report keeps the early KR gain against Clean separate from the much smaller E10 contrast against matched PAIR and the adverse selected result. [Mechanisms](MECHANISM_SELECTED.csv) · [Probe](HISTORY_GRADIENT_PROBE.csv) · [Organization](ORGANIZATION.csv) · [Final report](FINAL_REPORT.md)
- **S5 and S6 gate completion.** The KR fixed-EMA Gaussian interaction was −.002008 with 4/5 negative, so G10/G11 ran all ten required trajectories. Their direct KR AUC contrast was −.000230 with 2/5 improving and a −.007353 worst cell. ML's interaction was +.000085 with 3/5 improving. The S03/S04 pair-count results support sensitivity comparisons without a history-support claim, so the dependent PAIR arms stayed untriggered. The active configurations did not meet the refinement or cross-backbone conditions. The canonical roster assigns all 26 inactive groups `NOT_TRIGGERED`, including the Gaussian cross-backbone anchors. [Factorial results](FACTORIAL_SUMMARY.csv) · [Sensitivity](SENSITIVITY.csv) · [Gate decisions](../../artifacts/cct_20261130_v3_revised/CONDITIONAL_GATES.json)
- **Freeze and context.** The freeze binds the canonical roster and the three registered comparison families, with no final-method self-pair. Its selected RAM receipt verifies 150 logical endpoints, 140 distinct physical readouts and 80 physical trajectories. The context manifest records EXP084 updates to all four entries. The final report and freeze hashes match the manifest, as do the three accessible context append digests and the approved write-only append payload digest. [RAM readback](../../artifacts/cct_20261130_v3_revised/VALIDATION_SELECTED_RAM_READBACK.json) · [Context manifest](../../artifacts/cct_20261130_v3_revised/CONTEXT_UPDATE_MANIFEST.json)

## 3. Bugs and deviations

The implementation review's **MAJOR** staged-completion issue was resolved operationally. The final release relied on terminal receipts, explicit gate decisions and the reconciled canonical roster. No blocking finding remains. [Implementation review](IMPLEMENTATION_REVIEW.md)

## 4. Corrections made

This review added the evidence sign-off. The execution corrections and final outputs are recorded in the terminal receipts and freeze.

## 5. Remaining risks

Evidence for the Validation no-go is **STRONG** under the registered decision rules. The isolated KR interaction and the size of any underlying history effect remain less precise with five training seeds. The KR domain trade-off changes with the comparator, which limits a domain-size explanation. Generalization of the CCT intervention beyond M3oE fixed1 and these datasets remains open.

## 6. Release status

Validation is complete. Test is frozen pending explicit authorization, with zero accesses. [Validation freeze](../../artifacts/cct_20261130_v3_revised/VALIDATION_FREEZE.json) · [RAM readback](../../artifacts/cct_20261130_v3_revised/VALIDATION_SELECTED_RAM_READBACK.json)

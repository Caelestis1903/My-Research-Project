# EXP088 interrupted-attempt accounting review

## 1. Verdict

**PASS.** The interrupted ledger preserves available diagnostic CUDA time once per candidate and once in the attempt subtotal. The three current abandoned KuaiRand attempts reconcile to their persisted receipts. [Design §9](../../../experiments/published_models_20261215/recheck/DESIGN.md#L71) · [Original finding](ACCOUNTING_REVIEW.md#L28)

## 2. Requirement verification

| Requirement | Verification |
| --- | --- |
| Recover the measured diagnostic CUDA time for each candidate | The ledger reads `cost.accelerator_seconds` from `VALIDATION_DIAGNOSTICS.json` beside the candidate log and stores it in `candidate_progress`. Receipt discovery works before `candidate_complete` and after the stage moves. The producer publishes the receipt atomically before emitting that event. [Reader](interrupted.py#L182) · [Producer](../../../experiments/published_models_20261215/recheck/run.py#L211) · [Atomic writer](../../../experiments/published_models_20261215/data.py#L42) |
| Count each measurement once | One record per candidate directory contributes one receipt total to `math.fsum`. The receipt already aggregates member CUDA timing. A candidate with a missing receipt has a null measurement and contributes zero to the measured subtotal. [Candidate discovery](interrupted.py#L226) · [Subtotal](interrupted.py#L263) · [Receipt formula](../../../experiments/published_models_20261215/recheck/MGOE/diagnostics.py#L78) |
| Preserve diagnostic wall time, fit CUDA, and official accounting | The existing completion event supplies diagnostic wall time. Fit and epoch records supply fit Validation CUDA. The ledger includes only abandoned preauthorization attempts, and the diff is confined to the interrupted scalar ledger and its tests. [Phase timing](interrupted.py#L203) · [Attempt filtering](interrupted.py#L285) |

| Abandoned KuaiRand seed 2022 attempt | Candidate with a diagnostic receipt | Diagnostic CUDA subtotal (s) | Diagnostic wall (s) | Fit Validation CUDA (s) |
| --- | --- | ---: | ---: | ---: |
| MGOE `run_lgsi38ds` | `source_scale` | 2.3154586639404298 | 2.5267167239799164 | 42.760678817749024 |
| MMFI `run_7pl_ykdk` | — | 0 | 0 | 66.43347998046875 |
| MPT-Rec `run_4m2pv2_9` | — | 0 | 0 | 38.145347659111025 |

All four interrupted-ledger tests passed with CUDA hidden. An independent relocated fixture recovered two receipts of 0.50 s and 1.75 s, including one saved before `candidate_complete`. The CSV showed 2.25 s of diagnostic CUDA, 0.75 s of diagnostic wall time, and 2.00 s of fit Validation CUDA. A 100 s diagnostic receipt in the official replacement stayed outside the interrupted ledger. [Relocation regression test](test_interrupted.py#L121)

## 3. Bugs and deviations

The fix resolves the prior **MAJOR** omission. The review found zero remaining critical, major, or minor deviations within the targeted accounting change.

## 4. Corrections made

This review added the review report. The coder's implementation passed as submitted.

## 5. Remaining risks

An interrupted diagnostic contributes measured CUDA time once its sidecar has been published. An interruption before publication leaves an unknown candidate measurement, represented by null. The attempt subtotal covers persisted measurements.

## 6. Readiness

Approved experiments can continue. Run the interrupted ledger against the live stage after all 30 official seeds have completed with successful launcher exits. The live verification read persisted scalars and the end-to-end CSV check used a temporary fixture. [Completion gate](interrupted.py#L277)

# Scheme 2 host RAM dispatch review

## 1. Verdict

**PASS** for commit `6bc8eb862`. Stage 1 is cleared to retry the 20 registered trajectories.

## 2. Requirement verification

| Requirement | Evidence |
|---|---|
| Launch headroom and active limit | Each launch samples Linux `MemTotal` and `MemAvailable`. Admission requires available memory of at least 10% of total plus 14 GiB. That corresponds to 67.624% usage on the current host. Pending work waits and resamples after one second with active workers or five seconds with an idle queue. A reading at or above 90% with active workers triggers termination and join. [Dispatcher](../common/dispatch.py) |
| Evidence from the pause | The interrupted dispatch recorded 20 starts and 20 matching joins with nonzero exits. The last launch was admitted at 88.159% host RAM. Applying the new threshold to the original launch samples would have deferred seven launches, including the last. [Pause receipt](../../../research_report/mdmt_architecture_tournament/dispatch/stage1-12z0t7h8/dispatch.json) · [Events](../../../research_report/mdmt_architecture_tournament/dispatch/stage1-12z0t7h8/events.jsonl) |
| Retry roster and training identity | The audited queue matches all 20 prior starts in order, with zero reused rows. Each job requires a retry reason and resolves to a fresh `attempt2` path. Comparing original commands and parsed retry configurations identified two differences, the output path and the retry reason. The roster retains both arms and datasets, seeds 2022–2026, original splits, the 1,024-row batch size, and 50 epochs. All 19 written formal manifests carry the current worker source hashes. The twentieth worker has a recorded launch command. [Design](DESIGN_SPECIFICATION.md) · [Run matrix](../tournament/run_matrix.json) |
| GPU and training controls | Admission retains separate checks for each card, with memory and power below 85%, physical free memory, and the 8,192 MiB session cap. The diff is confined to dispatch and its tests, plus the coder report. The earlier review covers the model, objectives, tensor masks, gradient paths, metrics, and baseline reuse. [Dispatcher](../common/dispatch.py) · [Previous review](REVIEW_FIXES.md) |
| Stage 0 readiness | The current read-only audit reproduced the saved `READY` receipt and the copy in the completed Stage 0 dispatch. All six CUDA smokes and both 200-step primary benchmarks remain valid. [Stage 0 receipt](../../../research_report/mdmt_architecture_tournament/stage_0_preflight.json) · [Stage 0 review](../../../research_report/mdmt_architecture_tournament/REVIEW_STAGE0.md) |

All nine dispatcher tests passed on CPU with the isolated Scheme 2 interpreter. The tests cover admission at the headroom boundary, waiting under RAM pressure, resuming on an eligible card, termination at 90%, and the fixed retry batch budget. [Dispatcher tests](../common/tests/test_dispatch.py)

## 3. Bugs and deviations

The review found zero implementation issues.

## 4. Corrections made

The coder added the headroom in `6bc8eb862`. This review adds the verification record.

## 5. Remaining risk

The 14 GiB reserve sizes admission against observed host load. A shared-host memory increase between samples can still trigger the active limit and pause the run. The retry will supply live evidence for the new threshold.

## 6. Run clearance

Resume Stage 1 with a recorded host RAM retry reason and the existing `READY` preflight. Stage 2 requires a complete audited five-seed Stage 1 `ADVANCE` receipt.

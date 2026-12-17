# EXP088 scalar accounting review

## 1. Verdict

| Area | Verdict |
| --- | --- |
| Formal exporter and MGOE search CUDA accounting | **PASS** |
| Separate interrupted-attempt ledger | **FAIL** |

## 2. Requirement verification

| Requirement | Verification |
| --- | --- |
| Charge all MGOE seed 2022 diagnostic CUDA to search | The exporter reconciles each diagnostic receipt with its member timings, carries the verified total into the fit row, and sums all candidates into search. In the completed MovieLens record, the promoted candidate contributed 2.974080 s and the other two contributed 1.509140 s and 1.799318 s. The 6.282537 s diagnostic sum brought search CUDA to 615.703697 s. The promoted fit contributed 349.701637 s to formal CUDA. [Receipt and search accounting](export.py#L323) · [Cost rows](export.py#L636) |
| Preserve other official costs and endpoints | The synthetic six-group export retained 30 official endpoints and 42 candidate fits. Both datasets exercised three distinct diagnostic costs, including the promoted candidate, and all other seed groups reported zero diagnostic CUDA. Fit CUDA, search wall time, preprocessing, graph and Test accounting retain their existing formulas. The scope is scalar reporting. Model computations and gradient paths are outside the diff. [Export fixture](test_export.py#L487) · [Design §§5, 7 and 9](../../../experiments/published_models_20261215/recheck/DESIGN.md) |
| Preserve and attribute preauthorization attempts | A temporary fixture paired the three real abandoned KuaiRand attempt logs and their matching stdout with synthetic successful exits for the actual replacement launch PIDs. The ledger returned exactly one row per abandoned attempt. Completed epoch records supplied Train, refresh and Validation phase timing. MGOE also retained the completed fit, graph setup and diagnostic wall cost. Aborted MGOE diagnostic CUDA is missing. [Attempt binding](interrupted.py#L268) · [Phase accounting](interrupted.py#L181) |
| Report observed durations and resources | All three abandoned runs lack launcher exits. The ledger leaves exit status and exact wall duration blank. Independent calculations from the matching PID and GPU samples reproduced each observed wall lower bound and peak NVML residency through the next launch. [Resource accounting](interrupted.py#L143) |
| Prevent duplicate Test | Each old attempt had preauthorization events only. The launcher and runner hold seed locks and check persisted authorizations before retrying. The runner writes the authorization before reading Test arrays. The formal exporter requires a sole authorization in the official attempt, and the interrupted ledger rejects noncanonical attempts with authorization or Test completion. The duplicate authorization fixtures passed. [Launcher gate](launch.py#L107) · [Runner lock](../../../experiments/published_models_20261215/recheck/run.py#L425) · [Test gate](../../../experiments/published_models_20261215/runner.py#L520) · [Ledger rejection](test_interrupted.py#L157) |

| Aborted KuaiRand seed 2022 attempt | Old PID → replacement PID | Validation epochs | Completed fits | Observed wall lower bound (s) | Observed NVML peak (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| MGOE `run_lgsi38ds` | 3488164 → 3505995 | 12 | 1 | 1020.976 | 786 |
| MMFI `run_7pl_ykdk` | 3469361 → 3505994 | 8 | 0 | 2177.916 | 1844 |
| MPT-Rec `run_4m2pv2_9` | 3487664 → 3505980 | 51 | 0 | 1052.366 | 516 |

All 48 exporter, interrupted-ledger and launcher unit tests passed in the dedicated Python interpreter with CUDA hidden. The live-stage check read scalar receipts only.

## 3. Bugs and deviations

**MAJOR — The interrupted-attempt ledger omits measured MGOE diagnostic CUDA time.** The abandoned `run_lgsi38ds` candidate `source_scale` has a completed `VALIDATION_DIAGNOSTICS.json` with `cost.accelerator_seconds = 2.3154586639404298`. Its `candidate_complete` event records 2.5267167239799164 s of outer diagnostic wall time. The ledger carries the wall measurement and skips the sidecar, so neither the candidate progress nor the attempt row reports the measured CUDA cost. Design §9 requires available CUDA timing. Read the candidate's local diagnostic sidecar and record its measured CUDA time once in the candidate and its attempt subtotal. Preserve the existing wall measurement and the separate formal accounting. [Aborted diagnostic receipt](/tmp/exp088-recheck-20261217/raw/MGOE/kuairand/seed_2022_attempts/run_lgsi38ds/candidates/source_scale/VALIDATION_DIAGNOSTICS.json) · [Candidate and attempt accounting](interrupted.py#L181) · [Cost requirements](../../../experiments/published_models_20261215/recheck/DESIGN.md#9-预期日志与报告)

## 4. Corrections made

Review report only. The interrupted diagnostic accounting correction remains with the coder.

## 5. Remaining risks

Exact wall time and any phase work after the last recorded event remain unknown for the three vanished attempts. The formal exports require all 30 accepted completions and their successful foreground launcher exits.

## 6. Readiness

Approved training and preauthorization retries can continue. The formal exporter can run when the cohort exits are complete. The interrupted ledger requires the diagnostic CUDA correction and a targeted recheck before publication.

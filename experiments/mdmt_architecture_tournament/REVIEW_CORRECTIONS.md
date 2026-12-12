# Scheme 1 corrections review

## 1. Verdict

**PASS** for `238c58143`. The four blocking findings at `d4cf1e1fe` are corrected. The reviewed source is cleared for supervised Stage 0. Stage 1 clearance requires independent verification of the resulting live Stage 0 receipt for the same source and GPU UUIDs.

## 2. Requirement verification

| Requirement | Verification |
| --- | --- |
| Conditional Stage 2 dispatch | The dispatcher audits all 40 Stage 1 records and recomputes the gate using all epochs and the current routing configuration. The replay must return `ADVANCE` and match the saved routing receipt before the Stage 2 roster is built. The regression rejects an unexpected E3 collapse with identical selected, E10 and E50 endpoints, a stricter routing threshold, and a stale trajectory ID. [Dispatcher](common/dispatch.py#L638) [Regression](common/tests/test_tournament.py#L101) |
| Bounded CUDA OOM recovery | Stage 0 finds the failed bounded job's execution log and reads any matching supervisor residency sample. The demand includes the failed allocation request and measured process residency. Missing demand pauses the retry. With an explicit retry reason, admission checks the chosen card's CUDA-usable capacity and current free memory alongside its current utilization and power, host RAM and session residency. The retry retains batch 1024 and uses a higher attempt number. The two-card regression selects the card with physical fit. [OOM evidence](common/dispatch.py#L215) [Admission](common/dispatch.py#L394) [Regression](common/tests/test_dispatch.py#L190) |
| Complete Stage 0 qualification | Formal dispatch checks the current source and device identities, both pytest receipts and each device probe. The bounded audit requires ten distinct CUDA smokes and both 200-step benchmarks. It checks each registered job against its worker manifest, preflight record and launch log, and verifies step counts, row counts, timing, throughput, allocator peaks and NVML residency. It recomputes the arm footprints and Stage 1 ETA from those records. The regression rejects a missing smoke or benchmark, an invalid worker scalar and a mismatched aggregate. [Validator](common/dispatch.py#L449) [Formal gate](common/dispatch.py#L722) [Regression](common/tests/test_dispatch.py#L72) |
| Exact formal epoch evidence | Replay requires the exact `epoch_001.json` to `epoch_050.json` file set. The epoch audit requires the worker's five timing fields and four CUDA and NVML memory fields. The paired replay checks training counts, metrics, diagnostic sums and alert streaks. Regressions reject epoch 051, a missing epoch and omitted timing or memory fields. The formal and Stage 2 ETA consumers use the audited field names. [Audit](common/tournament.py#L209) [Worker records](common/worker.py#L595) [Regression](common/tests/test_tournament.py#L166) |
| Model, baselines and comparison contract | The correction diff changes dispatch and audit behavior. The field contractions, masks, gate and conditioner detaches, matched-arm initialization, optimizer groups, update order, baseline predictors and archive importer retain the implementation verified in the first review. Formal routing uses seeds 2022 through 2026 in both stages and applies performance gates to equal-weight paired means. Seed signs and leave-one-out values are descriptive. [Earlier review](REVIEW.md) [Registered gates](tournament/tournament_routing.json) |

The isolated CPU suite passed **66 checks**, with the opt-in CUDA check skipped. An additional CPU dry run resolved all 12 real dispatcher command lines, initialized each corresponding backend against the frozen datasets, and passed the production manifest and preflight writers' output through the complete Stage 0 validator. The dry run used fixture timing and CUDA residency and exercised the 40-job Stage 1 roster without starting workers. `git diff --check` passed for the correction range.

## 3. Bugs and deviations

The prior **CRITICAL** stale-advance finding and the three **MAJOR** findings covering bounded OOM retries, partial preflight receipts and incomplete formal epoch evidence are closed in the reviewed source. No blocking deviation remains in the reviewed paths.

## 4. Corrections made

The implementation changes are in `238c58143`. This review adds the verification report.

## 5. Remaining verification

The live Stage 0 receipt must confirm deterministic CUDA execution, all bounded smokes and benchmarks, measured NVML residency and the resulting throughput and ETA. If Stage 2 is reached, the execution record and the published-reference qualification retain their separate statuses. The MovieLens published comparison remains pending without an eligible paired reference.

## 6. Run clearance

- **Stage 0** may start under the current-conversation runner.
- **Stage 1** may start after the independent reviewer verifies the live Stage 0 receipt.
- **Stage 2** may start only after current replay of the complete Stage 1 panel returns `ADVANCE` and agrees with its receipt.

# Scheme 3 review report

## 1. Verdict

**FAIL** for branch `26-12-14` at `3ae761306d1f27510cef03d257ea11ec36ffbb86`. Two major issues block the reviewed run. The ranking tower combines sampled pools with anchors in a single call, which changes the registered dropout sequence. Formal dispatch can declare Stage 0 ready without evidence that its CPU suite passed.

## 2. Requirement verification

| Requirement | Review result |
|---|---|
| Adapter, trunk, towers and calibrators | Verified the schema-ordered width-16 tokens, zero non-domain OOV token values and lookup gradients, live domain zero, ML age token, two 192-wide residual blocks, and the eligible tower and calibrator shapes and initializers. Dense parameter counts are 454,914 KR and 341,655 ML. ML `d0t1` has no tower or calibrator and is zero in model outputs and null in metric and diagnostic records. |
| Fitting rows and sampling | Verified the frozen reader, fitting class priors and natural-row domain masses, fit-relative membership and held-out disjointness. The sampler uses one one-based PCG64 stream per cell and draws the negative and positive pools in order. Both one-label cases, replacement, empty-cell fallback, score reuse, and the 192 KR and 160 ML additional-row bounds passed CPU checks. |
| Ranking loss and gradients | The worker evaluates one trunk over natural and packed extra rows. The loss uses the mean over `16 × anchors` or the 256 fallback pairs within each cell, then the equal-cell mean. The hand-checked logistic pair has the expected gradient on both scores. The per-pool tower calls deviate from the design as described in finding 1. |
| Shared gradient and calibration | Verified bitwise identity and factor-`3q_d` trunk backward, unchanged private gradients and the factor-one control. All arms use the same independently sampled natural calibration subset, a dropout-free second ranker pass and eligible-label BCE. CPU `autograd.grad` checks show exact isolation for primary and no-bridge, positive coupled ranker gradients through the ordinary trunk, and live calibrator gradients. The calibrator passed the 10,000-point monotonicity fixture. |
| Step order, optimizer and reproducibility | Verified local initialization and dropout streams, row-order and sampling namespaces, eval RNG preservation, fixed coupled Adam groups and dataset weight decay, preclip norm and clipping tests, and the post-Adam EMA update. CPU checks included real KR and ML first batches, missing-label fixtures and natural-tail accounting. |
| Evaluation and diagnostics | The pinned metric, selection and EMA code matches the Scheme 2 copy. Calibrated FP32 sigmoid drives official metrics. Same-forward raw logits drive raw AUC diagnostics for each view. Selection uses the earliest unrounded online maximum and pairs EMA at that epoch. Verified E10/E50, fit and eval supports, calibration and pair denominators, coverage reset, finite gradients and diagnostic streak handling. |
| Pinned baselines | A read-only replay verified all 20 shared records against their original Scheme 1 producers and their pinned Scheme 2 copies, with 54 byte-bound files per trajectory. All three official KR archive panels passed the archive importer with five seeds each. The authorized published ML pool is empty. |
| Matrix and routing | Stage 1 has 20 new trajectories and 20 shared baseline records. Stage 2 has 30 Scheme 3 entries, with 10 identity-bound ML carry-forwards and 20 new launches after an audited Stage 1 advance. Each threshold uses five equal-weight paired seed deltas. Wins and leave-one-out means are descriptive. The outputs report the two smallest KR fitting-support cells and retain separate execution and qualification statuses. |
| Artifacts, interruption and dispatch | Verified frozen file and row identities, zero Test access, deterministic FP32 configuration, append-only attempts, atomic scalar writes and the 50-epoch completion gate bound to both CSVs and every epoch JSON. Reviewed both stop controls, independent current-card admission, first-update allocation protection, the 8,192 MiB session cap and the separate OOM physical-fit branch. The dispatch gate lacks complete Stage 0 evidence binding as described in finding 2. |

## 3. Blocking findings

1. **MAJOR — Ranking tower fuses the natural anchors and sampled pools across both dropout layers.** Design §5 and the source plan §7 prescribe scoring natural anchors once and each used sample pool as a 16-row group. `_ranking_forward` splits the packed activations only at cell boundaries, then invokes each tower once on anchors plus its used pools. With fixed weights, inputs and a local seed, a CPU fixture with 40 anchors and two 16-row pools produced different logits from the prescribed three calls, even though the final CPU generator state matched. This changes the per-occurrence scores and ranking loss under the registered seed. Keep the shared trunk pass and call the tower for the natural anchors and each used pool in the specified order, then concatenate the live scores for the existing loss and diagnostics. Add a small fixture that checks call sizes and order in both ordinary and fallback cells. [Model](model.py#L184), [design](DESIGN_SPECIFICATION.md#L53), [source plan](../../../research_plans/12-12/scheme_3/03_SCHEME_3_SPEC.md#L248).
2. **MAJOR — Formal dispatch uses a newly derived READY report without a successful CPU Stage 0 receipt.** Stage 0 calls the CPU suite before CUDA jobs. The normal Stage 1 path calls `audited_preflight()`, which recomputes READY from eight bounded CUDA receipts and the shared baseline panel. The recomputation ignores the Stage 0 closure and the CPU test result. Existing valid CUDA receipts can therefore authorize Stage 1 after a stopped or failed CPU preflight invocation. Require successful CPU evidence for the reviewed source in the formal preflight gate, while preserving reuse of valid bounded CUDA records. Add a dispatch check that exercises valid CUDA evidence with a missing or failed CPU result. [Dispatch](../common/dispatch.py#L407), [formal entry](../common/dispatch.py#L516), [readiness audit](../common/tournament.py#L1045), [design](DESIGN_SPECIFICATION.md#L96).

## 4. Corrections made

This review records the required corrections. The authorized review artifact is this report.

## 5. Verification and runner evidence

The common and Scheme 3 suite passed **64 CPU tests** with CUDA hidden in the dated Conda environment. The suite requires the dated repository root on `PYTHONPATH` when invoked from the suite directory because one copied baseline test uses the full repository import path. The supervisor already supplies it. The direct locked-baseline audit and the targeted tower-call reproduction ran read-only and in memory.

Stage 0 still requires the runner's isolated CUDA checks, six one-update dataset/arm smoke records, both 200-update primary benchmarks with complete validation, full-process residency and the updated queue estimate. These are execution evidence for the corrected revision. The pinned Stage 2 published ML comparison remains `INCOMPLETE` if the registered pool remains empty.

## 6. Run decision

Stage 0 and formal launches are blocked pending corrections and a fresh review. Formal dispatch then requires valid Stage 0 evidence.

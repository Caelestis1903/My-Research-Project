# Scheme 2 implementation review

## 1. Verdict

**FAIL** for implementation commit `8ecfc118e`. A trajectory alert aborts tournament replay and prevents the gate receipt from being written. The Stage 2 launch record also retains the Stage 0 throughput estimate where the shared protocol requires measured Stage 1 throughput.

## 2. Requirement-by-requirement verification

| Requirement | Verification |
|---|---|
| Architecture and capacity | KR uses 34 categorical tokens and MovieLens uses seven categorical tokens plus standardized age. Member inputs are 544 and 128 features. Wide uses widths 320 and 336. Dense counts for primary, wide, and uniform are 550,069, 556,742, and 530,514 on KR and 297,205, 300,854, and 290,962 on ML. Vocabulary counts match across arms at 89,504 and 393,984. Bias, LayerNorm, and initialization rules match the design. |
| Dispatch and masks | Task-major dispatch executes nonempty eligible towers. ML `d0t1` returns zero and its tower receives no gradient. Ordinary CPU groups preserve assigned-row order and skip empty private branches. Subset logits with dropout disabled agree with full forward on the assigned rows. Uniform logits equal the arithmetic member mean. |
| Schedule, loss, and gradients | Step 4 starts the joint schedule across epoch boundaries. Assignment uses the required SHA-256 bytes and consumes no RNG. The masked objective and detached utility, router conditioning, representation, and router BCE paths match the design. The independent gradient tests and primed Adam checks cover eligible joint gradients and inactive private branches. |
| Optimizer, clipping, and EMA | Coupled Adam decay covers tables, age slopes, and linear matrices. Biases, LayerNorm, and router codes have zero decay. Non-domain OOV rows stay zero. The worker clips globally only when a trigger norm exceeds five, preserves absent gradients, and updates EMA after the optimizer and model hook. |
| Data, RNG, and validation | The worker uses frozen Train and Validation files, exact row order, natural tails, FP32, and the locked cell masks. Primary and uniform share member initialization and dropout streams. Validation preserves RNG and uses the existing forwards for diagnostics. Online selection preserves the earliest unrounded maximum and supplies the EMA, E10, and E50 readouts. Atomic completion and the scalar-only write boundary passed CPU checks. |
| Baselines and carry-forward | The matrix imports 20 shared Stage 1 baseline records. A CPU manifest check passed for all 20 producer registrations, including the actual producer config, source, and trajectory digest code. The three locked KR archives each resolved to five seeds with 50 epochs. The ML carry-forward keeps the ten original Scheme 2 trajectories. The ML published reference remains an explicit incomplete comparison under the lock. |
| Five-seed gates and diagnostics | Gate inputs use equal-weight panels over 2022–2026. KR and ML cell thresholds use the prescribed strict Stage 1 and inclusive Stage 2 comparisons. Member selection uses the fused-selected epochs. Collapse checks use aggregate streaks and distinguish missing diagnostics from the expected uniform entropy. The paired CSV serialized all 38 registered columns. The trajectory-alert CSV fails as described below. |
| Dispatch and resource controls | The foreground supervisor selects cards independently, checks memory, power and RAM admission, keeps the registered batch size, and monitors worker PIDs and stop requests. The Stage 0 roster contains six CUDA smokes and two 200-step primary benchmarks. Stage 2 uses the Stage 0 queue estimate. |

All 66 common and Scheme 2 CPU tests passed under the isolated interpreter with the dispatcher's import paths. The suite exercised real first-batch ordinary and joint forward/backward on both datasets.

## 3. Bugs and deviations

1. **CRITICAL — Trajectory alerts abort Stage 1 or Stage 2 replay.** `_alerts` emits `carry_forward_from_stage`, `import_source`, and `artifact_hashes`, and `_ALERT_COLUMNS` omits all three. The strict `csv.DictWriter` raises `ValueError` as soon as it encounters a trajectory alert. An in-memory call using the actual row builder and CSV schema reproduced the failure with `ROUTER_ENTROPY`. The expected uniform-router entropy generates this alert in Stage 2. `main` writes the alert CSV before the stage and final decision receipts. Align the emitted fields and CSV schema, and exercise replay serialization with a trajectory alert. [Alert rows](../common/tournament.py#L667) [CSV schema and write order](../common/tournament.py#L1023)
2. **MAJOR — The Stage 2 queue estimate ignores recorded Stage 1 throughput.** Formal dispatch writes the same `queue_estimate` from audited Stage 0 evidence for both stages. The shared protocol requires replacing the estimates with measured Stage 1 throughput before Stage 2 launch. Use the audited Stage 1 timings to record the estimate for the registered Stage 2 queue before deployment. [Formal dispatch](../common/dispatch.py#L465) [Shared Stage 2 compute budget](../../../research_plans/12-12/00_SHARED_HARNESS_AND_TOURNAMENT_SPEC.md#L296)

## 4. Corrections made

This review records findings in `REVIEW.md`. Implementation corrections remain with the coder.

## 5. Remaining verification

The run stage owns six CUDA smokes, two 200-step CUDA benchmarks, NVML and allocator measurements, and the recorded Stage 0 queue estimate. Formal audits still require completed producer attempts and Scheme 2 run records. The current archive lock provides the full KR reference panels and leaves the published ML comparison incomplete.

## 6. Run clearance

**Formal experiments remain blocked.** Fix the replay and Stage 2 throughput issues, obtain independent clearance, and complete Stage 0 before Stage 1.

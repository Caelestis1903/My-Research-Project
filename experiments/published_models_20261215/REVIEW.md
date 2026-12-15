# Shared runner and STEM review

## Verdict

**FAIL.** A cache hit can supply different samples or labels under the original EXP068 split fingerprint. Formal runs are blocked until the loader verifies the split arrays it returns.

## Requirement verification

- **EXP068 population and metrics.** The runner calls the unchanged `original` population loader. It uses float32 sigmoid probabilities and the unchanged six-cell AUC, LogLoss and support calculations, including the −100 log floor. The selector computes `math.fsum` over six finite AUCs. The cache exception is documented below.
- **Routing, selection and budget.** STEM trains independent two-task domain members with disjoint parameter and seed streams. Original row IDs and tail batches are preserved. Evaluation sends `y=None` to forward and checks each label is scored once. Every completed epoch yields one synchronized validation result for the tuple of members. Strict improvement preserves the earliest tie. The two seed-2022 rates use the same schedule, with published-rate priority on a tie. STEM settings match the approved four-epoch minimum, three-validation patience and twenty-epoch cap.
- **STEM architecture, loss and gradients.** The implementation matches the pinned source recurrence and the specified local adaptation. Per-field task and shared chunks feed their own experts, and the task gate reads `h_t + h_S`. The opposite-task expert contributes to forward while its supervised gradients are zero. Gradients reach the own and shared expert and embedding paths and the gate coefficient for the opposite expert. The shared branch, two logit towers, summed task BCE, categorical L2, initialization, clipping and plateau scheduler match the specification.
- **Freeze and RAM state.** Both seed-2022 candidates finish before the winning LR and five-seed matrix are frozen. Per-seed selection binds source, population, validation, selected index and state hashes. The Test adapter checks those hashes before opening held-out scoring arrays. This order matches the original EXP068 per-seed authorization. CPU fixtures verified optimizer and RNG restoration and bitwise-identical STEM member predictions after restoring selected weights. Model states stay in RAM.
- **Measurement and preservation.** The runner records commands, backend, seeds, route parameters, observed labels, optimizer steps, objective components, validation points, stop reasons and per-stage costs. The reused historical population and metric source tree matches the pinned EXP068 revision. Adapter-specific findings are reported separately.

## Deviation and corrections

- **MAJOR — cached files are not bound to the sealed split fingerprint.** `data.py:63–95` compares manifest metadata with pinned values and loads the `.npy` payloads without verifying their contents. The original EXP068 cache verified reused files. In a temporary synthetic fixture, replacing `val_y.npy` after publication caused the next invocation to consume the new labels while keeping the old Validation fingerprint. The same loader path supplies Test and can produce a receipt with the stale fingerprint. Verify the audited ordered split fingerprint against the actual arrays before returning each role. The held-out verification belongs after per-seed authorization.
- No code changes were made in this review.

## Run readiness

The isolated CPU environment passed all six shared STEM tests. Formal data parsing, CUDA and Test inference remain unverified in this review. Recheck the cache failure on a synthetic fixture after the correction before starting formal runs.

## Independent follow-up review

**PASS.** Both major findings are resolved. The shared runner and STEM are cleared for formal runs under the approved EXP068 gate. Each other model requires its adapter verdict.

- **Population and Test gate.** `Population._arrays` recomputes the audited ordered fingerprint over the loaded features, labels and original row IDs and compares it with the pinned role fingerprint. The fixture rejected each of the three modified Validation payloads on a cache hit. Train and Validation loaded with the synthetic Test label file absent. A separate mocked endpoint rejected modified selected weights before calling the Test loader and reached that loader only after writing the authorization receipt for the intact seal. The original EXP068 report specifies a frozen configuration and matrix followed by per-seed selection and Test. [EXP068 report](../../research_reports/2026-11-03_overnight_AB/FINAL_REPORT.md#1-完成范围审计与实验身份)
- **RAM restore.** `Member.restore` clones the saved optimizer tensors before calling PyTorch. The CPU regression advanced Adam after the first restore and then verified that a second restore exactly recovered the selected model, optimizer, RNG, shuffle and step state across all three STEM members. This closes the shared Adam finding in the [MPT-Rec review](MPT-Rec/REVIEW.md).
- **Routing, metrics and STEM.** All nine targeted CPU tests passed. The suite rechecked natural-row and tail coverage across the three routing modes, label isolation during forward, earliest strict selection, five-seed freeze, equality to the upstream STEM layer recurrence, and both task gradient paths. The frozen EXP068 source tree still matches its pinned revision. The original review’s checks for STEM configuration and cost recording still apply.

This follow-up updated the review record. Formal data parsing, accelerator execution and authorized Test inference are run-stage checks.

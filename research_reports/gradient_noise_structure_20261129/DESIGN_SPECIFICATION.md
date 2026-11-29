# RV-GNSA design specification

**Disposition `STOPPED_AT_S0_MISSING_EXP075_STATE`.** The read-only S0 audit verified the EXP075 training source, configuration and data provenance. It found zero accessible authenticated EXP075 model snapshots and zero historical Adam snapshots. S1 and S2 are blocked by their input requirements, S3 and S4 were not triggered, and Test remains sealed. The [source and state manifest](S0_SOURCE_STATE_MANIFEST.json) records what was verified and how the gate was applied.

## 1. Research question

At the same historical EXP075 model state and natural Train batch, does the conditional mean of the AXIS-IID2 data gradient agree with AXIS-EVEN? If it does, which independently generated residual statistics are sufficient to reproduce the IID2 distribution of one-step Adam updates at that state?

EXP075 supplies the motivation. KuaiRand selected fixed-EMA Macro AUC for IID2 versus CLEAN was +.001269552, with two of five seeds positive and a 95% paired interval of [−.005028929, +.007568033]. This is weak evidence of a performance difference. It supplies neither a fixed-state noise estimate nor an Adam mechanism result.

## 2. Hypotheses

- **H1, global scale.** A single zero-mean noise RMS reproduces the one-step update distribution within the frozen tolerance.
- **H2, heterogeneous scale.** Global matching fails, and group or coordinate variance matching closes the update gap.
- **H3, joint direction or marginal shape.** Diagonal matching fails, and an isolated change in cross-coordinate structure or marginal shape closes the gap at matched second moments.
- **H4, temporal dependence.** One-step distributions leave a reproducible moment gap over a verified sequence of consecutive updates. A matched time-block control closes that gap relative to independent resampling.
- **H5, implementation or expectation mismatch.** At fixed state, the two canonical paths differ in gradient expectation because the support, reduction, derivative path, or non-view state is inconsistent.

## 3. Variables changed

S1 varies the view signs only. EVEN uses an antithetic pair per row and task. IID2 draws each sign independently per row, task and replica. S2 replaces the IID2 residual with an independently generated residual on the EVEN gradient and varies only the statistic matched at each level. S3, if triggered, changes gradient-noise generation only and uses the lowest sufficient independent control.

## 4. Variables held constant

Within a diagnostic stratum, use one authenticated EXP075 **online** model state including buffers, one natural Train batch in identical row order, the same training mode, fixed non-view RNG, shared detached base perturbations, original feature/label mapping, and the original BCE weights and reduction. Keep the source backward semantics and stable parameter ordering. Use the same pre-update optimizer moments, counters and parameter groups for every S2 draw.

Cover the frozen MovieLens-1M and KuaiRand-Pure protocols, M3oE fixed1, Sample objective, FP32, natural splits and seeds 2022–2026. Retain the 40,960 batch and natural tails, 50-epoch horizon and original Adam and fixed EMA clocks if a formal arm is triggered. Use Train only for diagnostic measurements and noise estimation. Any S3 report uses Validation for earliest peak six-cell Macro AUC selection, separately per seed, arm and readout. Report LogLoss at that epoch and the corresponding six cells.

## 5. Algorithmic definition

Let `d[i,t]` be the detached EXP075 NDP-A perturbation at fixed model state and batch and `b[i,t](s)` the target-task BCE from the source view with signed perturbation `s d[i,t]`. The source uses `L = .75 C + .25 V`, where `C` is mean BCE over the `2B` clean row–task entries and `V = sum(i,t,r) b[i,t](s[i,t,r])/(4B)`. Both arms use identical label support, task scope and replica masses. The all-zero case directly evaluates source CLEAN BCE.

For an IID2 draw, each signed view is equally likely to use either endpoint. The canonical row-wise M3oE forward, including per-row LayerNorm and detached gate input, has no configured cross-row normalization or non-view stochastic layer in this path. The full gate derivative is used only for the common detached probe. Thus, with the source state, reductions, detach semantics and non-view state held fixed, finite averaging gives `E[L_I | θ,B] = L_E` and `E[g_I | θ,B] = g_E`, where `g` denotes the gradient produced by source autograd with those stop-gradient paths. Equality is algebraic under these conditions. A fixed-state Monte Carlo check measures numerical agreement. Conditional task-residual cross-covariance is zero under independent task signs and additive task gradients. Revisit it only if a reproducible discrepancy or a source audit finding supplies a concrete reason.

Set `e = g_I − g_E`. For the source coupled Adam, the effective input for an active parameter is `h = g + wd·θ`. From the same `(m,v,s)`, compute `m' = β1 m + (1−β1) h`, `v' = β2 v + (1−β2) h²`, `s' = s + 1`, and the source bias-corrected update. A missing gradient skips the parameter and its counter. An explicit zero gradient stays active. Under mean agreement, IID2 increases the expected next `v` coordinate over EVEN by `(1−β2) Var(e)`. Non-diagonal dependence can change joint updates and function responses. Compare update draws directly because normalizing by the second moment is nonlinear. Equality of the full conditional transition law, including relevant history, gives equality of path distributions under common deterministic state updates.

## 6. Affected modules and provenance

The actual EXP075 entry is `experiments/task_axis_even_views_20261116/runner.py`. The worker calls `core.py::train_step`, which uses `core.py::make_replicas/losses`, the NDP-A probe in `experiments/auxiliary_objective_attribution_20261115/stage2/core.py`, and the view forward in that package’s `core.py`. The frozen v3 factory is reached through `experiments/conditional_information_momentum_20261102_v3/protocol.py` and its vendored view/model modules. EXP083 calls the same factory lineage through its own runner and applies its own objectives, optimizers and storage. The manifest gives the pinned byte identities, function lines, scheduler and worker invocation evidence, and snapshot lifecycle. The generic `m3oe/MDMTRec/trainers/ctr_trainer.py` sits outside the historical worker call chain.

A state-qualified S1 would add one standalone read-only diagnostic entry point under `experiments/gradient_noise_structure_20261129/` with outputs under the current research report directory. The current stop disposition leaves that entry point unimplemented.

## 7. Conditional implementation requirements

1. Bind each real snapshot to the EXP075 source/config/data identities, run key, seed, epoch, step, exact online state hash and parameter schema. Prioritize E10 and E50, with selected online as an additional, deduplicated endpoint. The plan supports an authenticated EXP075 state at another eligible historical epoch or a different authenticated EXP075 capture with the necessary payload and early/late coverage. A selected EMA tensor set cannot supply the online state for Adam. A digest, initialized state, reconstructed trajectory or EXP083 payload cannot supply EXP075 tensors.
2. Restore a clone in memory and choose a natural full Train batch with verified ordered row IDs. Predeclare the batch rule before inspecting any gradient. Use the canonical loader sequence where available, with the same ordered batch for both arms within a stratum. Generate the common probe once under its source derivative semantics. Preserve the source reduction and all-zero branch and collect gradients without calling an optimizer or EMA step.
3. Repeat IID2 using private device generators with the source Rademacher law and a versioned diagnostic draw index in the key. Keep the source key for provenance/replay checks. Start at K=64, then consider 128 and 256 only if needed. Stream the mean and second moments in FP64 using Welford or blocked sums. Include missing-gradient masks, with a fixed observed support where required for noise controls. Assign every named parameter to one verified group and retain a per-task view-gradient decomposition when source additivity supports it.
4. Freeze the normalized gradient-mean tolerance and interval estimator before examining IID2 draws. Ask whether the confidence region supports zero and fits within the tolerance. Quantify MC precision separately from seed-level variability. Advance only when global RMS relative MC SE is ≤5%, key group variance relative error is ≤10%, and the gradient-mean audit passes. Report an unresolved estimate at K=256 if precision remains inadequate.
5. S2 additionally requires actual pre-step `exp_avg`, `exp_avg_sq`, per-parameter `step`, and the matched optimizer flags and parameter mapping from an authenticated same-boundary continuation state. Restore a fresh clone of that state for each draw. Use distinct fit and evaluation samples and disjoint view and noise RNG namespaces. Measure noise-match error separately from update-match error. Freeze practical equivalence tolerances after the IID2 calibration distribution and before formal control comparisons. Stage actual-gradient and function-response comparisons at the same diagnostic state.
6. S3 requires stable and actionable S2 evidence, an independently estimable Train-only noise rule, and a separately frozen configuration, reviewer approval and supervised run. Reuse eligible historical references. Preserve Test sealing, the source EMA clock and compute accounting. S4 requires separate evidence of actionable Affinity–Diversity differences. Neither trigger is satisfied by S0 provenance.

## 8. Required and conditional comparisons

S1 is EVEN versus IID2 at identical state and batch, with zero-delta CLEAN identity as a correctness control. S2 starts with EVEN, IID2 and independent global Gaussian noise. If global noise fails, advance to group Gaussian and then coordinate Gaussian. Stop at the first level meeting all frozen update-match tolerances. Where needed, isolate low-rank/block structure from marginal shape by holding the compared marginals or covariance constant where feasible. A shape-only resampling control draws independently by coordinate or declared group from a separate Train fit set. Whole-vector resampling can preserve joint structure, so it cannot by itself identify a marginal-shape effect. Time-block controls require authentic consecutive history. E10/E50/selected fingerprints do not encode a time series.

If triggered, S3 is EVEN, historical IID2 and one EVEN+NOISE arm, with a compute-matched control where different forward budgets confound the comparison. Use the parent-specific AUC advancement thresholds in the plan (+.002 versus the base or +.001 for a direct-parent improvement), with every cell ≥−.001. Report AUC and LogLoss separately.

## 9. Logging

Record source commit, blobs and SHA-256, effective config and split identity, package/runtime identity, dataset/seed/arm/readout, epoch/step, ordered batch row-ID digest, model/buffer, optimizer, EMA and RNG hashes where available, parameter-group mapping and tensor/None counts. S1 logs loss, relative mean gradient gap, global and group RMS, coordinate variance summaries, marginal diagnostics, MC uncertainty and cost. S2 adds each control’s match errors, moment changes, update RMS/cosine/relative L2 and six-cell local logit/probability/ranking responses. Local function changes use held-fixed Train inputs and remain distinct from Validation metrics. Use seed as the performance inference unit, with paired mean, sample SD, 95% t interval and positive-seed count. Track elapsed time, forward calls, memory and stopping reason.

## 10. Reviewer acceptance

For the current disposition, independently verify the historical source chain, archive contents, snapshot retention and present liveness checks. Accept the early stop if no eligible EXP075 online tensor state is accessible. For a future eligible implementation, require exact zero-delta CLEAN identity, canonical backward and task-scope agreement, a numerical derivative check with detach and probe inputs held fixed, reproducible private RNG with source and loader state unchanged, and a Train-only smoke run. For S2 require step and parameter mapping checks, one-step agreement with source PyTorch Adam under actual flags and gradient masks, independently generated controls, and unchanged source model/Adam/EMA state hashes. A distinct implementation reviewer must pass the code before execution.

## 11. Falsification and resulting decision

- Bias beyond the frozen tolerance with adequate MC precision rejects gradient-mean agreement on the affected path. Investigate H5 before testing sufficiency.
- A precisely estimated global-control mismatch falsifies H1 for that stratum. If group and coordinate controls fail to close the gap beyond MC error, the H2 prediction fails at the tested resolution.
- With matched second moments, a marginal-shape control that fails to reduce the gap leaves H3 unsupported. A reproducible non-diagonal effect would be evidence about joint updates and local response. A temporal control must improve over the matched independent control on authenticated consecutive steps to support H4.
- Failure to reproduce across seeds or training stages narrows a local sufficiency claim. A formal arm that misses the AUC or six-cell gate closes advancement under the registered criteria.

Plan 05 requires S0 to pass before S1, and plan 07 §2 directs the corresponding stages to stop when required historical state cannot be recovered. The weaker case in plans 04 and 09, model-only S1 with S2 blocked, requires actual authenticated model tensors. S0 found no such tensors in the legal storage or archive evidence. This early stop establishes the evidence boundary. H1–H5 remain untested empirically.

Sources. [Execution specification](../../research_plans/26-11-29_gradient_noise_structure/CODEX_EXECUTION_SPEC.md) · [Stage gates](../../research_plans/26-11-29_gradient_noise_structure/05_EXPERIMENT_MATRIX.md) · [Runbook](../../research_plans/26-11-29_gradient_noise_structure/07_EXECUTION_RUNBOOK.md) · [Decision rules](../../research_plans/26-11-29_gradient_noise_structure/08_METRICS_AND_DECISION_RULES.md) · [EXP075 report](../task_axis_even_views_20261116/REPORT.md) · [EXP083 Validation report](../three_directions_20261128/FINAL_REPORT.md).

# EXP093 independent implementation re-review

## 1. Verdict

**PASS WITH FIXES.** The coder has corrected both Relevant findings from `REVIEW.md`. The current implementation is approved to enter the supervised RUN stage, beginning with population preparation and the population audit required by DESIGN.md §7. Actual training remains contingent on the existing population approval, and diagnostic Test readout retains its separate five-seed group authorization.

The re-review checked `DESIGN.md`, the three original implementation reports, `REVIEW.md`, `CODER_FIXES_1.md`, the current source and synthetic tests, and archived configuration and source receipts.

## 2. Requirement-by-requirement verification

| Requirement | Verification | Result |
| --- | --- | --- |
| Source-specific CSV inference (§5.3) | `population.py:79–123` now uses default `pd.read_csv` inference on X-only columns for ML and the typed KR populations. ML D receives the same parsed frame as the ML source-style arms. KR D receives its explicit historical types via `historical_types=True` in `_prepare_base_arms`, with string, float32, int32 and tab int8 handling. Parser modes, inferred dtypes and warning messages accompany the population's manifest and audit. | Pass, finding 1 corrected |
| Direct typed encoding and fit scope (§5.3) | `population.py:135–213,335–369` invokes `LabelEncoder.fit_transform` for full-domain X. T fits the specified local Train scope, ML uses 0-based categories and a tail OOV slot for T, and KR uses +1 with 0 reserved. Dense age uses `MinMaxScaler` for typed ML. Historical D retains the original encoder and scaler. | Pass |
| Unresolved repeated occurrences (§5.2) | `alignment.py:177–233` continues to resolve distinct X before selecting permitted labels, checks within-source X/y equivalence for repeated permitted rows, and rejects unresolved fitting-role or boundary-straddling groups. Unresolved repeated keys wholly in E_order/A Test keep the occurrence permutation and yield the explicit sorted canonical-ID exclusion list, verified matched count and excluded count. | Pass, finding 2 corrected |
| Raw matched source audit (§5.2) | `alignment.py:235–258` builds verified author positions from the exclusion receipt and calculates all raw-field differences, missing differences and category correspondence on those positions. Each field carries matched and excluded support. Empty verified support produces NA for the category bijection. `population.py:511–520` passes the actual duplicate receipt and keeps the lawful Train/Validation label diagnostic. The receipt is incorporated in `AUDIT.json` by `prepare_all`. | Pass |
| A authorized Test comparison (§5.2, §7) | `population.py:730–811` loads the exclusion list from the admitted audit for canonical A. The label audit intersects A Test with G/D Train and Validation, deduplicates that permitted union and removes the unresolved correspondence from comparison. Per-domain output includes native A Test rows, candidate lawful P3 overlap, verified matched rows, excluded ambiguous rows, the excluded lawful intersection and both task disagreements. The endpoint returns all native A Test rows and A labels in their source order. Independently identified A still reports unavailable P3 comparison. | Pass |
| Natural partitions, event mapping and support (§5.1–5.2, §8) | `population.py:54–74,320–405,430–564,611–663` preserves floor boundaries, natural within-domain order, original source identities and separate domain sidecars. G uses historical identity and fit arrays. D/T/E share ordered roles, E_order uses the P3 permutation, and A uses its own X/y. The corrected Test-only exclusion list affects matched source comparisons while role membership and fitting scope remain intact. P3 reconstruction and fixed source checks remain in the approved preparation path. Common Validation masks use canonical IDs and task-specific label equality. | Pass, actual population verification during preparation |
| Fixed recipes, historical baselines and routing (§3–4, §6) | `matrix.json` and `runner.py:36–57,123–210` fix 120 trajectories, five seeds and the four archived candidates. Independently resolved LR values were .01/.001 for ML PLE/MMoE and .0003/.0003 for KR PLE/MMoE. Historical batch and epoch settings match DESIGN. PhysicalPacked supplies explicit physical domains, including when local model-domain encoding is zero. S uses its fixed source representation and optimizer settings. Historical model constructors, loss, optimizer and natural-tail batching remain shared. The prior review's one-epoch G equality evidence is supported by rerunning the same synthetic tests on the corrected implementation. | Pass |
| Training gradients, stages and freeze (§4, §7) | `runner.py:183–348,395–478` builds the independent members, optimizes all model parameters through historical PLE/MMoE losses and retains task routing. Epoch coverage is checked. Strict improvement retains the earliest maximum six-cell Validation Macro AUC and the original E50 extension/E75 review. E1/E10/selected/last diagnostics reuse the respective predictions. Only E on ML and A on KR qualify for five-seed group Test. Source/population receipts, selected epoch, states and approval are verified before Test-label access. | Pass |
| Scoring and tabulation (§8–9) | `metrics.py` and `tables.py` retain the independently verified FP32-sigmoid to float64 BCE path and log floor −100, independent one-dimensional sklearn losses, positive-only 1.6.1 two-dimensional loss, row-normalized 1.2.2 loss and actual installed list-path scoring. Physical-domain masks, pooled weighting, calibration, common-support NA rules, native and common contrasts, model interactions and paired five-/four-seed statistics match the design. Formal archived results and diagnostic endpoints retain distinct identities. | Pass |
| Baseline/source identity and resource logging (§6, §9) | Independently executed `runner.source_receipt` against the fixed matrix and historical dependencies. The receipt verified and recorded 82 source/archive files. The original G replay, formal endpoint and successful synthetic five-seed integration evidence from the first review remains applicable. The current source includes the corrected population and alignment code. | Pass |

## 3. Bugs and deviations

| Classification | Finding | Disposition |
| --- | --- | --- |
| Relevant (major) | Source-default CSV inference previously replaced by `low_memory=False`. | Corrected by the coder. The synthetic 160,001-record mixed ZIP test reproduces the original default parser behavior, and the typed KR test verifies source-default parsing alongside historical D's explicit map. |
| Relevant (major) | Unresolved Test-only duplicate occurrence pairs previously entered raw and authorized label comparisons. | Corrected by the coder. The canonical exclusion receipt drives both comparisons, with verified and excluded support recorded. The native A endpoint remains complete. |
| Critical | Current blocking issue | None found. |
| Irrelevant | Absence of the authors' PLE training script, actual Table 2 ordered split and scoring version. | These are the source limitations already represented in DESIGN. The user-confirmed author CSV supplies the A population, and the protocol diagnoses the specified source and historical configurations. |

## 4. Corrections and verification

Both corrections are present in the actual code. This reviewer wrote only this review report.

The complete pinned-environment test suite passed **31/31 tests in 3.88 seconds**, including the three added population regressions and the pre-existing trainer, scoring and tables checks.

```bash
export CONDA_ENVS_PATH=/home_new/xzf/envs/ple_protocol_20261218 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
conda run --no-capture-output -n phase0-3-env python -B -m pytest -p no:cacheprovider -q experiments/ple_protocol_20261218/tests
```

Independent additional checks in the same environment used synthetic data and archived configuration receipts.

- An author-format CSV with an excluded tab, numeric-looking tags and sealed synthetic label tokens verified source-default X-only parsing, original filtered source-row positions and direct sklearn category encoding for each sparse field.
- A raw-source comparison with two unresolved occurrence IDs and two verified IDs returned the correct support and zero verified differences. Swapping the two arbitrary occurrence assignments produced identical comparison results. An all-excluded comparison returned zero matched support, the full excluded count and an undefined category bijection.
- The supplied held-out duplicate integration test exercises actual role-array serialization and authorized A readout. The two ambiguity-excluded occurrences have distinct P3 labels available in G/D. The audit reports three candidate lawful P3 rows, one verified row, two excluded lawful ambiguous rows and zero verified label disagreements, while the native A Test rows and labels remain unchanged in source order.
- The four archived recipes and historical dependency receipts resolved successfully. Historical model and results paths showed no working-tree changes during inspection.

## 5. Remaining verification

The supervised RUN preflight must establish actual input hashes, expected per-domain counts, source-parser receipts and encoder/scaler identities, reconstructed P3 event and permitted-label correspondence, author permutation and duplicate support, role overlaps and cache identity. A concrete source parser or mapping failure follows the affected-population procedure in DESIGN. Actual G CUDA curve reproduction, GPU/RAM admission, S capacity and runtime remain RUN-stage observations. The checks for this re-review used synthetic input and existing archive receipts exclusively.

## 6. Safe to run?

**Yes.** Both implementation blockers are resolved. Enter supervised population preparation, review the resulting audit, and proceed with the fixed matrix upon the existing population approval. Only the independently frozen and authorized ML E/KR A model groups may read their own diagnostic Test labels after completion of their five Validation trajectories and budget/state verification.

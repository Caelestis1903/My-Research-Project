# Shared worker implementation handoff

The worker retains Scheme 2's manifest, evaluation, CSV, and success receipt schema for Scheme 3. `common.config` exports `PRIMARY`, `CONTROL`, `NO_BRIDGE`, `PAIR_K=16`, and `CALIBRATION_BATCH=128`. The resolved configuration has `family="scheme_3"`, `pair_k`, and `calibration_batch`. The CLI accepts `--pair-k 16 --calibration-batch 128`. The source and trajectory ID formulas retain their pinned Scheme 2 inputs, with the common and Scheme 3 runtime source hashes and the new resolved configuration. Stage, output, device, and attempt reason remain outside `config_id`.

For Scheme 3, `run_manifest.json` also contains `scheme_3_fit` from `prepare_training`, `parameter_counts` (`vocabulary`, `dense`, `total`), and `bridge_scales` (list of three effective FP32 scales from the model). The `feature_schema` field is the unaugmented frozen schema.

In `epoch_NNN.json`, the existing `train` includes `ranking_forwards`, `calibration_forwards`, `objective_step_count`, and `objective_calibration_label_count`. `objective_reduction` is `optimizer_step_mean_with_calibration_eligible_label_mean`. `train.objectives` has `loss`, `rank_loss`, and `calibration_bce`. The first two use equal update weights, and calibration BCE uses eligible calibration-label counts. `train.valid_labels` counts all eligible natural labels. `diagnostics.training` and `diagnostics.validation.{online,ema}` use the flat keys in Design §9. Excluded fields use JSON null. The CSV flattens them as `training_*` and `validation_{online,ema}_*`. The step reducer sums preclip `shared_grad_norm` and takes the maximum of `max_added_rows_per_step` before finalization. The step context also includes the formal `seed`.

The existing `alerts`, `unexpected_collapse`, and `module_status` fields describe the individual trajectory. The routing gate uses the full five-seed panel. `_SUCCESS.json` keeps `validation_epochs_csv_sha256`, `diagnostic_scalars_csv_sha256`, and `epoch_json_sha256` keyed by the 50 `epoch_NNN.json` names. Selected, E10, and E50 receipt endpoints retain the existing `epoch`, `online`, and `ema` objects. Their raw ranking diagnostics are in the matching digest-bound epoch files.

The existing `preflight.json` timing and residency fields remain available. The Scheme 3 receipt also contains `first_update_startup_seconds`, `train`, `diagnostics.training`, and validation metrics and raw diagnostics for each full benchmark inference view. Smoke completes the first validation batch in each view.

Formal CUDA workers emit one flushed `SCHEME3_FIRST_UPDATE_COMPLETE` line after the first optimizer and EMA update and a CUDA synchronization. The supervisor can use the line to re-sample full-process residency before clearing pending startup.

# CODER IMPLEMENTATION REPORT

## Changes

- Imported the shared harness, archive lock and importer, baseline helper, and relevant tests from `f16c200bd29e6ef953a90f8b685e6606bce32b4d`.
- Bound Scheme 3 fit metadata, fit-relative batch fetch, natural step context, preclip shared and global gradient diagnostics, fixed clipping, post-Adam EMA, and same-forward raw validation readouts to the worker. Validation transfers the auxiliary rank tensor to CPU once per view for rank metrics.
- Recorded fixed launch settings, fit and model provenance, scalar preflight and epoch outputs, per-trajectory alerts, and the formal success receipt digests. Added the first-update marker for supervisor admission.

## Checks

- 34 CPU tests passed in the dated environment with CUDA hidden. The checks cover the worker, row order, EMA, metrics and selection, Train/Validation whitelist, write boundary, and the pinned baseline helpers.
- Parsed all 21 owned Python files. In-memory CPU integration verified the first natural update and both full validation views on KuaiRand holdout (coupled) and MovieLens official (primary). It checked fit provenance, dense counts, calibration denominators, gradient probe behavior, and the raw validation hook.

## Remaining verification

The independent review and CUDA Stage 0 remain pending. The CUDA startup marker, resource measurements, and formal trajectories require those stages.

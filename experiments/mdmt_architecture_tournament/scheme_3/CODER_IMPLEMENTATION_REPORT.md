# CODER IMPLEMENTATION REPORT — Scheme 3 model

## Worker interface

- `prepare_training(fit, dataset_spec, valid_cells)` returns in-memory state and JSON-safe metadata with `domain_mass` and `class_counts`. Pass the metadata to model construction as `dataset_spec["scheme_3_fit"]`. Read the effective multipliers separately from `model.bridge_scales.detach().cpu().tolist()` for the manifest.
- `prepare_step(state, batch, step_context, fetch_fit_batch)` uses the formal `step_context["seed"]`, one-based counters, and aligned CPU domain, label and mask arrays. It uses the fit-relative fetch callback once and stores the transient context under `step_context["scheme_3"]`.
- `compute_loss` returns the scalar loss and detached `rank_loss` and `calibration_bce` components. The worker uses the `calibration_labels` counter from `collect_diagnostics` to weight epoch calibration BCE. Aggregate the keys from `collect_diagnostics` by sum, except `max_added_rows_per_step`, which uses the maximum across the epoch. Pass the sum of per-step preclip shared norms as `sums["shared_grad_norm"]` to `epoch_diagnostics`.
- `parameter_counts(model)` returns `vocabulary`, `dense` and `total`. Model construction receives the initialization seed separately and reads `arm` and `dropout_seed` from the resolved config. The local dropout generator initializes lazily on the ranking input device.

## Implementation

- The ranker implements the 16-wide schema adapter, 192-wide residual trunk, eligible ranking towers and monotone per-cell calibrators. The dense totals are 454,914 for KuaiRand and 341,655 for MovieLens. The fixed bridge returns its input bitwise and scales only the backward gradient into the shared trunk on the ranking pass.
- Fit-relative class pools use the registered PCG64 streams. The ranking forward packs the natural rows and used sampled occurrences through one trunk call, then scores each cell's natural anchors and sampled groups in order. The pair loss reuses live pool scores across anchor terms and uses the prescribed fallback cross product when a cell has no natural anchor.
- The calibration subset uses its independent PCG64 stream and a bridge-free, dropout-free ranker call. The gradient probe runs on the existing calibration graph at the first update of each epoch. Validation returns calibrated logits and same-forward raw logits. Raw AUC uses SciPy average ranks, matching the tie treatment in the common metric.
- Adam partitions all parameters across the five prescribed groups. Training diagnostics retain the pair-score gradients through the ordinary backward and discard the step context after collecting their scalars. Coverage uses one in-memory Boolean flag per fitting pool entry.

## Checks

- Scheme 3 CPU suite passed all 11 tests with CUDA hidden. It exercised the frozen KuaiRand holdout and MovieLens official first-batch paths, the three matched arms on fixtures, missing-label and fallback pairs, exact RNG draws, the bridge, calibration isolation, EMA pairing and Adam decay groups.
- Python AST parsing passed for all eight Scheme 3 Python files. The example CLI showed the three registered arms and required `--pair-k 16` and `--calibration-batch 128` in the dated environment.
- CUDA behavior, Stage 0 resource measurements and formal trajectories remain for the reviewed runner. The CPU checks created no run artifacts.

# CODER IMPLEMENTATION REPORT — EXP093 training and integration

## Changes

- `matrix.json` fixes the 12 dataset/arm pairs, two models, five ordered seeds, historical recipe references, S overrides, and the two eligible diagnostic Test arms. The four referenced archive configurations match DESIGN.md (ML PLE R1, ML MMoE C1, KR PLE/MMoE C4).
- `runner.py` reuses historical MTL model constructors, Member, Adam settings, RNG capture and restore, natural tail batching, training objective and EXP068 metrics. Domain-local packs preserve canonical row order, and PhysicalPacked supplies a separate physical-domain tensor in each Batch. G, D, T, E, E_order and A use historical model initialization. S uses the existing FieldEncoder/ExtractionLayer/linear/relu_mlp with source embedding std and scalar age; the inherited model forward/loss is unchanged.
- The three independent physical models train together each epoch. The earliest strictly greatest six-cell Validation Macro AUC determines the selected CPU RAM states. E1, E10, the selected epoch and last epoch reuse the probabilities from their original Validation forward pass. Each seed JSON preserves the full history, model geometry and initial hashes, route seeds and batch-order identity, update counts, raw metrics, diagnostic aggregates and timing. The historical E50 extension and two-at-E75 budget-review rule are retained.
- G records historical same-candidate, same-seed, same-epoch Validation deltas, selected and last epochs. An absolute delta exceeding 1e-5, selected epoch difference or last epoch difference triggers a recorded review indicator for the orchestrator. This is an implementation comparison threshold.
- Source receipts cover new source/config/tests, the approved design, archived recipes and G curves, and historical dependency hashes verified against EXP091/092 source receipts. Prepare records the shared population audit SHA-256, source receipt, explicit source paths and file identities. Train requires the orchestrator's matching population approval and verifies identity at group freeze.
- Only ML E / KR A groups retain five selected seed states for Test. After writing CONFIGURATION_FROZEN.json, the process waits for its group-local APPROVE_TEST.json with the matching freeze SHA-256, polling at five seconds within a configurable timeout. The group rechecks source, population, budget, seed files, earliest peak and retained state hashes; TEST_AUTHORIZED.json precedes any Test-label request. The endpoint restores each seed's state and computes metrics from one prediction pass. A's authorized label audit is emitted and saved. The other arms finish at Validation.
- The process emits fit_start and first-epoch per-route pilot_memory events for the supervised resource scheduler. CUDA admission, 8 GiB session limit, and actual OOM handling belong to the current-conversation runner. The group logs failures and completed seeds. Model, optimizer and checkpoint files are absent from the result format.

Integration contract: `/home_new/xzf/ple_protocol_20261218_run/preflight/API.md`. Population preparation/diagnostics and aggregate table modules are owned by the other implementation workers.

## Basic checks

Using the pinned environment, the following synthetic tests passed (9 cases, 2.06 s):

```bash
cd /home/xzf/Code/othermodels/baselines_20261217
export CONDA_ENVS_PATH=/home_new/xzf/envs/ple_protocol_20261218 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
conda run --no-capture-output -n phase0-3-env python -B -m pytest -p no:cacheprovider -q experiments/ple_protocol_20261218/tests/test_runner.py
```

- G synthetic historical comparison for both models matched initial and after-one-epoch state hashes, objective, per-domain coverage, natural tails and all six AUC/LogLoss and Macro metrics.
- Local model-domain value zero still yielded physical 0/1/2 routing in the batch and Member positions.
- S geometry for both datasets and models matched ML 113 and KR 544 input dimensions, fixed optimizer recipe and sparse initialization distribution.
- A synthetic constant Validation Macro AUC curve chose E1, stopped at E20, retained the expected E1/E10/selected/last stages and state hashes.
- A missing or wrong group approval timed out without authorization; matching approval succeeded. A rejected verification prevented Test-label access.
- Both `train.py prepare --help` and `train.py train --help` executed from the examples directory. Reading the four effective historical configurations and verifying their archive source hashes succeeded.

## Integration commands

Use the actual examples directory and adjust cache/raw paths if the supervising runner has set a different external run root. All five seeds run sequentially within a single group process. The following illustrates ML E PLE.

```bash
cd /home/xzf/Code/othermodels/baselines_20261217/experiments/ple_protocol_20261218/examples
export CONDA_ENVS_PATH=/home_new/xzf/envs/ple_protocol_20261218 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
run_root=/home_new/xzf/ple_protocol_20261218_run
protocol_dir=/home/xzf/Code/othermodels/baselines_20261217/experiments/ple_protocol_20261218
result_dir=/home/xzf/Code/othermodels/baselines_20261217/research_report/ple_protocol_20261218/raw
conda run --no-capture-output -n phase0-3-env python -B train.py prepare \
  --ml-data /home_new/xzf/datasets/ml-1m/ml-1m.csv \
  --p3-data /home_new/xzf/datasets/kuairand/processed/kuai_rand.csv \
  --author-data /home_new/xzf/datasets/kuairand/kuai_rand.csv \
  --cache-dir "$run_root/cache" --config "$protocol_dir/matrix.json"
```

After the orchestrator assesses the population audit, the approval JSON at `$run_root/preflight/POPULATION_APPROVED.json` contains `{"audit_sha256":"<SHA-256 of cache/AUDIT.json>"}`.

```bash
conda run --no-capture-output -n phase0-3-env python -B train.py train \
  --ml-data /home_new/xzf/datasets/ml-1m/ml-1m.csv \
  --p3-data /home_new/xzf/datasets/kuairand/processed/kuai_rand.csv \
  --author-data /home_new/xzf/datasets/kuairand/kuai_rand.csv \
  --cache-dir "$run_root/cache" --config "$protocol_dir/matrix.json" \
  --population-approval "$run_root/preflight/POPULATION_APPROVED.json" \
  --dataset movielens --arm E --model PLE \
  --seeds 2022 2023 2024 2025 2026 --device cuda:0 \
  --output "$result_dir" --test-approval-timeout 1800
```

For this eligible group, wait for `$result_dir/movielens/E/PLE/CONFIGURATION_FROZEN.json`, inspect the selections and budget, then atomically write its neighboring APPROVE_TEST.json with `{"configuration_sha256":"<SHA-256 of CONFIGURATION_FROZEN.json>"}`. The process must remain live under supervision to retain the selected CPU arrays. An expired timeout releases those arrays and would require group rerun before an endpoint can be recovered. Group output directories are unique; a retry of a failed process needs a preserved prior failed-output location.

## Unresolved issues for independent reviewer and runner

- Real population preparation, GPU admission and five-seed training, G numerical replay and diagnostic endpoints remain for the RUN stage after independent implementation review. The tests used synthetic CPU arrays. Actual input-size S memory fit and measured runtime remain to be established through supervised execution.
- Population and metrics integration must be reviewed with their own implementation reports. This report covers runner and fixed training configuration code. No real population labels or experiments were accessed by this implementation worker.

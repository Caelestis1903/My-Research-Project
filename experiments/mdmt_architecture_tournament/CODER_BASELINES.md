# Coder implementation report for baselines

## Archive interface

`common.baseline_reuse.load_locked(baseline_id)` returns a dictionary with `baseline_id` and `available`. An available archive includes `records` keyed by integer seed (2022–2026) and `provenance` keyed by the same seeds. Each seed has an ordered list of 50 common epoch records with `epoch`, `epoch_row_order_hash`, `online` and `ema`. A failed validation returns `available=false`, a machine-readable `reason` and explanatory `details`. Use common selection on the returned records and read both views at the selected online epoch.

## Worker implementation

- `BASE_M3_WD` instantiates the pinned fixed1 predictor and the A1 dropout placements. Hooks capture the six final linears during the source forward, and a tensor gather maps the task-major heads to raw row logits. The loss uses one masked BCE mean. MovieLens age enters as the frozen scalar.
- `BASE_HYPERGATE_WD` instantiates the pinned EXP068 adapter and RecStudio core. Its batch adapter uses the CPU-validated fields with one categorical cast and the source domain offset. A hook captures task augmentation during the source forward. The losses use the source domain CE and detached representation boundaries, with summed per-task masked predictive and auxiliary means. An empty task contributes zero.
- Both arms use the common /examples entry point, the derived initialization and dropout seeds, a single coupled Adam weight decay group, and the harness's inference-only Fast EMA. Baseline gradient clipping is disabled by the common protocol. The loader and harness own data, metric, update and output handling.
- Source audit verifies the historical model dependencies before construction and includes their SHA-256 values in each new run manifest. The RecStudio mirror is an exported file tree. Its four runtime files match the SHA-256 pins for commit `f08cca607e998e8be4c5e915a393346baffa71f6` in the historical lock.

## Archive validation

- The archive lock pins 45 files across five seeds for each of `S2_M3_WD`, `A2_HG_SHADOW_EMA` and `S2_HG_WD1E5_MS`. The importer checks the source/config/trajectory digests, receipt bindings, data files, official fitting and evaluation ID hashes, six-cell supports, all epoch order hashes, update and exposure counts, metrics and earliest full-precision selected epochs. The returned epoch records expose online and Fast EMA together. Legacy extra views are validated with their receipt flags.
- The historical M3 worker used validation batches of 40,960 and the two HyperGate workers used 512. New workers use 1,024. The historical workers seeded initialization and Torch dropout directly from the run seed and used the published default Adam backend. New workers use separate derived seeds and the common deterministic FP32 settings. Historical M3 trained on sigmoid probabilities with its A1 BCE. The registered new M3 applies the common masked BCE to exposed logits.
- Each imported seed carries the exact source, config, trajectory, artifact and selection provenance. The two supplied WD Fast EMA means match the rounded means of the archives' independently selected Fast peaks. These checks are separate from common online selection.

## Checks

- The isolated Python 3.13.5 environment passed all eight baseline tests. On real first batches from both protocols, M3 probabilities and HyperGate logits agreed exactly with their source predictors. HyperGate objective components agreed exactly and gradients agreed within FP32 tolerance, with `rtol=1e-5` and `atol=1e-8`. The MovieLens empty-task batch matched the source loss. Both model evaluations preserved CPU RNG state.
- All 15 archived trajectories passed validation. The tampered digest check returned `ARCHIVE_VALIDATION_FAILED` for the affected seed.
- The shared baseline entry point displayed the registered CLI in its examples directory.

CUDA smoke and throughput measurements remain for the reviewed run stage.

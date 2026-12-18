# EXP093 population coder implementation report

## Changes

- `population.py` implements the G, D, T, E, E_order and A populations, role-preserving per-domain arrays, independent preprocessing cache, S alias, support masks, cross-arm role overlaps and common-Validation masks. G uses the audited historical Population and verifies its canonical split identities. D reuses the audited string-normalized global-Train encoding with the historical KuaiRand parse types. T, E, E_order and A use typed LabelEncoder and MinMaxScaler by physical domain and designated fit scope.
- `alignment.py` reconstructs the P3 source event sidecar from the three fixed raw logs and three actual feature tables, compares every serialized model-input field by P3 row and verifies both permitted target labels against the source logs. The author permutation uses the four specified event-key fields with multiplicities retained. Distinct repeated-key occurrences are resolved by their complete raw input tuples before reading targets. Indistinguishable occurrences require complete within-source X/y equivalence over permitted rows. Unresolved repeats entering Train/Validation block E_order. Entirely held-out repeated keys retain occurrence order and are counted separately.
- A reads its own CSV fields in the specified field order, keeps its original row number alongside the canonical P3 identity where verified, and records category correspondence, raw differences and allowed-role label disagreement. A remains independently identified by its source row number if the P3 correspondence fails. P3 support statistics depending on unavailable event metadata remain unavailable in that case.
- `tests/test_population.py` contains synthetic checks for role splitting, both encoding rules, local routing, typed missing categories, reconstruction, selected-label reads, repeated-event alignment, field/category comparison, joint video support, row-aligned per-task common masks, cache round-trip and Test authorization.

## Integration

The shared cache follows the agreed API.

- `prepare_all(cache_dir, ml_path, p3_path, author_path)` writes `AUDIT.json`, `identities/kuairand/alignment.json` and per-arm manifests and data files under `populations/<dataset>/<arm>/`. The audit describes population availability, fit scope, domain rows, unique IDs where available, Validation support, source identities, P3 reconstruction, author mapping and cross-arm 3×3 intersections. S references E on ML and A on KR. Role arrays have identity hashes and physical domain comes from the separate three-array interface.
- `Population(dataset, arm, cache_dir).arrays(role)` returns three `(x, y, row_ids)` tuples, each in native order, with FP32 X/y and int64 canonical row IDs. `features[d]` provides the corresponding schema. Metadata and common masks from `diagnostics("validation")` follow the API with the additional per-field `coverage` aggregate.
- Only ML E and KR A admit `arrays("test", authorized=True)` and `diagnostics("test", authorized=True)`. The training runner owns the group freeze and explicit authorization checks. New-arm Test labels are read from the verified original CSV at endpoint time, using only those source rows. The cache has role-limited Train/Validation targets, endpoint X and support masks, row identities and hashes. G uses the historical physical cache, whose Train/Validation accessor is the only target-array accessor used here.
- `Population.test_label_audit` gives A's authorized Test label disagreement with the union of already-permitted P3 G and D Train/Validation events. E_order's Test labels remain sealed. Population manifests and every exposed role array or support/common mask are checked against the recorded digest.

## Checks

Executed from `baselines_20261217` under the designated environment:

```bash
export CONDA_ENVS_PATH=/home_new/xzf/envs/ple_protocol_20261218 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
conda run --no-capture-output -n phase0-3-env python -B -m pytest -p no:cacheprovider experiments/ple_protocol_20261218/tests/test_population.py
```

Result: **11 passed**.

The tests include a synthetic three-log/three-feature-table P3 reconstruction, a role-limited label read with an invalid sealed label and quoted multiline CSV field, and an independent typed-domain cache round-trip with an authorized ML Test read. The real input files were inspected only for headers; real population generation, training and endpoint readout belong to the supervised RUN stage.

## Remaining verification

- Verify actual dataset SHA-256 receipts, G historical identities and expected natural split counts during preflight preparation.
- Verify the P3 full-X/source-label reconstruction and author occurrence mapping against the actual files. The strict serialized P3 field comparison treats a different serialized value as a mismatch. Any genuine mismatch is recorded for correction under the approved mapping requirements.
- The real data's inferred typed fields and missing values must pass the source-specific sklearn encoders. Full-scope scope/encoding hashes and allowed-role equality checks are emitted during population preparation. Actual runtime and memory of the external cache are also pending preflight.
- The fixed input SHA-256 check requires the three specified CSVs before preparation. P3 source reconstruction or author alignment failure then preserves independent natural populations while disabling E_order and affected event-support comparisons.

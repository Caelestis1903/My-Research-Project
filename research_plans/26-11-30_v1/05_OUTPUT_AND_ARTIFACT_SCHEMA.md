# 05｜Output, Artifact and Report Schema

## 1. Directory contract

New implementation:

`experiments/gradient_noise_structure_20261130/`

New research report:

`research_reports/gradient_noise_structure_20261130/`

New numeric artifacts:

`artifacts/gradient_noise_structure_20261130/`

Suggested artifact tree:

```text
artifacts/gradient_noise_structure_20261130/
  manifests/
    SOURCE_HASH_MANIFEST.json
    DATA_AND_SPLIT_MANIFEST.json
    PARAMETER_SCHEMA.json
    RUN_ROSTER.json
    RNG_KEY_MANIFEST.json
  A/
    anchors/
    basis/
    residual_fit/
    residual_reference/
    shadow_adam/
    function_readout/
    paired_summary/
  B/
    fixed_state/
    training/
    update_rms_controls/
    paired_summary/
  C/
    adam_derivative/
    calibration/
    training/
    paired_summary/
  D/
    temporal_windows/
    null_distributions/
    training/
    paired_summary/
  BC/
    factorial/
    paired_summary/
  validation/
    per_seed_selected.csv
    six_cell_selected.csv
    endpoints.csv
    validation_freeze.json
  costs/
    worker_costs.csv
    gpu_memory.jsonl
    host_memory.jsonl
    failures.csv
  receipts/
    epoch_receipts/
    attempt_manifests/
    trajectory_hashes/
```

The exact storage layout may follow current repository conventions, but every field below must be preserved.

## 2. Common identity fields

Every JSON/CSV row or artifact manifest should bind to:

- `experiment_version`
- `stage_id`
- `arm_id`
- `dataset`
- `seed`
- `model_id`
- `source_commit`
- `source_file_hashes`
- `code_commit`
- `config_hash`
- `data_manifest_hash`
- `split_hash`
- `train_row_ids_hash`
- `parameter_schema_hash`
- `optimizer_schema_hash`
- `ema_config_hash`
- `rng_namespace_version`
- `anchor_epoch` / `global_step` where relevant
- `batch_id_hash`
- `readout_panel_hash)
- `validation_accessed`
- `test_accessed`

Test access fields must remain false/zero.

## 3. A outputs

### 3.1 Basis metadata

`basis_manifest.json`:
- panel IDs and row IDs hash;
- six cell pair counts;
- VJP implementation and source model mode;
- basis rank;
- eigenvalues;
- orthogonality error;
- basis hash;
- fit/readout panel overlap count (must be zero);
- GPU/CPU storage and bytes;
- panel-to-panel principal angles.

### 3.2 Residual statistics

`residual_draws_summary.csv`:
- anchor, draw split, draw count;
- residual RMS;
- projected energy;
- complement energy;
- covariance trace/effective rank;
- marginal skew/kurtosis/quantiles;
- MC standard error and confidence bounds.

Do not dump full model-sized residual vectors as CSV. Use chunked binary/memmap or compact projected coefficients and include checksum and schema.

### 3.3 Control comparisons

`A2_CONTROL_COMPARISONS.csv`:
- control ID;
- fit distribution error;
- reference update RMS/cosine;
- Adam moment errors;
- logit/probability RMS;
- margin RMS/mean;
- pair-flip;
- per-cell values;
- MC intervals;
- status.

`A3_FUNCTION_LINEARIZATION.csv`:
- exact forward response;
- JVP/Jacobian linear response;
- relative approximation error;
- cell/panel/seed/anchor.

## 4. B outputs

`B_FIXED_STATE.csv`:
- κ;
- empirical sign marginals;
- empirical sign correlation;
- task gradient means;
- task cross-covariance;
- shared gradient covariance;
- Adam update response;
- projected function response;
- uncertainty and sample count.

`B_TRAINING_ENDPOINTS.csv`:
- arm, dataset, seed;
- selected online epoch/AUC/LL;
- selected EMA epoch/AUC/LL;
- E10/E30/E50 values;
- six-cell AUC/LL;
- update norm, covariance summaries;
- runtime and resource costs.

## 5. C outputs

`C_ADAM_SENSITIVITY.csv`:
- coordinate/tensor summary of (D_i,S_i,R_i);
- derivative validation error;
- active/None masks;
- clipping rates;
- sensitivity quantiles.

`C_CALIBRATION.csv`:
- calibration draw IDs;
- λ;
- expected baseline/transformed linear update energy;
- actual shadow update energy;
- relative mismatch;
- calibration uncertainty;
- calibration panel hash.

`C_TRAINING_ENDPOINTS.csv`:
- all fields in B training endpoints;
- weight refresh epochs;
- Aplus/Aminus/shuffle summary;
- scalar-only comparison.

## 6. D outputs

`D_TEMPORAL_WINDOWS.csv`:
- window ID/start/end global step;
- consecutive step count;
- fixed basis hash;
- lag 1–16 statistics;
- projected residual norm/cosine;
- Adam moment innovation correlation;
- margin response correlation;
- conditional null quantiles;
- shuffle/circular shift controls;
- per seed.

`D_TRAINING_ENDPOINTS.csv`:
- same selected endpoint schema;
- gamma frozen value;
- c calibration;
- history reset semantics;
- instant/shuffle/random-subspace controls.

## 7. Formal training outputs

Every arm and seed:
- epoch train loss breakdown;
- Validation six-cell AUC/LL by epoch;
- selected epoch and selected state hash;
- online and EMA selected results;
- optimizer step counts;
- EMA update counts;
- data loader and RNG hashes;
- full configuration and source identities;
- attempt status and cost ledger.

Validation arrays must be read only by the canonical evaluator. No Test arrays or Test-derived metrics may appear.

## 8. Report structure

`research_reports/gradient_noise_structure_20261130/FINAL_REPORT.md`:

1. Executive decision and current research conclusion.
2. Source/data/code identity and protocol.
3. RV-GNSA findings reused versus newly reproduced.
4. A: prediction-sensitive basis, joint covariance, marginal distributions and function response.
5. B: cross-task coupling mechanism and training outcomes.
6. C: Adam state modulation mechanism and training outcomes.
7. D: temporal dependence, trigger result and conditional training if run.
8. B×C interaction if triggered.
9. Selected AUC/LogLoss first, then training curves, then auxiliary metrics.
10. Six-cell protection and domain/task patterns.
11. Comparison to M3oE, HyperGate and AutoIFS under verified matching protocols.
12. Failure modes, unresolved mechanisms and scope boundaries.
13. Costs, technical failures and reproducibility.
14. Final direction ranking and next research decision.
15. Test status: sealed, zero access.

Also deliver:
- `A_MECHANISM_REPORT.md`
- `B_REPORT.md`
- `C_REPORT.md`
- `D_REPORT.md`
- `DECISION.json`
- `DATA_AVAILABILITY.md`
- `RUNNER_REPORT.md`
- `IMPLEMENTATION_REVIEW.md`

## 9. Decision JSON schema

At minimum:

```json
{
  "plan_version": "26-11-30_v1",
  "status": "VALIDATION_COMPLETE_TEST_PENDING_AUTHORIZATION",
  "test_accessed": false,
  "datasets": ["MovieLens-1M", "KuaiRand-Pure"],
  "seeds": [2022, 2023, 2024, 2025, 2026],
  "directions": {
    "A": {"status": "SUPPORTED_MECHANISM | MECHANISM_NOT_SUPPORTED | MECHANISM_UNRESOLVED", "evidence": []},
    "B": {"status": "NOT_TRIGGERED | ALGORITHM_IMPLEMENTED_NO_PERFORMANCE_GAIN | ALGORITHM_VALIDATION_CANDIDATE", "evidence": []},
    "C": {"status": "NOT_TRIGGERED | ALGORITHM_IMPLEMENTED_NO_PERFORMANCE_GAIN | ALGORITHM_VALIDATION_CANDIDATE", "evidence": []},
    "D": {"status": "NOT_TRIGGERED | ALGORITHM_IMPLEMENTED_NO_PERFORMANCE_GAIN | ALGORITHM_VALIDATION_CANDIDATE", "evidence": []}
  },
  "combination_BC": {"status": "NOT_TRIGGERED | COMPLETED", "evidence": []},
  "strongest_published_baseline": {
    "movielens": "M3oE fixed1",
    "kuairand": "HyperGate"
  },
  "validation_freeze": {},
  "source_hashes": {},
  "artifact_manifest": {},
  "commit": ""
}
```

The schema is illustrative; the delivered JSON must be valid machine-readable JSON, not Markdown fences.

## 10. Reproducibility and privacy

- Store deterministic RNG keys or sufficient key derivation metadata to reproduce all random draws.
- Store only Train-derived panels in mechanism diagnostics.
- Validation selected values are permitted for formal model selection.
- Test data, Test labels, Test metrics and Test checkpoints are forbidden in this project stage.
- Do not include personal data or raw identifiers in public reports; use hashed row IDs and aggregate metrics.
- Every plotted curve/table must be regenerable from committed numeric artifacts.

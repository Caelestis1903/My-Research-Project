# CODER IMPLEMENTATION REPORT — scoring and tabular exports

## Changes

- `metrics.py` implements the integration API `diagnostics(y, p, metadata)`. Inputs are three domain-indexed label and sigmoid-probability arrays with precomputed population masks. The function computes JSON aggregates from the input predictions and uses the historical EXP088 float64 probability BCE logarithm floor of −100. Common event and same-label masks are evaluated task by task. Empty and single-class common cells have NA AUC and LogLoss, alongside their actual support and prevalence. Seen/unseen cells retain BCE when the subset contains one label class. Full-support subsets reuse the native cell metric.
- Native cells include counts, positive rates, independent one-dimensional sklearn LogLoss, mean probability, calibration gap, Brier score, ECE, ten fixed bins, extreme-probability counts and the constant LogLoss from the domain Train rate. Domain coverage receipts accompany the domain diagnostics.
- For every domain and the pooled population, the official two-dimensional list call invokes installed sklearn, captures warnings/errors and records its result alongside two independent analytic formulas for 1.6.1 and 1.2.2. The pooled path directly evaluates both one-dimensional sklearn tasks and records the domain-size-weighted BCE and sklearn equivalent. The domain-mean path averages the three domain values. Version, epsilon, input dtype, row-sum distribution, label combinations and scoring differences are retained. The official two-dimensional scoring result can be NA when sklearn raises an exception.
- `tables.py` exports aggregate seed/stage/cell rows, support groups and common-label rows, calibration bins, scoring paths, trajectory costs and updates, domain-specific earliest Validation peaks, G archive reproduction receipts, Test endpoint identities and costs, and a fixed matrix status. Native macro AUC/LogLoss use the historical evaluator values. Subset macro values require all six valid cells. The count in a macro or a domain/task aggregate is the sum of included cell label counts. Region-level Train sizes per cell use the actual domain training rows.
- Paired exports cover the specified adjacent comparisons, total source population effects, S comparisons, PLE−MMoE by arm, interactions, diagnostic common-event/same-label comparisons, and the native-minus-common change where the labels on the entire common support agree. Formal archived Test and diagnostic Test appear with distinct role values, with their paired comparisons and the published Table 2 gaps. Historical numerical receipts are read from the exact EXP091/EXP092 model/dataset/seed paths and their candidate identity is checked. Diagnostic Test log identity, selection and authorization receipt hash are checked. Published numerical values come from the existing EXP091 published-model tables.
- Five-seed and four-seed summaries supply means, sample SD, direction counts and 95% paired t intervals. Incomplete comparisons retain observed means/SD and the missing seed list, with NA confidence limits. Individual seed rows and input aggregate JSON remain available for audit. Scoring path summaries and per-model loss differences permit comparisons between the two evaluation meanings.

## Offline export command

From the repository root `baselines_20261217`, after the raw result logs exist:

```bash
export CONDA_ENVS_PATH=/home_new/xzf/envs/ple_protocol_20261218
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
conda run --no-capture-output -n phase0-3-env python -B \
  -m experiments.ple_protocol_20261218.tables \
  --raw /absolute/path/to/EXP093/raw \
  --output /absolute/path/to/EXP093/analysis
```

The optional `--historical-report` parameter overrides the historical research_report root. `seed_metrics.csv` has one wide AUC/LogLoss row per stage, metric region and subset. The `neighbor` field identifies a corresponding arm for common subsets and the diagnostic group for support subsets. Calibration bin and scoring path tables supplement these rows. `contrasts.csv` and corresponding summaries use signed differences in the direction named by each comparison.

## Basic checks

Executed in the pinned environment:

```bash
export CONDA_ENVS_PATH=/home_new/xzf/envs/ple_protocol_20261218
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
conda run --no-capture-output -n phase0-3-env python -B -m pytest \
  -p no:cacheprovider \
  experiments/ple_protocol_20261218/tests/test_metrics.py \
  experiments/ple_protocol_20261218/tests/test_tables.py
```

8 tests passed in 1.50 seconds. Synthetic cases verify hand-calculated 2-D formulas and actual pinned list-path warnings, independent binary losses, exact sigmoid endpoints, class-degenerate and empty common cells, distinct event and same-label masks, pooled weighting, calibration bins, earliest domain peak selection, paired contrasts and interaction, and a partial-matrix table export with mock archive endpoints.

The actual full-population time and archived-curve reproduction remain RUN-stage observations. The export is exercised with synthetic data and historical file schemas. Scientific direction, evidence grades, and interpretation belong to the orchestrator during ANALYZE.

# CODER IMPLEMENTATION REPORT · Validation tables and reference archive

## Changes

- [archive_references.py](../../experiments/kuairand_diagnosis_20261205/archive_references.py) imports the pinned EXP071 Clean and EXP069 attached G-D0/G-D02 Validation curves and historical trajectory costs. It matches the Train and Validation data identities across manifests, then reconciles each row with the original epoch scalar and model-state receipt. Clean and both attached Gaussian references match all five seeds across 50 epochs on initialization, Train order, and update counts. The attached Gaussian first-batch receipts also match each other on batch identity and the d0 noise view.
- [reference_validation_epochs.csv](reference_validation_epochs.csv) contains 1,500 Validation rows from the three historical arms. [hypergate_online_anchor.csv](hypergate_online_anchor.csv) contains all 250 EXP068 HyperGate Online rows, verified against both the pinned Git CSV and the compressed Validation archive. [reuse_manifest.json](reuse_manifest.json) records source digests, Train/Validation data identity, historical trajectory IDs, selected epochs, first Gaussian batch traces, and cost definitions.
- [build_tables.py](../../experiments/kuairand_diagnosis_20261205/build_tables.py) loads the archive plus completed new trajectories. It verifies completion and CSV digests, finite Validation metrics and population counts, 50 unique epochs per readout, model-state receipts, exposure/step counts, matched B initialization and order, and matched A order. It selects the maximum Validation Macro AUC with earliest exact ties and preserves the selected state and same-epoch metrics.

## Outputs and decision inputs

| Output | Contents |
| --- | --- |
| `validation_epochs.csv`, `selected_summary.csv`, `stage_seed.csv`, `stage_summary.csv` | All epochs and readouts, selected points, and E10/selected/E50 metrics. Traffic AUC is `sample_weighted_cell_auc` and Pooled AUC is `pooled_task_mean_auc`. |
| `paired_seed.csv`, `paired_summary.csv` | New-minus-reference differences, seed means, sample SD, paired 95% t intervals, and strictly favorable seed counts. The comparison labels `protocol_gap_total`, `protocol_gap_explained`, and `protocol_gap_residual` supply the d0 decomposition. The two `hypergate_*_vs_online` rows per metric supply the EMA evidence. |
| `gain_retention.csv` | Attached G-D0 and detached B1 gain over Clean for each d0 cell and the d0 mean. The retained fraction is defined when the attached mean gain is positive. The paired files also report B1 and B2 against Clean and against their same-coverage attached arms, for both readouts. |
| `asynchrony_seed.csv`, `asynchrony.csv` | Per-seed U, D, C, three paired gaps, and the selected peaks and epochs per domain and cell. The five-seed output includes means, SDs, and 95% intervals. |
| `trajectory_costs.csv`, `a2_online_identity.csv`, `run_manifest.json` | Per-trajectory measured costs and budgets, EXP068-to-A2 matched epoch metric differences, and input/output digests. Historical Clean time covers the original five readouts and diagnostics. EXP069 wall time is the archived sum of committed worker time. |

## Checks

- Project Python 3.13 syntax checks passed for the three table modules.
- Reference regeneration completed against the pinned Validation sources. Both B0 references reproduced all ten expected Online/fixed-EMA selected-epoch pairs. All five G-D02 seeds passed the same completeness and identity checks and are eligible for the optional attached comparison.
- [check_tables.py](../../experiments/kuairand_diagnosis_20261205/check_tables.py) passed a synthetic end-to-end check with twenty completion receipts. It covered exact ties, pooled metric handling, the paired CI and gain count, the attached G-D02 comparison, (U \\le D \\le C), peak epoch selection, and output manifest counts.

Run after the twenty trajectories complete, from the worktree root.

```bash
/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -B -m \
  experiments.kuairand_diagnosis_20261205.build_tables \
  --runs "$RUN_ROOT" --output research_report/kuairand_diagnosis_20261205
```

Full aggregation against the twenty formal run receipts and the four-question scientific report belong to the run and analysis stages. This implementation used Validation-only archives and synthetic scalar checks. Test access count was zero.

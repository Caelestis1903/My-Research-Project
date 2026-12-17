# CODER IMPLEMENTATION REPORT

## Scalar exporter

`export.py` checks the six reviewed model–dataset groups for 30 official CUDA Test endpoints and 42 candidate fits. Within each group it checks candidate order, the complete effective configuration, canonical population and six-cell support, executable source receipts, and the foreground launch and exit. It recomputes each fit's earliest exact Validation maximum and the seed 2022 search winner, then reconciles the retained candidate and state with the matrix, frozen selection, sole Test authorization, and completion event. For graph runs it also checks the input source and role scopes.

The recommendation takes the new Validation values from the selected seals and the historical Validation values from the pinned EXP088 seals. The MGOE KuaiRand 2026 pair uses the original CUDA attempt and its original configuration receipt. The rule is a positive five-seed mean delta and at least four strictly positive deltas. The Validation tables include the five full-precision deltas and the 2023–2026 sensitivity values. Test tables retain both five-seed cohorts and identify which cohort the Validation rule recommends.

## Output files

| File | Rows |
| --- | --- |
| `final/test_seed_metrics.csv` | One Test endpoint per source, model, arm, estimator, dataset and seed. Includes six AUC and LogLoss cells, support, macro and domain/task averages, and provenance. |
| `final/test_performance.csv` | Test means and sample SD by cohort, region and metric, with the five-seed and 2023–2026 subsets. |
| `final/test_paired_seed.csv` and `test_paired_summary.csv` | New-minus-reference Test differences by matched seed and region. References include historical runs of the same model, STEM, HiNet, and the EXP068 arms and estimators. The summary adds wins, ties, losses, sample SD and 95% paired t intervals for both subsets. A LogLoss win is a negative delta. |
| `final/test_recommendation.csv` | Five-seed Test means and sample SD, including both recheck cohorts, all original published models, and the EXP068 arms and estimators. The six rechecked model–dataset groups carry the Validation recommendation flag. |
| `tables/validation_pairs.csv` and `validation_decision.csv` | Frozen Validation per-seed and group data. Each pair links the two selections and contains their epoch, values and deltas. Each decision contains the seed deltas, direction counts, mean and sensitivity summary. |
| `tables/seed_cost.csv`, `fit_cost.csv`, and `graph_cost.csv` | Per-seed and per-candidate costs, parameter totals, optimizer calls, timing, launch telemetry and graph cache receipts. Promoted fit costs count once under formal training. Search costs include discarded fits and diagnostics. MGOE diagnostics and MMFI mask counters link to the raw scalar records. |
| `tables/mpt_rec_milestones.csv` | Epochs 5, 10, 20, 30, 50 and 60 when recorded, best through 10, 50 and 60, first attainment of the seed 2022 control threshold, cumulative per-route updates and measured phase time, and late-budget status. The control threshold applies to the seed 2022 candidates and to later per-seed control fits if that configuration won. |

Historical receipt links refer to commit `f2ead52673d5932380d4936764f235858b08fc3d`, with the pinned EXP068 links retained. New receipt links use paths relative to the CSV under the same recheck directory. Moving `raw/`, `resources/`, `final/` and `tables/` together preserves those links.

## After independent approval

Run from the repository root after the last foreground launcher exits. The stage contains `raw/` and `resources/` and receives `final/` and `tables/`.

```bash
/home_new/xzf/envs/exp088_recheck_20261217/phase0-3-env/bin/python -B \
  -m research_report.published_models_20261215.recheck.export \
  --stage /tmp/exp088-recheck-20261217
```

## Checks and outstanding verification

- Six tests passed in the requested interpreter. A synthetic full matrix exercised all exports, receipt relocation, pair direction and Test independence of the Validation gate. Targeted checks exercised a later tied epoch, substitution of a same-LR candidate, duplicate authorization, and the historical MGOE KuaiRand 2026 receipt.
- The CUDA runtime and GPU UUID field shape were checked against run-start metadata. The UUID joins normalize the hardware field's optional `GPU-` prefix.
- The completed staging matrix and resulting CSV contents await the independent review and formal export. NVML peaks require a sample with a visible per-process value and appear blank when the sampler has no such observation.

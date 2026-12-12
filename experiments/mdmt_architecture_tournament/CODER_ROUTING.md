# CODER IMPLEMENTATION REPORT

## Run matrix interface

`tournament/run_matrix.json` has two top-level lists named `stage1` and `stage2`. Each row has `dataset`, `arm`, `seed`, integer `stage`, `split_protocol` and boolean `reuse_stage1`. Seeds are 2022 through 2026 inclusive.

- Stage 1 lists 40 physical trajectories across two datasets, the primary and pair control, and the two once-only baselines. KR uses `kr_holdout_20261212`. ML uses `official`.
- Stage 2 lists 30 scheme records on `official`. The ten ML primary and pair-control rows have `reuse_stage1: true`. Dispatch uses the other 20 rows. Stage 2 replay also reads the ten completed ML baseline rows from the Stage 1 matrix and the locked KR sections through `common.baseline_reuse.load_locked`.
- Run paths use `<scheme_1|common>/runs/<split_protocol>/<dataset>/<arm>/s<seed>/attemptN/`, as produced by the shared worker. An attempt can satisfy a matrix row after successful record audit.

## Offline replay

Run from `/home_new/xzf/scheme1_20261212/experiments/mdmt_architecture_tournament` with the isolated interpreter.

```bash
/home_new/xzf/envs/scheme1_20261212/phase0-3-env/bin/python -B -m common.tournament --stage 1
/home_new/xzf/envs/scheme1_20261212/phase0-3-env/bin/python -B -m common.tournament --stage 2
```

`common.tournament.load_matrix()` loads the registered matrix. `audit_row(row)` locates the latest attempt for the eligible physical stage. `audit_attempt(path, row)` checks an exact registered attempt. Both audit functions return a `Run` with `identity`, `epochs`, `path`, `selected_epoch` and `reused_stage1`, or raise `ValueError` for invalid or missing evidence. An ML carry-forward keeps its Stage 1 physical trajectory ID. A later authorized Stage 2 replacement can supply that row. Replay verifies the Stage 1 advance first.

The router rederives source, resolved configuration and physical trajectory identities. It verifies pinned input metadata, split supports, all 50 PCG64 row-order hashes, epoch counts, both metric views, diagnostic reductions and flags, and the validation CSV digest. The shared selector replays the earliest full-precision online maximum. EMA pairs use the corresponding online-selected epoch. Locked archives retain their source, selection and runtime provenance.

`common.paired_stats.compare(left, right)` accepts two seed-to-scalar mappings with the exact five registered seeds. All deltas are left minus right. The router chooses each reference by the highest five-seed selected-online Macro AUC, with lexical ID ties, and applies the mean and cell thresholds across the complete panel. The paired table includes sample SD, the nominal two-sided 95% t interval, win count, and leave-one-out means as descriptive statistics.

## Artifacts and status

Replay writes scalar artifacts atomically beneath `research_report/mdmt_architecture_tournament/`.

- `stage_1_screening_summary.json` contains `status` in `ADVANCE`, `STOP`, or `INCOMPLETE`, plus per-dataset checks, valid runs and evidence issues.
- `stage_2_confirmation_summary.json` contains `execution_status`, `qualification`, the Stage 1 advance status, separate qualified-reference checks, run provenance and carry-forward links. The current MovieLens published panel is unavailable and receives `NO_VERIFIED_COMPATIBLE_PUBLISHED_PANEL`. A completed execution can carry `qualification=INCOMPLETE`.
- `paired_comparison.csv` contains Stage 1 rows and adds Stage 2 rows after advancement. Each row identifies the dataset, split, signed contrast, selected/E10/E50 endpoint, online/EMA readout, metric, support convention and five-seed statistics. Invalid or absent contrasts appear in the receipt with reason codes. Eligible MovieLens Traffic metrics use five natural-support-weighted cells.
- `diagnostic_alerts.csv` records each alert with its epoch, physical trajectory ID, carry-forward status and expected/unexpected classification.
- `final_decision.json` and `tournament/final_comparison.csv` accompany a Stage 1 stop or a Stage 2 replay after advancement. Their recorded execution status identifies incomplete evidence.

Exit 0 denotes completed execution, including a valid screening stop or a completed Stage 2 with a pending published qualification. Exit 1 denotes incomplete formal evidence or a replay error. The CLI emits one JSON status line on successful receipt generation.

## Checks

- Ten focused CPU tests passed using the isolated Python 3.13.5 interpreter. Checks covered the matrix and five-seed mixed-sign screening, tie-breaking between reference arms, Stage 1 strict cell threshold, collapse and missing evidence, Stage 2 carry-forward and missing ML qualification, CSV/JSON artifacts, and exact on-disk online/EMA selection replay with missing-receipt and altered-CSV cases.
- The CLI help check passed. Review and execution will supply formal trajectories. The worker receipt binds the validation CSV directly. Diagnostic CSV contents are cross-checked against the per-epoch scalar logs and recomputed flags during replay.

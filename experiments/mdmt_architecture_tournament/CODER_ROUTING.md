# CODER IMPLEMENTATION REPORT

## Matrix and record audit

- Stage 1 schedules 20 Scheme 2 trajectories and consumes 20 one-time baseline records from Scheme 1. Stage 2 schedules 20 new Scheme 2 trajectories and carries the ten MovieLens primary and wide records from Stage 1. Each carry-forward keeps its physical trajectory ID and original manifest.
- The route verifies every seed record against the registered launch, frozen Train and Validation identities, source and trajectory digests, 50 exact row-order hashes, eligible-cell metrics, training counts, CSVs, and online-selected, E10, and E50 receipt entries. The Scheme 2 receipt also binds each epoch JSON and the diagnostic CSV.
- Shared-baseline imports verify the producer source tree and both CSVs against the producer records, then copy the original artifact bytes under local `common/runs`. The sidecar `_IMPORT.json` records the producer path, trajectory ID, and digest of every copied file. A conflicting copy or incomplete producer attempt leaves the row unavailable.
- Stage 2 loads the frozen public KuaiRand archive panels through the common importer. Each comparison uses one fixed reference arm selected by the highest eligible five-seed mean, with lexical order resolving ties. The supplied MovieLens single-value reference is recorded as context. The current lock has no eligible published MovieLens panel, so a finished Stage 2 can have `execution_status=COMPLETE` and `qualification=INCOMPLETE`.

## Replay and output

Run offline replay from the suite directory with the isolated environment.

```bash
cd /home_new/xzf/scheme2_20261212/experiments/mdmt_architecture_tournament
PY=/home_new/xzf/envs/scheme2_20261212/phase0-3-env/bin/python
"$PY" -B -m common.tournament --stage 0
"$PY" -B -m common.tournament --stage 1
"$PY" -B -m common.tournament --stage 2
```

- Stage 0 reads six CUDA smoke receipts and two 200-step primary benchmarks, checks the shared producer interface, and writes `stage_0_preflight.json`. The queue estimate uses each dataset's measured primary throughput and full validation cost as a proxy for its local queue. The runner records reviewer clearance and resource qualification before launch.
- For Stage 1, dispatch rows where `import_shared` is false. Replay imports baseline records as they become available. `ADVANCE` enables Stage 2. `STOPPED` completes the experiment at screening. `INCOMPLETE` identifies missing or invalid gate inputs.
- After advance, dispatch Stage 2 rows where `reuse_stage1` is false. Replay resolves all aggregate gates using the five registered seeds. It writes stage receipts, `paired_comparison.csv`, and `diagnostic_alerts.csv`, plus `final_decision.json` and `tournament/final_comparison.csv` on a Stage 1 stop or completed Stage 2. Reports are under `research_report/mdmt_architecture_tournament/`.
- Paired rows cover both views, selected/E10/E50 epochs, AUC and LogLoss, shared baselines, wide, the strongest same-epoch member, and the no-router run when reached. Seed deltas, wins, and leave-one-out values are descriptive. The aggregate diagnostics include 50 equal-weight epoch means and reasons for incomplete applicable collapse checks. Trajectory alerts remain available as descriptive records.
- The independent report writer uses the stage receipts and two CSVs to prepare the Markdown summaries and final decision for stages reached.

## Checks and pending evidence

Seven focused CPU tests cover paired statistics, matrix counts, MovieLens identity carry-forward, byte-identical import, aggregate-only collapse, strict and inclusive thresholds, and Stage 0 readiness with baseline runs pending. The source check resolved 42 producer source hashes and 19 local source hashes. CUDA preflight and production replay remain for the reviewed run stage.

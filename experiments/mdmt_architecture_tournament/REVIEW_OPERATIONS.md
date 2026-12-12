# Scheme 1 operations review

## 1. Verdict

**FAIL** for source revision `d4cf1e1fe`. Stage 2 dispatch can accept an outdated Stage 1 advance even when replay of the current evidence stops the scheme. The formal audit also accepts attempts with an extra epoch file or incomplete timing and memory records.

## 2. Requirement verification

| Requirement | Evidence and result |
|---|---|
| Stage 0 before formal dispatch | Stage 0 runs CPU pytest, checks CUDA visibility by GPU UUID, requires the opt-in deterministic CUDA test, and schedules ten single-batch smokes and two 200-step primary benchmarks. Its receipt binds the suite source fingerprint and GPU UUID set. Stage 1 and Stage 2 require that receipt. The code calculates the Stage 1 queue estimate from measured throughput, two evaluation passes, metric time, and logging time. CUDA execution remains pending. [Dispatcher](common/dispatch.py#L432) |
| Current resource limits | Card memory and power each use current measurements with strict 85% thresholds. Host RAM uses a strict 90% threshold. Per-card session accounting uses the supervised worker PIDs and measured full-process residency against 8192 MiB. The dispatch loop resamples after each launch and blocks further launches on that card until the starting worker has a PID residency sample and manifest. The physical-fit check adds CUDA-usable capacity and reported free memory after a recorded CUDA OOM. [Dispatcher](common/dispatch.py#L161) |
| Stage 1 roster and routing | The matrix contains 40 trajectories across both datasets, with all five seeds for the primary, pair control and both one-time baselines. Routing requires complete audited panels. It pairs equally across seeds, selects the strongest complete baseline by five-seed selected-online Macro AUC and lexical tie-break, and applies the registered mean gain and cell thresholds. It uses wins, Student t intervals and leave-one-out means as descriptive outputs. The route replay distinguishes `STOP`, `ADVANCE`, and `INCOMPLETE`. [Matrix and router](common/tournament.py#L80), [paired statistics](common/paired_stats.py#L13) |
| Conditional Stage 2 and baseline reuse | The Stage 2 matrix contains 30 scheme rows. The nominal path reuses ten MovieLens primary/control trajectories and launches twenty new trajectories. Stage 2 replay also carries forward the ten MovieLens baseline records and loads the pinned KuaiRand archives. The router emits selected, E10 and E50 contrasts for the no-condition ablation and keeps qualification pending when a required reference is unavailable. Replay checks the Stage 1 gate. Dispatch needs the correction in Finding 1 to enforce the same gate before launching. [Stage 2 dispatch](common/dispatch.py#L534), [Stage 2 replay](common/tournament.py#L558) |
| Completion and restart | Workers write atomic epoch JSON and flush both CSVs before `_SUCCESS.json`. The audit checks source, config and data identity, the validation CSV digest, expected row-order hashes, metric coverage, diagnostics and earliest unrounded online selection. It reads EMA from that same epoch. Completed attempts are reused. New attempts keep the fixed batch size, use a higher attempt number after interruption, and require a declared reason. Both workspace stop controls and foreground signals stop admission and join workers at their operation boundaries. Finding 2 concerns exact epoch coverage and runtime schema. [Worker](common/worker.py#L460), [audit](common/tournament.py#L283), [restart](common/dispatch.py#L534) |
| Mechanical deliverables | The router provides JSON receipts and paired and diagnostic CSVs. The planned post-run evidence writer will produce the required Stage 1 summary, conditional Stage 2 summary and final decision in Markdown from those receipts. [Report index](../../research_plans/12-12/report/README.md), [receipt writer](common/tournament.py#L647) |

## 3. Bugs and deviations

1. **CRITICAL — Stage 2 dispatch can bypass the current Stage 1 gate.** `formal_roster` requires a saved `ADVANCE`, audits current trajectories, and compares their physical IDs plus selected, E10 and E50 metric snapshots. Stage 1 also uses collapse information from all epochs. A CPU reproduction preserved the IDs and all three metric snapshots while adding an unexpected E3 collapse. Current replay returned `STOP`, and the dispatcher still returned twenty new Stage 2 jobs and ten carry-forwards. Before constructing the Stage 2 queue, replay the Stage 1 gate over the already-audited records and require current `ADVANCE` as well as agreement with the saved receipt. [Dispatch check](common/dispatch.py#L534), [collapse gate](common/tournament.py#L523)
2. **MAJOR — The formal audit accepts extra epochs and incomplete runtime records.** `_audit_epochs` opens the fifty expected paths without checking the exact epoch-file set. It checks values in the supplied timing and memory dictionaries without requiring the keys later consumed by Stage 2 ETA calculation and residency accounting. The current CPU audit fixture passed with timing limited to `eval_rows`, memory limited to `peak_cuda_allocated_bytes`, and an added malformed `epoch_051.json`. This lets offline routing certify incomplete evidence and can cause dispatch to fail later with missing scalar keys. Require the exact epoch-file set and the fields the formal worker emits and dispatch consumes. Verify rejection of each reproduced defect. [Epoch audit](common/tournament.py#L209), [runtime record](common/worker.py#L595), [runtime consumers](common/dispatch.py#L568)

## 4. Corrections made

Source revision `d4cf1e1fe` remains under review. This report records the two corrections for the coder.

## 5. Remaining risks

The isolated interpreter passed all 20 focused CPU tests for dispatch, routing, worker and paired statistics. Both defects were reproduced separately on temporary CPU fixtures. GPU visibility, deterministic CUDA execution, residency, throughput and the live queue remain to be verified in the supervised Stage 0. The Markdown evidence handoff is pending completed receipts.

## 6. Run authorization

Hold formal dispatch until the two findings are corrected and re-reviewed. Complete the reviewed Stage 0 qualification and verify its receipt before admitting Stage 1. Stage 2 requires the current audited Stage 1 gate to advance.

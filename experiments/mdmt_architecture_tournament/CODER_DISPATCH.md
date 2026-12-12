# CODER IMPLEMENTATION REPORT

## Dispatch

`common.dispatch` runs one approved stage in the foreground. Stage 0 executes the common and scheme 1 CPU suite, checks PyTorch CUDA visibility through each RTX 3090 UUID, runs the opt-in deterministic CUDA pytest, and supervises ten arm/dataset CUDA smokes and two 200-step primary benchmarks. Worker launch commands use the model-owning `examples/` directory, the pinned manifest, FP32 batch size 1024 and one physical GPU UUID exposed as `cuda:0`.

Stage 1 enqueues all 40 rows in the five-seed matrix. Stage 2 verifies the `ADVANCE` receipt against the current audited Stage 1 endpoints, then enqueues the 20 new rows and records the ten audited ML carry-forwards. A carry-forward identity mismatch pauses the queue for review. An explicitly reviewed `--attempt-reason` allows a fresh Stage 2 attempt when the Stage 1 route is still valid. Stage 2 uses the five completed Stage 1 timings per dataset and arm for its ETA, with primary timings as the proxy for the no-condition arm and row-count scaling for the official KR split.

The supervisor admits workers independently per GPU using current measured card memory and power below 85% and host RAM below 90%. Each candidate also has to fit within the session's 8192 MiB per-card budget using calibrated full-process residency, including allocator growth between PID samples. Unrelated processes contribute to current card telemetry. Session accounting uses the supervisor's worker PIDs. The supervisor resamples after each launch, waits for the active worker's allocation and manifest before admitting another worker on that card, and pauses if measured residency breaches the budget. Following an observed CUDA OOM, a fresh attempt retains the fixed batch size and checks the measured demand against CUDA-usable capacity and current free memory.

The foreground process and workers share an exclusive suite dispatch lock. A `{"stop":true}` at either suite's `experiments/mdmt_architecture_tournament/tournament/STOP.json`, SIGINT or SIGTERM stops admissions and signals workers to exit at their next atomic boundary. The supervisor joins its children and writes its closure. Successfully audited formal runs satisfy their matrix rows on reissue. Incomplete work uses a higher attempt number with a declared reason, and prior logs and outputs remain available. Existing Stage 0-only subdirectories can share formal `attempt1`.

## Runner commands

Run after independent implementation review from the suite directory. The Stage 0 command executes the full CPU pytest suite and opts in to the exact CUDA deterministic test by setting `SCHEME1_CUDA_SMOKE=1` for that GPU-masked child. It logs both checks before the formal stage can start.

```bash
cd /home_new/xzf/scheme1_20261212/experiments/mdmt_architecture_tournament
PY=/home_new/xzf/envs/scheme1_20261212/phase0-3-env/bin/python
"$PY" -B -m common.dispatch stage0
"$PY" -B -m common.dispatch stage1
"$PY" -B -m common.tournament --stage 1
```

Run Stage 2 only after Stage 1 routing reports `ADVANCE`.

```bash
"$PY" -B -m common.dispatch stage2
"$PY" -B -m common.tournament --stage 2
```

For a reviewed restart, reissue the relevant stage with `--attempt-reason "reason for the fresh attempt"`. Recheck the foreground user instruction and both suite stop files before dispatch. A dispatch exit of 0 records a complete mechanical queue, 1 records a technical pause and 130 records a stop.

`research_report/mdmt_architecture_tournament/stage_0_preflight.json` records the source fingerprint, GPU UUIDs and CUDA capacities, pytest logs, bounded worker receipts, measured footprints, admission evidence and Stage 1 ETA. The ETA uses the primary's measured train and two-pass evaluation rates as the same-dataset proxy for all Stage 1 arms. Per-invocation evidence lives under `research_report/mdmt_architecture_tournament/dispatch/stageN-*/`, with `events.jsonl`, `dispatch.json` and the original Stage 0 receipt where applicable. Worker execution logs live beside their corresponding attempt directories.

## Checks and open items

Five focused CPU tests passed using the isolated version interpreter. They cover both stop files, exact scheduling thresholds, full-process memory accounting, the five-seed matrix, fresh attempt paths and the Stage 0 forecast. CLI help and syntax parsing passed. GPU visibility, deterministic CUDA, measured residency, throughput and the formal queues are pending the reviewed runner stage.

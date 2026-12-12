# CODER IMPLEMENTATION REPORT

## Scope

`common.dispatch` supervises one Scheme 2 stage in the runner’s foreground. Stage 0 runs the CPU checks, probes CUDA on each RTX 3090, dispatches six CUDA smokes and benchmarks exactly 200 primary steps per dataset. Existing CUDA receipts pass through the tournament audit before reuse. The tournament writes the Stage 0 status, throughput, memory measurements and queue estimates.

Stage 1 schedules the 20 Scheme 2 rows in the five-seed matrix and skips rows with audited completions. Stage 2 replays the Stage 1 tournament and requires a current Scheme 2 `ADVANCE` receipt. It audits the ten registered ML carry-forwards against the Stage 1 trajectory and artifact hashes and schedules the remaining 20 rows after checking for audited completions. The tournament handles shared baselines, routing and aggregate reports.

The launcher runs workers from `scheme_2/examples/` with the isolated Python interpreter, the pinned absolute data manifest, explicit FP32 settings, batch size 1024, member count 3 and joint period 4. The card UUID selects one physical device per process, visible to the worker as `cuda:0`. Stage 0 calibrates one workload at a time per card. Formal admission uses the same-dataset primary benchmark and arm smoke, then raises the reservation as larger residency is observed. Live admission requires each card’s VRAM and power below 85%, host RAM below 90%, physical headroom and projected session residency at most 8,192 MiB. A newly started worker must appear in the card’s PID telemetry and write its manifest before it can share the GPU. Sampling tracks worker PIDs and allocator peaks, and the supervisor pauses on a measured breach. NVML polling can only detect residency changes when sampled.

The suite lock stays held until the foreground invocation and its children exit. A `{"stop":true}` in either workspace’s `tournament/STOP.json`, SIGINT or SIGTERM stops the queue. A failed attempt leaves its outputs and execution log available for review. Resuming an interrupted formal row requires `--attempt-reason` and uses a fresh attempt number at the registered batch size. A documented CUDA OOM requires a capacity diagnosis before retry. The dispatcher includes the CUDA error’s reported process residency and requested allocation in the new admission budget.

## Runner commands

Run after independent implementation review from the Scheme 2 suite directory.

```bash
cd /home_new/xzf/scheme2_20261212/experiments/mdmt_architecture_tournament
SCHEME2_PY=/home_new/xzf/envs/scheme2_20261212/phase0-3-env/bin/python
"$SCHEME2_PY" -B -m common.dispatch stage0 &&
  "$SCHEME2_PY" -B -m common.dispatch stage1 &&
  "$SCHEME2_PY" -B -m common.tournament --stage 1
```

After the tournament records `ADVANCE`, run the confirmation queue and replay its record.

```bash
"$SCHEME2_PY" -B -m common.dispatch stage2 &&
  "$SCHEME2_PY" -B -m common.tournament --stage 2
```

`common.dispatch` returns 0 on a completed queue, 1 on a technical pause and 130 on a stop. Invocation logs and receipts live under `research_report/mdmt_architecture_tournament/dispatch/stageN-*`. Each worker log is stored beside its attempt directory. The preflight and gate receipts live in `research_report/mdmt_architecture_tournament/`.

## Checks and open items

The six dispatcher tests and six tournament tests passed on CPU. The dispatcher tests cover the Stage 0 roster and resolved CLI settings, restart paths, capacity thresholds, both stop controls, the Stage 1 and Stage 2 queues, carry-forward provenance, simulated scheduling with a busy card and CUDA OOM retry admission. Syntax and CLI help checks passed. Stage 0 CUDA compatibility, measured residency and throughput remain for the reviewed runner stage.

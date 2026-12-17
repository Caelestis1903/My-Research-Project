# Runner Report — Round r015_59d0b2

**Stage label:** PHASE_A_SELECTION_ONLY / VERIFICATION_INCOMPLETE (1/5 seeds)  
**Run scope:** Existing Round 9 Phase A resume; seed 2022 only; Validation-only.  
**Test access:** Dispatcher input preflight recorded `test_access_count=0` and per-dataset counts of zero for KuaiRand and MovieLens.  
**Frozen code hash:** `1e3d49d081427abf45ccddf3cef0387d653fdc5f23546bab39d1973e9073a8a7` (matched by dispatcher preflight).

## Preflight and launch

- Before launch, the six previously observed training PIDs and candidate R9 dispatcher PIDs were absent. No R9 dispatcher or training process appeared in process listings.
- Checked stop-control marker paths for both workspaces (`/home/xzf/Code/phase0-3` and `/home/xzf/Code/phase0-3_tvg_rm_20261116`); no applicable `USER_STOPPED` or `PAUSE_TRAINING` marker was present.
- Initial live telemetry: GPU 0 9,673/24,576 MiB, 201.73/350 W; GPU 1 809/24,576 MiB, 181.15/350 W; host RAM approximately 36% used.
- Launched the pinned command in the foreground from `/home/xzf/Code/phase0-3`, with the requested `PYTHONPATH`, `-B`, and output appended to `runs/dispatch.execution.log` under `pipefail`.
- Dispatcher preflight recorded reference hash `e904a8a6022f8c483c71d67f1892de9e9779bd22d4315df3956eb47de2d7f612`, frozen code hash above, and zero Test access. Phase event reports 28 scheduled / 11 pending before scheduling.

## Raw execution state (in progress)

At the latest sample observed (2026-12-16 20:23:14 +08:00), 17 `_SUCCESS.json` receipts remained present and the dispatcher reported 5 trajectories pending. Six attempts were active:

| Dataset | Arm | Seed | Attempt | Observed epochs |
|---|---|---:|---|---:|
| MovieLens | PGD2_010 | 2022 | attempt3 | 9 |
| KuaiRand | LAM_035 | 2022 | attempt3 | 4 |
| KuaiRand | LAM_200 | 2022 | attempt3 | 4 |
| KuaiRand | RHO_T_9980 | 2022 | attempt2 | 4 |
| KuaiRand | RHO_T_9998 | 2022 | attempt2 | 4 |
| KuaiRand | EPS_013 | 2022 | attempt2 | 4 |

At the latest host sample: GPU 0 12,545/24,576 MiB and 255.45/350 W; GPU 1 3,070/24,576 MiB and 264.55/350 W; host RAM approximately 42.5% used. Both cards remained under 85% memory and power; host RAM remained under 90%. No batch-size change or OOM was recorded in this interval. Per-attempt session peaks and further progress are recorded in `runs/dispatch.events.jsonl`.

The foreground dispatcher is still running. Raw exit status, final receipt count, attempt outcomes, Test-access audit, zero-weight audit, and final telemetry will be appended after process completion. No performance analysis or candidate decision is included here.

## Evidence files

- `runs/dispatch.execution.log` — appended foreground stdout/stderr and raw exit status.
- `runs/dispatch.events.jsonl` — dispatcher input, scheduling, resource, attempt, receipt, and completion events.

## Final raw execution record

- **Dispatcher raw exit status:** `0` (`RUNNER_RAW_EXIT_STATUS=0` in `runs/dispatch.execution.log`). The dispatcher emitted `phase_end` with `reason=complete`, `completed=28`, `failures=[]`, and `pending=[]` at `2026-12-16T23:15:04+08:00`.
- **Verified receipts:** 28 `_SUCCESS.json` files. The 17 pre-existing verified receipts were preserved and skipped by resume checks; 11 remaining trajectories completed in this foreground session. Every final `completed` event has `exit_code=0`, `observed_epochs=50`, and the frozen code hash.
- **Final attempt IDs in completion events:**
  - MovieLens: `A00_HAVAT_005/attempt1`, `A00_HAVAT_010/attempt1`, `A00_HAVAT_015/attempt1`, `EPS_004/attempt1`, `EPS_007/attempt1`, `LAM_035/attempt1`, `LAM_200/attempt1`, `RHO_T_9980/attempt1`, `RHO_T_9998/attempt1`, `EPS_015/attempt1`, `EPS_025/attempt1`, `WD_3E4/attempt1`, `WD_1E3/attempt1`, `ASAM_0005/attempt1`, `ASAM_0015/attempt1`, `PGD2_010/attempt3`, `SYM_HIST_010/attempt1`.
  - KuaiRand: `EPS_004/attempt1`, `EPS_007/attempt1`, `LAM_200/attempt3`, `RHO_T_9998/attempt2`, `RHO_T_9980/attempt2`, `LAM_035/attempt3`, `EPS_013/attempt2`, `SYM_HIST_010/attempt1`, `PGD2_010/attempt1`, `ASAM_0005/attempt1`, `ASAM_0015/attempt1`.
- **Code and input hashes:** all three dispatcher `input_preflight` events report frozen code hash `1e3d49d081427abf45ccddf3cef0387d653fdc5f23546bab39d1973e9073a8a7`; the final preflight also records reference hash `e904a8a6022f8c483c71d67f1892de9e9779bd22d4315df3956eb47de2d7f612`, R5 source hash `f6eb526f740df67ef77df8c3269421ab0dc14354e33f9ef6a4814d4752b5c8c2`, and R7 source hash `98953de5e8484d935ac3dc3a7b28788f44b54d5786286877e2e014c277733688`.
- **Test-access audit:** all three dispatcher input preflights recorded `test_access_count=0` and KuaiRand/MovieLens per-dataset counts of zero. No Test evaluation was launched.
- **Saved-weight audit:** recursive scan of the run tree found zero `.pt`, `.pth`, `.ckpt`, `.pkl`, or `.safetensors` files.
- **Final dispatcher telemetry sample** (`23:14:53 +08:00`): GPU 0 9,675/24,576 MiB and 227.24/350 W; GPU 1 1,037/24,576 MiB and 254.13/350 W; host RAM fraction 0.1433. All 28 completed events report sampled peaks no greater than 2,080 MiB per run process; session memory remained within the configured 8,192 MiB/card limit.
- **Anomalies and interruptions:** before resume, stale incomplete attempts with partial epoch files were present; dispatcher recovery created new attempts where needed and retained the existing 17 verified successes. Some later telemetry samples exceeded 85% card power or memory while trajectories were running, with a maximum sampled power fraction of 0.9457 and maximum measured card memory of 23,802/24,576 MiB; these samples did not launch additional workers. Across all 37 `started` admissions, the maximum recorded power fraction was 0.8389 and maximum recorded card occupancy was 20,037/24,576 MiB (0.8153); maximum host RAM at admission was 0.7171. One of the post-admission power samples was GPU 1 at 300.30/350 W. The maximum dispatcher session reservation was 6,240 MiB/card and maximum per-run process peak was 2,080 MiB. No CUDA OOM or batch-size modification was recorded. No dispatcher failures remain.
- Full per-sample resource measurements, calibration and attempt file hashes, all receipts, Test-access fields, and raw attempt outcomes are preserved in `runs/dispatch.events.jsonl`; stdout/stderr and the exit status are preserved in `runs/dispatch.execution.log`.

This remains **PHASE_A_SELECTION_ONLY / VERIFICATION_INCOMPLETE (1/5 seeds)**. This execution record contains no performance interpretation or formal candidate verdict.

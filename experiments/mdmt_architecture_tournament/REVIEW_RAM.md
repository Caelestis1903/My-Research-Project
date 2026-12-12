# Scheme 1 host RAM and dispatch review

## 1. Verdict

**PASS** for `fa6826424`. Stage 0 may requalify the repaired source under the current-conversation runner. Stage 1 clearance requires independent verification of the new Stage 0 receipt.

## 2. Requirement verification

| Requirement | Verification |
| --- | --- |
| Prevent a repeat of the host RAM pause | The interrupted run started 25 workers and completed zero. The final admission left 593.5 MiB below the 90% limit. The largest rise between retained samples was 4,087.8 MiB over 15.9 seconds. The repair checks current `MemAvailable` against the headroom below 90% and reserves the candidate's dataset peak, the outstanding RSS growth of active workers on both cards and a shared 4 GiB margin. Live `VmRSS` and `VmHWM` and normal `wait4` reaping supply the process measurements. The regression tests strict host fit across both cards and growth of an observed peak. [Old events](../../research_report/mdmt_architecture_tournament/dispatch/stage1-m0ftxxvz/events.jsonl) · [Host headroom](common/dispatch.py#L164) · [Reservation](common/dispatch.py#L446) |
| Recover from host pressure | At a sampled 90%, the supervisor sends SIGTERM to the newest active worker and holds admissions while it stops. It rechecks host RAM before shedding another worker. A signaled exit or the worker's atomic-boundary exit code 130 requeues the job with a fresh attempt and a declared host RAM reason. Other failures pause the dispatch. [Recovery](common/dispatch.py#L407) · [Launch](common/dispatch.py#L492) |
| Preserve independent GPU admission | Each card uses its own current memory and power below 85%. The supervisor resamples after each launch and waits for the card's starting worker to allocate and write its manifest before another admission on that card. Its 8192 MiB budget uses supervised worker PIDs and calibrated full-process residency. Full-card telemetry includes other sessions. No projected power, projected 85% memory gate, fixed worker count or two-card fit requirement enters formal admission. A recorded CUDA OOM adds the existing CUDA-usable capacity and free-memory checks. Batch size stays 1024. The validation allowance follows the worker's two FP32 scores per row, with one GPU output buffer per pass. [Admission](common/dispatch.py#L214) · [Card loop](common/dispatch.py#L458) · [Validation allocation](common/worker.py#L189) |
| Requalify Stage 0 | Source fingerprint `9b1ace32f052c7c9592be9f60efd24adebcecdecfbe0df7acd90affe4a06e876` differs from the saved qualification. The live validator binds the rebuilt receipt to the source, device UUIDs, CPU and CUDA checks, ten smokes and two 200-step benchmarks. It requires positive per-worker host peaks and recomputes each dataset maximum, GPU footprints and the Stage 1 timing summary. All 12 retained bounded jobs resolve to fresh `attempt2` paths. [Qualification](common/dispatch.py#L554) · [Preflight gate](common/dispatch.py#L814) |
| Restart all registered Stage 1 rows | The dry roster selected all 40 rows with no reusable completions. The 25 interrupted rows resolve to `attempt2` and require an explicit `--attempt-reason`. The 15 unlaunched rows resolve to `attempt1`. The retry executes a fresh 50-epoch trajectory with the registered settings. Both stop controls remain in the launch path. [Roster](common/dispatch.py#L713) · [Attempt numbering](common/dispatch.py#L107) · [Stop controls](common/dispatch.py#L315) |
| Preserve methods, baselines and the decision contract | The source diff touches the dispatcher and its tests. Model formulas, tensor shapes, masks, routing, weighting, gradient paths and baseline implementations retain the prior approval. Both formal rosters use exactly seeds 2022–2026. The decision uses the mean of the paired five-seed deltas and waits for the complete registered panel. The final deliverables are execution and mechanical routing records. [Prior review](REVIEW_CORRECTIONS.md) · [Roster validation](common/dispatch.py#L144) · [Paired decision](common/tournament.py#L360) |

The isolated dispatch suite passed 10 CPU checks. A read-only dry roster verified the actual retained paths, source mismatch and mandatory Stage 1 retry reason. Replay of the historical event stream independently confirmed the host headroom and observed rise. The reviewed diff passed `git diff --check`.

## 3. Bugs and deviations

**MINOR.** `Popen.terminate()` polls the child before sending SIGTERM. A child that has already exited after `Active.poll()` can be reaped by that poll, leaving the supervisor with its last sampled RSS peak. A CPU subprocess reproduced the lost lifetime peak when termination followed the child's exit. A zero sample fails Stage 0 validation. A positive sample can omit late growth. During receipt review, compare `host_ram_shed` events with completed bounded jobs by PID and use an unaffected calibration for any overlapping completion. [Worker reaping](common/dispatch.py#L292) · [Pressure signal](common/dispatch.py#L446)

## 4. Corrections made

This review adds the report. The repair is in `fa6826424`.

## 5. Remaining risks

The 4 GiB margin comes from the observed host-wide rise. External allocations can change host usage between samples. The live receipt must establish the 12 bounded host peaks, deterministic CUDA check, GPU residency and admission evidence on the reviewed source and device UUIDs.

## 6. Run clearance

- **Stage 0** may start under the foreground runner after checking both stop controls.
- **Stage 1** may start with an explicit host RAM restart reason after independent verification of the new Stage 0 receipt. The complete five-seed panel is required before routing.
- **Stage 2** requires `ADVANCE` from the current, complete Stage 1 replay and an agreeing receipt.

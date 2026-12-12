# CODER IMPLEMENTATION REPORT

## Host RAM admission and recovery

The [interrupted Stage 1 dispatch](../../research_report/mdmt_architecture_tournament/dispatch/stage1-m0ftxxvz/events.jsonl) admitted worker 25 at 89.0737% host RAM, about 593.5 MiB below the 90% limit on a host with 65,607,248 KiB of RAM. The next recorded outcome was a pause after all 25 workers were joined. Zero completed. The largest increase between logged samples was approximately 4,088 MiB over 15.9 seconds, from 07:00:40.790 to 07:00:56.658 UTC. That host-wide change includes concurrent activity and supplies the 4 GiB shared margin. The earlier session tracked GPU PID residency and sampled total host RAM.

[Dispatch](common/dispatch.py) uses Linux `VmRSS` and `VmHWM` for live workers and `wait4().ru_maxrss` at exit. Stage 0 records lifetime high-water marks for all 12 bounded workers, including the two primary benchmarks with full validation, and reports the maximum by dataset. The formal queue starts with those maxima and raises them as it observes larger values. Admission requires the current host RAM to leave room below 90% for the candidate's estimated peak, the outstanding growth of every active worker across both cards, and the shared margin. Each active worker contributes its estimated peak less its sampled current RSS, floored at zero. Stage 0 uses 4 GiB per worker as the initial estimate while collecting its first measurements.

At a sample of 90% or higher, the dispatcher logs the pressure and sends the newest active worker SIGTERM. It holds further admissions and shedding while that worker stops. After exit it resamples host RAM before deciding whether to shed another worker. An interrupted worker returns to the queue and starts at the next attempt number with a host RAM retry reason. A worker that completes during signaling goes through the normal audit. Unexpected exits still pause the stage. Sample, shed and requeue events preserve the measured RAM and attempt evidence.

## GPU calibration

The per-card decisions retain the current GPU memory and power thresholds of 85%, the session limit of 8192 MiB and the CUDA-usable physical fit check after an observed OOM. The prior [Stage 0 measurements](../../research_report/mdmt_architecture_tournament/dispatch/stage0-jbwlp1ai/stage_0_preflight.json) show full-process primary residency of 802 MiB at smoke and 808 MiB at benchmark on KuaiRand, and 500 MiB at smoke and 504 MiB at benchmark on MovieLens. Both available KuaiRand primary epoch 1 memory records also show 808 MiB. The dispatcher reserves this measured difference, or the larger validation score allocation if applicable, for arms with smoke-only measurements. For Stage 2 KuaiRand it adds 2 MiB for the float32 scores of 150,460 additional validation rows. Live NVML and epoch high-water measurements continue to raise the GPU footprint.

## Checks and handoff

The isolated dispatch CPU tests passed. They cover strict host fit across the two cards, a rising resident-memory estimate, lifetime RSS recovery for a real CPU child, Stage 0 qualification evidence, CUDA validation accounting, and recovery by requeuing the newest worker while the other keeps running. Syntax parsing and whitespace checks passed.

The actual retained paths resolve to attempt 2 for all 12 Stage 0 jobs and for 25 of 40 Stage 1 rows. The remaining 15 Stage 1 rows resolve to attempt 1. The new source fingerprint requires a reviewed Stage 0 receipt before Stage 1 can proceed with a declared `--attempt-reason`. Live host calibration and recovery remain for the supervised run. Concurrent processes can change host usage between samples.

# Scheme 2 Stage 0 review

**Verdict — PASS.** The Stage 0 preflight is `READY` and its dispatch is `COMPLETE`. Stage 1 is cleared for the registered 20 Scheme 2 runs using seeds 2022–2026 and live resource checks. [Approved design](../../experiments/mdmt_architecture_tournament/scheme_2/DESIGN_SPECIFICATION.md) · [Implementation re-review](../../experiments/mdmt_architecture_tournament/scheme_2/REVIEW_FIXES.md) · [Preflight](stage_0_preflight.json)

## Requirements verified

- **CPU and CUDA readiness.** All 68 common and Scheme 2 CPU tests passed, covering real first-batch ordinary and joint steps, determinism, RNG isolation, and read/write boundaries. Both RTX 3090 probes reported PyTorch 2.9.0+cu126 with CUDA 12.6. [CPU log](dispatch/stage0-3q6ff9ql/cpu-pytest.log) · [CUDA probe 1](dispatch/stage0-3q6ff9ql/cuda-probe-GPU-2a59fb49-6bef-5320-74ab-ffb24d056908.log) · [CUDA probe 2](dispatch/stage0-3q6ff9ql/cuda-probe-GPU-4ac4b341-3045-1093-fec3-492516863e5a.log)
- **Exact CUDA roster and budget.** Three arms each completed one batch on KuaiRand holdout and MovieLens official. Each dataset's primary benchmark completed 200 steps with 150 ordinary updates and 50 joint updates, totaling 204,800 training rows. All eight receipts match the dispatch, worker logs, and current runtime source hashes. Launches used the isolated interpreter from `scheme_2/examples/`, FP32 with AMP and TF32 disabled, batch size 1,024, three members, joint period four, and diagnostic seed 2022. [Dispatch receipt](dispatch/stage0-3q6ff9ql/dispatch.json) · [Dispatcher implementation report](../../experiments/mdmt_architecture_tournament/CODER_DISPATCH.md)
- **Data and output scope.** Each run manifest identifies the pinned Train/Validation manifest. All eight run manifests and preflight receipts record `test_access_count=0`. The loader enforces the literal input whitelist. Stage 0 produced scalar receipts and logs under the suite roots, with zero formal trajectories or checkpoints. The preflight records the shared-baseline producer identity. Stage 1 routing requires the 20 audited shared baseline records from that producer. [Loader](../../experiments/mdmt_architecture_tournament/common/data_whitelist.py) · [Run matrix](../../experiments/mdmt_architecture_tournament/tournament/run_matrix.json) · [Preflight](stage_0_preflight.json)
- **Resources.** The event log shows one preflight worker per card. Recorded maxima were 16.11% host RAM and, at admission, 5.70% card VRAM and 81.15% card power. The largest sampled worker residency was 508 MiB against the 8,192 MiB session cap. Peak CUDA allocation stayed below the 12 GB activation-checkpointing trigger. [Dispatch events](dispatch/stage0-3q6ff9ql/events.jsonl) · [Preflight](stage_0_preflight.json)

| Primary benchmark | Train rows/s | Validation rows/s | Peak allocated MiB | Peak reserved MiB | NVML resident MiB |
|---|---:|---:|---:|---:|---:|
| KuaiRand holdout | 22,462 | 124,929 | 116.3 | 144 | 508 |
| MovieLens official | 20,754 | 155,220 | 104.1 | 126 | 490 |

## Findings and corrections

The review found zero blocking deviations and required zero corrections. Verification used existing receipts and source files.

## Remaining limits

The measured throughput projects **17.70 GPU-hours** for the 20 Scheme 2 Stage 1 runs, or about **8.85 hours** under balanced use of both GPUs. The projection applies primary-arm timings to both arms and covers the Scheme 2 queue. The provisional Stage 2 estimate is **20.94 GPU-hours** for new Scheme 2 runs. Stage 2 admission requires the audited five-seed Stage 1 `ADVANCE` decision and uses timings from the completed Stage 1 runs. [Preflight estimates](stage_0_preflight.json) · [Implementation re-review](../../experiments/mdmt_architecture_tournament/scheme_2/REVIEW_FIXES.md)

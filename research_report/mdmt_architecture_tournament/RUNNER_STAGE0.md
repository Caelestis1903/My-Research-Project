# Experiment execution report

## 1. Experiment ID and status

**MDMT architecture tournament, Scheme 1, Stage 0.** Dispatch `stage0-jbwlp1ai` closed `COMPLETE` with exit code 0 at 2026-12-12 14:53:40 CST (UTC+08:00). The Stage 0 receipt is `PASS`. A post-run call to the reviewed `common.dispatch.checked_preflight` accepted the receipt against the current source fingerprint and both live GPU UUIDs. The invocation copy and suite receipt are byte-identical. Stage 1 requires the independent live-receipt review. [Dispatch closure](dispatch/stage0-jbwlp1ai/dispatch.json) · [Stage 0 receipt](stage_0_preflight.json)

## 2. Source and configuration

- Worktree `/home_new/xzf/scheme1_20261212`, HEAD `2f47dec46a3e76aa962818418d24f42c2bd65a0e`. Reviewed implementation `238c58143`. The difference is the review report. Tracked files were clean before and after execution. Source fingerprint `c71921ea45514cbbee91978b32a4795e3734f31b9cdc2bcf9589c1605a3bbdb6`. [Source review](../../experiments/mdmt_architecture_tournament/REVIEW_CORRECTIONS.md)
- Dataset protocols `kr_holdout_20261212` for KuaiRand and `official` for MovieLens. Bounded worker settings were seed **2022**, batch size 1024, FP32 with AMP and TF32 disabled, learning rate `1e-3`, and Fast EMA `0.999`. Each smoke ran one optimizer step and evaluated 1,024 rows twice. Each primary benchmark ran 200 optimizer steps and two full Validation passes. The registered formal panel has seeds **2022, 2023, 2024, 2025, 2026**. [Design specification](../../experiments/mdmt_architecture_tournament/DESIGN_SPECIFICATION.md)
- Both current suite stop controls were clear at dispatch and after closure. The admission log records all 12 worker launches. Across those admissions, maxima were 17.69% host RAM, 10.58% card memory, 84.95% card power, and 0 MiB of existing session residency on the target card. The highest measured full-process footprint was 808 MiB against the 8,192 MiB per-card session budget. [Supervisor events](dispatch/stage0-jbwlp1ai/events.jsonl)

The command ran from the tournament suite directory.

```bash
/home_new/xzf/envs/scheme1_20261212/phase0-3-env/bin/python -B -m common.dispatch stage0
```

## 3. Checks

| Check | Result | Log |
| --- | --- | --- |
| CPU pytest | 66 passed, 1 opt-in CUDA test skipped, 34.50 s | [CPU log](dispatch/stage0-jbwlp1ai/cpu-pytest.log) |
| GPU 0 probe, `GPU-4ac4b341-3045-1093-fec3-492516863e5a` | RTX 3090, 24,135 MiB CUDA-usable, PyTorch `2.9.0+cu126`, CUDA `12.6` | [GPU 0 log](dispatch/stage0-jbwlp1ai/cuda-probe-GPU-4ac4b341-3045-1093-fec3-492516863e5a.log) |
| GPU 1 probe, `GPU-2a59fb49-6bef-5320-74ab-ffb24d056908` | RTX 3090, 24,135 MiB CUDA-usable, PyTorch `2.9.0+cu126`, CUDA `12.6` | [GPU 1 log](dispatch/stage0-jbwlp1ai/cuda-probe-GPU-2a59fb49-6bef-5320-74ab-ffb24d056908.log) |
| Deterministic CUDA pytest on GPU 0 | 1 passed, 2.38 s, 432 MiB sampled peak | [CUDA pytest log](dispatch/stage0-jbwlp1ai/cuda-deterministic-pytest.log) |
| Bounded CUDA workers | 10/10 smokes and 2/2 benchmarks completed | [Worker records](stage_0_preflight.json) |

## 4. Raw runtime metrics

Rates are rows per second. Validation rows count both evaluation passes. Full-process peaks use NVML samples and the recorded allocator high-water marks. The receipt preserves full timer precision and records each attempt’s launch log and output directory. Each directory contains the worker manifest and preflight JSON. Stage 0 records runtime qualification metrics. [Raw worker records](stage_0_preflight.json)

| Dataset | Mode | Arm | GPU | Steps | Train rows | Validation rows | Train rows/s | Validation rows/s | Peak CUDA allocated bytes | Peak CUDA reserved bytes | NVML process bytes | Full peak MiB | Wall s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KuaiRand | Smoke | `S1_DUAL_INTERACTION` | 0 | 1 | 1,024 | 2,048 | 1,375.61 | 76,594.78 | 419,966,464 | 459,276,288 | 840,957,952 | 802 | 6.188 |
| KuaiRand | Smoke | `S1_LINEAR_PAIR_REPLACE` | 1 | 1 | 1,024 | 2,048 | 1,418.51 | 110,044.18 | 275,526,656 | 312,475,648 | 694,157,312 | 662 | 6.170 |
| KuaiRand | Smoke | `S1_NO_CONDITION_STREAM` | 0 | 1 | 1,024 | 2,048 | 1,464.01 | 66,415.15 | 283,112,448 | 341,835,776 | 723,517,440 | 690 | 6.564 |
| KuaiRand | Smoke | `BASE_M3_WD` | 1 | 1 | 1,024 | 2,048 | 1,794.60 | 39,043.35 | 120,312,832 | 140,509,184 | 520,093,696 | 496 | 6.771 |
| KuaiRand | Smoke | `BASE_HYPERGATE_WD` | 0 | 1 | 1,024 | 2,048 | 3,248.03 | 165,409.78 | 139,322,368 | 159,383,552 | 538,968,064 | 514 | 5.267 |
| KuaiRand | Benchmark | `S1_DUAL_INTERACTION` | 1 | 200 | 204,800 | 200,614 | 40,738.34 | 213,834.32 | 423,723,008 | 465,567,744 | 847,249,408 | 808 | 9.494 |
| MovieLens | Smoke | `S1_DUAL_INTERACTION` | 1 | 1 | 1,024 | 2,048 | 2,855.13 | 130,472.18 | 117,325,312 | 142,606,336 | 524,288,000 | 500 | 1.904 |
| MovieLens | Smoke | `S1_LINEAR_PAIR_REPLACE` | 1 | 1 | 1,024 | 2,048 | 2,187.52 | 135,557.77 | 109,985,280 | 121,634,816 | 503,316,480 | 480 | 1.558 |
| MovieLens | Smoke | `S1_NO_CONDITION_STREAM` | 0 | 1 | 1,024 | 2,048 | 1,673.27 | 145,309.42 | 97,558,016 | 115,343,360 | 497,025,024 | 474 | 1.778 |
| MovieLens | Smoke | `BASE_M3_WD` | 1 | 1 | 1,024 | 2,048 | 2,251.69 | 51,695.10 | 96,746,496 | 121,634,816 | 501,219,328 | 478 | 1.919 |
| MovieLens | Smoke | `BASE_HYPERGATE_WD` | 0 | 1 | 1,024 | 2,048 | 3,304.10 | 172,123.14 | 119,041,024 | 136,314,880 | 515,899,392 | 492 | 1.756 |
| MovieLens | Benchmark | `S1_DUAL_INTERACTION` | 0 | 200 | 204,800 | 200,042 | 62,608.33 | 337,310.77 | 125,551,104 | 146,800,640 | 528,482,304 | 504 | 4.992 |

The receipt estimates 2,395.33 s per KuaiRand Stage 1 run and 676.67 s per MovieLens run. Its 40-run estimate is 61,440.08 serial GPU-seconds (17 h 4 min) or 30,720.04 s (8 h 32 min) with one worker per card and balanced assignment. The estimate uses the same-dataset primary throughput for each arm. [Stage 1 ETA inputs](stage_0_preflight.json)

## 5. Errors, missing runs, and logs

Zero runtime failures, zero retries, and zero missing Stage 0 runs. All worker PIDs had exited at closure. The suite receipt and all 12 worker records report `test_access_count=0`. Formal trajectories are pending their stage gates. [Dispatch closure](dispatch/stage0-jbwlp1ai/dispatch.json) · [Full events](dispatch/stage0-jbwlp1ai/events.jsonl) · [Raw receipt and worker log paths](stage_0_preflight.json)

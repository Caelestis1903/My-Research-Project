# Experiment execution report

## 1. Experiment ID and closure

MDMT architecture tournament, Scheme 1, Stage 0, dispatch `stage0-9kf98104`. The foreground dispatcher closed `COMPLETE` with exit code 0 at 15:17:51 CST on 2026-12-12. All 12 bounded workers completed on `attempt2`, and all 12 were reaped. A post-closure check found none of their PIDs in `/proc` or the CUDA process list. [Dispatch receipt](dispatch/stage0-9kf98104/dispatch.json) · [Supervisor events](dispatch/stage0-9kf98104/events.jsonl)

## 2. Source, configuration and seeds

The worktree `/home_new/xzf/scheme1_20261212` ran reviewed commit `fa6826424eb6e5936ab1304580870a0a404a20b2` with source fingerprint `9b1ace32f052c7c9592be9f60efd24adebcecdecfbe0df7acd90affe4a06e876`. Tracked source files were clean at launch and closure. The dispatcher updated the tracked Stage 0 receipt. Both configured suite stop paths were absent at launch and closure. The isolated environment reported PyTorch `2.9.0+cu126`, CUDA `12.6` and two RTX 3090s with 24,135 MiB of CUDA-usable memory each. [Implementation review](../../experiments/mdmt_architecture_tournament/REVIEW_RAM.md) · [Active receipt](stage_0_preflight.json)

Stage 0 used seed 2022, FP32, batch 1024, Adam at `0.001` and EMA decay `0.999`. KuaiRand used `kr_holdout_20261212` and MovieLens used `official`. Each dataset ran five one-step smokes and one primary benchmark with 200 optimizer and EMA updates and two full validation passes. The registered formal seeds are 2022–2026, with decisions based on the complete five-seed aggregate. [Design specification](../../experiments/mdmt_architecture_tournament/DESIGN_SPECIFICATION.md)

The command ran from `/home_new/xzf/scheme1_20261212/experiments/mdmt_architecture_tournament`.

```bash
/home_new/xzf/envs/scheme1_20261212/phase0-3-env/bin/python -B -m common.dispatch stage0 \
  --attempt-reason 'Requalify revised admission after host RAM pressure in stage1-m0ftxxvz'
```

## 3. Checks and resource measurements

The CPU suite recorded 70 passes and one expected CUDA-only skip. The separate deterministic CUDA case passed. `checked_preflight` accepted the active receipt against the current source and GPU identities. The active receipt matched the invocation copy byte for byte, including every bounded worker's positive host RSS peak. All 12 worker manifests recorded `test_access_count=0`. [CPU pytest log](dispatch/stage0-9kf98104/cpu-pytest.log) · [CUDA pytest log](dispatch/stage0-9kf98104/cuda-deterministic-pytest.log) · [Invocation receipt](dispatch/stage0-9kf98104/stage_0_preflight.json)

The 12 admission samples matched the selected GPU and job. The maxima across admissions were 20.25% current card memory, 64.76% current card power and 46.27% host RAM. The highest recorded host sample was 46.39%. Every admission retained positive headroom below the 90% host limit after accounting for candidate RSS, outstanding worker RSS growth and the shared 4 GiB margin. The largest measured worker GPU residency was 808 MiB under the 8,192 MiB per-card session budget. [Supervisor events](dispatch/stage0-9kf98104/events.jsonl)

| Bounded job | KuaiRand GPU MiB | KuaiRand host RSS KiB | MovieLens GPU MiB | MovieLens host RSS KiB |
| --- | ---: | ---: | ---: | ---: |
| `S1_DUAL_INTERACTION` smoke | 802 | 1,913,384 | 500 | 1,632,096 |
| `S1_LINEAR_PAIR_REPLACE` smoke | 662 | 1,905,548 | 480 | 1,634,104 |
| `S1_NO_CONDITION_STREAM` smoke | 690 | 1,908,064 | 474 | 1,634,640 |
| `BASE_M3_WD` smoke | 496 | 1,844,176 | 478 | 1,577,532 |
| `BASE_HYPERGATE_WD` smoke | 514 | 1,675,628 | 492 | 1,410,632 |
| `S1_DUAL_INTERACTION` benchmark | 808 | 1,929,456 | 504 | 1,647,888 |

| Primary benchmark | Train rows | Validation rows across both passes | Train rows/s | Validation rows/s | Worker wall seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| KuaiRand | 204,800 | 200,614 | 19,279.96 | 79,311.41 | 18.55 |
| MovieLens | 204,800 | 200,042 | 24,615.07 | 228,691.38 | 10.98 |

The bounded receipt contains runtime and resource metrics. It records a Stage 1 timing projection of 135,127 GPU-seconds serial or 67,564 seconds balanced with one worker per card, using each dataset's primary benchmark as the proxy for its other arms. Each `started` event links to the corresponding full execution log and output directory. [Bounded receipt](dispatch/stage0-9kf98104/stage_0_preflight.json) · [Worker log paths](dispatch/stage0-9kf98104/events.jsonl)

## 4. Runtime errors and missing runs

Zero worker failures, CUDA OOMs, host RAM sheds or requeues were recorded. All 12 required Stage 0 receipts are present. The 40 registered Stage 1 trajectories remain pending. [Supervisor events](dispatch/stage0-9kf98104/events.jsonl) · [Stage 1 attempt report](RUNNER_STAGE1.md)

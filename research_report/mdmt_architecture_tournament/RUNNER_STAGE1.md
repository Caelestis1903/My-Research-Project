# Experiment execution report

## 1. Experiment ID and status

MDMT architecture tournament, Scheme 1, Stage 1, dispatch `stage1-m0ftxxvz`. The foreground dispatcher started the registered 40-run queue at 14:59:02 and closed `PAUSED` with exit code 1 at 15:01:41 on 2026-12-12 (CST, UTC+08:00). The dispatcher recorded `Active workers reached the host RAM limit`. It started 25 trajectories, joined all 25 workers, and recorded zero completed trajectories. [Dispatch receipt](dispatch/stage1-m0ftxxvz/dispatch.json) · [Supervisor events](dispatch/stage1-m0ftxxvz/events.jsonl)

## 2. Source and configuration

The worktree `/home_new/xzf/scheme1_20261212` was clean at HEAD `ac0f43833c5523e0e4f85337f2793b8e9ae82654`. The reviewed implementation is `238c58143`, with fingerprint `c71921ea45514cbbee91978b32a4795e3734f31b9cdc2bcf9589c1605a3bbdb6`. Tracked files were clean at closure. The two current suite stop files were absent at launch and after closure. The dedicated PyTorch `2.9.0+cu126` environment reported CUDA `12.6` and two RTX 3090 devices with 24,135 MiB of CUDA-usable memory each. [Implementation review](../../experiments/mdmt_architecture_tournament/REVIEW_CORRECTIONS.md) · [Live Stage 0 review](REVIEW_STAGE0.md)

The matrix specifies `kr_holdout_20261212` for KuaiRand and `official` for MovieLens. Each dataset uses `S1_DUAL_INTERACTION`, `S1_LINEAR_PAIR_REPLACE`, `BASE_M3_WD`, and `BASE_HYPERGATE_WD` with seeds **2022, 2023, 2024, 2025, and 2026**, 50 epochs, batch 1024, FP32 with AMP and TF32 disabled, Adam at `0.001` with betas `(0.9, 0.999)` and epsilon `1e-8`, and inference-only EMA with decay `0.999`. The registered weight decay is `1e-5` for KuaiRand and `1e-4` for MovieLens, with each arm's optimizer groups defined in the design. Each run records natural-row training and online and EMA validation. [Run matrix](../../experiments/mdmt_architecture_tournament/tournament/run_matrix.json) · [Design specification](../../experiments/mdmt_architecture_tournament/DESIGN_SPECIFICATION.md)

The command ran from `/home_new/xzf/scheme1_20261212/experiments/mdmt_architecture_tournament`.

```bash
/home_new/xzf/envs/scheme1_20261212/phase0-3-env/bin/python -B -m common.dispatch stage1
```

## 3. Run status and missing runs

| Dataset and arm | Registered | Started | Joined | Completed | Epoch JSONs |
| --- | ---: | ---: | ---: | ---: | --- |
| KuaiRand `S1_DUAL_INTERACTION` | 5 | 5 | 5 | 0 | Epoch 1 for seeds 2022 and 2024 |
| KuaiRand `S1_LINEAR_PAIR_REPLACE` | 5 | 5 | 5 | 0 | 0 |
| KuaiRand `BASE_M3_WD` | 5 | 5 | 5 | 0 | 0 |
| KuaiRand `BASE_HYPERGATE_WD` | 5 | 5 | 5 | 0 | 0 |
| MovieLens `S1_DUAL_INTERACTION` | 5 | 5 | 5 | 0 | 0 |
| MovieLens `S1_LINEAR_PAIR_REPLACE` | 5 | 0 | 0 | 0 | 0 |
| MovieLens `BASE_M3_WD` | 5 | 0 | 0 | 0 | 0 |
| MovieLens `BASE_HYPERGATE_WD` | 5 | 0 | 0 | 0 | 0 |
| Total | 40 | 25 | 25 | 0 | 2 |

All 25 started trajectories used `attempt1`. Twenty-three workers joined with exit code 130. The MovieLens primary workers for seeds 2025 and 2026 joined with exit code `-15` (SIGTERM) before writing manifests. A post-closure `/proc` check found zero live PIDs from the launch list. The 23 manifests each recorded `test_access_count=0`. The attempt directories contain run manifests and epoch JSONs only. [Per-worker launch and join records](dispatch/stage1-m0ftxxvz/events.jsonl)

All 40 registered trajectories still require a complete 50-epoch record. Offline Stage 1 routing is pending the complete panel.

## 4. Raw metrics and logs

The two retained first-epoch records each contain 1,905,825 fit rows, 1,862 optimizer and EMA updates, and 200,614 evaluation rows across the online and EMA passes. Their full-precision JSON records preserve training objectives, online and EMA AUC and LogLoss for every domain, task and eligible domain–task cell, timing, memory and diagnostics. [Seed 2022 epoch 1](../../experiments/mdmt_architecture_tournament/scheme_1/runs/kr_holdout_20261212/kuairand/S1_DUAL_INTERACTION/s2022/attempt1/epoch_001.json) · [Seed 2024 epoch 1](../../experiments/mdmt_architecture_tournament/scheme_1/runs/kr_holdout_20261212/kuairand/S1_DUAL_INTERACTION/s2024/attempt1/epoch_001.json)

The supervisor event stream records every admission, worker PID, GPU UUID, output directory and `.formal.execution.log` path. All 25 worker logs remain at those paths. No worker log contained an out-of-memory error or traceback. [Supervisor events](dispatch/stage1-m0ftxxvz/events.jsonl)

## 5. Runtime error

The 25 admissions matched a fresh `admit` sample on the selected GPU. Across those admissions, maxima were 58.48% current card memory, 84.81% current card power, 89.0737% current host RAM, 7,536 MiB of measured session residency and 8,152 MiB of session reservation including the candidate. The last admission sample was at 15:01:22 CST. A later sample met the active-worker stop condition of host RAM at or above 90%. The supervisor raises before writing the periodic or admission sample, so the exact crossing value is unavailable. The closure and all join events were written to disk. [Supervisor events](dispatch/stage1-m0ftxxvz/events.jsonl) · [Host RAM check and sampling order](../../experiments/mdmt_architecture_tournament/common/dispatch.py#L364) · [Dispatch receipt](dispatch/stage1-m0ftxxvz/dispatch.json)

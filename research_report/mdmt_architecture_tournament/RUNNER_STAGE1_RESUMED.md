# Experiment execution report

## Experiment ID and status

MDMT architecture tournament, Scheme 1, Stage 1, dispatch `stage1-7vybaalg`. The foreground dispatcher started at 15:31:29 and closed `COMPLETE` at 21:12:39 CST (UTC+08:00) on 2026-12-12. All 40 workers joined after completing 50 epochs, with 2,000 epoch records and zero live worker PIDs at the closure check. The registered Stage 1 replay exited 0 with execution status `COMPLETE` and screening status `STOP`. Stage 2 has zero launches. [Dispatch receipt](dispatch/stage1-7vybaalg/dispatch.json) · [Supervisor events](dispatch/stage1-7vybaalg/events.jsonl) · [Screening receipt](stage_1_screening_summary.json)

## Source, configuration and seeds

The Scheme 1 worktree was at `85eb712a8e48079ca2e3829c90f464bd22d9cb99`, with tracked files clean before replay. The reviewed Stage 0 dispatcher revision was `fa6826424` and the verified preflight fingerprint was `9b1ace32f052c7c9592be9f60efd24adebcecdecfbe0df7acd90affe4a06e876`. The dedicated environment used PyTorch 2.9.0+cu126 with two RTX 3090 devices. Both suite stop controls were absent at the closure check. [Stage 0 RAM review](REVIEW_STAGE0_RAM.md) · [Preflight receipt](stage_0_preflight.json)

Each dataset and arm ran seeds **2022, 2023, 2024, 2025 and 2026** at 50 epochs, batch size 1024, FP32 with AMP and TF32 disabled, Adam at 0.001 with betas (0.9, 0.999) and epsilon 1e-8, and inference-only EMA with decay 0.999. The registered weight decay was 1e-5 for KuaiRand and 1e-4 for MovieLens, with optimizer groups and loss defined by arm. KuaiRand used `kr_holdout_20261212` with six eligible domain–task cells. MovieLens used `official` with five eligible cells. All 40 manifests record zero Test accesses. [Run matrix](../../experiments/mdmt_architecture_tournament/tournament/run_matrix.json) · [Design specification](../../experiments/mdmt_architecture_tournament/DESIGN_SPECIFICATION.md)

The foreground dispatch and offline replay ran from `/home_new/xzf/scheme1_20261212/experiments/mdmt_architecture_tournament`.

```bash
/home_new/xzf/envs/scheme1_20261212/phase0-3-env/bin/python -B -m common.dispatch stage1 \
  --attempt-reason "Fresh Stage 1 after host RAM pressure in stage1-m0ftxxvz and Stage 0 requalification on fa6826424."
/home_new/xzf/envs/scheme1_20261212/phase0-3-env/bin/python -B -m common.tournament --stage 1
```

## Run status and missing runs

| Dataset | Arm | Registered | Completed | Epoch records |
| --- | --- | ---: | ---: | ---: |
| KuaiRand | `S1_DUAL_INTERACTION` | 5 | 5 | 250 |
| KuaiRand | `S1_LINEAR_PAIR_REPLACE` | 5 | 5 | 250 |
| KuaiRand | `BASE_M3_WD` | 5 | 5 | 250 |
| KuaiRand | `BASE_HYPERGATE_WD` | 5 | 5 | 250 |
| MovieLens | `S1_DUAL_INTERACTION` | 5 | 5 | 250 |
| MovieLens | `S1_LINEAR_PAIR_REPLACE` | 5 | 5 | 250 |
| MovieLens | `BASE_M3_WD` | 5 | 5 | 250 |
| MovieLens | `BASE_HYPERGATE_WD` | 5 | 5 | 250 |
| Total | | 40 | 40 | 2,000 |

The closure contains 25 fresh `attempt2` runs and 15 `attempt1` runs. All registered Stage 1 rows completed and replay found zero evidence issues. [Dispatch receipt](dispatch/stage1-7vybaalg/dispatch.json) · [Screening receipt](stage_1_screening_summary.json)

## Raw metrics

The displayed endpoint is each run's earliest epoch with maximum full-precision online Validation Macro AUC. EMA uses that same epoch. Every table value below is an equal-weight mean over all five registered seeds, displayed to nine decimal places. [Screening receipt](stage_1_screening_summary.json)

| Dataset | Arm | Online Macro AUC | Online Macro LogLoss | EMA Macro AUC | EMA Macro LogLoss |
| --- | --- | ---: | ---: | ---: | ---: |
| KuaiRand | `S1_DUAL_INTERACTION` | 0.712860609 | 0.455142229 | 0.715351541 | 0.452395807 |
| KuaiRand | `S1_LINEAR_PAIR_REPLACE` | 0.704472733 | 0.458369211 | 0.708032051 | 0.456111776 |
| KuaiRand | `BASE_M3_WD` | 0.715532633 | 0.455039020 | 0.717938920 | 0.452763910 |
| KuaiRand | `BASE_HYPERGATE_WD` | 0.716667829 | 0.454635896 | 0.719329077 | 0.452848537 |
| MovieLens | `S1_DUAL_INTERACTION` | 0.753689316 | 0.540000993 | 0.755198861 | 0.537362782 |
| MovieLens | `S1_LINEAR_PAIR_REPLACE` | 0.753588801 | 0.544418122 | 0.754989248 | 0.541279568 |
| MovieLens | `BASE_M3_WD` | 0.754143365 | 0.538381754 | 0.756372943 | 0.535418927 |
| MovieLens | `BASE_HYPERGATE_WD` | 0.752202267 | 0.539393309 | 0.753133389 | 0.537805574 |

| Dataset | Registered reference | Online Macro AUC paired mean delta | Online Macro LogLoss paired mean delta | Macro AUC gate |
| --- | --- | ---: | ---: | --- |
| KuaiRand | `S1_LINEAR_PAIR_REPLACE` | +0.008387876 | −0.003226982 | Pass |
| KuaiRand | `BASE_HYPERGATE_WD` | −0.003807220 | +0.000506333 | Fail |
| MovieLens | `S1_LINEAR_PAIR_REPLACE` | +0.000100516 | −0.004417129 | Fail |
| MovieLens | `BASE_M3_WD` | −0.000454049 | +0.001619239 | Fail |

Deltas are `S1_DUAL_INTERACTION` minus reference on the online-selected endpoint. Both matched-control cell checks and the cross-dataset minimum gain check passed. The no-unexpected-collapse check failed. The diagnostic export contains 457 rows flagged as unexpected collapse, with 288 `C_CROSS_ENERGY` and 169 `G_CROSS_ENERGY` alerts. [Screening receipt](stage_1_screening_summary.json) · [Diagnostic alerts](diagnostic_alerts.csv)

The 744 paired rows include full-precision means for per-domain, per-task and eligible domain–task cell AUC and LogLoss, as well as Macro, Traffic and pooled metrics at the selected epoch, epoch 10 and epoch 50 for both views. The traffic weighting uses six eligible cells on KuaiRand and five on MovieLens. [Paired comparisons](paired_comparison.csv) · [Final comparison](../../experiments/mdmt_architecture_tournament/tournament/final_comparison.csv) · [Final decision](final_decision.json)

## Logs and runtime errors

The event stream maps each worker to its complete `.formal.execution.log` and scalar output directory. All 40 worker logs are present. The completed dispatch recorded zero worker failures, CUDA OOMs, host RAM shedding events or requeues. Its sampled host RAM peak was 86.17%. [Supervisor events](dispatch/stage1-7vybaalg/events.jsonl)

The preceding dispatch `stage1-m0ftxxvz` paused after reaching the host RAM limit. All 25 workers from that invocation joined with zero completed trajectories. The current dispatch started all 40 rows after the reviewed RAM dispatcher requalification. The preceding attempt logs and records are retained. [Interrupted execution report](RUNNER_STAGE1.md) · [Stage 0 RAM review](REVIEW_STAGE0_RAM.md)

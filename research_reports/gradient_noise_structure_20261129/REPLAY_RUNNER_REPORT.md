# EXPERIMENT EXECUTION REPORT

**Status `REPLAY_COMPLETE`.** Both CUDA smoke checks passed. All 10 AXIS-IID2 trajectories and 20 anchors completed. The formal roster recorded 500 exact epoch fingerprints and 17,250 canonical Adam and EMA updates.

## 1. Experiment ID

RV-GNSA, EXP075 AXIS-IID2 replay with S1 and conditionally enabled S2 at E10 and E50. The independent R1 implementation review released the corrected digest as `PASS WITH FIXES`, with formal dispatch gated on both smoke exits. [Design](REPLAY_DESIGN_SPECIFICATION.md) · [Release review](REPLAY_IMPLEMENTATION_REVIEW_R1.md)

## 2. Git and worktree

Branch `26-11-29`, worktree `/home/xzf/Code/phase0-3_gradient_noise_structure_20261129`, dispatch HEAD `03195fcfb1403e7bfc980f950913c9d88067c7e0`. The released worker and replay reports were untracked at dispatch. The runner independently verified the SHA-256 `13fd098d60412852c56587711fd2897f211299f02a92284239bd16b3c5535d90` using the sorted six-file manifest. The frozen design SHA-256 is `530b276dffab632f02f010750a6c464dcdbf26d29d8d305fc2f318d168c1648d`.

## 3. Config

The worker replays the authenticated EXP075 M3oE fixed1 trajectory for MovieLens-1M and KuaiRand-Pure through 50 epochs. Each natural full batch contains 40,960 rows. MovieLens has 20 steps per epoch and a 21,927-row tail. KuaiRand has 49 steps per epoch and a 40,052-row tail. The full roster has 17,250 canonical Adam and EMA updates. Source settings are FP32, sample BCE, alpha .03, view mixture .25, Adam learning rate .01, betas (.9, .999), epsilon 1e−8, and coupled weight decay 1e−4 and 1e−5 for MovieLens and KuaiRand. The respective fixed EMA coefficients are .9828205985452511 and .995.

Workers used Python 3.13.5 and PyTorch 2.9.0+cu126 from `/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python` with `-B`. Each run log records the full invocation, the physical GPU UUID and the source and output paths. CUDA reported 24,135.1875 MiB usable on each RTX 3090. Admission used independent current board memory and power below 85%, current host RAM below 90%, allocation acknowledgement and measured full-process physical fit. The worker manifests bind the Train data, runtime, source and config. S0–S2 use Train arrays only. Historical Validation metrics remain in EXP075 and Test stays sealed. [Source manifest](S0_SOURCE_STATE_MANIFEST.json)

## 4. Seeds

The smoke seed was 2022 for both datasets. The ten formal configurations cover seeds 2022, 2023, 2024, 2025 and 2026 on each dataset.

## 5. Run status

| Smoke | Physical GPU | Exit | S1 | S2 | Worker seconds | Train CUDA event seconds | Callback CUDA event seconds | Peak sampled PID MiB |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| MovieLens 2022 | 0 | 0 | `SMOKE_CALLBACK_COMPLETE` | `SMOKE_SHADOW_COMPLETE` | 24.01 | 11.63 | 9.31 | 4,610 |
| KuaiRand 2022 | 1 | 0 | `SMOKE_CALLBACK_COMPLETE` | `SMOKE_SHADOW_COMPLETE` | 39.50 | 13.23 | 15.17 | 5,686 |

Formal workers started after both smoke workers exited successfully. The terminal cost ledgers record 10 successful and one failed formal attempt.

The first E10 identity was reached in about 3m21s for MovieLens 2022 and 11m07s for KuaiRand 2022 under the observed overlap. First formal diagnostic residency reached 4,620 MiB and 5,812 MiB respectively. The MovieLens 2022 E10 callback produced both receipts in 1,268.24 seconds from the identity receipt and resumed canonical E11.

## 6. Raw metrics

Both smoke and first formal workers for seed 2022 matched their archived E1/B1 outputs at the recorded precision.

| Dataset | Rows | Train loss | Clean BCE | View BCE | Data gradient L2 | Adam update L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MovieLens | 40,960 | 0.6957963705062866 | 0.6957953572273254 | 0.6957994699478149 | 1.2222512733938002 | 8.636802589844667 |
| KuaiRand | 40,960 | 0.7191649675369263 | 0.7191649079322815 | 0.7191649675369263 | 2.9152117254408196 | 12.07869879355058 |

Each formal epoch receipt records source/current BCE, p95 absolute per-batch BCE error, per-batch cell support and fixed-state digest comparisons. S1 receipts include fit looks, parameter groups and per-task records. S2 receipts retain the Train six-cell support, numerical repeat floors and the registered per-cell function metrics where measured. AUC and Validation LogLoss retain their original EXP075 attribution. This replay records Train-only BCE and local function metrics.

The first completed anchor was MovieLens 2022 E10 at step 200, with exact source/current fingerprints and Train losses 0.47314150598091514 total, 0.4731264545774186 clean and 0.4731866435180273 view. Both S1 looks (K=64 and K=128) reported `S1_PASS`. S2 recorded global `UNRESOLVED` at K=64, then `REJECTED` at K=128 for global, group and coordinate. The anchor disposition is `S2_DIAGONAL_REJECTED` with higher-control status `TARGET_REQUIRES_REGISTERED_GROUP_MAPPING`. [Anchor receipts](../../artifacts/26-11-29_gradient_noise_structure/runs/movielens_2022_attempt01/E10)
<!-- runner-coverage-start -->
Formal trajectories and the startup failure are recorded below. Exit statuses and worker times come from the terminal `COST_STAGE_LEDGER.json` files. Peak PID residency comes from worker-recorded diagnostic stage samples.

| Dataset | Seed | Attempt | Log | Epochs | Steps | Status | Exit | Exact/non-bitwise | Worker s | Sampled peak diagnostic PID MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| movielens | 2022 | [movielens_2022_attempt01](../../artifacts/26-11-29_gradient_noise_structure/runs/movielens_2022_attempt01) | [worker log](../../artifacts/26-11-29_gradient_noise_structure/runner_logs/runs_movielens_2022_attempt01.log) | 50 | 1000 | REPLAY_COMPLETE | 0 | 50/0 | 3445.39 | 4620 |
| movielens | 2023 | [movielens_2023_attempt01](../../artifacts/26-11-29_gradient_noise_structure/runs/movielens_2023_attempt01) | [worker log](../../artifacts/26-11-29_gradient_noise_structure/runner_logs/runs_movielens_2023_attempt01.log) | 50 | 1000 | REPLAY_COMPLETE | 0 | 50/0 | 3568.13 | 4620 |
| movielens | 2024 | [movielens_2024_attempt01](../../artifacts/26-11-29_gradient_noise_structure/runs/movielens_2024_attempt01) | [worker log](../../artifacts/26-11-29_gradient_noise_structure/runner_logs/runs_movielens_2024_attempt01.log) | 50 | 1000 | REPLAY_COMPLETE | 0 | 50/0 | 4023.55 | 4620 |
| movielens | 2025 | [movielens_2025_attempt01](../../artifacts/26-11-29_gradient_noise_structure/runs/movielens_2025_attempt01) | [worker log](../../artifacts/26-11-29_gradient_noise_structure/runner_logs/runs_movielens_2025_attempt01.log) | 50 | 1000 | REPLAY_COMPLETE | 0 | 50/0 | 4472.40 | 4620 |
| movielens | 2026 | [movielens_2026_attempt01](../../artifacts/26-11-29_gradient_noise_structure/runs/movielens_2026_attempt01) | [worker log](../../artifacts/26-11-29_gradient_noise_structure/runner_logs/runs_movielens_2026_attempt01.log) | 50 | 1000 | REPLAY_COMPLETE | 0 | 50/0 | 3376.25 | 4620 |
| kuairand | 2022 | [kuairand_2022_attempt01](../../artifacts/26-11-29_gradient_noise_structure/runs/kuairand_2022_attempt01) | [worker log](../../artifacts/26-11-29_gradient_noise_structure/runner_logs/runs_kuairand_2022_attempt01.log) | 50 | 2450 | REPLAY_COMPLETE | 0 | 50/0 | 7000.50 | 5812 |
| kuairand | 2023 | [kuairand_2023_attempt01](../../artifacts/26-11-29_gradient_noise_structure/runs/kuairand_2023_attempt01) | [worker log](../../artifacts/26-11-29_gradient_noise_structure/runner_logs/runs_kuairand_2023_attempt01.log) | 50 | 2450 | REPLAY_COMPLETE | 0 | 50/0 | 6890.49 | 5812 |
| kuairand | 2024 | [kuairand_2024_attempt01](../../artifacts/26-11-29_gradient_noise_structure/runs/kuairand_2024_attempt01) | [worker log](../../artifacts/26-11-29_gradient_noise_structure/runner_logs/runs_kuairand_2024_attempt01.log) | 50 | 2450 | REPLAY_COMPLETE | 0 | 50/0 | 6902.13 | 5812 |
| kuairand | 2025 | [kuairand_2025_attempt01](../../artifacts/26-11-29_gradient_noise_structure/runs/kuairand_2025_attempt01) | [worker log](../../artifacts/26-11-29_gradient_noise_structure/runner_logs/runs_kuairand_2025_attempt01.log) | 0 | 0 | REPLAY_TECHNICAL_FAILURE | 30 | 0/0 | 11.20 | – |
| kuairand | 2025 | [kuairand_2025_attempt02](../../artifacts/26-11-29_gradient_noise_structure/runs/kuairand_2025_attempt02) | [worker log](../../artifacts/26-11-29_gradient_noise_structure/runner_logs/runs_kuairand_2025_attempt02.log) | 50 | 2450 | REPLAY_COMPLETE | 0 | 50/0 | 6745.28 | 5812 |
| kuairand | 2026 | [kuairand_2026_attempt01](../../artifacts/26-11-29_gradient_noise_structure/runs/kuairand_2026_attempt01) | [worker log](../../artifacts/26-11-29_gradient_noise_structure/runner_logs/runs_kuairand_2026_attempt01.log) | 50 | 2450 | REPLAY_COMPLETE | 0 | 50/0 | 8148.76 | 5812 |

| Attempt group | Attempts | Worker s | CPU s | Train CUDA event s | Anchor CUDA event s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Formal completed | 10 | 54,572.87 | 265,862.81 | 21,262.89 | 32,476.45 |
| Formal failed | 1 | 11.20 | 6.98 | — | — |
| Smoke completed | 2 | 63.51 | 82.24 | 24.86 | 24.47 |

Formal attempts total 54,584.07 worker-seconds. The formal roster spanned 4h 16m 10s from first dispatch at 18:39:12 to the final ledger write at 22:55:21 UTC+08 on 2026-11-29, with overlapping workers.

Successful formal ledgers record 103,500 training forward calls, 51,750 training backward calls, 42,656 audit forward calls and 6,628 audit backward calls. Diagnostic draws total 2,944 fit, 2,944 IID reference and 10,112 controls. Terminal ledgers retain CUDA allocated/reserved peaks, host RAM, peak RSS and per-stage resource samples.

The 20 anchor rows give Train epoch BCE and the raw simulator dispositions. Anchor seconds measure the interval from the identity receipt write to the S2 receipt write.

| Dataset | Seed | Attempt | Anchor | Step | Identity | Train BCE | Clean BCE | View BCE | S1 | Fit K | S2 | S2 looks | Higher | Anchor s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| movielens | 2022 | attempt01 | [E10](../../artifacts/26-11-29_gradient_noise_structure/runs/movielens_2022_attempt01/E10) | 200 | EXACT_FINGERPRINT_REPLAY | 0.47314150598091514 | 0.4731264545774186 | 0.4731866435180273 | S1_PASS | 64/128 | S2_DIAGONAL_REJECTED | global K64 UNRESOLVED, global K128 REJECTED, group K128 REJECTED, coordinate K128 REJECTED | TARGET_REQUIRES_REGISTERED_GROUP_MAPPING | 1268.24 |
| movielens | 2022 | attempt01 | [E50](../../artifacts/26-11-29_gradient_noise_structure/runs/movielens_2022_attempt01/E50) | 1000 | EXACT_FINGERPRINT_REPLAY | 0.4145561242096217 | 0.4144926797582934 | 0.41474647445255886 | S1_PASS | 64/128 | S2_DIAGONAL_REJECTED | global K64 UNRESOLVED, global K128 REJECTED, group K128 REJECTED, coordinate K128 REJECTED | TARGET_REQUIRES_REGISTERED_GROUP_MAPPING | 1100.50 |
| movielens | 2023 | attempt01 | [E10](../../artifacts/26-11-29_gradient_noise_structure/runs/movielens_2023_attempt01/E10) | 200 | EXACT_FINGERPRINT_REPLAY | 0.4706626032703059 | 0.4706488288800494 | 0.47070392867552235 | S1_PASS | 64/128 | S2_DIAGONAL_REJECTED | global K64 UNRESOLVED, global K128 REJECTED, group K128 REJECTED, coordinate K128 REJECTED | TARGET_REQUIRES_REGISTERED_GROUP_MAPPING | 1038.81 |
| movielens | 2023 | attempt01 | [E50](../../artifacts/26-11-29_gradient_noise_structure/runs/movielens_2023_attempt01/E50) | 1000 | EXACT_FINGERPRINT_REPLAY | 0.41734591327625237 | 0.4172914443586847 | 0.41750933844346816 | S1_PASS | 64/128 | S2_DIAGONAL_REJECTED | global K64 UNRESOLVED, global K128 REJECTED, group K128 REJECTED, coordinate K128 REJECTED | TARGET_REQUIRES_REGISTERED_GROUP_MAPPING | 1394.57 |
| movielens | 2024 | attempt01 | [E10](../../artifacts/26-11-29_gradient_noise_structure/runs/movielens_2024_attempt01/E10) | 200 | EXACT_FINGERPRINT_REPLAY | 0.4733239772302759 | 0.4733134458587603 | 0.4733555429602735 | S1_PASS | 64/128 | S2_DIAGONAL_REJECTED | global K64 UNRESOLVED, global K128 REJECTED, group K128 REJECTED, coordinate K128 REJECTED | TARGET_REQUIRES_REGISTERED_GROUP_MAPPING | 1367.40 |
| movielens | 2024 | attempt01 | [E50](../../artifacts/26-11-29_gradient_noise_structure/runs/movielens_2024_attempt01/E50) | 1000 | EXACT_FINGERPRINT_REPLAY | 0.4135703983944918 | 0.41351423310212737 | 0.4137388949804715 | S1_PASS | 64/128 | S2_DIAGONAL_REJECTED | global K64 UNRESOLVED, global K128 REJECTED, group K128 REJECTED, coordinate K128 REJECTED | TARGET_REQUIRES_REGISTERED_GROUP_MAPPING | 1319.71 |
| movielens | 2025 | attempt01 | [E10](../../artifacts/26-11-29_gradient_noise_structure/runs/movielens_2025_attempt01/E10) | 200 | EXACT_FINGERPRINT_REPLAY | 0.47590798023534947 | 0.47589271760359536 | 0.47595377891732227 | S1_PASS | 64/128/256 | S2_DIAGONAL_REJECTED | global K256 REJECTED, group K256 REJECTED, coordinate K256 REJECTED | TARGET_REQUIRES_REGISTERED_GROUP_MAPPING | 2372.79 |
| movielens | 2025 | attempt01 | [E50](../../artifacts/26-11-29_gradient_noise_structure/runs/movielens_2025_attempt01/E50) | 1000 | EXACT_FINGERPRINT_REPLAY | 0.41917261531085553 | 0.419117855328832 | 0.4193369006502815 | S1_PASS | 64/128 | S2_DIAGONAL_REJECTED | global K64 UNRESOLVED, global K128 REJECTED, group K128 REJECTED, coordinate K128 REJECTED | TARGET_REQUIRES_REGISTERED_GROUP_MAPPING | 1082.28 |
| movielens | 2026 | attempt01 | [E10](../../artifacts/26-11-29_gradient_noise_structure/runs/movielens_2026_attempt01/E10) | 200 | EXACT_FINGERPRINT_REPLAY | 0.47259011483938745 | 0.4725736625978333 | 0.4726394621951125 | S1_PASS | 64/128 | S2_DIAGONAL_REJECTED | global K64 UNRESOLVED, global K128 REJECTED, group K128 REJECTED, coordinate K128 REJECTED | TARGET_REQUIRES_REGISTERED_GROUP_MAPPING | 1077.39 |
| movielens | 2026 | attempt01 | [E50](../../artifacts/26-11-29_gradient_noise_structure/runs/movielens_2026_attempt01/E50) | 1000 | EXACT_FINGERPRINT_REPLAY | 0.4174124128238677 | 0.41735365382153106 | 0.4175886816019762 | S1_PASS | 64/128 | S2_DIAGONAL_REJECTED | global K64 UNRESOLVED, global K128 REJECTED, group K128 REJECTED, coordinate K128 REJECTED | TARGET_REQUIRES_REGISTERED_GROUP_MAPPING | 1180.84 |
| kuairand | 2022 | attempt01 | [E10](../../artifacts/26-11-29_gradient_noise_structure/runs/kuairand_2022_attempt01/E10) | 490 | EXACT_FINGERPRINT_REPLAY | 0.5207394162425992 | 0.5207344671176527 | 0.5207542746241411 | S1_PASS | 64/128 | S2_DIAGONAL_REJECTED | global K64 UNRESOLVED, global K128 REJECTED, group K128 REJECTED, coordinate K128 REJECTED | TARGET_REQUIRES_REGISTERED_GROUP_MAPPING | 1825.08 |
| kuairand | 2022 | attempt01 | [E50](../../artifacts/26-11-29_gradient_noise_structure/runs/kuairand_2022_attempt01/E50) | 2450 | EXACT_FINGERPRINT_REPLAY | 0.4897504449179479 | 0.48973534871912267 | 0.4897957158548424 | S1_PASS | 64/128 | S2_DIAGONAL_REJECTED | global K64 UNRESOLVED, global K128 REJECTED, group K128 REJECTED, coordinate K128 REJECTED | TARGET_REQUIRES_REGISTERED_GROUP_MAPPING | 1870.86 |
| kuairand | 2023 | attempt01 | [E10](../../artifacts/26-11-29_gradient_noise_structure/runs/kuairand_2023_attempt01/E10) | 490 | EXACT_FINGERPRINT_REPLAY | 0.5188257784000816 | 0.5188221065741273 | 0.5188368036137195 | S1_PASS | 64/128 | S2_DIAGONAL_REJECTED | global K64 UNRESOLVED, global K128 REJECTED, group K128 REJECTED, coordinate K128 REJECTED | TARGET_REQUIRES_REGISTERED_GROUP_MAPPING | 1746.04 |
| kuairand | 2023 | attempt01 | [E50](../../artifacts/26-11-29_gradient_noise_structure/runs/kuairand_2023_attempt01/E50) | 2450 | EXACT_FINGERPRINT_REPLAY | 0.48907251938582486 | 0.48905579198592675 | 0.4891226979211146 | S1_PASS | 64/128 | S2_DIAGONAL_REJECTED | global K64 UNRESOLVED, global K128 REJECTED, group K128 REJECTED, coordinate K128 REJECTED | TARGET_REQUIRES_REGISTERED_GROUP_MAPPING | 1857.59 |
| kuairand | 2024 | attempt01 | [E10](../../artifacts/26-11-29_gradient_noise_structure/runs/kuairand_2024_attempt01/E10) | 490 | EXACT_FINGERPRINT_REPLAY | 0.5176052844440265 | 0.5176003936287906 | 0.5176199776052339 | S1_PASS | 64/128 | S2_DIAGONAL_REJECTED | global K64 UNRESOLVED, global K128 REJECTED, group K128 REJECTED, coordinate K128 REJECTED | TARGET_REQUIRES_REGISTERED_GROUP_MAPPING | 1749.97 |
| kuairand | 2024 | attempt01 | [E50](../../artifacts/26-11-29_gradient_noise_structure/runs/kuairand_2024_attempt01/E50) | 2450 | EXACT_FINGERPRINT_REPLAY | 0.4884814073620802 | 0.48846346669516416 | 0.4885352123252219 | S1_PASS | 64/128 | S2_DIAGONAL_REJECTED | global K64 UNRESOLVED, global K128 REJECTED, group K128 REJECTED, coordinate K128 REJECTED | TARGET_REQUIRES_REGISTERED_GROUP_MAPPING | 1843.26 |
| kuairand | 2025 | attempt02 | [E10](../../artifacts/26-11-29_gradient_noise_structure/runs/kuairand_2025_attempt02/E10) | 490 | EXACT_FINGERPRINT_REPLAY | 0.5194132628832294 | 0.5194091903527611 | 0.519425484098572 | S1_PASS | 64/128 | S2_DIAGONAL_REJECTED | global K64 UNRESOLVED, global K128 REJECTED, group K128 REJECTED, coordinate K128 REJECTED | TARGET_REQUIRES_REGISTERED_GROUP_MAPPING | 1728.35 |
| kuairand | 2025 | attempt02 | [E50](../../artifacts/26-11-29_gradient_noise_structure/runs/kuairand_2025_attempt02/E50) | 2450 | EXACT_FINGERPRINT_REPLAY | 0.4884123999546643 | 0.4883967600405492 | 0.4884593354906662 | S1_PASS | 64/128 | S2_DIAGONAL_REJECTED | global K64 UNRESOLVED, global K128 REJECTED, group K128 REJECTED, coordinate K128 REJECTED | TARGET_REQUIRES_REGISTERED_GROUP_MAPPING | 1404.38 |
| kuairand | 2026 | attempt01 | [E10](../../artifacts/26-11-29_gradient_noise_structure/runs/kuairand_2026_attempt01/E10) | 490 | EXACT_FINGERPRINT_REPLAY | 0.5209937914942269 | 0.5209889908099019 | 0.5210082093138805 | S1_PASS | 64/128/256 | S2_DIAGONAL_REJECTED | global K64 UNRESOLVED, global K128 UNRESOLVED, global K256 REJECTED, group K256 REJECTED, coordinate K256 REJECTED | TARGET_REQUIRES_REGISTERED_GROUP_MAPPING | 3073.94 |
| kuairand | 2026 | attempt01 | [E50](../../artifacts/26-11-29_gradient_noise_structure/runs/kuairand_2026_attempt01/E50) | 2450 | EXACT_FINGERPRINT_REPLAY | 0.4911375665655973 | 0.49111906240034875 | 0.491193069325568 | S1_PASS | 64/128/256 | S2_DIAGONAL_REJECTED | global K128 REJECTED, group K128 INPUT_UNRESOLVED, group K256 REJECTED, coordinate K256 REJECTED | TARGET_REQUIRES_REGISTERED_GROUP_MAPPING | 2174.13 |

Anchor counts are `EXACT_FINGERPRINT_REPLAY` (20), `S1_PASS` (20), `S2_DIAGONAL_REJECTED` (20) and `TARGET_REQUIRES_REGISTERED_GROUP_MAPPING` (20).
<!-- runner-coverage-end -->

## 7. Logs

The archive manifest records 684 verified members. The relative raw links resolve in the execution worktree or after extracting the archive into its artifact directory. [Archive manifest](../../artifacts/26-11-29_gradient_noise_structure/REPLAY_ARCHIVE_MANIFEST.json) · [Raw archive](../../artifacts/26-11-29_gradient_noise_structure/REPLAY_RAW_LOGS.tar.xz)

The periodic runner log contains 337 samples from 18:39:03 through 22:29:09 UTC+08 on 2026-11-29. MovieLens 2026 and KuaiRand 2025 attempt 02 and 2026 finished after the last sample. Their worker logs end after the startup warning. The terminal ledgers record their exit statuses and cost, and the foreground orchestrator confirmed that every worker exited. [Resource and stop telemetry](../../artifacts/26-11-29_gradient_noise_structure/runner_logs/telemetry.jsonl)

- [Smoke receipts](../../artifacts/26-11-29_gradient_noise_structure/smoke)
- [Formal receipts](../../artifacts/26-11-29_gradient_noise_structure/runs)
- [Captured stdout and stderr](../../artifacts/26-11-29_gradient_noise_structure/runner_logs)
- [Overlap admission decisions](../../artifacts/26-11-29_gradient_noise_structure/runner_logs/admissions.jsonl)

## 8. Runtime errors

The smoke logs contain the inherited PyTorch TF32 API deprecation warning. Both smoke exits were successful.

KuaiRand seed 2024 was admitted at 296.28 W against the 297.50 W threshold on GPU 1. The launch-log re-sample recorded 300.81 W, then a later sample recorded 285.55 W. Subsequent launches use a final in-command resource gate that defers dispatch if the last sample crosses a limit.

KuaiRand seed 2025 attempt 01 exited 30 on a CUDA allocation failure during its first training batch, with zero completed steps. At admission the board used 17,908 MiB, the measured worker requirement was 5,812 MiB and the physical-fit total was 23,720 MiB against 24,135.1875 MiB usable. A new unrelated PID reached 2.24 GiB during startup. The allocator had 7.25 MiB free when a 10 MiB allocation failed. Recorded cost was 11.20 worker seconds. Attempt 02 started on GPU 0 at 20:39:25 UTC+08, passed the first full 40,960-row FP32 batch and completed all 50 epochs and both anchors. [Failed attempt ledger and traceback](../../artifacts/26-11-29_gradient_noise_structure/runs/kuairand_2025_attempt01/COST_STAGE_LEDGER.json) · [Retry receipts](../../artifacts/26-11-29_gradient_noise_structure/runs/kuairand_2025_attempt02)

## 9. Missing runs

| Dataset | Planned | Completed | Missing |
| --- | ---: | ---: | ---: |
| MovieLens | 5 | 5 | 0 |
| KuaiRand | 5 | 5 | 0 |

# R10 execution report

- Experiment **r017_9ca1f0 / m3oe_havat_hpo_test_r10_20261216**
- Dispatcher session **66b82968f2cb4a408c082bb71e367ec6**
- Git status unavailable because the project directory has no enclosing worktree.
- Reviewed source digest **693ee37b5bb2261aeb36365999f0855ea4f3ccb478ff3299ee12396bc1ca22ed**
- Dispatcher wall time **11,785.3 s** from preflight receipt to final dispatcher event.
- Dispatcher exit code **0**
- Commands used project Python at `/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python` with `-B -m experiments.m3oe_havat_hpo_test_r10_20261216.check_training` and one invocation with `-B -m experiments.m3oe_havat_hpo_test_r10_20261216.dispatch`.

## Configuration

All arms use seeds 2022–2026, 50 epochs, FP32, evaluation batch size 40,960, and the five registered readouts. E1–E3 use the clean objective. Active HA-VAT begins at E4.

| Dataset | Arm | Train batch | LR | Weight decay | Dropout | VAT ε | λ max | Fast ρ | Teacher ρ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| kuairand | KR_R5_DEFAULT | 1024 | 0.001 | 1e-05 | 0.3 | 0.1 | 1.0 | 0.999 | 0.9995 |
| kuairand | KR_RHO_T_9998 | 1024 | 0.001 | 1e-05 | 0.3 | 0.1 | 1.0 | 0.999 | 0.9998 |
| movielens | ML_7R_DEFAULT | 1024 | 0.001 | 0.0001 | 0.3 | 0.1 | 1.0 | 0.999 | 0.9995 |
| movielens | ML_LAM_200 | 1024 | 0.001 | 0.0001 | 0.3 | 0.1 | 2.0 | 0.999 | 0.9995 |
| movielens | ML_EPS_004 | 1024 | 0.001 | 0.0001 | 0.3 | 0.04 | 1.0 | 0.999 | 0.9995 |
| movielens | ML_HAVAT_COMBO | 1024 | 0.001 | 0.0001 | 0.3 | 0.04 | 2.0 | 0.999 | 0.998 |
| movielens | ML_A00_HAVAT_005 | 40960 | 0.01 | 0.0001 | 0.0 | 0.05 | 1.0 | 0.9828205985452511 | 0.9913731318 |

## Preflight and completion

- Synthetic preflight **PASS**. Verified 750 order hashes and 15 initializations. Synthetic Test denial, RAM custody, and immediate release checks passed. Preflight Test access count and saved weight count were both zero.
- R10 stop controls were clear in both workspaces at launch.
- Validation **35/35** trajectories and **175/175** selected readouts verified in supervisor custody.
- Exact historical incumbent selected Validation parity **10/10** proofs. KuaiRand WD E1/E3 parity **20/20** proofs.
- Global Validation freeze hash **ebfb862b0db1ab2628a4ecb58c082e375f7e8dde31165443aa0ad1189a506f89**.
- Selected Test **35/35** completed trajectories and **175/175** readouts. Recorded **175** inference passes and **35** per-trajectory Test claims.
- Weight files found **0**.

## Resource telemetry

| GPU | UUID | Memory at dispatcher preflight | Power at dispatcher preflight | Peak sampled R10 residency | Peak R10 reservation at admission |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | `GPU-4ac4b341-3045-1093-fec3-492516863e5a` | 11368/24576 MiB | 233.69/350.0 W | 7506 MiB | 7506 MiB |
| 1 | `GPU-2a59fb49-6bef-5320-74ab-ffb24d056908` | 2962/24576 MiB | 263.9/350.0 W | 8096 MiB | 8096 MiB |

- Sampled peak host RAM usage **50.56%**.
- Whole-card admission-threshold observations in periodic samples **0**. These thresholds are checked before admitting workers.
- Validation starts **35** across **35** registered trajectories. Hard budget release requests **0**.

| Active E4 memory class | GPU UUID | Measured class reservation | Calibration time |
| --- | --- | ---: | --- |
| movielens/a00 | `GPU-4ac4b341-3045-1093-fec3-492516863e5a` | 2080 MiB | 2026-12-17T00:20:33.259259+08:00 |
| kuairand/ordinary | `GPU-2a59fb49-6bef-5320-74ab-ffb24d056908` | 1012 MiB | 2026-12-17T00:25:41.833172+08:00 |
| movielens/ordinary | `GPU-4ac4b341-3045-1093-fec3-492516863e5a` | 834 MiB | 2026-12-17T00:40:13.538211+08:00 |
| kuairand/ordinary | `GPU-4ac4b341-3045-1093-fec3-492516863e5a` | 1012 MiB | 2026-12-17T02:38:50.709487+08:00 |

## Raw metrics and run receipts

Every completed attempt retains six-cell, Macro, Traffic and Pooled AUC and LogLoss for each selected readout in its Validation and Test receipts. The table links those receipts and records the raw selected Fast endpoints for each completed Validation trajectory.

| Dataset | Arm | Seed | Selected Fast epoch | Validation Macro AUC | Validation Macro LogLoss | Test Macro AUC | Test Macro LogLoss | Receipts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| kuairand | KR_R5_DEFAULT | 2022 | 42 | 0.7066317619 | 0.4213454533 | 0.684967119370338 | 0.430128066235659 | [Validation](runs/kuairand/KR_R5_DEFAULT/s2022/attempt1/validation_frozen.json) · [Test](runs/kuairand/KR_R5_DEFAULT/s2022/attempt1/test_selected.json) |
| kuairand | KR_R5_DEFAULT | 2023 | 48 | 0.7024182323 | 0.4217987647 | 0.685931457921086 | 0.4306972315019592 | [Validation](runs/kuairand/KR_R5_DEFAULT/s2023/attempt1/validation_frozen.json) · [Test](runs/kuairand/KR_R5_DEFAULT/s2023/attempt1/test_selected.json) |
| kuairand | KR_R5_DEFAULT | 2024 | 39 | 0.7005078817 | 0.4245094035 | 0.6787048267703016 | 0.43255609573644976 | [Validation](runs/kuairand/KR_R5_DEFAULT/s2024/attempt1/validation_frozen.json) · [Test](runs/kuairand/KR_R5_DEFAULT/s2024/attempt1/test_selected.json) |
| kuairand | KR_R5_DEFAULT | 2025 | 45 | 0.6990500326 | 0.4228240985 | 0.6871000828902853 | 0.42950155551254526 | [Validation](runs/kuairand/KR_R5_DEFAULT/s2025/attempt1/validation_frozen.json) · [Test](runs/kuairand/KR_R5_DEFAULT/s2025/attempt1/test_selected.json) |
| kuairand | KR_R5_DEFAULT | 2026 | 46 | 0.7042960047 | 0.4218269457 | 0.6802090013020757 | 0.4326762491767684 | [Validation](runs/kuairand/KR_R5_DEFAULT/s2026/attempt1/validation_frozen.json) · [Test](runs/kuairand/KR_R5_DEFAULT/s2026/attempt1/test_selected.json) |
| kuairand | KR_RHO_T_9998 | 2022 | 43 | 0.7061397175 | 0.4218105446 | 0.6779853692495621 | 0.4330523531369222 | [Validation](runs/kuairand/KR_RHO_T_9998/s2022/attempt1/validation_frozen.json) · [Test](runs/kuairand/KR_RHO_T_9998/s2022/attempt1/test_selected.json) |
| kuairand | KR_RHO_T_9998 | 2023 | 41 | 0.6905001637 | 0.4239130631 | 0.6875974481943611 | 0.4296631833057965 | [Validation](runs/kuairand/KR_RHO_T_9998/s2023/attempt1/validation_frozen.json) · [Test](runs/kuairand/KR_RHO_T_9998/s2023/attempt1/test_selected.json) |
| kuairand | KR_RHO_T_9998 | 2024 | 45 | 0.6988737957 | 0.4236214601 | 0.6837083083291682 | 0.43041429214948024 | [Validation](runs/kuairand/KR_RHO_T_9998/s2024/attempt1/validation_frozen.json) · [Test](runs/kuairand/KR_RHO_T_9998/s2024/attempt1/test_selected.json) |
| kuairand | KR_RHO_T_9998 | 2025 | 31 | 0.6989791399 | 0.4218409513 | 0.6877491103948309 | 0.42864551703856707 | [Validation](runs/kuairand/KR_RHO_T_9998/s2025/attempt1/validation_frozen.json) · [Test](runs/kuairand/KR_RHO_T_9998/s2025/attempt1/test_selected.json) |
| kuairand | KR_RHO_T_9998 | 2026 | 49 | 0.6996262893 | 0.4232567026 | 0.6918222465251621 | 0.42870121414607903 | [Validation](runs/kuairand/KR_RHO_T_9998/s2026/attempt1/validation_frozen.json) · [Test](runs/kuairand/KR_RHO_T_9998/s2026/attempt1/test_selected.json) |
| movielens | ML_7R_DEFAULT | 2022 | 8 | 0.7586243412 | 0.5181096986 | 0.7777046312478834 | 0.48590959873646683 | [Validation](runs/movielens/ML_7R_DEFAULT/s2022/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_7R_DEFAULT/s2022/attempt1/test_selected.json) |
| movielens | ML_7R_DEFAULT | 2023 | 7 | 0.7590563552 | 0.5176656931 | 0.777301136659985 | 0.4847323945367669 | [Validation](runs/movielens/ML_7R_DEFAULT/s2023/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_7R_DEFAULT/s2023/attempt1/test_selected.json) |
| movielens | ML_7R_DEFAULT | 2024 | 18 | 0.7589767541 | 0.5192941985 | 0.7791421212015132 | 0.48463963259515364 | [Validation](runs/movielens/ML_7R_DEFAULT/s2024/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_7R_DEFAULT/s2024/attempt1/test_selected.json) |
| movielens | ML_7R_DEFAULT | 2025 | 8 | 0.7586778787 | 0.5184644432 | 0.7779766237317837 | 0.48542522906670876 | [Validation](runs/movielens/ML_7R_DEFAULT/s2025/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_7R_DEFAULT/s2025/attempt1/test_selected.json) |
| movielens | ML_7R_DEFAULT | 2026 | 12 | 0.7590936874 | 0.5183094993 | 0.7783823239890152 | 0.48481229475204485 | [Validation](runs/movielens/ML_7R_DEFAULT/s2026/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_7R_DEFAULT/s2026/attempt1/test_selected.json) |
| movielens | ML_A00_HAVAT_005 | 2022 | 50 | 0.7597440672 | 0.5194849012 | 0.778397880796924 | 0.4865978180099832 | [Validation](runs/movielens/ML_A00_HAVAT_005/s2022/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_A00_HAVAT_005/s2022/attempt1/test_selected.json) |
| movielens | ML_A00_HAVAT_005 | 2023 | 49 | 0.7593696349 | 0.5197853675 | 0.7786443954738184 | 0.4880832342040032 | [Validation](runs/movielens/ML_A00_HAVAT_005/s2023/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_A00_HAVAT_005/s2023/attempt1/test_selected.json) |
| movielens | ML_A00_HAVAT_005 | 2024 | 50 | 0.7594422208 | 0.5199592918 | 0.7799831524839108 | 0.4853955813699033 | [Validation](runs/movielens/ML_A00_HAVAT_005/s2024/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_A00_HAVAT_005/s2024/attempt1/test_selected.json) |
| movielens | ML_A00_HAVAT_005 | 2025 | 50 | 0.7596385658 | 0.5194157118 | 0.7788307522483268 | 0.4871837400960583 | [Validation](runs/movielens/ML_A00_HAVAT_005/s2025/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_A00_HAVAT_005/s2025/attempt1/test_selected.json) |
| movielens | ML_A00_HAVAT_005 | 2026 | 48 | 0.7598082722 | 0.5182869860 | 0.7795993295619567 | 0.48650224320308016 | [Validation](runs/movielens/ML_A00_HAVAT_005/s2026/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_A00_HAVAT_005/s2026/attempt1/test_selected.json) |
| movielens | ML_EPS_004 | 2022 | 8 | 0.7593668635 | 0.5173434972 | 0.7786986246133788 | 0.4851380795397405 | [Validation](runs/movielens/ML_EPS_004/s2022/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_EPS_004/s2022/attempt1/test_selected.json) |
| movielens | ML_EPS_004 | 2023 | 7 | 0.7597103417 | 0.5169374578 | 0.7779844719660076 | 0.4841292377871072 | [Validation](runs/movielens/ML_EPS_004/s2023/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_EPS_004/s2023/attempt1/test_selected.json) |
| movielens | ML_EPS_004 | 2024 | 11 | 0.7593106825 | 0.5182877602 | 0.7794639041839949 | 0.48375649351072786 | [Validation](runs/movielens/ML_EPS_004/s2024/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_EPS_004/s2024/attempt1/test_selected.json) |
| movielens | ML_EPS_004 | 2025 | 8 | 0.7596420530 | 0.5175909811 | 0.7789961935824216 | 0.48425443625750336 | [Validation](runs/movielens/ML_EPS_004/s2025/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_EPS_004/s2025/attempt1/test_selected.json) |
| movielens | ML_EPS_004 | 2026 | 8 | 0.7596512097 | 0.5173852343 | 0.7787413269348219 | 0.4841904150969894 | [Validation](runs/movielens/ML_EPS_004/s2026/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_EPS_004/s2026/attempt1/test_selected.json) |
| movielens | ML_HAVAT_COMBO | 2022 | 8 | 0.7593597522 | 0.5192185748 | 0.7783546920484543 | 0.48752048824496147 | [Validation](runs/movielens/ML_HAVAT_COMBO/s2022/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_HAVAT_COMBO/s2022/attempt1/test_selected.json) |
| movielens | ML_HAVAT_COMBO | 2023 | 7 | 0.7593728252 | 0.5188346222 | 0.7785119155759226 | 0.48719219235211275 | [Validation](runs/movielens/ML_HAVAT_COMBO/s2023/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_HAVAT_COMBO/s2023/attempt1/test_selected.json) |
| movielens | ML_HAVAT_COMBO | 2024 | 8 | 0.7592794764 | 0.5195778060 | 0.7786676707376158 | 0.4872122299497416 | [Validation](runs/movielens/ML_HAVAT_COMBO/s2024/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_HAVAT_COMBO/s2024/attempt1/test_selected.json) |
| movielens | ML_HAVAT_COMBO | 2025 | 10 | 0.7593169466 | 0.5203480042 | 0.7790373320632815 | 0.4872624883734491 | [Validation](runs/movielens/ML_HAVAT_COMBO/s2025/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_HAVAT_COMBO/s2025/attempt1/test_selected.json) |
| movielens | ML_HAVAT_COMBO | 2026 | 9 | 0.7594358233 | 0.5200360260 | 0.7788811967822773 | 0.48788849022235575 | [Validation](runs/movielens/ML_HAVAT_COMBO/s2026/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_HAVAT_COMBO/s2026/attempt1/test_selected.json) |
| movielens | ML_LAM_200 | 2022 | 32 | 0.7593420496 | 0.5185001495 | 0.7764258881283382 | 0.4873353860612144 | [Validation](runs/movielens/ML_LAM_200/s2022/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_LAM_200/s2022/attempt1/test_selected.json) |
| movielens | ML_LAM_200 | 2023 | 47 | 0.7593154305 | 0.5185260258 | 0.7774078405592286 | 0.48710988936529787 | [Validation](runs/movielens/ML_LAM_200/s2023/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_LAM_200/s2023/attempt1/test_selected.json) |
| movielens | ML_LAM_200 | 2024 | 39 | 0.7586513296 | 0.5188907020 | 0.7753436387098208 | 0.4880502620980247 | [Validation](runs/movielens/ML_LAM_200/s2024/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_LAM_200/s2024/attempt1/test_selected.json) |
| movielens | ML_LAM_200 | 2025 | 29 | 0.7593700603 | 0.5174380543 | 0.7758614130753405 | 0.48794613590601926 | [Validation](runs/movielens/ML_LAM_200/s2025/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_LAM_200/s2025/attempt1/test_selected.json) |
| movielens | ML_LAM_200 | 2026 | 41 | 0.7605254059 | 0.5167452900 | 0.7774543952401572 | 0.4878339951428495 | [Validation](runs/movielens/ML_LAM_200/s2026/attempt1/validation_frozen.json) · [Test](runs/movielens/ML_LAM_200/s2026/attempt1/test_selected.json) |

## Logs, errors, and missing runs

- [Launch controls and telemetry](RUNNER_LAUNCH.log)
- [Synthetic preflight](RUNNER_PREFLIGHT.log)
- [Foreground dispatcher output](RUNNER_DISPATCH.log)
- [Dispatcher event stream](runs/dispatch.events.jsonl)
- [Global Validation freeze](VALIDATION_SELECTION_FROZEN.json)
- [Global Test claim](TEST_ACCESS.json)
- Global freeze **2026-12-17T03:35:02.440715+08:00** and Test claim **2026-12-17T03:35:03.155779+08:00**. Checked all 1,750 Validation epochs (8,750 readouts) for zero Test access and checked the epoch/hash binding of all 175 one-pass Test receipts.
- [kuairand Test source receipt](test_cache_kuairand.json) records one cache opening for 250,767 verified rows.
- [movielens Test source receipt](test_cache_movielens.json) records one cache opening for 100,021 verified rows.
- All 35 admission receipts met the independent GPU memory and power, host RAM, and session reservation predicates. No R10 dispatcher or worker process remained after exit.
- No run failures or resource evictions were recorded.
- No missing Validation trajectories.
- No missing Test trajectories.

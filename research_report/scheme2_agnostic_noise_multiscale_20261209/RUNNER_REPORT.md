# EXPERIMENT EXECUTION REPORT

## 1. Experiment ID

Scheme 2, Stage 2.1A training and Stage 2.1B live diagnostics. The original dispatcher accepted 15 of 15 E50 trajectories and ended at 09:30:52 CST on 2026-12-09. The frozen table builder exited successfully and emitted the registered status `TECHNICAL_PENDING`. [Table manifest](stage21/manifest.json) · [Routing record](stage21/routing.json)

## 2. Git and runtime

The study worktree finished on branch `26-12-09` at commit `9e93c7aa3bb86ce66cfe9dd487ba52ad83c122d9`, with zero tracked changes. The worktree also contains the two pre-existing untracked Python cache directories and the run artifacts. Dispatcher PID `1995950` used the reviewed source closure `c911b90de25da3dcfe5ac259504d2bb8b7f04be80d27312638cb438c39d760fb`. The dedicated interpreter ran with `-B` from `examples/`. Both RTX 3090 devices reported 24,135.1875 MiB CUDA-usable capacity. [Review approval](REVIEW_FINAL.md) · [Run closure](RUN_CLOSURE.json)

## 3. Configuration

KuaiRand-Pure Train and Validation contributed 2,006,132 and 250,767 rows. All arms used 50 epochs, batch 1,024, tail 116, 1,960 updates per epoch, FP32, coupled Adam with learning rate .001, betas (.9, .999) and epsilon 1e-8, Fast EMA .999 and Slow EMA .999875. Each arm used Online, Fast EMA, MS-Param and equal-weight MS-Logit. M3 WD and HG WD0 also recorded the registered .7 MS-Logit sensitivity.

| Arm | Model | Coupled WD | Validation batch | Live M3 anchors |
| --- | --- | ---: | ---: | --- |
| `S2_M3_WD_MS` | M3oE fixed1 | 1e-5 | 40,960 | E5, E15, E30 |
| `S2_HG_WD0_MS` | HyperGate | 0 | 512 | — |
| `S2_HG_WD1E5_MS` | HyperGate | 1e-5 | 512 | — |

[Frozen design](DESIGN_SPEC.md) · [Configuration and source provenance](stage21/manifest.json)

## 4. Seeds

Each arm ran seeds **2022, 2023, 2024, 2025 and 2026**.

## 5. Run status and cost

The dispatcher started its first worker at 00:41:13 CST and finished after 8:49:39 elapsed. It accepted all 15 runs on attempt 1. The 750 epoch receipts contain 3,500 Validation readout rows. M3 WD and HG WD0 each recorded 250 `EXACT_REPLAY` epochs, and HG WD1e-5 recorded 250 `HG_WD_MATCHED_PROTOCOL` epochs. The 15 trajectories recorded 1,470,000 optimizer steps, 1,470,000 training forwards, 1,470,000 backwards and 1,504,599,000 training row exposures. [Dispatch events](runs/dispatch.events.jsonl) · [Replay audit](stage21/replay_audit.csv)

The first M3 E5 diagnostic ran as the only study worker on GPU 0 while GPU 1 independently admitted the ten HyperGate runs. Its completed resource receipt recorded 1,020, 1,030, 1,190 and 1,330 MiB process residency at the four registered measurement points. The dispatcher re-sampled before admitting additional M3 runs. [First E5 receipt](runs/S2_M3_WD_MS/s2022/attempt1/diagnostics/e5/receipt.json) · [Dispatch events](runs/dispatch.events.jsonl)

Cumulative worker durations in seconds are summed across concurrent workers. Peak memory fields are the maximum across the workers in each arm.

| Arm | Worker wall s | CPU s | Training s | CUDA training s | Validation s | Diagnostic s | CUDA allocated MiB | CUDA reserved MiB | RSS MiB | GPU process residency MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M3 WD | 33,846.76 | 33,587.65 | 20,458.25 | 20,458.12 | 946.69 | 12,378.10 | 944.55 | 1,046.00 | 2,192.07 | 1,362 |
| HG WD0 | 158,772.67 | 158,641.37 | 91,659.67 | 91,659.85 | 67,054.07 | 0.00 | 104.66 | 126.00 | 1,730.11 | 440 |
| HG WD1e-5 | 158,707.15 | 158,577.71 | 91,857.77 | 91,857.99 | 66,787.61 | 0.00 | 104.66 | 126.00 | 1,728.22 | 440 |
| Total / peak | 351,326.58 | 350,806.73 | 203,975.69 | 203,975.97 | 134,788.37 | 12,378.10 | 944.55 | 1,046.00 | 2,192.07 | 1,362 |

[Per-trajectory costs and device identities](stage21/trajectory_costs.csv)

| GPU | Card memory peak MiB | Power peak W | Study process residency sum peak MiB |
| ---: | ---: | ---: | ---: |
| 0 | 22,510 | 326.83 | 4,084 |
| 1 | 14,938 | 284.88 | 5,762 |

Card totals include other processes. Peak host RAM use was 53.60% in dispatcher samples. [Resource samples](runs/dispatch.events.jsonl)

### Stage 2.1B live anchors

All 15 anchors completed and recorded matching before and after live-state digests. S1 recorded 12 `PASS` and 3 `S1_UNRESOLVED` labels. The 15 diagnostic receipts account for 3,584 fit draws and 10,782 complete S2 Validation evaluations. Thirteen anchors used 256 draws and 770 evaluations. M3 s2024 E30 and s2025 E30 used 128 draws and 386 evaluations each. S1 fitting took 776.26 s, S2 took 11,575.43 s, and diagnostic wall and CPU totals were 12,376.19 s and 12,359.35 s. [Anchor receipts](stage21/anchor_receipts.csv) · [S2 action metrics](stage21/s2_anchor_actions.csv)

M3 s2026 recorded `S1_UNRESOLVED` at all three anchors after 256 draws. The registered per-field relative SE bound was 0.10 for fields with at least 1% of shared variance.

| M3 s2026 anchor | Field | Share of variance | Relative SE |
| ---: | --- | ---: | ---: |
| E5 | `embedding.embed_dict.7.weight` | 4.315890% | 0.10451270 |
| E15 | `embedding.embed_dict.7.weight` | 1.859856% | 0.10984539 |
| E30 | `embedding.embed_dict.24.weight` | 1.124958% | 0.11044003 |

[s2026 E5 S1](runs/S2_M3_WD_MS/s2026/attempt1/diagnostics/e5/s1.json) · [s2026 E15 S1](runs/S2_M3_WD_MS/s2026/attempt1/diagnostics/e15/s1.json) · [s2026 E30 S1](runs/S2_M3_WD_MS/s2026/attempt1/diagnostics/e30/s1.json)

## 6. Raw metrics

E50 Validation macro AUC and macro LogLoss appear in each cell. The seed-level endpoint table contains the full-precision selected, E10 and E50 values for overall, per-domain, per-task and six-cell metrics, including registered sensitivity readouts. Per-run curves retain training objectives and the full Validation metrics at each epoch.

| Arm | Seed | Online AUC / LogLoss | Fast EMA AUC / LogLoss | MS-Param AUC / LogLoss | MS-Logit AUC / LogLoss |
| --- | ---: | ---: | ---: | ---: | ---: |
| M3 WD | 2022 | 0.6933674630 / 0.4256005611 | 0.6970920396 / 0.4258384892 | 0.6980318868 / 0.4256401020 | 0.6982216581 / 0.4254663931 |
| M3 WD | 2023 | 0.6824329260 / 0.4308114411 | 0.6911964090 / 0.4287486062 | 0.6927075862 / 0.4289413367 | 0.6931870245 / 0.4285651343 |
| M3 WD | 2024 | 0.6856510105 / 0.4277452191 | 0.6934491462 / 0.4262613881 | 0.6931790128 / 0.4263513900 | 0.6932215431 / 0.4261156174 |
| M3 WD | 2025 | 0.6861007495 / 0.4334059910 | 0.6868694687 / 0.4296802241 | 0.6876273086 / 0.4291294024 | 0.6880111776 / 0.4289634811 |
| M3 WD | 2026 | 0.6936268812 / 0.4321460711 | 0.7029348348 / 0.4266570920 | 0.7035446583 / 0.4263502590 | 0.7036302490 / 0.4260638534 |
| HG WD0 | 2022 | 0.6902074615 / 0.4283180088 | 0.6928082076 / 0.4294481650 | 0.6912095020 / 0.4302570810 | 0.6918131000 / 0.4298156357 |
| HG WD0 | 2023 | 0.6825087774 / 0.4388155571 | 0.6850733045 / 0.4376585250 | 0.6875352408 / 0.4375496932 | 0.6877799234 / 0.4370124481 |
| HG WD0 | 2024 | 0.6935761698 / 0.4330089648 | 0.6938677425 / 0.4304829373 | 0.6945512813 / 0.4306712390 | 0.6952994841 / 0.4301529899 |
| HG WD0 | 2025 | 0.6873147783 / 0.4369119952 | 0.6907608714 / 0.4331935795 | 0.6919858084 / 0.4332149956 | 0.6923789541 / 0.4328313147 |
| HG WD0 | 2026 | 0.6857940142 / 0.4367557716 | 0.6870688530 / 0.4300721427 | 0.6878204305 / 0.4300241021 | 0.6881340642 / 0.4296357995 |
| HG WD1e-5 | 2022 | 0.6806148407 / 0.4259803059 | 0.6876938090 / 0.4272490730 | 0.6900220620 / 0.4279657037 | 0.6901809105 / 0.4273305110 |
| HG WD1e-5 | 2023 | 0.6953850487 / 0.4260623328 | 0.7001862444 / 0.4259886122 | 0.7003980839 / 0.4278198256 | 0.7006486123 / 0.4270250144 |
| HG WD1e-5 | 2024 | 0.6879125937 / 0.4298142876 | 0.6964225190 / 0.4258752497 | 0.6967298987 / 0.4269751474 | 0.6972456053 / 0.4264224359 |
| HG WD1e-5 | 2025 | 0.6897898509 / 0.4338029508 | 0.6957542537 / 0.4279245192 | 0.6967256416 / 0.4289057357 | 0.6974956820 / 0.4281051250 |
| HG WD1e-5 | 2026 | 0.6884693730 / 0.4312505350 | 0.6915570860 / 0.4267898595 | 0.6927718068 / 0.4279981909 | 0.6934725532 / 0.4271579850 |

[Seed endpoints](stage21/endpoint_seed.csv) · [Endpoint summary](stage21/endpoint_summary.csv) · [Paired metrics](stage21/paired_seed.csv) · [S2 seed metrics](stage21/s2_seed.csv) · [Registered routing record](stage21/routing.json)

## 7. Logs and access

The foreground dispatch and table-builder commands used the dedicated Python interpreter with `SCHEME2_RUN_CLOSURE_SHA256` set to the reviewed digest. Per-worker execution logs are at `runs/<arm>/s<seed>/attempt1.execution.log`. Each attempt directory contains a manifest, epoch JSON receipts, `validation_epochs.csv` and its accepted `_SUCCESS.json`.

Official Test access was recorded as 0 in all current receipts and the table manifest. The attempt directories contain 0 model checkpoint files. All 12 published table files matched the SHA-256 recorded in the manifest. [Foreground dispatch log](dispatch.foreground.log) · [Dispatch events](runs/dispatch.events.jsonl) · [Table-builder log](build_tables.foreground.log) · [Table manifest](stage21/manifest.json)

## 8. Runtime errors

The run recorded 0 worker error receipts, 0 worker stop receipts and 0 CUDA OOM retries. The original runner API stream became unavailable during supervision. Dispatcher PID `1995950`, its existing foreground log, resource heartbeats and completion events carried the same dispatch through E50.

The table builder recorded complete S2 response coverage and three S1 precision-pending anchors. [Routing record](stage21/routing.json)

## 9. Missing runs

Zero missing training runs and zero missing anchor receipts.

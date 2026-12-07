# EXPERIMENT EXECUTION REPORT

## 1. Experiment ID

KuaiRand-Pure formal five-seed Validation diagnosis, `kuairand_diagnosis_20261205`.

## 2. Git and worktree

Worktree `/home_new/xzf/kuairand_diagnosis_20261205`, branch `26-12-05`, reviewed commit `058a4be7b03315039480621c0052029c5e9826a0`. Tracked source was clean at dispatch and at report generation. The independent reviewer authorized all four arms in [REVIEW.md](REVIEW.md).

## 3. Configuration

Every run used frozen KuaiRand-Pure Train and Validation inputs, 50 epochs, FP32, Adam, and independent Validation Macro AUC selection for each readout. Exact ties select the earliest epoch. Frozen data identity `d04c8460dea7b817ff99f30e4bb38922dece4b284b86ff46502c98ea1f33dca3`. The worker manifests preserve the full settings, environment and source digests.

| Arm | Backbone and perturbation | Batch | Learning rate | Weight decay | Dropout | Readouts |
| --- | --- | --- | --- | --- | --- | --- |
| B1_GD0_DETACH_EMB | M3oE fixed1, detached d0 | 40960 | 0.01 | 1e-5 | 0 | Online, fixed EMA ρ=.995 |
| B2_GD02_DETACH_EMB | M3oE fixed1, detached d0 and d2 | 40960 | 0.01 | 1e-5 | 0 | Online, fixed EMA ρ=.995 |
| A2_HG_SHADOW_EMA | EXP068 HyperGate | 1024 | 0.001 | 0 | 0.3 | Online, EMA ρ=.995^(49/1959), EMA ρ=.999 |
| A1_M3_HG_PROTO | M3oE fixed1, HyperGate protocol | 1024 | 0.001 | 0 | 0.3 | Online, EMA ρ=.995^(49/1959), EMA ρ=.999 |

B1 and B2 used κ=.1 and λ=.5 from EXP069. Each B trajectory completed 2,450 optimizer updates and each A trajectory completed 98,000. Each trajectory processed 100,306,600 original rows across its epochs.

The two GPUs were admitted independently at current card memory and power below 85% and current host RAM below 90%. Admission also checked free physical capacity and full process residency within 5,722 MiB per GPU for this study. Each GPU was resampled after a startup.

## 4. Seeds

2022, 2023, 2024, 2025 and 2026 for all four arms.

## 5. Run status

20 of 20 trajectories completed. The first workers started at 2026-12-07T11:53:42+08:00 and the dispatcher confirmed the final receipt at 2026-12-07T16:08:55+08:00.

Peak sampled study-only GPU residency was 5,316 MiB on GPU 0 and 5,300 MiB on GPU 1. The GPU columns below refer to physical device indices. The peak PID column uses the full residency reported by the driver. Wall time includes worker setup, training and Validation.

| Arm | Seed | GPU | Train s | Validation s | Wall s | Peak PID MiB | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1_GD0_DETACH_EMB | 2022 | 0 | 830.09 | 133.62 | 1024.35 | 1,760 | [Complete](runs/B1_GD0_DETACH_EMB/s2022/attempt1/_SUCCESS.json) |
| B1_GD0_DETACH_EMB | 2023 | 1 | 867.64 | 137.92 | 1067.13 | 1,760 | [Complete](runs/B1_GD0_DETACH_EMB/s2023/attempt1/_SUCCESS.json) |
| B1_GD0_DETACH_EMB | 2024 | 0 | 823.71 | 135.44 | 985.53 | 1,760 | [Complete](runs/B1_GD0_DETACH_EMB/s2024/attempt1/_SUCCESS.json) |
| B1_GD0_DETACH_EMB | 2025 | 1 | 866.27 | 127.05 | 1021.75 | 1,760 | [Complete](runs/B1_GD0_DETACH_EMB/s2025/attempt1/_SUCCESS.json) |
| B1_GD0_DETACH_EMB | 2026 | 0 | 831.41 | 133.35 | 995.38 | 1,760 | [Complete](runs/B1_GD0_DETACH_EMB/s2026/attempt1/_SUCCESS.json) |
| B2_GD02_DETACH_EMB | 2022 | 1 | 1035.87 | 138.72 | 1199.72 | 1,780 | [Complete](runs/B2_GD02_DETACH_EMB/s2022/attempt1/_SUCCESS.json) |
| B2_GD02_DETACH_EMB | 2023 | 0 | 1172.42 | 171.50 | 1379.45 | 1,778 | [Complete](runs/B2_GD02_DETACH_EMB/s2023/attempt1/_SUCCESS.json) |
| B2_GD02_DETACH_EMB | 2024 | 1 | 1146.64 | 170.31 | 1338.10 | 1,778 | [Complete](runs/B2_GD02_DETACH_EMB/s2024/attempt1/_SUCCESS.json) |
| B2_GD02_DETACH_EMB | 2025 | 0 | 1175.58 | 169.08 | 1366.66 | 1,778 | [Complete](runs/B2_GD02_DETACH_EMB/s2025/attempt1/_SUCCESS.json) |
| B2_GD02_DETACH_EMB | 2026 | 1 | 1147.03 | 161.81 | 1329.54 | 1,778 | [Complete](runs/B2_GD02_DETACH_EMB/s2026/attempt1/_SUCCESS.json) |
| A2_HG_SHADOW_EMA | 2022 | 0 | 9460.19 | 4339.41 | 13819.47 | 436 | [Complete](runs/A2_HG_SHADOW_EMA/s2022/attempt1/_SUCCESS.json) |
| A2_HG_SHADOW_EMA | 2023 | 1 | 7960.25 | 3194.87 | 11175.91 | 436 | [Complete](runs/A2_HG_SHADOW_EMA/s2023/attempt1/_SUCCESS.json) |
| A2_HG_SHADOW_EMA | 2024 | 0 | 9443.11 | 4225.40 | 13687.64 | 436 | [Complete](runs/A2_HG_SHADOW_EMA/s2024/attempt1/_SUCCESS.json) |
| A2_HG_SHADOW_EMA | 2025 | 0 | 9256.85 | 4154.68 | 13430.80 | 436 | [Complete](runs/A2_HG_SHADOW_EMA/s2025/attempt1/_SUCCESS.json) |
| A2_HG_SHADOW_EMA | 2026 | 0 | 8913.02 | 3985.36 | 12918.39 | 436 | [Complete](runs/A2_HG_SHADOW_EMA/s2026/attempt1/_SUCCESS.json) |
| A1_M3_HG_PROTO | 2022 | 1 | 4284.20 | 225.45 | 4530.08 | 976 | [Complete](runs/A1_M3_HG_PROTO/s2022/attempt1/_SUCCESS.json) |
| A1_M3_HG_PROTO | 2023 | 1 | 4265.09 | 223.90 | 4507.22 | 976 | [Complete](runs/A1_M3_HG_PROTO/s2023/attempt1/_SUCCESS.json) |
| A1_M3_HG_PROTO | 2024 | 1 | 4263.77 | 220.22 | 4503.43 | 976 | [Complete](runs/A1_M3_HG_PROTO/s2024/attempt1/_SUCCESS.json) |
| A1_M3_HG_PROTO | 2025 | 1 | 4241.15 | 216.92 | 4478.86 | 976 | [Complete](runs/A1_M3_HG_PROTO/s2025/attempt1/_SUCCESS.json) |
| A1_M3_HG_PROTO | 2026 | 0 | 3352.42 | 184.66 | 3555.99 | 976 | [Complete](runs/A1_M3_HG_PROTO/s2026/attempt1/_SUCCESS.json) |

## 6. Raw metrics

The aggregate contains 4,000 Validation rows, comprising 2,500 new and 1,500 reused rows. The selected Macro AUC and Macro LogLoss means are below. The CSVs retain full precision and include six cells, domain and task measures, Traffic AUC and Pooled AUC.

| Arm | Readout | Selected epoch range / mean | Macro AUC | Macro LogLoss |
| --- | --- | --- | --- | --- |
| B0_REF_CLEAN | online | 18–50 / 39.0 | 0.686278250 | 0.430564390 |
| B0_REF_CLEAN | fixed_ema | 33–50 / 46.0 | 0.688454428 | 0.429660603 |
| B0_REF_GD0 | online | 21–41 / 33.4 | 0.689632814 | 0.428543345 |
| B0_REF_GD0 | fixed_ema | 25–50 / 40.0 | 0.690802423 | 0.428719100 |
| B1_GD0_DETACH_EMB | online | 23–44 / 34.8 | 0.685882244 | 0.427792531 |
| B1_GD0_DETACH_EMB | fixed_ema | 26–45 / 34.6 | 0.688452104 | 0.428235119 |
| B2_GD02_DETACH_EMB | online | 29–49 / 38.8 | 0.685277498 | 0.430198605 |
| B2_GD02_DETACH_EMB | fixed_ema | 30–50 / 41.8 | 0.687148970 | 0.428341738 |
| A1_M3_HG_PROTO | online | 10–12 / 10.8 | 0.689904938 | 0.429589623 |
| A1_M3_HG_PROTO | ema_equiv | 13–17 / 15.4 | 0.692713534 | 0.429111350 |
| A1_M3_HG_PROTO | ema_fast | 10–19 / 12.8 | 0.693347727 | 0.429023975 |
| A2_HG_SHADOW_EMA | online | 10–43 / 26.4 | 0.695600322 | 0.429954108 |
| A2_HG_SHADOW_EMA | ema_equiv | 23–43 / 30.4 | 0.696134797 | 0.431345750 |
| A2_HG_SHADOW_EMA | ema_fast | 9–43 / 26.0 | 0.697053562 | 0.429060959 |
| REF_GD02_ATTACHED | online | 20–50 / 38.4 | 0.686045412 | 0.428979665 |
| REF_GD02_ATTACHED | fixed_ema | 33–50 / 42.4 | 0.688562777 | 0.428724667 |

All 10 formal B first-batch traces matched their corresponding EXP069 archive on step, original rows, domain rows, noise key, generator seed and noise digest.

The A2 Online replay matched all 33 archived metrics exactly for 250/250 matched seed–epoch rows. The largest absolute scalar difference across all matched rows was 0. [A2 replay differences](a2_online_identity.csv)

- Full curves and selected means. [All Validation epochs](validation_epochs.csv), [selected means](selected_summary.csv)
- Stage values and timing. [Per-seed E10, selected and E50](stage_seed.csv), [five-seed stage means](stage_summary.csv), [trajectory costs](trajectory_costs.csv)
- Paired summaries and peak epochs. [Paired seed values](paired_seed.csv), [paired statistics](paired_summary.csv), [gain retention](gain_retention.csv), [asynchrony per seed](asynchrony_seed.csv), [asynchrony summaries](asynchrony.csv)

## 7. Log locations

- Dispatch admissions, sampled resources, first-epoch replay and terminal receipts. [Dispatch log](runs/dispatch.events.jsonl)
- The approved table builder exited with status 0. [Build log](runs/build_tables.execution.log)
- Per-attempt stdout and stderr appear in `runs/<arm>/s<seed>/attemptN.execution.log`. Each corresponding `attemptN/` holds its `STARTED.json`, `run_manifest.json`, 50 scalar epoch receipts, CSV and terminal receipt.
- The aggregate run manifest records all successful trajectory receipts and table digests. [Run manifest](run_manifest.json), [reference reuse manifest](reuse_manifest.json)

## 8. Runtime errors

Zero failed or interrupted attempts.

The ten B execution logs each contain the PyTorch TF32 API deprecation warning.

## 9. Missing runs

None. Test access count is 0. The run directory holds scalar records, provenance and logs.

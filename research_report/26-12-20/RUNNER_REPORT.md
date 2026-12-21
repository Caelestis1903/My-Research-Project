# EXPERIMENT EXECUTION REPORT

## 1. Experiment identity and status

- Experiment ID `va_hat_20261220`, main 195-trajectory roster. Independent implementation review PASS.
- Reviewed launch commit `be620d5e4cce44b70f76bf818a1904be35653baa`; launch worktree clean. Source-map digest `4afa699302aacd241ee134ecffbfca64cbb6783515822692b2cc42114e025c0f` (115 sources), design SHA-256 `8578b666f43b2ce529b84be88a393dcac03b8ab16049b93e0b255607730f779f`.
- Foreground dispatcher OS PID 1403244, command session 76467, study session `26c5f658d15a4c268a5521c420ee9885`.
- Launch 2026-12-20 12:29:54 UTC, all Validation trajectories accepted 2026-12-21 04:29:49.161105 UTC, dispatcher completed 04:38:33.990991 UTC (approximately 16h 9m elapsed). Dispatcher exit 0. `build_tables` exit 0 at approximately 04:41:49 UTC.
- After the run, the workspace HEAD had advanced to `d072fdf8727b0c2deafc8c22226b31bf9d1aad2a` for concurrent project work. The diff from the launch commit in `experiments/va_hat_20261220/` was empty. The completed freeze authenticates the reviewed source digest.
- Status **COMPLETE**. Missing trajectories, missing logical Test readouts and unfinished selected RAM states = 0.

## 2. Configurations and actual seeds

The full registered config, initialization and row-order hashes are in `runs/registered_26c5f658d15a4c268a5521c420ee9885.json`. All five registered seeds (2022, 2023, 2024, 2025, 2026), 50 epochs and three readouts (Online, Fast EMA, Teacher EMA) completed for every registered profile and setting.

| Profile | Trajectories | Settings per seed | Train batch | Eval batch | Train rows | Updates/epoch | Updates/run | LR | Weight decay | Dropout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| KR_R5 | 85 | 17 | 1024 | 40960 | 2006132 | 1960 | 98000 | .001 | .00001 | .3 |
| ML_A00 | 85 | 17 | 40960 | 40960 | 800167 | 20 | 1000 | .01 | .0001 | 0 |
| ML_7R | 25 | 5 | 1024 | 40960 | 800167 | 782 | 39100 | .001 | .0001 | .3 |

KR_R5 and ML_A00 registered A0–A8 BASE, plus EPS_UP and LAM_UP for A1, A2, A4, A5. ML_7R registered A2–A6 BASE. Runtime Python 3.13.5, PyTorch 2.9.0+cu126, CUDA 12.6, cuDNN 91002, driver 570.144, FP32. Lock SHA-256 `5ca1c78d5a1f58636eb3a23b51fd2dbd550c9b2619b9fd918882d622070ebb13`. Both RTX 3090 GPUs reported 24,576 MiB, 350W limits and 24,135 MiB CUDA-usable memory. Stop controls clear at launch.

Exact foreground launch and aggregation commands (same explicit versioned environment and examples directory).

```bash
cd /home_new/xzf/va_hat_20261220/experiments/va_hat_20261220/examples
export CONDA_ENVS_PATH=/home_new/xzf/envs/va_hat_20261220 PYTHONPATH=/home_new/xzf/scheme1_decoupled_anchor_20261209:/home/xzf/Code/phase0-3:/home_new/xzf/va_hat_20261220 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
/home_new/xzf/envs/miniconda3/bin/conda run --no-capture-output -n phase0-3-env python -B -u -m experiments.va_hat_20261220.dispatch --deadline 2026-12-21T11:53:00+00:00 > /home_new/xzf/va_hat_20261220/research_report/26-12-20/RUNNER_DISPATCH.log 2>&1
/home_new/xzf/envs/miniconda3/bin/conda run --no-capture-output -n phase0-3-env python -B -m experiments.va_hat_20261220.build_tables > /home_new/xzf/va_hat_20261220/research_report/26-12-20/RUNNER_TABLES.log 2>&1
```

## 3. Execution ledger

- 206 starts, 195 accepted trajectories, 11 failed attempts, 10 distinct failed keys and all 10 recovered. All 195 successful attempts contain exactly 50 epoch JSON receipts; six additional epoch receipts belong to unsuccessful attempts and remain preserved.
- Maximum concurrent active workers observed in the resource samples = 50, maximum sampled host RAM use = 87.7714%. GPU0 peak sampled memory 23,535 MiB and power 322.73W. GPU1 peak sampled memory 24,123 MiB and power 306.48W. GPU starts followed the reviewed independent real-time admission predicate and measured physical-fit check after actual OOM. The first OOM enabled physical-fit checks at 2026-12-20 12:35:28 UTC. All subsequent retries used the registered seed, batch size and configuration.
- All 15 A5_BASE historical Validation replay trajectories passed exact comparison of all three readouts. Exact group completion UTC on 2026-12-20 was ML_A00 13:09:32, ML_7R 14:46:57, KR_R5 19:29:58.
- All 195 trajectories accepted and 585 selected readout states retained in RAM, 2,667,519,480 bytes, immediately before global freeze. Freeze published 2026-12-21 04:32:50.334635 UTC with `test_access_count=0`, canonical hash `e76e7e160a6cd309c335a8b5b89619373713ed8ff68d952fae52862131013d83`. Exclusive Test claim at 04:32:53.231925 UTC confirmed selected RAM hash verification. Exactly two dataset cache claims and 530 new inference claims executed.

| Dataset | Test completion UTC 2026-12-21 | Logical rows | New inference | Historical reuse | Same-state alias | Failed |
|---|---|---:|---:|---:|---:|---:|
| KuaiRand | 04:36:25.039778 | 255 | 235 | 15 | 5 | 0 |
| MovieLens | 04:38:33.899208 | 330 | 295 | 30 | 5 | 0 |
| Total | 04:38:33.990991 | 585 | 530 | 45 | 10 | 0 |

`TEST_COMPLETION.json` records an empty list of remaining states and zero saved weights. The main run tree contains 195 `validation_frozen.json`, 195 `test_selected.json`, 195 `_SUCCESS.json`, and 11 `FAILED.json`. The scan of the run tree found zero model/array checkpoint files (`.pt`, `.pth`, `.ckpt`, `.pkl`, `.pickle`, `.safetensors`, `.npz`, `.npy`).

## 4. Failed runs and recovery

Every failure in the dispatcher ledger was a `torch.OutOfMemoryError`. The original attempt directories, failure receipts and worker logs remain available. The first nine failures occurred on GPU1 during E1. They each completed on attempt2. The final key recovered on attempt3 after GPU0 and GPU1 training E4 OOMs.

| Key | Failed attempt(s) | OOM UTC | GPU index | Completed epochs on failed attempt | Successful attempt |
|---|---|---|---:|---:|---|
| KR_R5/A4_LAM_UP/s2022 | 1 | Dec 20 12:35:28 | 1 | 0 | 2 |
| KR_R5/A5_LAM_UP/s2022 | 1 | Dec 20 12:35:44 | 1 | 0 | 2 |
| KR_R5/A8_BASE/s2022 | 1 | Dec 20 12:36:27 | 1 | 0 | 2 |
| KR_R5/A0_BASE/s2023 | 1 | Dec 20 12:36:43 | 1 | 0 | 2 |
| KR_R5/A1_LAM_UP/s2023 | 1 | Dec 20 12:37:10 | 1 | 0 | 2 |
| KR_R5/A2_EPS_UP/s2023 | 1 | Dec 20 12:37:50 | 1 | 0 | 2 |
| KR_R5/A3_BASE/s2023 | 1 | Dec 20 12:38:17 | 1 | 0 | 2 |
| KR_R5/A4_BASE/s2023 | 1 | Dec 20 12:38:29 | 1 | 0 | 2 |
| KR_R5/A5_EPS_UP/s2023 | 1 | Dec 20 12:39:20 | 1 | 0 | 2 |
| ML_A00/A6_BASE/s2023 | 1 | Dec 21 02:15:13 | 0 | 3 | 3 |
| ML_A00/A6_BASE/s2023 | 2 | Dec 21 02:22:24 | 1 | 3 | 3 |

The two later A6 failures each requested 10 MiB. Free memory in the corresponding error messages was 4.94 MiB and 6.88 MiB. GPU0 outside-supervised-PID memory samples at 02:14:27/43/59 and 02:15:14/29/45 UTC were 0/278/778/1870/1870/0 MiB. GPU1 samples at 02:21:00/16/32/48 and 02:22:04/19/24 UTC were 308/446/256/336/1482/1482/0 MiB, coincident with the second OOM interval. Other-process allocations were observed contemporaneously; these samples do not identify an exclusive cause. The original admission and recovery logic continued. A6_BASE/s2023 attempt3 deposited successfully at 03:01:03.992718 UTC. No external process was modified.

## 5. Raw results and log locations

`tables/availability.json` and `tables/TABLE_MANIFEST.json` record coverage and file hashes. All 21 published table SHA-256 values and both metadata hashes were independently rechecked against the manifest. Full per-seed, per-task, per-domain and six-cell AUC/logloss values are present in the 29,250 Validation epoch/readout rows, 585 Validation selected rows and 585 Test selected rows. Training supervised/consistency/total losses, sample counts, row hashes and measured cost fields are in the epoch records and associated scalar tables. Each of Online, Fast EMA and Teacher EMA has 195 Validation and 195 Test selected rows.

| Artifact in `tables/` | Rows |
|---|---:|
| `validation_epochs.csv` | 29,250 |
| `validation_selected.csv` | 585 |
| `test_selected.csv` | 585 |
| `roster.csv`, `trajectory_costs.csv` | 195 each |
| `epoch_stage.csv.gz` | 29,250 |
| `direction_components.csv.gz` | 69,000 |
| `direction_quality.part000–003.csv.gz` | 345,000 total |
| `task_direction.csv.gz` | 51,750 |
| `direction_pairwise.csv.gz` | 345,000 |
| `train_dose.csv.gz` | 34,780 |
| `hpo_ranking.csv` | 24 |
| `selected_summary.csv` | 7,722 |
| `paired_seed.csv`, `paired_summary.csv` | 107,415 / 21,483 |
| `factorial_seed.csv`, `factorial_summary.csv` | 8,910 / 1,782 |
| `domain_attributes.csv` | 936 |

Diagnostic epoch coverage = 5,750. `runs/<profile>/<arm_variant>/s<seed>/attemptN/` holds the individual run logs and receipts. Complete verbose execution and resource histories are in `RUNNER_DISPATCH.log`, `runs/dispatch.events.jsonl`, and `runs/supervision_status.json`. `RUNNER_TABLES.log` records the completed aggregation. Integrity anchors (file SHA-256) are listed below.

| Artifact | SHA-256 |
|---|---|
| `RUNNER_DISPATCH.log` | `758b5198726dffcaaa29febfe910ba6e6d97c6b2b8e430eb6ca1763bcfed2d9f` |
| `RUNNER_TABLES.log` | `9ae0be676272fa066fd14e8804b7a02cb2bd3b675e722b53d953f52431abefa0` |
| `runs/dispatch.events.jsonl` | `8db7823ce8037f5c1c248561e786a410e8e68721d27bc7139f8cf824a9a72396` |
| `VALIDATION_SELECTION_FROZEN.json` | `dc3fe2a264f7bcdfedf91048640c5af8129978778073a5cb040c05e55ae76247` |
| `TEST_ACCESS.json` | `95b5186e0bac594ecee8852d9bcfbc86187aadd3f5c28f047c1a74c2bafda865` |
| `TEST_COMPLETION.json` | `8bcf26ceb95d14446875da2c61af3598d6f9afe3e232a61493b000e626dd7dce` |
| `tables/availability.json` | `78a636b5a30ba8d1eed688e4dc18442201b84a9badabe15164f1ecec6d7e4cc7` |
| `tables/TABLE_MANIFEST.json` | `36ca4ab502ee79f177ba257ba0c41c42d5450d27c86dc670888d54f9db7afce4` |

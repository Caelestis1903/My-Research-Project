# EXPERIMENT EXECUTION REPORT

## 1. Experiment ID

Round 5 `m3oe-havat-r5-20261215`, instance `m3oe-pert-hist-20261214`, round `r007_e8d447`. The dispatcher session was `06cff8bb1e22468886a989d149f0bfcb`. [Approved design](DESIGN.md) · [Independent PASS](REVIEW.md)

## 2. Git and worktree state

The execution root `/home/xzf/Code/phase0-3` had no Git metadata. The dependency worktree `/home_new/xzf/scheme1_decoupled_anchor_20261209` was on `26-12-09_v2` at `eca5c4ff2fd9b906b220da08bd5d62dbf1c613dd` with a clean tracked status at preflight.

The 58-entry reviewed source manifest matched `f6eb526f740df67ef77df8c3269421ab0dc14354e33f9ef6a4814d4752b5c8c2` before launch and after completion. The frozen Validation reference digest was `bee2aed49b4f16bc46ce4fe45b85228d9ffb7a6cb5298ef975489a6d986b2046`.

## 3. Config

- `M3_HAVAT_EMA` used exact M3oE fixed1 with 1,614,254 parameters. `M3_RESLIVE_HAVAT` used ResLive with 1,182,730 parameters. Both used the authenticated KuaiRand-Pure Train and Validation split and 250 paired seed/epoch Train row orders.
- Each trajectory ran 50 epochs in FP32 with AMP and TF32 disabled. Train batch size was 1,024 with a 116-row tail. Validation batch size was 40,960. Dropout was 0.30. Coupled Adam used learning rate 0.001, weight decay 0.00001, betas (0.9, 0.999), and epsilon 0.00000001.
- Both arms performed clean training during E1–E3, ramped HA-VAT linearly during E4–E9, and used weight 1.0 during E10–E50. The relative probe scale was 0.01 and the perturbation scale was 0.10. Fast EMA used 0.999 and Teacher EMA used 0.9995. Each epoch produced `online`, `ema_fast`, and `ema_teacher` Validation readouts.
- The foreground shell invoked the approved dispatcher with the project Python 3.13.5 environment, PyTorch `2.9.0+cu126`, and CUDA 12.6. Both stop-control roots were clear at launch. The 85% current GPU memory and power limits, 90% host RAM limit, and 8,192 MiB session budget per card governed dispatch.

## 4. Seeds

Both arms ran seeds **2022, 2023, 2024, 2025, 2026**. The dispatcher recorded zero baseline retrains.

## 5. Run status

**10/10 complete.** The first worker started at 04:56:25 and the final worker completed at 07:52:14 on 2026-12-15 Asia/Shanghai. All ten workers finished on `attempt1` with exit code 0. The foreground pipeline exited 0 with dispatcher and `tee` both returning 0.

- The final receipt audit authenticated 500 epoch records and 1,500 candidate Validation readouts. Each trajectory had 50 epoch records and 150 CSV rows with matching identities, full-precision scalars, checksums and per-readout selections.
- All five fixed1 seeds passed exact same-seed WD initialization, E1 and E3 parity. Each of the ten epoch parity receipts matched frozen row order, supervised loss, counters, Online and Fast model hashes, and Validation scalars. ResLive receipts authenticated the parameter count, RMS diagnostics and routed gate masses.
- Each trajectory consumed 2,006,132 Train rows and 1,960 batches per epoch. Totals per trajectory were 100,306,600 Train rows and 98,000 Adam, backward, Fast EMA and Teacher EMA updates each. Probe, perturbed and Teacher training forwards each used 92,120 batches and 94,288,204 rows in E4–E50. Totals across ten trajectories were 1,003,066,000 Train rows and 980,000 optimizer steps.
- ResLive calibrated on GPU 1 (`GPU-2a59fb49-6bef-5320-74ab-ffb24d056908`, PID 878244) at 04:59:28. The fresh post-receipt sample was 1,254 MiB against 985,661,440 E4 reserved and peak bytes. The measured bound was 1,254 MiB.
- Fixed1 calibrated on GPU 0 (`GPU-4ac4b341-3045-1093-fec3-492516863e5a`, PID 878208) at 05:00:53. The fresh post-receipt sample was 990 MiB against 708,837,376 E4 reserved and peak bytes. The measured bound was 990 MiB.
- The audit reauthenticated both isolated calibrations through active E4 and all three Validation readouts. All later starts used the matching arm and GPU calibration. Across ten starts, the maxima for card memory, card power and host RAM at admission were 84.63%, 80.78% and 43.97%. Across sampled telemetry, peak host RAM was 46.03% and peak per-card session residency was 3,960 MiB on GPU 0 and 6,270 MiB on GPU 1.
- Summed worker costs were 61,956.07 s training, 1,219.55 s Validation, and 63,487.01 s elapsed across individual workers. Elapsed time from first worker start to final completion was 2 h 55 min 49 s.
- All receipts recorded `test_access_count = 0`. The run directory contained exactly 552 files across the expected log, manifest, receipt, CSV and epoch JSON types, with zero weight or checkpoint files.

## 6. Raw metrics

Macro AUC / Macro LogLoss are given for E50 and the registered selected epoch in Online, Fast and Teacher order. The CSVs retain full-precision values for every epoch and readout, including six domain-task cells, three domain macros, two task macros, traffic-weighted and pooled AUC and LogLoss. Training losses below are the E50 supervised, VAT and total values. Worker cost is training, Validation and elapsed seconds in that order.

### M3_HAVAT_EMA

- **Seed 2022.** E50 0.697264812 / 0.423676557 · 0.702172772 / 0.421904339 · 0.703004629 / 0.421820889. Selected E41 0.706773523 / 0.421054736 · E42 0.706631762 / 0.421345453 · E42 0.705848887 / 0.421673798.
  E50 train losses 0.486595050 / 0.504075287 / 0.990670336. Worker cost 6,190.27 / 130.21 / 6,350.84 s. GPU 0 process peak 990 MiB. [Validation CSV](runs/M3_HAVAT_EMA/s2022/attempt1/validation_epochs.csv) · [Completion receipt](runs/M3_HAVAT_EMA/s2022/attempt1/_SUCCESS.json) · [Worker log](runs/M3_HAVAT_EMA/s2022/attempt1.execution.log)
- **Seed 2023.** E50 0.698976725 / 0.422271599 · 0.702400338 / 0.422088809 · 0.702415295 / 0.422001444. Selected E46 0.701875297 / 0.423535199 · E48 0.702418232 / 0.421798765 · E49 0.702543584 / 0.421773097.
  E50 train losses 0.486963741 / 0.507122474 / 0.994086216. Worker cost 6,312.34 / 140.43 / 6,487.59 s. GPU 0 process peak 990 MiB. [Validation CSV](runs/M3_HAVAT_EMA/s2023/attempt1/validation_epochs.csv) · [Completion receipt](runs/M3_HAVAT_EMA/s2023/attempt1/_SUCCESS.json) · [Worker log](runs/M3_HAVAT_EMA/s2023/attempt1.execution.log)
- **Seed 2024.** E50 0.691380947 / 0.427250499 · 0.695346946 / 0.425202691 · 0.696360754 / 0.425284205. Selected E48 0.702047516 / 0.423827298 · E39 0.700507882 / 0.424509404 · E39 0.699837575 / 0.424826150.
  E50 train losses 0.489749287 / 0.514817389 / 1.004566676. Worker cost 6,307.80 / 138.06 / 6,472.30 s. GPU 0 process peak 990 MiB. [Validation CSV](runs/M3_HAVAT_EMA/s2024/attempt1/validation_epochs.csv) · [Completion receipt](runs/M3_HAVAT_EMA/s2024/attempt1/_SUCCESS.json) · [Worker log](runs/M3_HAVAT_EMA/s2024/attempt1.execution.log)
- **Seed 2025.** E50 0.692572565 / 0.427204314 · 0.697016901 / 0.423216990 · 0.697050244 / 0.423224314. Selected E44 0.697384002 / 0.425048804 · E45 0.699050033 / 0.422824099 · E45 0.698944420 / 0.422879941.
  E50 train losses 0.487420159 / 0.504605422 / 0.992025582. Worker cost 6,045.22 / 132.41 / 6,208.43 s. GPU 0 process peak 990 MiB. [Validation CSV](runs/M3_HAVAT_EMA/s2025/attempt1/validation_epochs.csv) · [Completion receipt](runs/M3_HAVAT_EMA/s2025/attempt1/_SUCCESS.json) · [Worker log](runs/M3_HAVAT_EMA/s2025/attempt1.execution.log)
- **Seed 2026.** E50 0.697965176 / 0.429711778 · 0.703192362 / 0.421694800 · 0.703138065 / 0.421795508. Selected E44 0.703110309 / 0.420032755 · E46 0.704296005 / 0.421826946 · E49 0.703775815 / 0.421685019.
  E50 train losses 0.487221367 / 0.506231754 / 0.993453121. Worker cost 3,667.73 / 102.42 / 3,786.95 s. GPU 0 process peak 990 MiB. [Validation CSV](runs/M3_HAVAT_EMA/s2026/attempt1/validation_epochs.csv) · [Completion receipt](runs/M3_HAVAT_EMA/s2026/attempt1/_SUCCESS.json) · [Worker log](runs/M3_HAVAT_EMA/s2026/attempt1.execution.log)

### M3_RESLIVE_HAVAT

- **Seed 2022.** E50 0.682040684 / 0.435072280 · 0.686964813 / 0.440301642 · 0.687663693 / 0.439863525. Selected E27 0.698625331 / 0.426532881 · E24 0.702054957 / 0.423191161 · E28 0.702284216 / 0.424199426.
  E50 train losses 0.477914820 / 0.501050809 / 0.978965629. Worker cost 6,556.21 / 112.29 / 6,697.22 s. GPU 1 process peak 1,254 MiB. [Validation CSV](runs/M3_RESLIVE_HAVAT/s2022/attempt1/validation_epochs.csv) · [Completion receipt](runs/M3_RESLIVE_HAVAT/s2022/attempt1/_SUCCESS.json) · [Worker log](runs/M3_RESLIVE_HAVAT/s2022/attempt1.execution.log)
- **Seed 2023.** E50 0.689730386 / 0.433054383 · 0.695666277 / 0.431762099 · 0.695701222 / 0.431565844. Selected E38 0.701532918 / 0.423978052 · E41 0.701811411 / 0.423555738 · E41 0.702097756 / 0.423667341.
  E50 train losses 0.481456810 / 0.502925340 / 0.984382150. Worker cost 6,715.71 / 116.84 / 6,876.97 s. GPU 1 process peak 1,254 MiB. [Validation CSV](runs/M3_RESLIVE_HAVAT/s2023/attempt1/validation_epochs.csv) · [Completion receipt](runs/M3_RESLIVE_HAVAT/s2023/attempt1/_SUCCESS.json) · [Worker log](runs/M3_RESLIVE_HAVAT/s2023/attempt1.execution.log)
- **Seed 2024.** E50 0.680460118 / 0.436520124 · 0.685651995 / 0.434146354 · 0.686529042 / 0.434015283. Selected E28 0.696455453 / 0.425588334 · E31 0.698097535 / 0.424224180 · E31 0.697502268 / 0.424363501.
  E50 train losses 0.476993210 / 0.497401447 / 0.974394657. Worker cost 6,724.00 / 114.60 / 6,876.01 s. GPU 1 process peak 1,254 MiB. [Validation CSV](runs/M3_RESLIVE_HAVAT/s2024/attempt1/validation_epochs.csv) · [Completion receipt](runs/M3_RESLIVE_HAVAT/s2024/attempt1/_SUCCESS.json) · [Worker log](runs/M3_RESLIVE_HAVAT/s2024/attempt1.execution.log)
- **Seed 2025.** E50 0.685188098 / 0.441758561 · 0.689356789 / 0.436688099 · 0.690439628 / 0.436409100. Selected E44 0.692834577 / 0.430697026 · E36 0.694305385 / 0.426974812 · E36 0.693822936 / 0.427000254.
  E50 train losses 0.477605983 / 0.500348842 / 0.977954825. Worker cost 6,715.90 / 116.68 / 6,871.13 s. GPU 1 process peak 1,254 MiB. [Validation CSV](runs/M3_RESLIVE_HAVAT/s2025/attempt1/validation_epochs.csv) · [Completion receipt](runs/M3_RESLIVE_HAVAT/s2025/attempt1/_SUCCESS.json) · [Worker log](runs/M3_RESLIVE_HAVAT/s2025/attempt1.execution.log)
- **Seed 2026.** E50 0.685585963 / 0.432643807 · 0.689969333 / 0.429157749 · 0.691245837 / 0.428439496. Selected E38 0.693569514 / 0.424838001 · E41 0.696575961 / 0.423113361 · E42 0.696755117 / 0.423639688.
  E50 train losses 0.481938149 / 0.502595320 / 0.984533469. Worker cost 6,720.89 / 115.61 / 6,859.57 s. GPU 1 process peak 1,254 MiB. [Validation CSV](runs/M3_RESLIVE_HAVAT/s2026/attempt1/validation_epochs.csv) · [Completion receipt](runs/M3_RESLIVE_HAVAT/s2026/attempt1/_SUCCESS.json) · [Worker log](runs/M3_RESLIVE_HAVAT/s2026/attempt1.execution.log)

## 7. Log locations

The foreground pipeline preserved the complete combined dispatcher stream and exit codes. Event telemetry includes start samples, E4 receipt digests, fresh PID readings, periodic resource samples, and terminal worker status. Each attempt directory contains the configuration manifest and 50 epoch receipts. [Dispatcher output](runs/dispatch.execution.log) · [Dispatcher events](runs/dispatch.events.jsonl)

## 8. Runtime errors

None. The dispatcher recorded zero CUDA OOMs, failed attempts, interrupted attempts, telemetry failures or retries.

## 9. Missing runs

None. Both arms have authenticated completions for all five seeds.

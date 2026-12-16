# Round 5 training implementation

## Receipt contract

The worker accepts the Round 4 arguments plus required `--rho-teacher 0.9995`. Pass the registered `--model` for the chosen arm and `--rho 0.999` for Fast. The R4 identity and trajectory digest conventions apply. The architecture name is in `config.model`. ResLive records its own seeded initialization hash. Fixed1 checks its hash against WD.

- `run_manifest.json` retains identity, runtime, source, config and optimizer group metadata.
- `epoch_NNN.json` contains `rows`, `train`, `resources`, `epoch1_parity`, and `epoch3_parity`. The applicable parity proof appears at E1 and E3 for fixed1. Inapplicable proofs are null. A proof carries `passed`, `reference_path`, `reference_sha256`, `init_hash`, `row_order_hash`, `train_loss`, `model_hashes`, and `validation_scalars`.
- `validation_epochs.csv` and `_SUCCESS.json` use the R4 layout and carry three readouts in Online, Fast, Teacher order. Success records both parity proof keys, null for ResLive.
- `train` carries the R4 counters and costs plus `ema_fast_updates` and `ema_teacher_updates`, each equal to `updates`. `ema_updates` counts the paired update calls and remains equal to `updates`. Forward counters are `embedding`, `natural`, `probe`, `perturbed`, and `teacher`, each with `_rows` and `_forwards` suffixes. Only embedding and natural counters are positive in E1–E3. `covered_rows` is the native zero for fixed1 E1–E3 and equals `exposure_rows` otherwise.
- `train` diagnostics are `train_sup_loss`, `train_vat_loss`, `train_total_loss`, `lambda`, `emb_nd_norm_mean`, `adv_grad_nonzero_frac`, and `mean_abs_adv_diff_d0` through `mean_abs_adv_diff_d2`. VAT-only diagnostics are null in E1–E3. `train_objective` repeats the diagnostics with `loss` equal to `train_total_loss`.
- ResLive per-epoch Online RMS diagnostics in `train` and `train_objective` are `rms_embeds`, `rms_shared_proj`, `rms_domain_gamma_d{0,1,2}`, `rms_domain_gamma_matrix_d{0,1,2}`, `rms_domain_experts_d{0,1,2}`, and `rms_domain_expert_matrix_d{0,1,2}`. These fields are null for fixed1.
- Gate masses appear on each readout row under `gate_shared_sum_d{0,1,2}`, `gate_domain_w_d{0,1,2}`, and `gate_task_w_d{0,1,2}`. These fields are null for fixed1.

## Implementation

- `models.py` implements ResLive, routes the fixed1 logit path through the Round 4 implementation, and implements the HA-VAT objective. It computes the direction with a private generator, restores training mode in `finally`, and uses a separate forked RNG stream for adversarial dropout.
- `worker.py` uses the native Step 2 probability BCE and training loop for fixed1 E1–E3, with a detached embedding diagnostic hook and the dual EMA update adapter. It checks the frozen initialization and writes exact R2-derived E1/E3 receipts. ResLive uses fused clean BCE from E1. Both arms run fused clean and adversarial BCE from E4.
- `examples/train.py` exposes the pinned training worker. `check_training.py` exercises the seed-2022 fixed1 warmup and the active training mechanics of both arms on authenticated Train and Validation arrays.

## Verification

Both model configurations round-tripped through their JSON manifests, and source manifest verification succeeded. The fixed1 and ResLive models contain 1,614,254 and 1,182,730 trainable parameters respectively. Coupled Adam uses one group covering 134 fixed1 or 133 ResLive parameter tensors.

Debug command, with `CUDA_VISIBLE_DEVICES=GPU-2a59fb49-6bef-5320-74ab-ffb24d056908` selecting physical GPU 1.

```bash
PYTHONPATH=/home_new/xzf/scheme1_decoupled_anchor_20261209:/home/xzf/Code/phase0-3 \
  /home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -B \
  -m experiments.m3oe_havat_r5_20261215.check_training --device cuda:0
```

The debug run exited 0. Fixed1 completed 5,880 steps and 6,018,396 Train exposures across its three warmup epochs. At E1 and E3, the candidate exactly matched frozen WD on the initialization hash, order hash, training loss, clean update counters, Online and Fast state hashes, and 102 Validation metrics and counts across the two readouts per epoch.

The active direction checks used the first 1,024 rows of the authenticated E4 order. Fixed1 used its E3 Teacher. ResLive used its Teacher after one clean candidate update. The check reduced Bernoulli KL in FP64 in eval mode at the registered relative scale.

| Arm | Clean | Adversarial | Random | Opposite | Nonzero probe gradient rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| M3_HAVAT_EMA | 0.0068944242 | 0.0804649946 | 0.0069727372 | 0.0269399991 | 1,024 |
| M3_RESLIVE_HAVAT | 0.2450388345 | 0.3060082414 | 0.2447342160 | 0.1820171033 | 1,024 |

Both arms preserved the domain slice bit for bit and restored train mode after the probe success and forced exception. Both preserved the ambient CPU and CUDA RNG states across isolated operations, retained gradient flow through the adversarial embedding, and kept both shadows gradient-free. All 134 fixed1 and 133 ResLive parameter tensors had finite gradients. All 133 ResLive tensors also had nonzero gradients, including the attached gate paths. Both arms matched the two exact EMA updates after Adam on the real 116-row tail batch. ResLive returned finite positive RMS diagnostics and valid routed gate masses for all three Validation readouts.

Both workspaces had clear stop markers before the start. Physical GPU 1 used 3,207/24,576 MiB and drew 280.53/350 W at admission, with host RAM at 29.32%. The only Round 5 GPU debug PID was 861971. Its largest observed NVML residency sample was 976 MiB and its full-run PyTorch reserved peak was 1,042 MiB. The debug run recorded zero Test accesses and zero weight files. Its scope was the seed-2022 debug checks. Formal trajectories and full E4 calibration belong to the reviewed run stage.

The complete receipt is in [check_training.log](check_training.log).

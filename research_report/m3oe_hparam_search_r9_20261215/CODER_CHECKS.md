# Round 9 training check handoff

**PHASE_A_SELECTION_ONLY / VERIFICATION_INCOMPLETE (1/5 seeds)**

The debug harness exercises the production fixed1 models and worker on pinned natural seed-2022 Train and Validation data. [Check program](../../experiments/m3oe_hparam_search_r9_20261215/check_training.py) · [Raw check log](check_training.log)

## CPU checks

- Exit code 0. All 28 initializations matched the pinned state digests and parameter counts of 1,614,254 on KuaiRand and 773,470 on MovieLens. The 50 epoch settings matched the registered lambda, epsilon and ASAM schedules for every arm.
- The 50 small-batch and 50 A00 MovieLens row orders matched their separate historical order digests. All three A00 models matched the native module topology. Each had zero Dropout layers and preserved the MovieLens domain and age slices.
- The first 64 and final 37 rows of each dataset's E4 order exercised PGD2, SYM_HIST, both ASAM radii and ordinary HA-VAT. Independent PGD2 reconstruction matched both probe inputs and the projected displacement exactly. Projection clipped 39 of 64 KuaiRand rows and 14 of 64 MovieLens rows. Probe-mode restoration and private RNG preservation passed.
- The SYM_HIST check matched the supervised, clean-history, adversarial and total losses exactly. ASAM selected 33 upper-weight tensors on each dataset, used the joint displacement formula, passed the second gradients to Adam, and restored the original weights bit for bit. An injected second-clean-pass failure restored the weights and propagated before any Adam or shadow update.
- Train diagnostics matched row-weighted losses and per-domain discrepancies over both tasks. The active checks observed the frozen pre-update Teacher, one Adam step and one update for each of the three EMA shadows.

## CUDA checks

The GPU entry point checks the stop controls, current card memory and power, and host RAM. It pins the admitted GPU by UUID and samples full-process residency through training. Source identities are checked before and after the debug.

- The A00 check exercised a 40,960-row supervised batch. It then selected the frozen E4 order and ran the actual active protocol for all 800,167 rows, with 19 batches of 40,960 and one batch of 21,927. This debug epoch followed one supervised update and used the E4 schedule and global step numbers. It observed 20 Adam steps and 20 updates per EMA, with Fast rho 0.9828205985452511 and Teacher rho 0.9913731318.
- The MovieLens CUDA mechanism checks used natural full and tail batches of 1,024 and 423 rows. Validation on the A00 model used 12 forwards over 100,021 rows to produce the five registered readouts. The Fast and Slow logit average matched exactly.
- The KuaiRand native warmup used the shared path under `PGD2_010`, with 2,006,132 natural rows and 1,960 updates per epoch. At E1 and E3, Online and Fast matched the frozen `S2_M3_WD` initialization, model and order hashes, clean counters, supervised losses of 0.5443708572737043 and 0.5204227254709568, and 51 Validation scalars per readout. The harness also verified the routing through the shared warmup on all 11 KuaiRand arms. The formal Phase A workers must each supply E1 and E3 proofs.
- The KuaiRand CUDA mechanism checks used natural full and tail batches of 1,024 and 116 rows. Validation used 28 forwards over 250,767 rows for all five readouts and matched the Fast and Slow logit average exactly.

Attempt 1 exercised both datasets and exited 1 at the final source comparison because `build_tables.py` changed between snapshots. The six other Round 9 source digests stayed constant. Attempt 2 ran the unchanged harness after the table owner froze the source and exited 0. The source identities matched at startup and completion. Both the CPU check and the final CUDA check recorded zero Test accesses and zero saved weights.

Attempt 2 ran on RTX 3090 `GPU-2a59fb49-6bef-5320-74ab-ffb24d056908` with PyTorch 2.9.0+cu126 and CUDA 12.6. At admission, the card used 17,546 of 24,576 MiB, drew 244.29 of 350 W, and host RAM usage was 66.49%. The peak sampled full-process residency was 2,086 MiB.

## Reproduction

Run from the repository root with the pinned environment. Omit the GPU variable and GPU argument for the CPU check.

```bash
CUDA_VISIBLE_DEVICES=GPU-2a59fb49-6bef-5320-74ab-ffb24d056908 \
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=/home_new/xzf/scheme1_decoupled_anchor_20261209:/home/xzf/Code/phase0-3 \
/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -B \
-m experiments.m3oe_hparam_search_r9_20261215.check_training \
--gpu-uuid GPU-2a59fb49-6bef-5320-74ab-ffb24d056908
```

## Frozen source identities

| Source | SHA-256 |
| --- | --- |
| `build_tables.py` | `9661adac742f07fd349f6663fb8e43e4aa67fc0696a30f5eb60c7b3dfbb082e1` |
| `check_training.py` | `c12e938b3f4d84eebc6dd0645d36c0dd040851e397722e2aa740c536720422ef` |
| `dispatch.py` | `3ef829fde066dc99518659643a34d156c82bd7e92abbda61c4d70b047d4f78e0` |
| `models.py` | `faa31455c9950bc59521fe8a2d3d4471a3d8b66dcc56679255be60b91a789a8e` |
| `provenance.py` | `19a59d1b200bf16d308c24189774427c8920d0079ac11a7d7cc339985dd4bf8e` |
| `worker.py` | `8b8f49421ce6154416274461a375f02fa5573e96ed04a7bcce4f06a2ca93ae67` |
| `examples/train.py` | `f2547be3bacaa18b84dd8ea6965ef78c26b3ea6adc72ce81a753aaaf93061152` |

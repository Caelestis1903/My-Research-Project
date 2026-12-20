# CODER IMPLEMENTATION REPORT · Training and algorithm (§9.1)

## Implementation

- `provenance.py` registers 195 trajectories (85 KR_R5, 85 ML_A00, 25 ML_7R). Every registered configuration has seeds 2022–2026. It authenticates the R10 plan, historical source map and 15 default replay references, and opens only the pinned Train/Validation arrays through R7's read-only loader. The R10 source map has one reviewed change, its post-run table builder. The remaining historical pins agree exactly. Source checks use direct SHA-256 and the frozen Validation selection document.
- `models.py` uses the original R10 fixed1 builders and original R5/R7 routed logits. KR E1–E3 use native probability BCE, and remaining training and evaluation follow the specified dataset-specific kernels. The nine arms implement random, local, teacher-local, HA and pure history directions and the paired student/teacher targets. Probe and adversarial forwards use the registered private streams, preserved teacher and student modes, and isolated adversarial Dropout. A8 aliases the Fast shadow and performs a single EMA update. A5 ML calls the original R7 incumbent direction routine. A5 KR preserves the R5 probe, BCE gradient and perturbation operation order while exposing the raw gradient.
- `worker.py` retains the exact native KR warmup routine, verifies WD E1/E3 parity and checks each KR row-order hash. It accumulates loss and dose statistics on device in the active epoch. Dose records cover all rows and each domain, including tail batches, with fixed relative radius bins. The worker writes atomic per-epoch metric and diagnostic records, checks full-order/update budgets, writes the selected Validation receipt and transfers detached CPU states to the runner through the provided RAM pipe. The readiness signal `allocated.json` is written after the first optimizer and EMA update and CUDA synchronization. Each epoch records actual CUDA allocator, process and host RAM statistics.
- `examples/train.py` exposes the registered worker with explicit profile, arm, seed, absolute input root, model configuration, runner session, GPU UUID and RAM descriptor. The command validates the version-specific interpreter and the explicit JSON configuration. Stop markers are checked before initialization, each epoch and final selection.
- `check_algorithm.py` provides reproducible numerical and source/data/init/order checks. It uses a small fixed Train subset for gradient checks, a synthetic tensor for large-batch perturbation geometry and the registered Validation panel for diagnostic isolation checks.

## Checks

Environment used for implementation checks was the cloned Python 3.13.5, PyTorch 2.9.0+cu126, CUDA 12.6, cuDNN version 91002 and NVIDIA driver 570.144. The three fixed1 parameter counts and initialization digests match the locked profile identities. All fifteen profile/seed pairs and all 750 epoch permutations regenerate the fifteen exact R10 order digests. All fifteen historical A5 Validation references match their canonical freeze entries, receipt hashes, selected epoch logs, metric fields and evaluation kernels. Both cached populations authenticate via R7's whitelist and pins.

The following checks completed on CUDA using all five seeds for each of the three profiles. Each unit check uses only a small number of rows and isolated steps.

| Check | Result |
|---|---|
| A5 native R10 active-step loss, Online/Fast/Teacher state digest, Adam state, and ambient RNG | 15/15 exact |
| Diagnostic-enabled vs diagnostic-free subsequent step, loss/state/optimizer and RNG | 15/15 exact |
| A0–A8 warmup step, Online/Fast state, independent Teacher state and A8 alias | 15/15 exact |
| A0–A8 equal ambient RNG, target/probe mode and isolated Teacher gradients | 15/15 pass |
| Same-graph local/history/HA decomposition, per-task decomposition and BCE/VJP comparisons | max relative residual 3.532e-7, max absolute residual 3.027e-9 |
| All seven directional probe arms A2–A8 and mathematical targets | 15/15 pass |
| Protected embedding slices and radius bound | all unit checks pass |
| Full 40,960-row ML geometry with synthetic zero and clamped gradients | 1 exact zero, 2 below-clamp rows, maximum relative radius 1.0000001192092896 |
| Per-domain/all-row CUDA dose accumulation and disjoint bins | synthetic six-row case passes, count sum exact |
| Python syntax and imports for training files | pass |

All numerical checks concern the implementation. Formal 50-epoch trajectories and Test evaluation are reserved for the supervised RUN stage after independent review.

The complete cross-module source and data preflight passed after all twelve source files were available, followed by the full numerical check. The reconstructed post-aggregation map digest is `a47dbd0b89d8e5d64c9f085e90c01fe7c3395d67edda4c664d8ef63edd9c3196`. Full A5 selected Validation parity and historical Test reuse remain runtime acceptance gates.

## Reviewer handoff

From the new examples directory, the approved numerical check is reproducible with

```bash
cd /home_new/xzf/va_hat_20261220/experiments/va_hat_20261220/examples
PYTHONPATH=/home_new/xzf/scheme1_decoupled_anchor_20261209:/home/xzf/Code/phase0-3:/home_new/xzf/va_hat_20261220 \
  /home_new/xzf/envs/va_hat_20261220/phase0-3-env/bin/python -B \
  -m experiments.va_hat_20261220.check_algorithm --device cuda:0
```

The `--only inputs` and `--only algorithm` modes isolate the lock checks and numerical checks. The module prints raw scalar verification evidence. Training receipts use the schema in §9.1 and the shared selection/diagnostic interfaces. The implementation writes no model state files.

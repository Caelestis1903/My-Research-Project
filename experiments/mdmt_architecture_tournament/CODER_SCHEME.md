# CODER IMPLEMENTATION REPORT

Implemented the three Scheme 1 arms and registered them with the shared worker. The primary and pair-replacement arms differ only in their pair operator. The no-condition arm sends an exact zero conditional vector to the main towers and retains the detached conditional representation for the gate and auxiliary heads.

## Changes

- The model implements schema-ordered 16-dimensional tokens, the Train-standardized MovieLens age token, direct triangular pair contractions, two residual streams, the identity-initialized conditioner, and six independent main and auxiliary heads. The shared worker supplies domain row indices for tensorized head dispatch. Direct API callers may omit them to use fixed-shape masked routing. Training dropout uses a device-local generator with the same schedule across arms. [Model](scheme_1/model.py)
- Both BCE losses average over the same eligible labels. The optimizer partitions all parameters into the five prescribed coupled Adam groups and exposes the no-op post-step hook. Clipping and inference-only EMA follow the shared worker step order. [Loss](scheme_1/losses.py), [optimizer](scheme_1/optimizer.py)
- Diagnostics use the existing forward tensors and return additive per-batch statistics. Gate SD uses sample SD within eligible task-channel groups of at least two rows, weighted by eligible row count. The worker performs epoch reduction and applies the diagnostic thresholds. [Diagnostics](scheme_1/diagnostics.py)
- The configuration records the registered budget, all five seeds, Stage 1 and Stage 2 arms, and split protocols. The CLI uses the shared resolved configuration and worker. [Configuration](scheme_1/config.yaml), [CLI](scheme_1/examples/train.py)

## Checks

The dedicated Python environment ran the Scheme 1 suite with 19 CPU cases passing and one runner-controlled CUDA case skipped. The frozen 1,024-row first batches passed finite forward and backward checks. Parameter counts were 462,204 for KuaiRand and 499,036 for MovieLens. [Tests](scheme_1/tests/test_scheme_1.py)

The suite checked the MovieLens mask, pair order and two-field formulas, conditioner and gate detaches, auxiliary-only and main-only gradients, identity initialization, Adam decay with seeded sentinels, exact matched-arm initialization hashes and dropout schedule, no-condition inputs, gate diagnostic reductions, deterministic CPU outputs, first-step EMA arithmetic, and rejection of invalid input values at the data boundary.

All seven Python sources compiled and the YAML parsed. CLI help loaded from the examples directory. The CLI rejected the Test and checkpoint flags before creating an attempt directory.

## Remaining verification

CUDA determinism, per-arm CUDA first-batch smoke tests, and the 200-step throughput and residency measurements remain scheduled for Stage 0 after independent review.

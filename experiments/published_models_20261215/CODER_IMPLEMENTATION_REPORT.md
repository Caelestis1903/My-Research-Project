# CODER IMPLEMENTATION REPORT

## Shared runner and STEM

- The common entry point dispatches one formal seed per invocation. Seed 2022 trains both published configurations sequentially and retains the higher Validation Macro AUC trajectory, with the published rate winning an exact tie. The frozen JSON records the full five-seed configuration before the promoted run reaches Test. Seeds 2023–2026 use that configuration from independent invocations.
- Routed packed batches preserve natural row IDs, global domains, task columns, and final short batches. Member 0 uses the formal seed and later members use the formal seed plus 100,000 times the route ID. Shuffled models draw one permutation per route and epoch. Evaluation passes labels only to the metric adapter and verifies that each label is scored once.
- The runner reuses the audited EXP068 population and metrics. Preprocessing caches arrays outside the repository so concurrent seeds can reuse them. Every cached role load recomputes the audited ordered fingerprint over features, labels and original row IDs and compares it with the pinned identity before returning arrays. The trainer receives only Train and Validation. The Test scoring adapter opens and verifies held-out cache payloads after the matrix and selected member states have been sealed and verified. For MGOE the seal also binds each graph cache key and Test rechecks the raw graph source hashes.
- Checkpoint selection compares the six-cell AUC mean with `math.fsum`. Each strict improvement retains model, optimizer, seed stream, shuffle stream, step and scheduler information in RAM. A member copies its saved optimizer state on restore so subsequent Adam updates preserve the RAM snapshot. Inference restores the selected member weights from RAM. Output files hold configuration, cost, scalar metrics, source and Test receipts.
- STEM trains one independent two-task model in each domain. The layer retains shared and task-specific embeddings, the intervening experts, a shared gate, and the task gates with detached opposite-task expert outputs. The task towers emit logits and use taskwise mean BCE and the approved categorical embedding regularizer. The scheduler monitors the common Validation metric, with its threshold independent of checkpoint selection.

## Implementation checks

- The CPU fixture suite passed with 16 tests. The MGOE duplicate-point fixtures produced 13 scikit-learn cluster convergence warnings. The suite ran from the repository root using the existing project Python. The shared fixture covers the three routing modes, tail coverage, validation label isolation, exact selection ties, five-seed freeze validation, optimizer and RNG restore, and exact STEM predictions after independently restoring each member.
- Compared a seeded STEM layer exactly with the pinned upstream recurrence. Isolated task BCE backpropagation reached own and shared expert parameters and the opposite expert's gate coefficient. The opposite task embedding slice and expert parameters received zero gradient. Changing the opposite expert output changed predictions. The check also exercised the Adam update and confirmed a trainable OOV embedding.
- Verified the pinned upstream STEM commit and both historical adapter checksums. Verified the frozen EXP068 loader, feature encoder, split identities and metrics match their files at `c8675ae2923c15b6965884b140b5b646690cd95e`.
- Checked the CLI help and config export. The config exporter emits canonical JSON for all four registered models.

```sh
PYTHONDONTWRITEBYTECODE=1 /home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m pytest -q experiments/published_models_20261215/tests experiments/published_models_20261215/MGOE/test_mgoe.py
```

## Shared review corrections

The isolated CPU environment passed all nine shared tests. Before the fixes,
the regression fixtures reproduced acceptance of changed Validation features,
labels and row IDs under the original cache manifest, and mutation of the saved
CPU optimizer state after a resumed step. The fixtures now verify rejection of
each payload change, successful fit loading with the synthetic Test label file
absent, and identical member state after a resumed step and second restore.

```sh
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home_new/xzf/envs/published_models_20261215/phase0-3-env/bin/python -B -m pytest -q -p no:cacheprovider \
  experiments/published_models_20261215/tests/test_shared_stem.py
```

## Open validation

Formal dataset parsing, CUDA execution, full trajectories and the authorized
Test read remain for the reviewed run stage. All implementation checks used
small synthetic data or source fingerprints.

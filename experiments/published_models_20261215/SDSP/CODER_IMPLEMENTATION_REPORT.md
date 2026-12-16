# CODER IMPLEMENTATION REPORT · EXP088 PLE+SDSP

## Changes

- [model.py](model.py) defines one PLE+SDSP member per task. It preserves source initialization order, private and shareable expert order, the second softmax for restricted masks, and detached unsquared prototype reconstruction. The scored mask is a persistent model buffer.
- [native.py](native.py) reproduces the full-width source sampler and extends it with ordered residual batches. It records the original row IDs and caches only the final full batch’s pre-update prototypes for directed distance. Each route has its own sampler, optimizer, reward window, selector and RNG state.
- The shared selector retains the earliest strict six-cell validation maximum. A search decision updates a pending mask after validation. RAM continuation snapshots include the pending mask, native state, optimizer and RNGs. Loading inference weights restores the scored mask.
- [train.py](train.py) uses the shared EXP068 population, evaluation, selection seal, Test gate and receipt schema. It freezes the dataset preset and both seed-2022 candidate curves, promotes the winning fit in RAM, and uses its rate on later seeds. The local entry verifies completed receipt chains under the seed lock and blocks reauthorization if Test authorization exists without a finalized endpoint.
- [presets.json](presets.json) and [UPSTREAM.json](UPSTREAM.json) record the approved settings, pinned author files and paper identity. The shared source receipt covers all SDSP executable files. The fit ledger records the ordered Train row-ID fingerprint, per-domain tail counts, last full-batch prototype and mask provenance, search transitions and component costs.

## Engineering checks

- Nine CPU fixture cases passed in [test_sdsp.py](test_sdsp.py). They cover full-width and partial prototype operators and gradients, supervised Adam updates, distance and membership ties, sampler coverage over two epochs, one-row and absent-domain tails, and the computed MovieLens and KuaiRand quotas from the frozen Train counts.
- A direct check against the pinned author checkout matched initialization, all-active and restricted forward probabilities, and full-width prototypes exactly on the fixed CPU batch. Objective parity passed at floating-point tolerance. Domain sets agreed for every requested count and the full sampler indices agreed across two epochs.
- Scripted AUC and RNG fixtures covered epochs 5, 7 and 9, both exploration and exploitation, action ties, task isolation and constant LR. RAM restore reproduced logits, optimizer state, subsequent batch order and search transitions. The checkpoint selected at the mask-changing decision retained its scored mask through a later exact validation tie.
- A synthetic run passed the unchanged table reader’s full and Test-only seed contracts. It confirmed label-blind scoring, one Test access, promotion of the retained candidate, a verified return on repeated invocation, and a blocked invocation when the finalized endpoint was absent. Fixture directories contained data or receipt files and the seed lock.
- Syntax, source receipts, pinned author hashes, paper hash and model-local configuration printing passed. The shared CPU backend emitted PyTorch’s TF32 configuration deprecation warning.

## Pending

Formal GPU allocation, the two datasets’ formal trajectories and Test endpoints follow independent review. The implementation checks used CPU fixtures and frozen population identities.

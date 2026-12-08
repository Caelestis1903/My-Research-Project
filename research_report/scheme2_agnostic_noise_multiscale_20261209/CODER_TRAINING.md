# CODER IMPLEMENTATION REPORT

## Stage 2.1 training worker

Implemented the three KuaiRand training arms and five-seed worker entry point governed by DESIGN SPECIFICATION SHA-256 `38ddb502192a078653d2bcf7ad2ce2aa4d421caddc31a819a5b69bde4e3abce9`. [Design specification](DESIGN_SPEC.md)

- `config.py` and `examples/train.py` validate the registered arm, model, seed, input root, hyperparameters and explicit CUDA device before training. The worker calls EXP086's clean WD update for M3oE and EXP085's native objective and optimizer update for both HyperGate arms. It preserves the source initialization and PCG64 row order, 1,024-row batches, 116-row tail, and 1,960 updates per epoch. HyperGate evaluates in 512-row batches and M3oE in 40,960-row batches.
- `source.py` verifies the EXP085/086 runtime copies against their archived source-closure hashes. It binds the RecStudio and EXP068/069 sources, the Train/Validation manifest and arrays, and the dedicated EXP068/069 Validation curves. It validates all ten historical KuaiRand runs against their archive commits and completion receipts. The historical EXP085 `ema_equiv` identity, update count and curve remain separate from the registered Slow shadow.
- `readouts.py` updates both in-memory shadows after each real Adam step using the EXP085 operations. Online and Fast preserve the source probabilities. M3oE captures the final Linear outputs and gathers the two task logits by domain. HyperGate uses its adapter logits directly. MS-Param uses equal parameter weights and the online buffers. MS-Logit blends the two logits at .5, with the registered .7 sensitivity readout on M3 WD and HG WD0. The worker checks the live RNG identity after diagnostic and Validation calls.
- `worker.py` calls `audit_anchor` for M3 WD after the final Adam and EMA update at E5, E15 and E30. The call carries both fixed E1 Train batches, ordered row-ID digests, source identity, feature order and live optimizer flags. It records direct epoch-level replay evidence and requires the historical Online and Fast peak epochs to match. Numerical replay requires a recorded runtime difference and all epoch metric differences within `1e-6`.
- Attempts publish `STARTED.json`, `run_manifest.json`, `epoch_NNN.json` and `validation_epochs.csv` as progress becomes available. The terminal receipt is `_SUCCESS.json`, `STOP.json`, or `ERROR.json`. Completion binds the CSV SHA-256 and each readout's independently selected peak. Anchor files are written under `diagnostics/e5`, `e15` and `e30`. The artifacts contain numerical receipts and hashes. `test_access_count` is 0.

## Checks

- The normal worker entry point from `examples/` parsed the frozen arm, model and argument contract. Six new worker-owned Python files compiled.
- `PYTHONDONTWRITEBYTECODE=1 /home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -m experiments.scheme2_agnostic_noise_multiscale_20261209.check_training` passed. It verified the source and frozen input identities, both dedicated Validation archives, the ten historical KuaiRand manifests and 500 epoch receipts, and both backbone families' historical initialization and first ordered row-ID fingerprints for all five seeds.
- Six synthetic rows exercised both source objectives and probabilities, the two logit blends, buffer copying, and the Fast/Slow update operations. A two-update comparison matched online state, Adam state, shadow state and RNG with and without intervening Validation readouts. The check also rejected a modified Validation batch size.

## Pending runtime verification

Formal GPU trajectory replay, live diagnostic execution, and measured GPU costs are Stage 4 work after independent review. This worker implements the registered Stage 2.1 KuaiRand matrix. Stage 2.2 follows its separate freeze and review gate.

# CODER IMPLEMENTATION REPORT · Training

## Implemented

- `experiments.kuairand_diagnosis_20261205.train` runs one of the four approved arms, one seed at a time. B1/B2 use the archived EXP069 objective code and GA31-R3 noise generator. Their model subclass detaches the embedding output immediately before the original view transform while retaining the original clean path.
- A2 uses the byte-identical EXP068 HyperGate adapter and its frozen configuration. The RecStudio loader checks the four upstream files against EXP068 SHA-256 values before using the original loader lifecycle. A1 adds Dropout(.3) after the hidden ReLU of each of the nine fixed1 experts and six towers. A1 and A2 use the EXP068 HyperGate PCG64 row order.
- Shadow parameters start as independent copies of Online. Two PyTorch foreach operations apply the separate multiply and add for each decay, followed by buffer copies. The grouping avoids a separate kernel launch per parameter while retaining the original recurrence.
- The loader opens the six fixed read-only Train/Validation arrays and their feature schema. It checks their digests, population, and schema against the current manifest and EXP069 identity. The evaluator accepts only this Validation scope.
- The worker saves atomic per-epoch JSON receipts and, after all 50 epochs, a flat `validation_epochs.csv` plus `_SUCCESS.json` with its digest. Every row includes full Validation metrics, an estimator state digest, original exposure and perturbation coverage, optimizer steps, time, and row-order digest. The complete CSV and success receipt identify the earliest strict Macro AUC maximum for each readout. The run manifest records the runtime, source lock, full configuration and frozen input hashes. State lives in the worker's memory. On SIGINT or SIGTERM the worker finishes its current epoch and keeps its scalar receipts. An interrupted or failed trajectory restarts from epoch 1 in a fresh attempt directory.

## Checks

- Project Python 3.13.5 compilation and CLI help passed. The CUDA self-check matched all Train/Validation array identities and both archived EXP069 first-batch coverage traces for seeds 2022–2026, including the d2 traces, raw batch/target order digests, keys, generator seeds, noise bytes, and initialization digests.
- Attached and detached branches gave identical clean and perturbed outputs, scalar loss, clean gradients and perturbation gradients after EMBED. The perturbation contribution at EMBED was disconnected in B1/B2. A single update per arm matched the scalar fixed EMA recurrence bit for bit.
- Two small A2 updates with and without both shadows produced identical Online tensors, Adam state, torch RNG state and shuffled rows. Both shadow updates matched the scalar EMA recurrence bit for bit on CUDA. The check confirmed all 15 A1 dropout positions, the shared small-batch protocol and the earliest-tie selector.
- The implementation checks used a few small batches. Formal 50-epoch runs and A2's full archived Online trajectory comparison belong to RUN. Test input, prediction and metric accesses totaled 0.

## Reviewer commands

From the worktree root:

```bash
PYTHON=/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python
"$PYTHON" -m compileall -q experiments/kuairand_diagnosis_20261205
"$PYTHON" -m experiments.kuairand_diagnosis_20261205.check_training --device cuda:0
"$PYTHON" -m experiments.kuairand_diagnosis_20261205.train --help
```

The run interface is `python -m experiments.kuairand_diagnosis_20261205.train --arm ARM --seed SEED --device cuda:0 --output ATTEMPT_DIR`. The four-file RecStudio closure is pinned from the verified local cache at `/home/xzf/.cache/cct_20261130_v3/upstream/recstudio`. Review may proceed. The run stage still needs the independent verdict.

# CODER IMPLEMENTATION REPORT · Direction A Phase 1 training

## Implementation

- D1 groups the entire fixed1 embedding module under zero weight decay and applies the original coupled Adam decay to its complement.
- D2 replaces the three STAR slots with rank-16 residual modulation and adds dropout after the STAR MLP ReLU. A seeded local CPU generator initializes each Kaiming-uniform U while each V starts at zero. The frozen constructor supplies every retained parameter.
- D3 initializes the shared task towers from original towers 0 and 3, adds zero-initialized domain FiLM, and mixes domain experts with weights .5, .25, and .25. The six gates retain their task-major order.
- D4 uses the frozen EXP085 adapter objective and sets both weighted auxiliary losses to zero. D5 uses the same adapter objective and a local forward that bypasses the embedding and biasing gates while preserving the 544-dimensional expert input, zero added expert bias, dynamic fusion and both original auxiliary losses. The registered gate combinations are enforced in model construction. [Model implementation](../../experiments/direction_a_phase1_20261208/models.py)
- The worker verifies the locked Train/Validation data and source closure, authenticates the corresponding historical run through the reference manifest, and checks the Train order hash every epoch. It reuses EXP085 batching, objectives, Adam update, Fast EMA and readout scoring with the EXP085/086 batch sizes and budgets. The run manifest, per-epoch JSON, CSV and completion receipt record identity, source and state digests, budgets, losses and timing. Per-epoch JSON includes resource peaks and diagnostics for both readouts. Epoch 1 JSON appears after both validations finish. [Worker](../../experiments/direction_a_phase1_20261208/worker.py) · [CLI](../../experiments/direction_a_phase1_20261208/examples/train.py)
- The embedding diagnostic computes Train token groups within fields, records OOV counts separately, and reports embedding and STAR norms directly from parameter values. Gate diagnostics accumulate float64 domain moments within the frozen evaluation loop. Existing metric computation receives the same predictions. [Diagnostics](../../experiments/direction_a_phase1_20261208/diagnostics.py)

## Checks

The versioned Phase 1 environment passed syntax and whitespace checks for the five training files. CLI help rendered and the worker rejected an unregistered HyperGate validation batch size of 4,096. The following CPU check uses the real frozen input loader and a fixed 57-row Train batch covering both labels for each task in all three domains. [CPU check](../../experiments/direction_a_phase1_20261208/check_training.py)

```sh
cd /home_new/xzf/kuairand_diagnosis_20261205
/home_new/xzf/envs/direction_a_phase1_20261208/phase0-3-env/bin/python -B -m experiments.direction_a_phase1_20261208.check_training
```

```text
Frozen inputs verified. CPU Train batch has 57 rows across all three domains
D1_M3_NO_EMB_WD historical initialization matches all five seeds
D4_HG_NO_AUX historical initialization matches all five seeds
D1 optimizer groups and absent token match protocol (user_active_degree, ID 0)
D2 preserved state, RNG, shared STAR equivalence, parameter count and V gradients passed
D3 preserved state, FiLM identity, expert mix, task-major gates and shared tower gradients passed
D4 logits, loss difference, fixed anchors and augmentation gradients passed
D5 whitelist, retained initialization, bypasses, expert inputs, fusion and auxiliary gradients passed
Diagnostics passed group counts, prediction parity, gate coverage and component moments
CPU checks passed with test_access_count=0
```

The CPU check verified a finite loss, backward, Adam step and exact Fast EMA arithmetic in each arm. D2 and D3 had 829,358 and 1,597,226 trainable parameters. The Train-absent embedding row used for the D1 check is the OOV row for the `user_active_degree` field.

## Review status

All prescribed training-side CPU checks passed. Independent review and formal CUDA execution remain pending. Test access count was zero.

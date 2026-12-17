# Round 9 training implementation

**PHASE_A_SELECTION_ONLY / VERIFICATION_INCOMPLETE (1/5 seeds)**

The worker and CLI implement the shared training and Validation path for the 11 KuaiRand and 17 MovieLens recipes at seed 2022. The CLI verifies overrides against `provenance.arm_config`. The worker advances one private CPU order generator across A00 epochs and authenticates each epoch order against its profile's reference. [worker.py](../../experiments/m3oe_hparam_search_r9_20261215/worker.py) · [examples/train.py](../../experiments/m3oe_hparam_search_r9_20261215/examples/train.py)

KuaiRand E1–E3 call native Step 2 supervised training and use native Online and Fast probabilities for Validation. E1 and E3 check model hashes, initialization, order, training loss, Validation scalars and clean counters against the pinned WD receipts. MovieLens and active KuaiRand use the logits path. Each batch takes one coupled Adam step and updates three independent EMA shadows. Validation uses four model evaluations for five readouts.

Receipts retain row-weighted supervised, adversarial, total and ASAM losses, clean teacher BCE for active SYM, per-domain adversarial discrepancy across both tasks, norms and schedule values. Active PGD2 contributes two probes per update. Active ASAM contributes two student passes and outer backwards per update. Run and epoch JSON receipts and Validation CSV rows carry the phase metadata. The worker persists scalar metrics and hashes and reads authenticated Train and Validation inputs.

## Verification

Both Python entry points compile in the pinned environment. The CLI help loads successfully and lists seed 2022 and the registered arm union. CPU smoke checks using frozen Train and Validation inputs covered all 28 configurations, including initialization hashes, method budgets, one Adam step and one update per shadow, active SYM loss decomposition, native A00 dropout topology and two consecutive A00 orders. Forward hooks verified four model evaluations for five Validation readouts on native KuaiRand, small-batch MovieLens and A00 MovieLens. An in-memory check of both completion paths verified receipt labels, A00 generator forwarding and earliest-epoch tie handling. Exact archived E1/E3 KuaiRand parity requires the CUDA debug and formal run receipts.

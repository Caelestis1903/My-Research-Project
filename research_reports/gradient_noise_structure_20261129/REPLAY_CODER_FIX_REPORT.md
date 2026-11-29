# CODER IMPLEMENTATION REPORT — RV-GNSA replay fixes

**Status `READY_FOR_INDEPENDENT_REVIEW`.** The patch addresses all three findings in the initial review. [Initial review](REPLAY_IMPLEMENTATION_REVIEW.md) · [Original implementation report](REPLAY_CODER_IMPLEMENTATION_REPORT.md)

| Identity | SHA-256 |
| --- | --- |
| Frozen design | `530b276dffab632f02f010750a6c464dcdbf26d29d8d305fc2f318d168c1648d` |
| Fixed implementation | `13fd098d60412852c56587711fd2897f211299f02a92284239bd16b3c5535d90` |

The implementation digest uses the replay manifest convention. It hashes the sorted compact JSON mapping all six Python filenames in the package to their byte SHA-256 hashes. [Frozen design](REPLAY_DESIGN_SPECIFICATION.md) · [Manifest code](../../experiments/gradient_noise_structure_20261129/replay.py#L244)

## Corrections and regression coverage

1. **S2 reference resolution.** The shared criterion requires agreement between the IID2 reference halves before it returns `REJECTED` or `SUFFICIENT`. A failed split yields `UNRESOLVED` for both the Gaussian tiers and higher-control confirmations. The regression uses reference-half RMS values of 1 and 2 and a candidate RMS of 4. The simultaneous lower bound exceeds the tolerance and the failed split keeps the decision unresolved. [Criterion](../../experiments/gradient_noise_structure_20261129/rv_stats.py#L311) · [Regression](../../experiments/gradient_noise_structure_20261129/test_replay.py#L205)
2. **S1 discrepancy across looks.** Each fit look records whether any look at the anchor found a bounded, zero-excluding interval. A pending direct-source investigation keeps a later otherwise-passing look at `S1_UNRESOLVED`. The initial S2 entry and S2 fit extensions use this same status gate. In the regression, the K=64 loss interval excludes zero and the K=128 interval is `[0, 0]`. The callback reports `requires_h5_audit` and leaves S2 at `S2_GATED_S1`. [Fit gate](../../experiments/gradient_noise_structure_20261129/diagnostics.py#L193) · [Regression](../../experiments/gradient_noise_structure_20261129/test_replay.py#L218)
3. **Restart anchor reuse.** The Adam schema records `betas` as a list, matching the JSON receipt. Reuse still compares every registered identity field and verifies the report's state binding. The regression takes one source-configured Adam step, writes a matching parent receipt, and verifies reuse and a cache miss after an Adam moment changes. [Adam schema](../../experiments/gradient_noise_structure_20261129/replay.py#L107) · [Reuse comparison](../../experiments/gradient_noise_structure_20261129/replay.py#L205) · [Regression](../../experiments/gradient_noise_structure_20261129/test_replay.py#L258)

## Checks and remaining gates

- The three focused regressions reproduced the initial failures before the production patch. The complete focused CPU suite then passed all 11 tests. PyTorch emitted the inherited TF32 API deprecation warning.
- All six Python files compiled in memory and the replay CLI help parsed. The worker's digest matched an independent SHA-256 computation. The frozen design, initial review, historical source adapter and higher-control source retained their previous byte hashes.
- Independent review of the fixed digest and the supervised natural-batch CUDA smoke on both datasets remain pending before formal replay.

```bash
conda run --no-capture-output -n phase0-3-env python -B -m pytest -q -p no:cacheprovider \
  experiments/gradient_noise_structure_20261129
```

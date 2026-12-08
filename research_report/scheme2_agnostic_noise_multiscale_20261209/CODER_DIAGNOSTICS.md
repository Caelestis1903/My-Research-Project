# Coder implementation report

## Scope

Implemented S1 and S2 for the five M3 WD seeds at E5, E15, and E30 under DESIGN SPECIFICATION SHA-256 `38ddb502192a078653d2bcf7ad2ce2aa4d421caddc31a819a5b69bde4e3abce9`. [Design specification](DESIGN_SPEC.md)

- The anchor adapter uses the frozen EXP069 single-domain objective, differentiable embedding view, locked Train dropout, and independent keyed Monte Carlo streams. It checks both zero-noise and zero-mix paths and verifies zero non-target view loss and gradient. The receipt hashes the live model, Adam, EMA, RNG, gradients, and modes before and after the audit. [diagnostics.py](../../experiments/scheme2_agnostic_noise_multiscale_20261209/diagnostics.py)
- S1 accumulates FP64 mean, raw second moments, and unbiased centered variance for the full gradient and both d0 task contributions. The 16-block jackknife uses the registered K and precision thresholds. Correlations use fit-positive, SHA-ranked coordinates on the independent TRUE and matched Gaussian draws. The S1 Gaussian comparison reports every group. S2 uses its shared-embedding coordinates for DIAG and normalizes ISO over the registered shared tables.
- One scratch model and native Adam pair serve all actions. Each TRUE draw computes its gradient at the restored anchor. Each action applies one Adam step from the original state. V-EXACT computes the bias-corrected denominator with D on its positive support and preserves native moments and counters. [preconditioner.py](../../experiments/scheme2_agnostic_noise_multiscale_20261209/preconditioner.py)
- S2 records each action on full Validation and each six-cell function response on the fixed second Train batch. The action means are under `s2.json.actions`. Interleaved draw blocks supply Monte Carlo intervals. Anchor JSON files contain only scalar summaries and draw records. The supplied emitter publishes them atomically.

## Checks

- Python syntax checks passed for both implementation modules.
- Three CPU checks passed in `phase0-3-env`. They cover coupled WD, unequal Adam clocks, explicit zero and absent gradients, lazy state, the corrected denominator and exact zero-D restoration, FP64 moments with mean bias and zero variance, and synthetic S1/S2 integration with fixed anchor identity and stop handling. The integration check substitutes a 16-draw look and a scalar Validation stub. [test_diagnostics.py](../../experiments/scheme2_agnostic_noise_multiscale_20261209/test_diagnostics.py)
- The runtime EXP069 objective, view and key derivation files matched their frozen hashes in the isolated workspace.

## Review and runtime verification

The reviewer can trace aggregation through `receipt.json`, `s1.json`, and `s2.json`. Full Validation throughput, CUDA Adam execution, peak residency, and S1 precision at the fifteen live anchors remain to be measured in the approved run.

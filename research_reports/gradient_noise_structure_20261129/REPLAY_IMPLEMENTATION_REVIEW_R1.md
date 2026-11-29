# RV-GNSA replay implementation review R1

## 1. Verdict

**PASS WITH FIXES.** All three findings from the first review are closed. Implementation SHA-256 `13fd098d60412852c56587711fd2897f211299f02a92284239bd16b3c5535d90` is released for supervised Train-only CUDA smoke on MovieLens and KuaiRand. Formal replay requires both smoke checks to pass. [Initial review](REPLAY_IMPLEMENTATION_REVIEW.md) · [Coder fix report](REPLAY_CODER_FIX_REPORT.md)

I independently recomputed the digest over the six Python files using the manifest convention. The design file matched its frozen SHA-256 `530b276dffab632f02f010750a6c464dcdbf26d29d8d305fc2f318d168c1648d`. [Design](REPLAY_DESIGN_SPECIFICATION.md) · [Worker manifest](../../experiments/gradient_noise_structure_20261129/replay.py#L244)

## 2. Requirement verification

| Requirement | Verification |
| --- | --- |
| Canonical source, Train inputs and baseline preservation | The fixed-source CPU suite reverified the 79-file source packet, formal receipts, authenticated read-only Train arrays, the canonical setup and shuffled row digests, and eval/restore invariance. The worker makes the source training call and keeps the shadow path outside the online Adam, EMA and loader clocks. The prior review records the full archive and two-dataset CPU fixture checks. [Source adapter](../../experiments/gradient_noise_structure_20261129/source.py#L144) · [Replay worker](../../experiments/gradient_noise_structure_20261129/replay.py#L224) |
| Anchor eligibility and optimizer schema | The CPU checks exercised clock and numerical gates, exact and accepted non-bitwise identities, and selected receipts. The optimizer schema still verifies named parameter order, effective Adam options, lazy state, tensor shape, dtype, device and per-parameter step. E10/E50 callbacks run after the final natural-tail update. [Schema](../../experiments/gradient_noise_structure_20261129/replay.py#L107) · [Anchor callback](../../experiments/gradient_noise_structure_20261129/replay.py#L345) |
| Source loss, gradient routing and S1 | The fixed-source CPU suite exercised exact all-zero CLEAN routing, target-task additivity and a smooth finite-difference direction with the source detached probe and gate inputs. The S1 calculations retain the same fit draws, precision tests and bounds. A bounded zero exclusion now persists across looks and blocks S2. [Gradient path](../../experiments/gradient_noise_structure_20261129/diagnostics.py#L89) · [Fit gate](../../experiments/gradient_noise_structure_20261129/diagnostics.py#L173) |
| Shadow Adam and Train readout | The CPU suite rechecked real PyTorch Adam with active, explicit-zero, absent and naturally lazy gradients under source flags and coupled weight decay. The callback checks existing gradients, modes and live model, EMA, optimizer, RNG and loader hashes. The prior review records six-cell readout coverage, loss and mask semantics, and independent RNG streams. [Shadow step](../../experiments/gradient_noise_structure_20261129/diagnostics.py#L107) · [Callback isolation](../../experiments/gradient_noise_structure_20261129/diagnostics.py#L455) |
| S2 matching, uncertainty and conditional tiers | The registered tolerance ratios, whole-block bootstrap and reference split remain the inputs to the decision. The Gaussian tiers and L4/L5 confirmation call the same corrected criterion. A failed split cannot resolve the current comparison. At an unresolved Gaussian tier the worker extends precision through the registered looks and withholds escalation if the tier remains unresolved. Independent probes verified resolved equivalence, resolved rejection and unresolved split disagreement. [S2 criterion](../../experiments/gradient_noise_structure_20261129/rv_stats.py#L311) · [Gaussian decisions](../../experiments/gradient_noise_structure_20261129/diagnostics.py#L392) · [Higher confirmation](../../experiments/gradient_noise_structure_20261129/higher.py#L155) |
| Records, restart and stop controls | JSON-normalized Adam betas round-trip, and reuse still checks the full identity and numerical receipt state binding. Adam-state changes produce a cache miss. Both workspaces' current stop controls were clear at review time. The historical Cycle05 stop remains recorded under its own scope. [Reuse checks](../../experiments/gradient_noise_structure_20261129/replay.py#L205) · [Stop controls](../../experiments/gradient_noise_structure_20261129/replay.py#L48) |

## 3. Bugs and deviations

| Prior finding | Closure |
| --- | --- |
| **MAJOR** — S2 rejection bypassed reference resolution | The shared criterion requires `split_pass` for both resolved outcomes. My independent probe used reference-half RMS values 1 and 2 and candidate RMS 3. The global RMS ratio had a simultaneous lower bound of 8.974, and the failed split yielded `UNRESOLVED`. Matched reference halves produced `SUFFICIENT` for an equal candidate and `REJECTED` for a discrepant candidate. |
| **MAJOR** — A later S1 look could reopen S2 after a bounded zero exclusion | The callback regression reproduced the original loss-gap case. My independent gradient-only probe used a positive residual for the first 64 draws and the opposite residual for the next 64. The K=64 gradient ball excluded zero, and the otherwise passing K=128 look remained `S1_UNRESOLVED` with `requires_h5_audit` set. A separate probe started from `S1_PASS` and observed `S2_S1_EXTENSION_GATED` when the extension found a bounded exclusion, before new reference draws. |
| **MINOR** — JSON conversion prevented matching restart reuse | I stepped source-configured Adam for each dataset and round-tripped the manifest, identity and diagnostic receipts. The matching anchor was reused. Changing one Adam second moment caused a miss in both cases. |

All three findings are closed. The release review identified no new issues.

## 4. Corrections made

The coder added the split-reference decision gate, the per-anchor S1 discrepancy flag and JSON-compatible Adam beta serialization. The review independently exercised all three corrections.

## 5. Remaining runtime checks

The focused project CPU suite passed all 11 tests. PyTorch emitted the inherited TF32 API deprecation warning. The CUDA smoke must verify each dataset's full-size canonical first step, Train callback, shadow allocation and measured full-process residency. Formal replay measures the E10/E50 fingerprints.

## 6. Dispatch disposition

The supervised runner may start the two mandatory Train-only smoke checks on the released digest, under the registered current-use and measured physical-capacity controls. Launch the formal roster after both smoke checks pass. Test remains sealed.

# Round 9 model implementation

**PHASE_A_SELECTION_ONLY / VERIFICATION_INCOMPLETE (1/5 seeds)**

[models.py](../../experiments/m3oe_hparam_search_r9_20261215/models.py) implements the fixed1 construction and batch objectives for the 28 registered seed-2022 configurations. Small-batch construction uses the R7 fixed1 paths. A00 calls native `views.make_model` and supplies `non_domain_width = 96` for the shared logits and perturbation helpers. The worker retains the native KuaiRand E1–E3 probability BCE path and owns the single Adam step and three EMA updates.

- Schedules read the canonical arm recipe. The private VAT direction and adversarial dropout keys match the R5 KuaiRand and R7 MovieLens incumbent namespaces. The three A00 arms share the MovieLens namespace.
- HA-VAT probes detached embeddings in eval mode against the detached pre-update Teacher target. The adversarial training pass retains gradients through the live embedding and preserves the domain slice and MovieLens age.
- PGD2 starts at the sampled displacement, adds two sequential normalized increments, and projects onto the per-row L2 ball. The existing gradient coverage diagnostic uses the final probe gradient.
- SYM_HIST computes the clean Teacher BCE from the logits already used for supervised BCE and exposes the unscaled value through `BatchTerms.clean_hist`.
- ASAM reuses the detached perturbation and Teacher target, applies the R8 second-clean dropout stream, and replays the adversarial dropout stream. A device-side copy restores the saved original tensors in `finally` and leaves the second-pass gradients in place for Adam.

## CPU verification

The pinned interpreter parsed the source and checked all 28 schedules through epoch 50. Fixed1 initialization, dropout topology, embedding width, native and reconstructed logits, and the 33-tensor ASAM filter matched on two KuaiRand configurations and six MovieLens configurations, including all three A00 radii.

Backward-only checks on 16 Train rows per dataset verified the incumbent VAT keys, PGD2 probe count and projection radius, SYM_HIST loss arithmetic, and ASAM perturbation reuse, second-pass gradients and bitwise restoration. The ASAM restoration check also covered an injected second-pass fault. CUDA parity and trajectory execution belong to the separate verification stages.

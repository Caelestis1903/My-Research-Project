# MGOE review

## 1. Verdict

**PASS.** The MGOE implementation meets the approved design for both datasets. Formal execution remains subject to the shared runner review and frozen Test gate.

## 2. Requirement verification

| Requirement | Evidence |
| --- | --- |
| Source fidelity | Verified the checkout at `5766bc4ccd34e7ffe191bc8cb1b2d50ce6d5ca28` against the implementation and paper. The two-task adaptation retains the macro graph, expert interaction, Dice towers, cascade and frequency calibration. The documented attention-axis and parameter-registration corrections implement the approved design. |
| Identity and population | MovieLens keys come from the original CSV. The full KuaiRand P3 replay matched all 36 projection fields in order for 2,006,132 Train and 250,767 Validation rows. Both datasets matched frozen source and Train/Validation row fingerprints, Train label hashes and Train domain populations. |
| Graph scope and math | Each member builds from its domain's Train rows. Timestamp ties share a preceding snapshot, and Validation uses the complete Train snapshot. Sparse per-task unions, weighted Gram-row clustering, cluster alignment, first- and second-hop weights, event-multiplicity histories and correction counts match the specification. The implicit Gram path preserves the squared distance and weighted centroid formulas. |
| Predictions and gradients | The three macro experts and the fusion layer preserve the upstream source-slot ordering and use the approved masks and gates. Opposite-task expert values contribute through their detached path. Q/K/V and the cascade receive gradients and update. The logits represent the calibrated probabilities used by both the summed BCE and the evaluator. Explicit L2 and Adam weight decay match the design. |
| Routing, selection and restore | `mtl` builds three two-task members. The CPU check covered shuffled 1,024-row batches and singleton tails for all three members, along with label-free evaluation. The shared path assembles six cells at each synchronized Validation point and takes the earliest strict Macro AUC maximum. The two LR candidates, five seeds and graph source identity feed the freeze gate. RAM restore reproduced fixture predictions. |
| Entry point and records | `../MGOE/run.py --print-config` works from `examples/`. The runner records model and graph identities, graph coverage, per-route cost and selected states. MGOE resides in its own directory and uses the existing EXP068 protocol. |

## 3. Findings

**MINOR.** `process_peak_rss_bytes` is a process-lifetime high-water mark. When graphs build sequentially, a later domain's receipt can inherit an earlier peak. It gives an upper bound for individual graph builds and a process-level total for the serial preflight.

## 4. Corrections

This review added this report. The implementation passed as inspected.

## 5. Verification and remaining risks

Five focused CPU tests passed. The additional routed CPU check took 0.19–0.21 seconds per full fixture batch for forward and backward on one thread. The uncached MovieLens Train graphs took 27.8 seconds in total, with peak process RSS of 0.88 GiB. The uncached KuaiRand key build took 130.5 seconds, followed by 31.3 seconds for all three Train graphs. Peak process RSS across KuaiRand preprocessing was 1.42 GiB.

The review exercised Train and Validation preprocessing and fixture updates. Formal throughput, accelerator memory and held-out identity verification belong to the run stage.

## 6. Run clearance

MGOE is ready for formal execution once the shared runner passes review. Use the frozen batch, routing and selection settings on both datasets.

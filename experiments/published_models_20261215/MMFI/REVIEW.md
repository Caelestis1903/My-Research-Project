# MMFI review report

## Verdict

**PASS** for the model and its adapter. The formal run is ready after the shared runner clears review and accelerator capacity is checked at the configured batch size.

## Requirement verification

- The adapter builds one three-domain, two-task model. MovieLens contributes seven fields and 21 pairs. KuaiRand contributes 33 fields and 528 pairs. Both use the EXP068 feature values and train vocabularies. The domain indicator supplies scenario conditioning and routing. Each natural training row contributes both labels.
- The pairwise and first-order streams have independent embeddings, affine bottoms, and shared and local experts. Pair order, pair scales, row-conditioned gates reused by both streams, and cell bias matched the pinned implementation. The model evaluates all six branches before training-time row selection and uses frozen BatchNorm in routed evaluation. A singleton uses running statistics with affine gradients intact. [Pinned implementation](https://github.com/EnnengYang/MMFI/tree/1bfaf547b032132bea8a6f270e2260ef1954b62b)
- A mixed-domain fixture directly compared the pinned model in both sparsity modes. Probabilities, mean BCE, all mapped active gradients, and 54 BatchNorm buffers per mode agreed. The three CPU tests also verified exact hard-mask zeros, both softmax axes, an Adam update, OOV input, singleton handling, state restoration, and cell mask totals.
- The shared integration uses native shuffled batches of 2048, Adam with coupled weight decay `1e-6`, LRs `1e-3` and `3e-4`, and a 25-epoch cap with minimum four and patience five. The selector keeps the earliest six-cell Macro AUC maximum and its mask counts. MovieLens and KuaiRand use 391 and 980 steps per epoch. Both LR candidates and the four subsequent seeds allow at most 58,650 and 147,000 optimizer steps, respectively.

## Findings and corrections

Model-specific implementation deviations and corrections were both absent.

## Remaining limits

At 2,048 rows on two CPU threads, a synthetic forward/backward took 0.33 s for MovieLens and 8.53 s for KuaiRand. The process peaked at 544 MiB and 2,023 MiB, respectively. Each active parameter had finite gradients. These fixtures establish configured-batch execution on CPU. GPU residency and timing are run-stage measurements. The paper audit covers the abstract and public preview. Layer, objective, and optimizer verification used the pinned code because the ACM full text was inaccessible. [Public preview](https://paperity.org/p/376886300/multi-scenario-and-multi-task-aware-feature-interaction-for-recommendation-system)

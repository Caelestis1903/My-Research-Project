# CODER IMPLEMENTATION REPORT

## Scheme 2 backend

Implemented the primary ensemble, single-wide control, and uniform-router ablation through the shared worker API. Each predictor has six registered towers. Dispatch visits nonempty eligible towers in task-major order, and the MovieLens `d0t1` tower stays inactive.

The backend uses disjoint packed categorical tables, a final MovieLens age token standardized with the common loader statistics and the shared age denominator convention, and one model-local dropout generator. Ordinary steps use the prescribed SHA-256 row assignment and one packed index transfer for stable CPU groups. Step 4 starts the four-step joint cycle. Primary and uniform arms initialize identical member parameters and consume dropout in the same order.

The joint loss provides separate member, representation, router BCE, and semantic supervision terms. The optimizer applies coupled Adam decay to categorical tables, age slopes, and linear matrices. The backend supplies private-member gradient norms to the worker for clipping. Validation diagnostics reuse the same forward logits and weights for member metrics, centered-logit cosines, router weights, and entropy. The online parameter diagnostic takes private/shared table norms once per epoch.

| Dataset | Primary dense | Wide dense | Uniform dense | Vocabulary per arm |
|---|---:|---:|---:|---:|
| KuaiRand | 550,069 | 556,742 | 530,514 | 89,504 |
| MovieLens | 297,205 | 300,854 | 290,962 | 393,984 |

## Checks

- Parsed all eight Scheme 2 Python files using the isolated Scheme 2 interpreter. The CLI help registered all three arms, seeds 2022–2026, and fixed options `--member-count 3` and `--joint-period 4`.
- Passed all 19 CPU contract checks with `-B -m pytest -p no:cacheprovider`. Coverage includes architecture and parameter counts, masked joint loss and independent gradient paths, stable assignments and subset dispatch, inactive branch preservation with primed Adam, decay and OOV behavior, reference EMA arithmetic, evaluation RNG preservation, and scalar diagnostics.
- The frozen KuaiRand holdout and MovieLens official paths each passed first-batch ordinary and joint forward/backward checks. The real batch checks exercised the common loader and batch context without an optimizer update.

## Reviewer handoff

Shared clipping, worker, and routing checks are covered by their implementation handoffs. Stage 0 CUDA smoke and the 200-step benchmarks follow independent source review.

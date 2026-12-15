# CODER IMPLEMENTATION REPORT · MMFI

## Implementation

- `model.py` implements the native three-domain, two-task model. It keeps independent embeddings for the pair and first-order streams, strict-upper-triangle pair products with learned scalars, row-domain task conditioning, a gate shared by both streams within each branch, the cell bias and task towers. The MovieLens adapter adds one dense age token. KuaiRand uses its 33 categorical fields and all 528 pairs.
- Every training branch computes its normalized masks and token weights over the full minibatch. The training singleton uses running statistics with trainable BatchNorm affine terms. Evaluation uses frozen statistics, computes only each branch's selected rows, and reports exact mask-zero and total counts by cell.
- Shared experts are projected once per stream. Affine expert parameters are packed within each group, the gate uses separate token and context projections, and the weighted sums avoid expanding the row context or concatenating all experts per branch. These changes preserve the source affine maps and normalization axes.
- `__init__.py` records the source and defaults, including batch 2048, a 25-epoch cap, minimum four epochs, patience five, and LRs `1e-3` and `3e-4`. The hard model is the formal configuration. The soft option retains source softmax normalization. `examples/train.py` selects MMFI through the shared FP32 runner. [Paper](https://doi.org/10.1145/3651312) · [Pinned code](https://github.com/EnnengYang/MMFI/tree/1bfaf547b032132bea8a6f270e2260ef1954b62b)

## Checks completed

- Python byte-compilation and `python train.py --help` from `examples/` passed. `python -m pytest -q experiments/published_models_20261215/tests/test_mmfi.py` passed three CPU tests. They cover both schemas, all 528 KuaiRand pairs in forward and backward, literal source recurrence comparisons, both sparsity modes, full-batch BatchNorm updates, active gradients and Adam steps, OOV ID zero, singleton BatchNorm behavior, cell mask counts and model-state restoration.
- A separate fixed-weight CPU fixture loaded the pinned upstream `MMFIModel`. Its two numeric slots represented an affine-encoded categorical fixture field and dense age, so its field sequence matched the local fixture. Hard and soft modes matched upstream probabilities, mapped active parameter gradients and BatchNorm buffers.
- A 12-row synthetic fixture through the shared runner verified one-member label coverage, six-cell assembly and mask totals, earliest selection on an exact tie, and RAM restoration of model and optimizer state.

## Review scope

KuaiRand's 528-pair shape passed the small CPU forward/backward check. Peak accelerator memory and timing at the configured batch size of 2048 remain run-stage measurements.

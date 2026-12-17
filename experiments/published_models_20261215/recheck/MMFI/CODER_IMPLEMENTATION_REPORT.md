# CODER IMPLEMENTATION REPORT — MMFI

## Changes

- The adapter builds the complete historical hard MMFI model before configuring the candidate. The soft candidate removes the six learned pair reductions and uses the existing temperature-1 softmax. The construction preserves the initialization stream and all retained tensors. Each soft model has `6P` fewer parameters.
- The dropout candidates add `Dropout(0.2)` after each of the three hidden ReLUs in each task tower. The original layer names, ordering of trainable parameters, routing, loss and BN behavior carry through the adapter. The model reports the effective readout, dropout, field count and pair count. [Adapter](model.py)
- Pair and field weighting follow the pinned public MMFI forward. The hidden dropout placement follows the public MLP layer order. [Public model](https://github.com/EnnengYang/MMFI/blob/1bfaf547b032132bea8a6f270e2260ef1954b62b/models/mmfi.py) · [Public MLP](https://github.com/EnnengYang/MMFI/blob/1bfaf547b032132bea8a6f270e2260ef1954b62b/models/layers.py)

## Checks

- Two CPU engineering tests passed on fixtures with 21 and 528 pair tokens. They checked hard/soft weights and direct score gradients against hand-computed formulas, field and soft pair normalization, hard reference logits and BCE, candidate initialization and RNG state, active parameter differences and dropout placement. All three tested configurations received finite nonzero gradients on the sampled embeddings, pair score projections and tower weights. The checks also covered an Adam step, restored model and BN state, deterministic evaluation across RNG changes and batch grouping, a singleton tail, real-domain counts and agreement with all-cell-then-route evaluation. [CPU checks](test_model.py)
- The shared resolver returned the three approved candidates for both datasets in specification order with the expected readout, dropout, batch size and learning rate. The source receipts cover the original model and the recheck adapter. [Candidate matrix](../configs.json) · [Resolver](../run.py)

## Verification scope

The CPU checks passed via the module entry point in the December 15 `phase0-3-env` and via standard `python -m pytest` collection in the December 17 recheck environment. Formal CUDA execution, validation selection and Test access are outside these implementation checks.

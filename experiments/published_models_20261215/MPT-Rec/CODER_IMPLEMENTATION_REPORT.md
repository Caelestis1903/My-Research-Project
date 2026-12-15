# CODER IMPLEMENTATION REPORT · MPT-Rec

## Implementation

- `model.py` implements the two-task source model for one domain per member. It retains the shared and prompted task-specific experts, `[specific, shared]` gates, reused task towers, latent-task classifier, gradient reversal, and both L2 terms. The schema encodes dense values before categorical embeddings and routes the domain outside the encoder.
- The classifier uses independent seeded latent assignments keyed by source row ID. Every second epoch recomputes assignments by per-task fused BCE on the whole training route. The callback verifies exact row coverage before updating the persistent latent buffer. It reports latent counts and, on reassignment epochs, changed rows, examples and elapsed time.
- `__init__.py` registers routing, the pinned source, Byte-Rec architecture and optimizer settings, batch 4000 in stable order, the 10-epoch cap, minimum five epochs, patience three and LRs `1e-4` and `1e-3`. `examples/train.py` selects MPT-Rec through the shared CLI. [Paper](https://doi.org/10.1145/3736403) · [Pinned code](https://github.com/BAI-LAB/MPT-Rec/tree/77f7a1c27fea88dd2f9980ee1144057eb85dcf57)

## Checks completed

- Python byte-compilation of the model and entry point passed.
- `python -m pytest -q experiments/published_models_20261215/tests/test_mpt_rec.py` passed both CPU tests. They cover fused and shared logits, all loss terms, reversal of the shared gradient alone, fused-path Adam updates, OOV ID zero, singleton shape, reassignment ordering and ties, duplicate-row rejection, and state restoration.
- A separate CPU fixture imported the pinned upstream `MPTRec` directly. With matched seeds and a fixed mixed-feature batch, the port matched the upstream fused and shared probabilities, classifier and L2 terms, total objective and active parameter gradients.
- `python train.py --help` passed from `examples/`. A 12-row synthetic fixture through the shared runner verified three independent members and optimizers, label coverage, reassignment and GRL logging, six-cell assembly, earliest selection on an exact tie, and RAM restoration of model and optimizer state.

## Review scope

The implementation checks used miniature CPU fixtures. Formal-batch accelerator timing and memory remain run-stage measurements.

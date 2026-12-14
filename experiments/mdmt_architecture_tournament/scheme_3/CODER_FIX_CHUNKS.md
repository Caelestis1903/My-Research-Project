# CODER IMPLEMENTATION REPORT — Scheme 3 ranking tower calls

## Changes

The ranking forward runs the shared trunk once on the natural and sampled rows. For each eligible cell in order, it calls the tower once for nonempty anchors and once for each used 16-row label pool, negative before positive. Empty cells call the tower for the two fallback pools. Concatenated live scores feed the existing pair loss, natural logits and retained-gradient diagnostics. [Model](model.py) · [Review finding 1](REVIEW.md#3-blocking-findings)

## Checks

- The new CPU fixture checks the single trunk call, tower call sizes, cell and row order, and gradient flow from the training objective to every chunk score. It covers cells with 40 anchors and both pools, and empty cells with both fallback pools. Against the reviewed implementation it failed on the first tower call with 40 rows expected and 72 observed. [Fixture](tests/test_scheme_3.py)
- All 12 Scheme 3 tests passed in the dated Conda environment with CUDA hidden, including both real first-batch paths. The scoped Git whitespace check passed.

## Remaining verification

Independent review and runner-owned CUDA Stage 0 checks remain pending.

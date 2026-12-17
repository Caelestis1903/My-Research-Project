# MMFI review report

## 1. Verdict

**PASS.** The MMFI adapter passes the specialist design review. Formal runs depend on the shared runner and launcher verdict.

## 2. Requirement verification

| Requirement | Evidence |
| --- | --- |
| Approved matrix | The resolver loads `tower_dropout`, `soft_pair`, and `paper_recipe` in that order for both datasets. The first two retain batch 2048 and LR 0.001. `paper_recipe` uses 2048/0.0005 on MovieLens and 512/0.0001 on KuaiRand. The original Adam settings, shuffle, and min 4, max 25, patience 5 carry through. [Registry](../configs.json) · [Historical configuration](../../MMFI/__init__.py) |
| Paired initialization | The adapter constructs the full hard model before switching either component. CPU checks found identical retained tensors and initial RNG state. The soft candidate removes six `pair_reduce` weights, exactly `6P` parameters, before Adam construction. The hard adapter with dropout zero produces identical logits and BCE to the historical builder. [Adapter](model.py#L10) · [CPU checks](test_model.py#L68) |
| Readouts, gradients, and tensor shapes | The retained `_Cell` applies `ReLU(tanh(s))` and the learned reduction for hard readout or temperature-1 softmax along the `P` axis for soft readout. Hand-computed gradients matched autograd, including zero direct hard-score gradients at nonpositive scores and finite nonzero score gradients in the soft fixture. First-order weights sum to one along the field dimension. Tests covered `P=21` and `P=528`, `[B,2]` logits, embedding and scoring gradients, and an actual Adam update. [Readouts](../../MMFI/model.py#L67) · [CPU checks](test_model.py#L40) |
| Dropout and normalization | Each task tower retains its affine and BN modules and receives `Dropout(0.2)` immediately after each of three hidden ReLUs in the two dropout candidates. Train retains mixed-domain BN and singleton handling. Eval is deterministic, restores the selected BN buffers, and matches all-branch forward followed by true-domain routing within FP32 tolerance. [Adapter](model.py#L21) · [Forward](../../MMFI/model.py#L136) · [CPU checks](test_model.py#L111) |
| Population, metrics, and artifacts | The shared fit routes each training row through a single MDMT member with both tasks. Evaluation passes label-free batches to the model, aggregates the true-domain counters, and measures AUC and LogLoss on the original labels. For each domain and task the counter denominator is its evaluated row count multiplied by `P`, including the singleton tail. The candidate metadata records actual hard/soft mode, dropout, field count, and pair count. The shared runner seals the selected state and records effective configuration, epoch trajectory, optimizer calls, costs, and the Test authorization. [Shared evaluation](../../runner.py#L262) · [Trajectory](../run.py#L175) |
| Historical baseline | The legacy MMFI model, config, runner, and table entry match `f2ead5267`; the new adapter has its own source receipt and registry. [Shared review](../REVIEW.md) |

## 3. Bugs and deviations

- **MINOR, corrected by the coder.** Standard pytest collection initially failed on the test module's relative imports. The package initializer enables standard discovery and is included in the MMFI source receipt. [Package initializer](__init__.py)
- **MINOR.** The registry uses the fully qualified module name where the design lists `MMFI.model`. Both spellings resolve to the same module and normalized frozen configuration. [Registry](../configs.json) · [Resolver](../run.py#L51)

## 4. Corrections made

The coder added the MMFI package initializer during review. The reviewer made documentation changes only.

## 5. Remaining risks

The two MMFI CPU tests passed in the versioned December 17 interpreter. Actual CUDA memory and timings for the KuaiRand candidates remain RUN measurements.

## 6. Run decision

The MMFI adapter is approved for formal runs with the approved shared workflow. The scientific outcome and historical pairing depend on the resulting five-seed receipts.

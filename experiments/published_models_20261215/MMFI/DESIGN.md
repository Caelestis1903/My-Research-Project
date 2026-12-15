# MMFI design specification

## 1. Research question

How does published MMFI rank on the matched MovieLens-1M and KuaiRand-Pure benchmark, using one native MDMT model for the three domains and two tasks?

## 2. Hypothesis

MMFI attains competitive five-seed Macro AUC against the strongest matched published reference on each dataset. Use signed seed-paired differences and retain the six domain-task scores and LogLoss independently of rank.

## 3. Variables changed

Use the published scenario-task aware pairwise interaction and first-order feature attention in place of the comparison model's architecture. Adapt the input field definitions and number of scenarios to the EXP068 schema. The public entry point trains the hard-sparse variant. The model code also defines a temperature-softmax variant, which the adapter supports for source coverage. [TKDD paper](https://doi.org/10.1145/3651312) · [official implementation](https://github.com/EnnengYang/MMFI/tree/1bfaf547b032132bea8a6f270e2260ef1954b62b)

## 4. Variables held constant

Use the common EXP068 population, preprocessing, splits, labels, six-cell evaluation and seeds 2022–2026, with one native two-task prediction per row. Use the earliest strict maximum of equally weighted validation Macro AUC to select one model state per dataset and seed. Apply the common freeze and Test access gate.

## 5. Algorithm

1. Maintain separate categorical embedding tables and separate dense-block projections for the pairwise and first-order streams. Each produces `F` token vectors of width `D=16`. Enumerate the `P=F(F-1)/2` distinct unordered pairs in field order. Pair token `i,j` is `I_ij=w_ij (E_i * E_j)`, with trainable global scalar `w_ij` and elementwise multiplication. The first-order token stream is `L_j`, with its own lookup or projection.
2. Let `d` be the row's domain and `t` the output task. Compute source condition `c_dt = a_dt (e_d * e_t)` with learned domain and task indicators of width 4 and a learned scalar `a_dt`. For each task, evaluate every domain's branch using that row's `c_dt`, and select the row's domain after the branch output. Each stream has its own fully shared affine bottom `16→14`, four shared affine experts `14→4` and two affine experts `14→4` per domain-task pair. Each token's branch-specific gate maps `[c_dt, token]` to six softmax weights, and takes the weighted sum of the four shared and two local expert vectors. The pinned `forward` reuses the same gate for both token streams. Gates are specific to the evaluated domain-task branch. This is distinct from the row-derived condition.
3. **Pairwise hard sparsity.** For each domain-task branch, flatten the `P×4` mixture, project to `P` scores, then apply per-pair `BatchNorm1d → tanh → ReLU`. The result `m` has exact zeros. Multiply `I` by `m` and reduce across its pair axis with that branch's learned bias-free `Linear(P,1)`, leaving a vector of width `D`.
4. **Pairwise soft sparsity option.** In the alternate public branch, use `Linear(4P,P) → BatchNorm1d → divide by temperature → Softmax(pair axis)` to weight and sum the pair tokens. Temperature is 1 in the pinned implementation. First-order weighting uses this softmax form in both variants, with `F` in place of `P`. Add the learned width-`D` bias of the row's domain-task pair to the selected first-order sum.
5. Concatenate the selected pairwise and biased first-order vectors, then evaluate the task-specific tower `32→40→32→8→1`, with `BatchNorm1d → ReLU` after each hidden affine layer. Return both task logits. Train the equal mean of their minibatch BCE losses. The sparse mask is learned by this objective through the hard-sparsity operation. The public trainer applies coupled Adam weight decay and has no separate sparsity penalty. [Pinned model](https://github.com/EnnengYang/MMFI/blob/1bfaf547b032132bea8a6f270e2260ef1954b62b/models/mmfi.py) · [pinned trainer](https://github.com/EnnengYang/MMFI/blob/1bfaf547b032132bea8a6f270e2260ef1954b62b/main.py)

## 6. Affected modules and source pins

Local `MMFI/model.py` exports the architecture and shared trainer adapter. Use the shared CLI with `--model MMFI` and the model-specific manifest or config. Read `models/mmfi.py`, `models/layers.py`, `datasets/aliexpress_all.py` and `main.py` at the pin for branching, feature offsets, numerical grouping and training. [Official commit 1bfaf54](https://github.com/EnnengYang/MMFI/tree/1bfaf547b032132bea8a6f270e2260ef1954b62b)

Source audit covers the official implementation, published abstract and first-page preview. The ACM PDF endpoint returned HTTP 403 during design, so the layer, objective and optimizer audit is grounded in the pinned source. [Published preview](https://paperity.org/p/376886300/multi-scenario-and-multi-task-aware-feature-interaction-for-recommendation-system) · [ACM article](https://doi.org/10.1145/3651312)

## 7. Implementation requirements

- Export `ROUTING = "mdmt"` and `build_model(feature_specs, *, num_domains, num_tasks, config, train_data)`. `forward` accepts `Batch(x,y,domain,rows)` and returns logits with shape `[B,2]`. Use the train-fitted schema vocabulary sizes and unknown index. The dedicated scenario input comes from `batch.domain`, with the schema's `domain_column` excluded from both feature token lists. Preserve source order within categorical fields. MovieLens has six categorical fields plus its single available user-dense `age` block, yielding `F=7`, `P=21`. KuaiRand has 33 categorical fields and no dense blocks, yielding `F=33`, `P=528`. Instantiate dense projections only for existing blocks and add their tokens after the categorical fields. Reuse the same schema-transformed values as all other baselines.
- Preserve full-minibatch statistics for *every* domain-task branch in training, because its BatchNorm runs before the per-row domain selection in `MMFIModel.forward`. A domain branch can run only on its selected rows in eval mode with frozen running statistics. For an actual singleton training tail, use running statistics on that batch in BatchNorm while preserving affine gradients and the sample. Avoid unrestricted `squeeze()`. Include BatchNorm running buffers in model state.
- Use vectorized pair gathering and shared expert reuse per stream. Split the gate affine into token and context projections if needed to avoid allocating a repeated context over every pair. Use tensor contraction to combine token weights and expert outputs. Such changes preserve the axes, normalization, affine parameters and gradients. Keep the upstream Xavier initialization for embedding tables and pair/context scales, zero-initialize cell bias, and retain default PyTorch affine and BatchNorm initialization. Omit declared upstream modules never called by `forward` (`scenario_linear`, `task_linear`, `linear_gates`) from the local active-parameter count.
- Use source settings `D=16`, indicator width 4, shared experts 4, local experts 2, hard sparsity on, batch 2048, Adam betas `(0.9,0.999)`, eps `1e-8`, coupled weight decay `1e-6`, maximum 25 epochs, original patience 5 with the common minimum of four trained epochs. Search `1e-3` (source default) and `3e-4` (adjacent lower setting), choosing one LR per dataset via the common seed-2022 procedure.

## 8. Ablations required

Run the two preregistered LR configurations with the original hard-sparse model. Cover the soft-sparse path with a forward/backward fixture and native normalization checks. The formal baseline has the complete feature and scenario-task interaction mechanism.

## 9. Logging requirements

Record the common seed, data identity, checkpoint, six-cell scores, counts, epoch timing, peak memory and parameter count. Report per-task training BCE, number of fields/pairs, the sparsity mode and the selected LR. Record per-cell exact zero-mask fractions on the selected validation checkpoint, using the matching scenario-task branch. A small reviewed fixture can verify the mask statistic from explicit tensor values.

## 10. Acceptance criteria for reviewer

- Verify both input schemas, strict upper triangle enumeration, scalar-weighted pair products, row-domain conditioning, gate weight sharing across the two streams and first-order cell bias. Compare fixed-weight logits, full-batch BatchNorm updates and active gradients to the upstream semantics on a mixed-domain fixture containing both tasks.
- Verify the hard mask has exact zeros for nonpositive pre-tanh activations and that a masked pair contributes zero. Verify the soft variant and first-order weights sum to one over their respective token axes, and that a selected route uses its intended domain-task module. Backpropagate and update the active parameters in both modes.
- Exercise true train and eval entry points, natural final batches including a singleton, unknown category embeddings, serialized model-state round trip and stable predictions after restoration. Report matching checkpoint selection and total configured run cost.

## 11. Falsification conditions

The competitive-performance hypothesis fails on a dataset if the candidate's signed paired Macro AUC differences against its strongest eligible published reference show a consistent deficit, assessed with the five-seed mean, interval and direction counts. Retain any independent LogLoss and cell differences. Failure to match the source interactions, active gradients or data population invalidates the comparison until corrected.

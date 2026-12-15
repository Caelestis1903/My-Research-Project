# MPT-Rec design specification

## 1. Research question

How does the published MPT-Rec two-task model rank on the matched MovieLens-1M and KuaiRand-Pure benchmark when each domain has its own MTL model?

## 2. Hypothesis

The domain-wise ensemble attains competitive five-seed Macro AUC against the strongest matched published reference on each dataset. Measure the signed seed-paired difference and report LogLoss and each domain-task cell separately.

## 3. Variables changed

Use three independent two-task MPT-Rec instances per dataset and seed, one per domain. Each instance has its own input embeddings, experts, task embeddings, towers, classifier, optimizer, and latent assignments. The paper's §4.2 two-task benchmark and upstream `two_task` branch define this endpoint. Paper §3.3 and the upstream `three_task` branch define the distinct experiment of adopting a third task with frozen pretrained parameters. [TOIS paper](https://doi.org/10.1145/3736403) · [open full text](https://arxiv.org/abs/2408.17214) · [official two-task code](https://github.com/BAI-LAB/MPT-Rec/tree/77f7a1c27fea88dd2f9980ee1144057eb85dcf57)

## 4. Variables held constant

Use the common EXP068 population, preprocessing, splits, task labels, metrics, FP32 protocol and seeds 2022–2026. Train each instance on the full in-domain training subset. At each epoch evaluate all three current instances on their own validation rows and select one epoch for the complete three-instance set by the earliest strict maximum of six-cell Macro AUC. Apply identical frozen checkpoint identity checks for Test.

## 5. Algorithm

- Concatenate the schema-transformed dense scalars and categorical field embeddings in deterministic schema order within each type, with dense scalars first. Use one categorical table per field and one task embedding vector `e_t` per task. Route by `batch.domain` and exclude the schema's `domain_column` from the single-domain model's encoder. MovieLens has six categorical fields and its min–max-scaled age scalar. KuaiRand has 33 categorical fields. Use the shared schema's training vocabularies and unknown index for every domain member.
- From encoded input `x`, compute a shared expert `s = E_s(x)` and task-specific experts `p_t = E_t(x)` with ReLU after each of the two hidden linear layers. For each task, compute `v_t = p_t * e_t` elementwise and `g_t = softmax(W_t x)`, where the gate is bias-free and its slots correspond to `[specific, shared]`. Use the same task tower `T_t` for both `a_t = T_t(s)` and `b_t = T_t(g_t[0] v_t + g_t[1] s)`. Return `b` as the two prediction logits and `a` as shared auxiliary logits during training.
- The bias-bearing linear classifier estimates the latent task from `s` through gradient reversal. Its forward is identity before the classifier. Its backward multiplies the input gradient by `-rho`, while classifier parameter gradients have the usual NLL sign. In the original code, `rho = 2/(1+exp(-10p))-1` and `p=(batch_index+(epoch-1)*batch_size)/(max_epochs*batch_size)`. Keep the configured batch size and fixed cap in this expression, including for the last short batch and when early stopping ends training.
- Train using `sum_t mean_BCE(b_t,y_t) + 0.9 sum_t mean_BCE(a_t,y_t) + 0.1 mean_NLL(log_softmax(classifier(GRL(s))),z) + R`. `R = 0.5*1e-4*sum ||embedding weights||² + 0.5*7e-6*sum ||linear weights||²`. The first sum is over input categorical tables. The second is over shared and task-specific experts and task towers. Biases, task embeddings, gates, and classifier lie outside `R`. Each BCE uses logits algebraically equivalent to the source's sigmoid/BCE, and all values and gradients stay on device.
- Seed `z_i` independently and uniformly in `{0,1}` for every in-domain training row in stable row order, with a deterministic stream derived from the formal seed. Every second completed epoch, use the updated model in eval mode and without gradients to recompute `z_i = argmin_t BCE(b_t(x_i),y_it)` for every in-domain training row. Resolve exact ties to task 0. Use `z` in the subsequent epoch's classifier objective. Both prediction tasks retain every row and their original labels regardless of `z`.

## 6. Affected modules and source pins

Local `MPT-Rec/model.py` implements the adapter, predictions and loss. The adapter's epoch callback performs the latent assignment update through the shared trainer, with a model-scoped row lookup and persistent latent state. Use the shared CLI with `--model MPT-Rec` and a model-specific manifest or config. Upstream `multitaskrec/model.py` defines `EmbeddingNetwork`, `MPTRec`, `LinearLogSoftMaxEnvClassifier`, and `ReverseLayerF`. `multitaskrec/train.py` defines `MPTRecTrainManager.train`, `.cluster`, and `.evaluation`. `byterec_main.py` provides the default configuration at the pinned commit. [Pinned official implementation](https://github.com/BAI-LAB/MPT-Rec/tree/77f7a1c27fea88dd2f9980ee1144057eb85dcf57)

## 7. Implementation requirements

- Export `ROUTING = "mtl"` and `build_model(feature_specs, *, num_domains, num_tasks, config, train_data)`. Accept `Batch(x,y,domain,rows)`. `forward` returns a dict with `logits` of shape `[B,2]` plus training outputs. `training_loss(batch,output,*,epoch,batch_index)` evaluates the source objective with the prescribed reversal schedule. The GRL coefficient may be applied to the auxiliary shared representation inside `training_loss` so the ordinary prediction interface is independent of progress. Use `after_train_epoch(train_batches,*,epoch)` for the scheduled training-only passes.
- Keep immutable training source row IDs as keys, with a deterministic local index and checkpointed latent assignments. Verify full one-to-one row coverage on reassignment. Preserve latent state, optimizer state, epoch count and random state across exact resume. Retain natural tails including a one-row batch, with prediction shapes fixed at `[B,2]`.
- For both datasets use the Byte-Rec implementation's embedding width 4, expert widths `[128,64]`, tower hidden widths `[32,32]`, zero dropout, Adam with betas `(0.9,0.999)`, eps `1e-8`, and Adam weight decay zero. Use its batch size 4000 and original unshuffled stable-order training loader, with equivalent on-device batched row gathering. Use a 10-epoch cap and three-epoch validation patience, with at least five epochs trained so both first reassignments can affect subsequent updates. Candidate LRs are the Byte-Rec default `1e-4` and the paper's Census-income setting `1e-3`. Freeze one LR per dataset via the shared seed-2022 procedure.
- Use fused logits for Validation, Test and clustering. The source computes specific-only predictions as a diagnostic mode. The full objective and readouts use just the fused and shared paths described above, so the unused specific-only tower invocation can be omitted. Inference can skip the shared-only tower call and latent classifier. Sum training and clustering cost across all three domain members.

## 8. Ablations required

Run the two preregistered LR configurations for selection. This benchmark requires the full two-task method. Validate gradient reversal and reassignment with the reviewer checks below.

## 9. Logging requirements

Record the common data, seed, six-cell validation and final metrics, checkpoint hashes and costs. Per domain and epoch record fused BCE and shared BCE by task, classifier NLL, regularizer contribution, total objective, GRL coefficient range, step count, latent-task counts and number of changed assignments after each scheduled pass. Report clustering time and examples separately alongside the complete cost, and report parameter counts for each member and their sum.

## 10. Acceptance criteria for reviewer

- Verify source-equivalent logits and all scalar loss terms on a frozen miniature fixture, including gate order and reuse of each tower for fused and shared representations. Test the single-row output contract and train-only unknown category IDs.
- Verify classifier-only backprop scales and reverses the gradient reaching `s`, preserves the classifier gradient sign, and leaves task-specific expert gradients absent for that branch. Verify the fused branch updates shared input embeddings, task embeddings, gates, experts and towers.
- Verify scheduled `argmin` reassignment matches per-row BCE on a fixture with a tie and survives both reordered minibatches and restoration of a checkpoint. Each reassignment pass covers the training-domain rows once. Verify domain models and optimizer states are independent and assembled to exactly one same-epoch six-cell checkpoint.

## 11. Falsification conditions

The competitive-performance hypothesis fails on a dataset if the candidate's signed paired Macro AUC differences against its strongest eligible published reference show a consistent deficit, assessed with the five-seed mean, interval and direction counts. Report the result at full fidelity, including any compensating log-loss or domain-task advantages. A source-equivalence, training-population or state-resume failure invalidates the comparison until corrected.

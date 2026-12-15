# DESIGN SPECIFICATION · Published recommendation baselines

## 1. Research question

How do MGOE, MMFI, MPT-Rec, and STEM rank against the existing published baselines and M3oE variants on the frozen MovieLens-1M and KuaiRand-Pure comparison? This specification covers the shared runner and STEM. The other model specifications define their own objectives, adaptation and training stages.

## 2. Hypothesis

STEM’s two-task predictions within each domain can match or exceed the strongest published comparator on that dataset. The primary comparison is paired Test Macro AUC against EXP068 M3oE on MovieLens and HyperGate on KuaiRand. Report Macro LogLoss and the six cell differences separately. Report evidence strength and seed consistency from the paired results. Any claim about a meaningful performance gain uses the index’s +.003 Macro AUC and −.001 cell protection thresholds.

## 3. Variables changed

- Published model, native objective, optimizer, stage schedule and routing. Use the model-specific specification and record each difference from upstream.
- Two preregistered initial learning rates per model and dataset. Freeze all other model settings before the search. STEM uses `1e-3` (released run) and `5e-4` (paper grid).

## 4. Variables held constant

- Reuse EXP068 `FULLTRAIN_NATURAL80_10_10 / AUC_SELECTED_V1`. The fixed 80/10/10 ordered boundaries and train-only feature encoding apply to all seeds and routes. MovieLens d0/d1/d2 follow ages `{1,18}/{25}/{35,45,50,56}`, labels `rating>3` and `rating>4`, and Train counts `155949/318599/325619`. KuaiRand domains follow tabs `0/1/4`, labels `is_click` and `long_view`, and Train counts `172782/1743898/89452`. Use train vocabularies, OOV ID zero and the existing train MinMax scaling for MovieLens age. Preserve the raw source row IDs and the natural training tail.
- Use formal seeds `2022, 2023, 2024, 2025, 2026`, one retained trajectory per seed. Set Python, NumPy and PyTorch seeds before route construction with deterministic distinct route streams derived from each formal seed. Preserve the declared native ordering or shuffle rule and log it. For shuffled methods, use seeded permutations independently per member and epoch, with no replacement.
- Six cell ROC AUC and absolute LogLoss use EXP068 metrics with `float()` sigmoid probabilities and the historical log floor of −100. Macro AUC and Macro LogLoss are equal means over the six cells. Return support, positives and negatives for each. The ranking rule requires six defined AUC cells.

## 5. Mathematical and algorithmic definition

### Routing and selection

| Routing | Fit members per model/dataset/seed | Prediction assembly |
| --- | --- | --- |
| `mdmt` | One all-domain, two-task model | Both columns directly |
| `mdr` | One three-domain model per task | Put member `t` in column `t` |
| `mtl` | One two-task model per domain | Write member `d` only into original rows of domain `d` |

At every eligible validation point finish the corresponding training step or epoch for each member, run any required train-only epoch hook, and collect all six cell scores in natural validation row order. Use `math.fsum(cell_aucs) / 6` for the EXP068 selector. Keep the earliest state tuple with the strict maximum Macro AUC. Independent members use the same model-level checkpoint index. For methods with native step-level validation, the model specification defines how to map different route lengths to a common validation index.

### STEM

STEM is `mtl`. Fit a separate two-task STEM-Net per domain, using that domain’s Train rows and the fixed project schema. Each field has a contiguous embedding of width `3*16` with disjoint task and shared slices. Categorical fields use learned tables and dense age uses a bias-free projection. Split each field into task 0, task 1 and shared chunks and flatten within each chunk to obtain \(h_0,h_1,h_S\).

Experts within a group take only that group’s embedding. For task \(t\), let \(e_t,e_{1-t},e_S\) be the expert outputs ordered by source group. Compute \(g_t=\mathrm{softmax}(G_t(h_t+h_S))\), then combine own, other-task and shared expert outputs with their matching weights. Apply stop-gradient to the value of the other-task expert before weighting. The gate weights for all experts continue to receive gradients. Retain the upstream shared gate and shared output path. Each source tower emits a single binary logit from its task gate output. With one layer, only the two task outputs feed towers.

STEM’s training loss is the sum across the two tasks of mean BCE over route rows, plus `(1e-6 / 2) * sum(weight.square().sum())` over categorical embedding weights. The regularizer applies to embedding tables and the supervised cross-task gradient restriction applies to each task loss. Initialize categorical weights from `Normal(0, 1e-4)` with trainable OOV entries, and linear weights with Xavier normal and zero biases. Use one STEM layer, one shared and one specific expert per task, ReLU expert widths `[512,256,128]`, gate and tower widths `[128,64]`, zero dropout and no batch norm. These are the upstream constructor’s expert settings and the prior port’s MovieLens-scale settings. Use embedding width 16 and batch 4096 from the release, Adam with standard betas and epsilon, global gradient norm clip 10, and no Adam weight decay. Use the source plateau LR multiplier 0.1 with floor `1e-6` at a validation non-improvement of less than `1e-6`, substituting six-cell Macro AUC for the source monitor. The exact strict checkpoint tracker operates independently of this scheduler threshold. The common formal stop rule replaces the published patience of one to allow time after decay.

## 6. Affected modules and source references

- New `experiments/published_models_20261215/runner.py` for shared batching, routing, optimization, validation, selection and final evaluation. `examples/train.py` provides the common command and `STEM/` owns STEM model code, source receipt and two-rate configuration. Other published model folders supply the same runner interface. Keep the historical implementations frozen.
- Reuse `experiments/mdmt_history_information_20261103/protocol.py` for `load_dataset(..., 'original', ...)` and `metrics`. The underlying audited loader is `vendor/v3/vendor/ema02/data.py` within that historical directory. Its resolved identities are in `vendor/v3/vendor/ema02/vendor/gradient_aug_20261031_v2/vendor_ga31/resolved_protocol.json`. Set the two contemporary data paths from repository `AGENTS.md`. The loader, metric implementation and identities match the corresponding EXP068 files at `c8675ae2923c15b6965884b140b5b646690cd95e`.
- Reuse model layer code and preserve provenance from `/home/xzf/Code/phase0-3/experiments/mdmt_next_20261024/baselines/stem.py` (`636b3f396f7eed603d7deeadb272b83fe1720900ff2740d657fefa216a721f55`) and `baselines/common.py` (`95da7a71a6837330f53e84c35734052878321a1a0f640945df6095f460746c37`). Bring the minimal required code into `STEM/` so the delivered package is self-contained. Keep the task path and adapt input and initialization. The October `STEM_VARIANT_DECISION.json` pertains to a different six-head adapter, population protocol and seed schedule, so its numbers stay in the historical record.
- STEM provenance is Su et al., *STEM: Unleashing the Power of Embeddings for Multi-Task Recommendation*, AAAI 2024. Pin upstream commit `769e2af0d0d1a0be9f58b475b95e05f502a20df5` and record `models/STEM.py`, `config/model_config.yaml`, `fuxictr/pytorch/models/{multitask_model,rank_model}.py` and `fuxictr/pytorch/layers/embeddings/feature_embedding.py`. Include the applicable Apache-2.0 notice. [Paper](https://ojs.aaai.org/index.php/AAAI/article/view/28749) · [Upstream source](https://github.com/LiangcaiSu/STEM/tree/769e2af0d0d1a0be9f58b475b95e05f502a20df5)

## 7. Implementation requirements

- Each model directory exports `ROUTING` and `build_model(feature_specs, *, num_domains, num_tasks, config, train_data)`. `feature_specs` is the frozen `FeatureSchema.as_dict()`. `num_domains` is the number modeled by the member and `num_tasks` is its output width. `config` includes the formal seed, route ID and resolved member schedule. `train_data` is the CPU train-only `Batch` restricted to the member’s rows and supervised columns.
- A `Batch(x, y, domain, rows)` has an ordered mapping `x` of `[B]` named values, int64 for sparse fields and float32 for dense fields, a float32 `y[B,Tlocal]`, and int64 `domain[B]` and `rows[B]` holding global domain IDs and original positions. `forward(batch)` returns logits `[B,Tlocal]` as a tensor or as `output['logits']` with auxiliary tensors. Graph methods can add reserved `__graph_user`, `__graph_item`, `__graph_time` channels under `x` after verified row alignment. Preprocessing and graph fitting use Train only. Forward consumes predictors and graph lookup keys only. The evaluation adapter exposes labels to metrics and supplies `y=None` to forward.
- `training_loss(batch, output, *, epoch, batch_index)` is optional and returns a scalar or a mapping containing scalar `loss` and optional components. Use the native optimizer options specified for each model. Without a loss override use equal-weight BCE averaged over examples and tasks. Epoch is one-based and batch index is zero-based. Optional `after_train_epoch(train_batches, *, epoch)` takes a repeatable original-order training batch iterable before validation for native train-only refreshes. Carry all mutable training state through RAM-only restore, including optimizer/scheduler/RNG and any native refresh state, with selected model/auxiliary inference state copied to CPU separately.
- Drive each LR candidate with seed 2022 using the formal selection schedule, including native prerequisite stages. Use max 20 final-stage epochs, at least four completed final-stage epochs and at least three successive eligible validations without a strict improvement before stopping, unless overridden by the model-specific source schedule. Validate every epoch by default. Use earliest strict maximum across every legal validation point reached. Report max-budget exits and gaps between best and last evaluation. After both candidates finish, promote the highest-scoring 2022 trajectory and use its initial LR unchanged for 2023–2026. An exact candidate tie favors the published LR. Treat seed 2022 as the configuration-selection seed in claims and show a 2023–2026 sensitivity summary alongside the required five-seed summary when useful to interpretation.
- Freeze the model/dataset’s winning configuration and full five-seed matrix before any Test evaluation, including the promoted 2022 run. As each formal seed completes, seal its selected state tuple across all route members, source/data/configuration identities, selected index and validation scores. Then evaluate that seed on Test using the EXP068 per-seed gate. Verify the selected state hashes before inference. Keep held-out arrays outside the trainer and model builder. Isolated source-identity preprocessing may check file and split fingerprints. Discard model states after completing each seed’s evaluation. Keep scalar logs, receipts and result data on disk.
- Run from `examples/` with explicit absolute data paths, seed, device and configuration. Use the isolated PyTorch environment with the repository lock as the starting package snapshot. Check NVIDIA status and PyTorch CUDA availability before dispatch. Apply `start.md` limits to each GPU independently and keep host RAM below 90%. CPU is valid with the same batch/precision and thread limits suited to available capacity. Keep the optimization budget fixed across hardware and log the backend. Keep the original batch after an OOM unless a revised, explicit configuration is adopted for all affected comparable runs.

## 8. Required ablations and comparisons

The only sweep is initial LR. The previous STEM port supplies reusable code and the published paper supplies the method. The current baseline question uses the four faithfully routed models, historical EXP068 published rows, and previously frozen M3oE variants whose population, seeds and readout match. Component ablations address a separate research question.

## 9. Logging requirements

Provide complete commands, seeds and routing members, model source and local adaptation identity, data/split and ordered row fingerprints, effective optimizer and stage settings, candidate and formal validation curves including six cells and macro metrics, selected state hashes and epoch/step, and the freeze/Test receipt. Provide Test six-cell AUC/LogLoss and macro values by seed, five-seed mean and sample SD, paired model differences, and label counts/rates. Log train objective components, examples and labels seen, steps/optimizer calls, trainable and total parameters, elapsed and accelerator time, peak memory, hardware/backend, and graph build, preprocessing, tuning, pretraining, refresh and evaluation costs. Sum resource use across all route members and record wall time separately.

## 10. Review acceptance

- The unchanged EXP068 fingerprints, schema, split population and score readout are verified by the reused identities. Route/sample bookkeeping proves each observed label contributes exactly once per fit epoch and is scored once per evaluation. Tests exercise checkpoint selection with an exact tie and restore all member states from RAM.
- The STEM forward/backward/update check proves task \(t\) scores depend on the other task’s expert values, and its isolated BCE gradient is zero for the opposite task embedding slice and expert parameters. Own and shared gradients, including task-gate weights for the opposite expert, remain active. Compare one seeded layer against the copied upstream recurrence on the same weights and inputs. Verify distinct member parameters and unchanged predictions after RAM restore.
- All benchmark records correspond to actual trajectories with original labels, five unique formal seeds per completed model/dataset, exact validation-selected checkpoints and explicit Test receipts. Review uses implementation and correctness evidence. Low scores do not invalidate a faithful run.

## 11. Falsification and completion criteria

A negative paired mean Test Macro AUC and consistent paired seed losses weigh against STEM matching the strongest comparator on that dataset. Report positive means below the promotion or cell protection thresholds as observed changes. Contradictory seed signs or disagreement between datasets narrow the performance claim. LogLoss effects and domain size, baseline difficulty and cell support contextualize the comparison independently.

Finish each successfully adapted priority model on both datasets with five Test endpoints per dataset under the authorized selection gate. A source-required input or operation that cannot be recovered on the frozen population is a technical block for the affected model/dataset. Document the exact failed requirement and complete independent rows. Handle additional baselines only after the priority scope is complete and resources permit.

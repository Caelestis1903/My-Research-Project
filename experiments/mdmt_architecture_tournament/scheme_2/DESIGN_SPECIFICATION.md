# Scheme 2 design specification

Apply the [shared tournament specification](../../../research_plans/12-12/00_SHARED_HARNESS_AND_TOURNAMENT_SPEC.md), [Scheme 2 architecture](../../../research_plans/12-12/scheme_2/02_SCHEME_2_SPEC.md), and [routing defaults](../../../research_plans/12-12/tournament/tournament_routing.json) with the resolutions below. The current `g_start.md` fixes every formal comparison and gate to an equally weighted panel of seeds 2022–2026. Complete the applicable experiment matrix and deliver the mechanical records and routing decisions.

## 1. Research question

Does an input-diverse, three-member logit ensemble improve validation ranking over its individual functions, their uniform logit ensemble, and a slightly larger single model?

## 2. Hypotheses

- H1. Fused Macro AUC exceeds the strongest member's five-seed mean at the same fused-selected epochs.
- H2. Conditional fusion improves KR d2 AUC while retaining d1 and Traffic AUC, and improves ML task and domain AUC over the uniform ensemble.
- H3. The ensemble exceeds the slightly larger single-wide control under the same row, update, and validation budget.

## 3. Variables changed

| Arm | Architecture | Training objective |
|---|---|---|
| `S2_FUNCTION_ENSEMBLE` | Three shared/private-input members and learned router | Assigned-member BCE for three steps, then joint member, representation, and router losses |
| `S2_EQUAL_CAPACITY_SINGLE_WIDE` | One 32-D-input trunk and six towers | Masked BCE every step |
| `S2_NO_ROUTER` | Same three members with fixed uniform logit fusion | Same assignment schedule and representation objective as primary, with router losses absent |

The capacity comparison tests the full ensemble architecture and training recipe. The router ablation measures the combined effect of learned fusion during training and evaluation. The same-forward member scores in H1 measure complementarity within the trained primary.

## 4. Variables held constant

Use the exact frozen loader, split, row order, metrics, and selection in the [shared harness design, §§7–8](/home_new/xzf/scheme1_20261212/experiments/mdmt_architecture_tournament/DESIGN_SPECIFICATION.md) and [implementation interface](/home_new/xzf/scheme1_20261212/experiments/mdmt_architecture_tournament/CODER_HARNESS.md). In particular:

- KR has domains 0–2 and both tasks, and uses `kr_holdout_20261212` in Stage 1 and `official` in Stage 2. ML uses `official` throughout. Its five cells are `00,10,11,20,21`. Apply the worker's mask to exclude `01` from all training and validation reductions. Return zero logits at invalid positions and export null ineligible metrics.
- Use 50 epochs, natural 1,024-row batches with tails, exact shared PCG64 epoch permutation, FP32 everywhere in model/loss, deterministic kernels, Adam `lr=0.001, betas=(0.9,0.999), eps=1e-8`, and inference-only EMA `rho=0.999` initialized from online and updated immediately after optimizer and post-step hook. Epochs and trajectory seeds have identical definitions across arms.
- Select earliest unrounded online Macro AUC maximum. Read EMA at that same epoch and read E10/E50 for both views. Use exact common metrics, including eligible-cell Macro, natural-support-weighted Traffic, explicit task-pooled AUC and LogLoss, and cell/domain/task AUC and LogLoss. Pair online with online and EMA with EMA. Scientific routing uses selected online AUC. LogLoss has its own reported values and deltas.
- The common read boundary is the manifest at `/home/xzf/Code/phase0-3/artifacts/history_information_20261124/DATA_MANIFEST.json` and its locked Train/Validation whitelist. Require `test_access_count=0` and write scalar artifacts only inside the registered suite roots.

## 5. Mathematical and algorithmic definition

**Forward.** Implement Scheme 2 §§2.1–2.6 with biased linears, including the residual projection, and affine LayerNorm. Use the frozen feature order, with an affine projection of standardized age as the final ML token. The standardization values come from the shared loader. Use Kaiming-uniform ReLU initialization for tower hidden linears and Xavier-uniform for the other linears, with zero biases and LayerNorm initialized to scale one and offset zero. Initialize categorical tables, age slopes, and router domain/task codes with `Normal(0,0.02)`. The six independent towers remain registered on every model. Execute only nonempty eligible towers, in task-major order `3*t+d`, with stable row order. Router input is the detached mean of the three flattened input vectors. Apply router softmax over members and mix the live raw logits. Fixed router weights are (1/3) on eligible entries. Set the invalid entries of member logits, fused logits, and router weights to zero. A wide model emits only its predictions.

**Capacity.** Count all trainable non-vocabulary coefficients, including bias, LayerNorm, router codes, and the 64 ML age coefficients. For member input (P=16F), a member trunk has (192P+46{,}272) coefficients, each narrow tower has 4,353, and the router has (32P+2{,}147). For wide input (32F), the wide non-vocabulary count before age is ((32F+387)w+84{,}742). Both architectures have exactly (32\sum_f V_f) vocabulary coefficients with identical OOV rules.

| Dataset | Wide width | Ensemble dense | Wide dense | Wide excess |
|---|---:|---:|---:|---:|
| KR | 320 | 550,069 | 556,742 | +1.2131% |
| ML | 336 | 297,205 | 300,854 | +1.2278% |

Both widths meet `[-2%,+8%]`. Without its router, `S2_NO_ROUTER` removes 19,555 KR or 6,243 ML coefficients from the primary. It has identical member tensors at initialization.

**Assignment.** The first three optimizer steps are ordinary. Step 4 is the first joint step, and every fourth optimizer step thereafter is joint, across epoch boundaries. For an ordinary step, the assignment is the first eight bytes of `SHA256(b"member_assign\0" + struct.pack("<QQq", seed, epoch, row_id))` interpreted as an unsigned little-endian integer modulo three. Hash only the formal run seed, one-based epoch, and row ID with that namespace. Each row trains one member. Execute only each member's assigned subset and leave the entire private branch's gradients `None` for an empty subset. Forward and backward count once per optimizer update. Wide trains its sole model every step.

**Objective.** Write (B(\cdot)) for BCE with logits averaged over eligible row/task entries. On an ordinary step use (B(z_{assigned})); wide uses (B(z_{wide})). On joint steps average member BCE over eligible row/task/member entries. For learned routing use

\[
\begin{aligned}
q&=\operatorname{softmax}(-\operatorname{detach}(\operatorname{BCE}_{element}(Z,y))/0.5),\\
z_{rep}&=\sum_k\operatorname{detach}(\pi_k) Z_k,\qquad
z_{router}=\sum_k\pi_k\operatorname{detach}(Z_k),\\
L&=0.5 B(Z)+0.5 B(z_{rep})+0.5 B(z_{router})
   -0.5\operatorname{mean}_{valid}\sum_k q_k\log(\pi_k+10^{-8}).
\end{aligned}
\]

`S2_NO_ROUTER` uses the first two terms and (z_{rep}=\operatorname{mean}_k Z_k). Keep all three members live in those two terms. The task mask applies before every reduction, including the semantic cross entropy. Validation computes full inference for every ensemble batch, with neither assignments nor utility targets.

**Optimizer and clipping.** Use coupled Adam decay `1e-5` KR or `1e-4` ML on all categorical tables, age slopes, and all linear weight matrices including router linears. Use zero decay for all biases, LayerNorm affine parameters, and router codes. The wide table and affine age map follow the same partition. Before Adam, compute the L2 of live gradients in each private member's table, age slope/bias, trunk and towers, including norms and biases. Shared adapter and router parameters contribute to global clipping but are outside these trigger groups. Wide has one trigger group comprising its entire predictor. Clip all present gradients to global norm 5 only when any trigger norm exceeds 5. Use the common `min(1,5/(global_norm+1e-6))` coefficient, applied on device, and log pre/post global norms, per-member preclip norms, and clipped update fraction. An absent gradient remains `None`, including after clipping. `post_optimizer_step` is a no-op.

## 6. Files and handoff

Paths are relative to `experiments/mdmt_architecture_tournament/`.

| Ownership | Files and contract |
|---|---|
| Scheme model | `scheme_2/{model.py,losses.py,optimizer.py,member_schedule.py,diagnostics.py,config.yaml,examples/train.py,tests/test_scheme_2.py}` and package entry point. Expose the shared six-method API and the two diagnostic hooks below. |
| Shared integration | Import a pinned copy of Scheme 1 `common/`; adapt `config.py`, `model_api.py`, `worker.py`, `atomic_io.py` and their tests for Scheme 2 registration, context, diagnostics and local output. Reuse loader, metrics, selection, row order, seed derivation, EMA, and archive lock/importer. Preserve existing behavior for shared reference records. |
| Offline routing | `common/{tournament.py,paired_stats.py}`, `tournament/{tournament_routing.json,run_matrix.json,final_comparison.csv}` and the existing report list. Validate and import common receipts, build aggregate panels and resolve gates from JSON. Runner owns dispatch. |

## 7. Implementation requirements and shared hooks

- **Step context.** Add a trailing optional `Batch.step_context` dict defaulting to `None`. For Scheme 2 training only, the shared worker supplies the same dict to the batch and `compute_loss`, with `epoch`, `batch_ordinal`, `optimizer_step` all one-based integers and `row_id_cpu`, `domain_cpu` as aligned NumPy `int64[B]` arrays from CPU batching. Keep `forward_batch(model, batch, *, training)` and the remaining shared signatures. Group ordinary rows by member and domain on the CPU in stable order and transfer the packed row index vector once. Forward only the selected subset through each member, with explicit per-cell tower paths. Use the precomputed common domain indices for joint and eval. Batched categorical lookup may use disjoint offset tables, one for shared and one per private member, with a distinct packed table for wide. Preserve zeroed non-domain OOV rows and suppress their lookup gradients. Domain ID zero is a live entry. This supports one categorical lookup per table with no per-field or per-row device sync.
- **Model outputs.** Joint and eval ensemble return FP32 `ModelOutput.logits [B,2]` and `aux["member_logits"] [B,2,3]`, `aux["router_weights"] [B,2,3]`. Ordinary ensemble returns assigned logits and only small step bookkeeping, with no full member cube. Wide returns `[B,2]` and empty aux. Return fixed loss-part keys `ordinary_bce`, `member_bce`, `representation_bce`, `router_bce`, `semantic_ce`, using scalar zero for inapplicable terms and putting the wide BCE in `ordinary_bce`.
- **RNG.** Use common family `scheme_2` for arm- and stage-independent `init` and `dropout` derivation. Build member parameters before router parameters in the isolated CPU initialization scope. Use one dedicated device dropout generator on the model, in fixed member/layer/tower order, with Bernoulli probability 0.7 and inverse keep scaling. Isolate assignment hash, epoch permutation and evaluation from this generator. Audit online and EMA evaluation for no RNG drift.
- **Gradient hook.** Provide `member_grad_norms(model, parameter_norms)` on the backend. Worker maps `id(p)` to detached FP32 parameter L2 computed after backward on live gradients. Hook returns a detached device FP32 `[3]` for ensemble or `[1]` for wide, zero for a fully inactive group. The shared worker owns the finite check, clipping, step, and epoch norm aggregation. Preserve the base Adam and EMA audit hooks.
- **Existing-forward validation hook.** Expose `VALIDATION_AUX_KEYS = ("member_logits", "router_weights")` and `validation_diagnostics(aux, y, domain, valid_mask) -> dict`. Accumulate detached named tensors from the same evaluation forwards in row order when the output has those keys. The hook receives full-split device tensors in `aux`, and aligned NumPy labels, domains and mask. Use FP32 Torch sigmoid on member logits, then reuse `common.metrics.evaluate_cells` for each member. Return a flat scalar map under `diagnostics.validation.online` and `.ema`. Wide returns an empty map. Stage 0 one-batch smoke skips full-split ranking. The worker flattens nested diagnostic keys for scalar CSV. Neither aux tensors nor gradients are written to disk.
- **Runtime.** Invoke the shared CLI from the scheme's `examples/` using `/home_new/xzf/envs/scheme2_20261212/phase0-3-env/bin/python`, absolute data/output paths and explicit device, dataset, stage, arm, and seed. Register member count 3 and joint period 4 as fixed settings. After source review, smoke all arms on both datasets and benchmark exactly 200 primary CUDA steps per dataset with common Stage 0 split and seed 2022. This includes 50 joint updates. Report throughput, peak allocated and reserved memory, NVML residency, and a measured queue estimate. Follow `g_start.md` GPU, RAM, stop and fixed-batch rules. Activation checkpointing is conditional on measured Stage 0 activation memory exceeding 12 GB and a reviewed plan applying the same rule to all compared arms with identical dropout semantics. Keep online and EMA model states in memory.

## 8. Required ablations, run matrix and gates

| Stage | KR / ML split | Scheme 2 cells in matrix | Baselines |
|---|---|---:|---|
| 0 | Holdout / official | 0 formal trajectories | Verify locked import / shared record interface |
| 1 | Holdout / official | 20, primary and wide × 2 datasets × 5 seeds | 20 exact shared records, two arms × 2 datasets × 5 seeds |
| 2, after advance | Official / official | 30, primary, wide and no-router × 2 datasets × 5 seeds | Reuse 10 shared ML records and verified KR archive panels |

The one-time `BASE_M3_WD` and `BASE_HYPERGATE_WD` records are generated by Scheme 1. Read completed attempts from `/home_new/xzf/scheme1_20261212/experiments/mdmt_architecture_tournament/common/runs` and make validated exact copies under local `common/runs`. Verify hashes, `_SUCCESS` bindings, source/config/trajectory identities, split, row order, seed, mask, metric/selection identity, and all 50 epochs. Bind the source directory and hashes in the local receipt without rewriting the shared run records. Await missing records for a dependent gate. Stage 2 carries the ten ML primary and wide trajectories forward when source, config, data, split, seed, and budget identity match. With those links, Stage 2 needs 20 new physical Scheme 2 runs. Preserve the original trajectory IDs and record the carry-forward links.

Use [`CODER_BASELINES.md`](/home_new/xzf/scheme1_20261212/experiments/mdmt_architecture_tournament/CODER_BASELINES.md) and shared design §7 for official KR import eligibility. Stage 2 same-protocol KR eligible WD anchors are `S2_M3_WD` and `S2_HG_WD1E5_MS`; the published architecture pool also admits `A2_HG_SHADOW_EMA`. A published ML comparison requires an eligible, already authorized five-seed same-split five-cell published reference under the shared baseline rules. Historical single-value ML and archived KR Fast peaks are contextual checks. If a necessary reference is unavailable, mark the corresponding decision `INCOMPLETE`. Choose the highest eligible fixed baseline arm by five-seed mean selected online Macro AUC with lexical ID tie-break. Use that same reference for every seed and cell of the comparison.

**Stage 1.** Require primary-minus-wide mean Macro AUC `>=+0.0010` on both datasets and `>=+0.0015` on either, every valid cell mean `>−0.0010`, and primary-minus-strongest-same-protocol mean Macro AUC `>=+0.0005` on both datasets. Require complete finite valid metrics and identities, zero Test access, and the aggregate collapse check in §9. Complete valid gate failure yields `STOPPED`. This isolated invocation advances Scheme 2 if it passes its own gate. Shared tournament rankings apply only to a complete multi-scheme routing panel.

**Stage 2.** Complete all three arms and both datasets. The mechanical qualification requires mean primary-minus-strongest-published Macro AUC `>=+0.0030` and every valid cell mean `>=−0.0010` on each dataset, plus strictly positive means against the strongest same-protocol baseline and wide on each. The five-seed mean governs every decision. Wins, single-seed floors and leave-one-out means are descriptive under the current aggregate rule. Report router ablation and member deltas with all relevant readouts. Finish with the Stage 1 stop or the completed Stage 2 record and its qualification status.

## 9. Logging and diagnostic semantics

- Reuse common manifests, epoch records, diagnostic CSV, validation CSV and completion receipt. Add the fixed assignment hash, member count/period, dense/vocabulary counts and optimizer group audit to provenance. Record phase counts, valid labels, assigned rows per member for ordinary steps, corresponding clip and gradient norms, and objectives. `collect_diagnostics` returns additive scalars `ordinary_steps`, `joint_steps`, `ordinary_rows`, `assigned_rows_0..2` (zero when inapplicable). On formal ensemble epochs each member must have ordinary coverage, assignment totals must equal `ordinary_rows`, and joint counts must agree with the global step range. Epoch objective parts use the worker's valid-label weighted mean with zero where inactive.
- Per view, report `member_{k}_{metric}` for the common metrics. Report `d{d}t{t}_member_cosine` as the arithmetic mean of the three pairwise cosines after centering each member's raw logits across that cell's full validation population, computed in float64. A zero denominator produces null for that cell with an explicit diagnostic reason. Report `router_entropy` as mean `−sum(pi*log(pi))/log(3)` over eligible row/task positions, with the zero-weight term defined as zero, and `router_weight_{k}` as each mean. Report post-update `private_shared_norm_ratio_{k}` as the L2 of the complete private categorical table divided by shared table L2 plus `1e-12`. Take this snapshot once per epoch from the online parameters. Assignment fractions use ordinary rows as denominator.
- For each dataset and arm, form equal-weight five-seed epoch means of applicable scalars. Flag unexpected collapse for any eligible cell cosine `>0.995` for five consecutive epochs, or, for learned routing, entropy `>0.999` or any mean weight `<1e-4` for three consecutive epochs, or any private/shared ratio `<1e-4` from E6 onward. These are the Stage 1 collapse gates on the online view of applicable arms. Null eligible cosine makes that check incomplete unless a different complete check already establishes a decisive collapse. Wrong or missing applicable values produce a diagnostic reason. Keep raw trajectory flags as diagnostics. Uniform routing has entropy one by construction and its uniform-router flag is expected. Wide's inapplicable member/router fields and the excluded cell carry nulls in aggregate tables. Once-only alerts are mean E10 member AUC `<0.5`, assignment deviation `>0.03` from one third, and mean clipping frequency `>20%`; record these descriptively.
- For H1, choose the strongest member index by the five-seed mean of its Macro AUC read at each seed's fused-selected epoch. Report the same-epoch fused-minus-member paired contrast, including E10/E50 and EMA. For H2 report matched primary-minus-no-router at each arm's own online-selected epoch, with named KR/ML cell, task, domain and Traffic endpoints. Reuse the common paired statistic fields, including five deltas, equal-weight mean, sample SD, nominal 95% paired t interval, wins and leave-one-out means. Export the report-index artifacts for stages reached, with explicit reasons for missing comparisons and the mechanical decision.

## 10. Reviewer acceptance criteria

- Review the design, code and coder implementation report together. Check the exact KR/ML dimensions, both table and dense counts, locked mask, fixed parameter initialization and cell dispatch. Verify ordinary subset outputs against evaluation on assigned rows with dropout disabled. Check empty groups, exactly uniform masked logits, all-eligible joint gradients and zero `01` gradients.
- Isolate representation, router BCE, semantic, and conditioning gradients with independent autograd checks. Verify detached utilities, same-seed primary/no-router member states and dropout streams, stable label/domain-independent assignments, and expected coverage on a large integer ID fixture. Test an ordinary step on a primed Adam state with sentinels to prove only the assigned private branch and shared adapter move. Check zero-WD groups with explicit zero gradients, coupled WD on tables/slopes/matrices, zero OOV rows, conditional clip behavior with a global norm over five and all trigger norms under five, the positive clip case, and post-step EMA.
- Pass the common tests and Scheme 2 tests, real first-batch CPU paths for ordinary and joint, and a one-batch CUDA smoke per dataset/arm after reviewer clearance. Check finiteness, deterministic fixed-seed output, validation RNG isolation, read/write paths, atomic failure behavior, and recorded Stage 0 runtime before Stage 1. Review `PASS` or closed `PASS WITH FIXES` is required before formal runs.
- Audit same-protocol baseline reuse with no duplicate launches, five distinct seeds, selected/E10/E50 metrics and row identities, ML carry-forward, collapse streak/null handling, and route replay using saved data. Confirm interrupted or incomplete attempts cannot supply successful route inputs.

## 11. Conditions that would falsify the hypotheses

- H1 fails on a dataset if the five-seed fused mean Macro AUC is at or below the strongest same-epoch member mean. Persistent centered-logit collapse supplies direct evidence against the diversity mechanism.
- H2's directional prediction fails if KR d2 mean gain is nonpositive or d1 or Traffic mean declines. For ML, require both task means and every domain mean to improve and every valid cell to stay within the `−0.0010` mean AUC guardrail. Report each condition independently of the routing decision.
- H3 fails its screening standard if the ensemble misses the prescribed mean or cell thresholds against wide. A nonpositive mean against wide on either official Stage 2 split directly contradicts the corresponding directional claim. An unavailable comparator or an incomplete panel leaves its contrast unevaluated.

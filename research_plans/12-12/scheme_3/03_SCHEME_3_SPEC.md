# Scheme 3 — Ranking Backbone with Isolated Probability Calibration

**Arm IDs:** `S3_RANK_CAL_DECOUPLED`, `S3_RANK_CAL_COUPLED_GRAD`, `S3_NO_SHARED_GRADIENT_BRIDGE`  
**Model family:** pairwise ranking is the sole representation-training objective; monotone per-cell calibrators are trained independently on natural samples.

## 1. Positioning and falsifiable hypotheses

### H1 — Pairwise risk improves selected AUC over pointwise BCE
A fresh current-model pairwise objective improves selected Macro AUC on KR and ML, including KR low-support cells.

### H2 — Separating ranking and calibration gradients improves representation learning
Detaching ranking scores in the calibration branch gives higher selected AUC than the same architecture and data where calibration BCE also updates the ranking network.

### H3 — Natural-mass shared gradient and equal-cell private ranking gradients preserve both traffic and macro quality
A domain-mass gradient bridge on the shared representation, while keeping each private tower's ranking gradient cell-balanced, improves the macro/Traffic tradeoff.

**Matched controls**
- `S3_RANK_CAL_COUPLED_GRAD`: identical model, pair sampler, ranking loss and calibration data; calibration BCE gradients are allowed into ranking backbone. The calibration branch does not apply the shared-gradient bridge, preventing squared domain weighting.
- `S3_NO_SHARED_GRADIENT_BRIDGE`: Stage-2 ablation; forward identical, ranking gradient to shared trunk is unscaled; private tower gradients unchanged.

## 2. Exact PyTorch architecture

### 2.1 Input adapter

KR: 34 sparse fields × 16 = `[B,544]`. ML: 7 sparse fields × 16 plus standardized age token ×16 = `[B,128]`. Embeddings `Normal(0,.02)`. Age affine weight `Normal(0,.02)`, bias zero. Domain index is also returned for selecting six towers.

### 2.2 Module table

| Module | Dimensions | Norm/activation/dropout | Initialization |
|---|---|---|---|
| Input projection | `P→192` | LN192, ReLU, Dropout(.3) | Xavier |
| Residual block 1 | `192→192→192` | LN192, ReLU, Dropout(.3), residual | Kaiming |
| Residual block 2 | `192→192→192` | LN192, ReLU, Dropout(.3), residual | Kaiming |
| Final norm | 192 | LN | weight 1, bias 0 |
| Six ranking towers | `192→128→64→1` | LN/ReLU/Dropout(.3) after first two | Xavier/Kaiming; final no bias |
| Six monotone calibrators | 1 intercept + 10 positive slopes | piecewise-linear, no dropout/norm | slopes initialized 1, intercept logit train prior |

### 2.3 Ranking backbone and domain towers

`h0 = Dropout(.3)(ReLU(LN192(W0*x+b0)))`.

For block `l=0,1`:
`u = Dropout(.3)(ReLU(LN192(Wl1*h+b_l1)))`;
`h = h + Dropout(.3)(Wl2*u+b_l2)`.

`h = LN192(h)`.

For each valid cell `c=(d,t)`:
`r_c = Wc3(Dropout(.3)(ReLU(LN64(Wc2(Dropout(.3)(ReLU(LN128(Wc1*h))))))))`.
Dimensions `192→128→64→1`. Return raw ranking score `r:[B,T]`.

### 2.4 Shared-gradient bridge

The bridge is an autograd identity in forward:

`h_tower = h.detach() + (D*q_d) * (h - h.detach())`.

Forward equals `h`; backward to shared trunk is multiplied by `D*q_d`. This is applied only on the ranking branch. Private tower parameters receive their normal per-cell gradients.

For the coupled-gradient matched control, calibration branch uses `h` without bridge and scores are not detached. The ranking branch retains the same bridge. For the Stage-2 no-bridge ablation, replace `D*q_d` with 1.

### 2.5 Monotone calibrator

Fixed knots `kappa=(-4,-3,-2,-1,0,1,2,3,4)`. Ten trainable slopes:
`s_j = softplus(alpha_j) + 1e-4`, `j=0..9`.
Trainable intercept `b`.

Define:
`phi(r)=b+s_0*r + sum_{j=1}^9 (s_j-s_{j-1})*relu(r-kappa_j)`.

Derivative on each interval equals one positive slope, hence `phi` is strictly increasing. Probability is `sigmoid(phi(r))`. There are 11 parameters per valid cell (KR 66; ML 55; absent ML `01` has no calibrator).

### 2.6 PyTorch-style forward pseudocode

```python
def forward(self, ids, age, domain, *, calibration=False):
    x = self.embed_and_flatten(ids, age)                # [B,P]
    h = self.drop(F.relu(self.input_ln(self.input(x)))) # [B,192]
    for l in range(2):
        u = self.drop(F.relu(self.block_ln1[l](self.block1[l](h))))
        v = self.block2[l](u)
        h = h + self.drop(v)
    h = self.final_ln(h)                                # [B,192]

    ranking_h = h.detach() + self.shared_grad_scale(domain) * (
        h - h.detach())
    rank_logits = self.dispatch_rank_towers(ranking_h, domain) # [B,T]

    # Calibration scores are detached in the primary arm.
    cal_scores = rank_logits.detach() if self.decoupled else rank_logits
    cal_logits = self.dispatch_monotone_calibrators(cal_scores, domain)
    return rank_logits, cal_logits, {"h": h, "cal_scores": cal_scores}
```

For primary, `self.decoupled=True`; for coupled control false. Calibration uses the same batch or a deterministic 128-row natural subset, with backbone `eval()` and `no_grad()` for primary calibration score extraction. In coupled control, perform calibration forward with gradients through backbone; `cal_scores` are live. Model always returns raw ranking and calibrated logits.

### 2.7 Parameter estimate

Non-vocabulary:
- shared input/residual trunk: approximately 0.16M;
- six towers: approximately 0.29M;
- six calibrators: <0.001M.
Expected total **0.455M KR / 0.375M ML ±5%**. Add `16*sum(V_f)` embedding parameters. The ML total includes five valid cell towers/calibrators; no `01` parameters.

## 3. Loss, optimizer groups and special training steps

### 3.1 Pair index and sampling

Build per-cell positive and negative row-id arrays from Train labels once. Store row indices only in memory; do not serialize pair queues. For each optimizer step and valid cell:
- natural batch rows in that cell form anchors;
- sample `K=16` opposite-label rows uniformly from the cell's full Train index;
- sample with replacement if a class has fewer than 16 rows;
- use independent PCG64 stream `SeedSequence([seed,2,cell_id,epoch,step])`;
- no validation or Test rows are ever eligible.

If a cell has no positive or no negative in the Train manifest, fail preflight. A batch with no positive is valid: negative anchors pair with sampled positive rows. A batch with no negative is valid symmetrically. The sampler always creates both sides from Train indexes.

### 3.2 Pairwise logistic objective

For each anchor `i` and sampled opposite row `j`, define `s_i=2*y_i-1`. Then:

`pair_loss(i,j)=softplus(-s_i*(r_c(x_i)-r_c(x_j)))`.

For each cell:
`L_c = sum_{i in anchors_c} sum_{j=1..K} pair_loss(i,j) / (K*max(1,|anchors_c|))`.

If a cell has no natural anchor in a batch, use a deterministic `16 positive × 16 negative` sampled mini-pair set for that cell and average its 256 pair losses. Overall:
`L_rank = mean_c(L_c)` across valid cells, including ML's five cells only.

Each pair is scored by the current online model; both anchor and sampled opposite examples receive gradients. No stale score cache, no pair memory, no teacher labels.

### 3.3 Calibration objective

Take 128 natural rows from the current batch using an independent sampler; if batch size <128, use all rows. Compute ranking scores with the primary backbone in `eval()` under `no_grad()`. Calibrator receives detached scores:

`L_cal = mean_valid BCEWithLogits(phi_c(r_c(x).detach()), y)`.

Primary objective:
`L_total = L_rank + L_cal`, but because of detach, `L_cal` updates only calibrator parameters.

The coupled control uses the same `L_cal` with live score and live backbone; it uses ordinary `h` for calibration, not the gradient bridge, so it tests the gradient separation alone.

### 3.4 Optimizer groups

Adam `lr=1e-3`, betas `(0.9,0.999)`, eps `1e-8`.

| Group | Parameters | WD |
|---|---|---:|
| `embedding_full` | full embedding tables and age weight | `1e-5` KR / `1e-4` ML |
| `shared_dense` | input projection and residual trunk weights | same |
| `ranking_towers` | all tower weights | same |
| `calibration_no_decay` | all slopes `alpha`, intercepts `b` | `0` |
| `bias_norm_no_decay` | all biases and LN affine | `0` |

No scheduler; fixed LR. Fast EMA `rho=.999` updates after optimizer step. EMA is evaluated as a separate ranking model and calibration is applied to its scores only if calibrator snapshot is paired with that EMA epoch. Primary selection remains online. Do not update calibration parameters from EMA scores.

### 3.5 Full training-step pseudocode

```python
# 1. ranking forward
rank_logits, _, diag = model.forward_rank(batch)
pair_context = pair_sampler.sample(batch, seed, epoch, step)
pair_logits_anchor, pair_logits_other = model.score_pairs(pair_context)
L_rank = pairwise_logistic(pair_logits_anchor, pair_logits_other,
                           pair_context.labels, K=16)

# 2. calibration-only forward
with torch.no_grad():
    model.eval()
    cal_scores = model.forward_rank(cal_batch).detach()
model.train()
cal_logits = model.calibrate(cal_scores, cal_batch.domain)
L_cal = masked_bce(cal_logits, cal_batch.y, cal_batch.valid_mask)

loss = L_rank + L_cal
loss.backward()
assert_all_finite_grads(model)
optimizer.step()
ema.update(model)
```

The coupled control performs calibration forward with gradients enabled and uses live `cal_scores`; primary does not. Pair sampler RNG, row-order RNG, dropout RNG and calibration-row RNG are independent. No extra augmentation or adversarial perturbation.

## 4. Arms, budgets and CLI

### Stage 1

| Arm | Dataset × seeds | Trajectories |
|---|---|---:|
| `S3_RANK_CAL_DECOUPLED` | KR/ML × 2022,2023 | 4 |
| `S3_RANK_CAL_COUPLED_GRAD` | KR/ML × 2022,2023 | 4 |

### Stage 2

| Arm | Dataset × seeds | Trajectories |
|---|---|---:|
| `S3_RANK_CAL_DECOUPLED` | KR/ML × 2022–2026 | 10 |
| `S3_RANK_CAL_COUPLED_GRAD` | KR/ML × 2022–2026 | 10 |
| `S3_NO_SHARED_GRADIENT_BRIDGE` | KR/ML × 2022–2026 | 10 |

KR memory 8–14 GB, 0.9–1.8 h/trajectory; ML 5–10 GB, 0.4–1.0 h/trajectory. Pair sampling adds at most 192 examples per step; pair scores are chunked by cell to cap activation memory.

### CLI

```bash
python experiments/mdmt_architecture_tournament/scheme_3/examples/train.py \
  --dataset kuairand --arm S3_RANK_CAL_DECOUPLED --seed 2022 \
  --epochs 50 --batch-size 1024 --pair-k 16 --calibration-batch 128 \
  --lr 1e-3 --ema-rho 0.999 --precision fp32 \
  --disable-amp --disable-tf32 \
  --output experiments/mdmt_architecture_tournament/scheme_3/runs/kr_s3_2022
```

## 5. Per-epoch activation diagnostics

| Module | Scalar(s) | Alert |
|---|---|---|
| Pair sampler | per-cell positive/negative sampled counts and unique-row coverage | zero count or coverage `<1e-4` |
| Pair gradients | mean `||grad_r||₂` and fraction finite | norm `<1e-8` for 3 epochs or any nonfinite |
| Ranking margin | mean `r_pos-r_neg` on sampled pairs | absolute margin `<1e-4` after E5 |
| Shared bridge | per-domain multiplier `D*q_d` and shared gradient norm | multiplier nonfinite or gradient norm `<1e-8` |
| Calibrator | min/max slope and mean absolute calibration logit change | min slope `<1e-4` (numerical floor) or nonfinite |
| Calibration separation | calibration gradient norm on backbone | primary must be exactly zero; coupled must be positive |

All diagnostics use already computed pair scores, gradients and calibrator parameters. The exact zero backbone calibration gradient is tested with `autograd.grad`.

## 6. Pre-launch tests (`tests/test_scheme_3.py`)

1. KR and ML forward shapes; ML `01` absent and masked.
2. Positive/negative Train indices cover every valid cell; no Validation row IDs present.
3. Pair sampler with a batch containing no positive still produces valid pairs from Train positive index.
4. Pair sampler with a batch containing no negative still produces valid pairs from Train negative index.
5. Rare class sampling with replacement is deterministic and exactly K samples per anchor.
6. Pair loss matches hand-computed two-example logistic formula and is finite.
7. Both anchor and sampled opposite logits receive gradients.
8. Calibration monotonicity: sample 10,000 ordered scores; assert `phi(r[i+1]) > phi(r[i])` within numerical tolerance.
9. Calibration score detach: primary `autograd.grad(L_cal, ranking_backbone_params)` is exactly `None`/zero; calibrator gradient is nonzero.
10. Coupled control: calibration BCE produces nonzero ranking-backbone gradient.
11. Gradient bridge forward identity: `h_tower == h` bitwise; backward gradient equals `D*q_d` times reference gradient.
12. No-bridge control multiplier equals one.
13. Optimizer WD=0 calibration parameters/biases/LN do not decay on zero-gradient step; embeddings/dense weights follow configured WD.
14. Fast EMA update ordering and deterministic output tests.
15. Pair sampler, dropout, row permutation and calibration sampler are independent RNG namespaces.
16. Same seed reproduces pair index arrays exactly.
17. All gradients finite for KR/ML real first batch, including missing-positive batch construction.
18. No pair indices are written to disk; run artifact allowlist test passes.

## 7. Engineering and numerical risk controls

- **Pair activation memory:** score sampled pairs in chunks of 16 per cell; reuse shared trunk activations where possible. Do not materialize all `D×T×B×K` activations at once.
- **Pair sampler CPU overhead:** precompute contiguous positive/negative NumPy int64 arrays; vectorized PCG64 sampling; transfer only selected row indices.
- **Rare positives:** sample with replacement; always sample from Train only. Record unique positive coverage; no label reweighting in BCE because BCE is not a ranking-head objective.
- **Gradient magnitude:** pairwise loss uses mean over K and anchors, then equal valid-cell mean; deterministic global norm clip 5.0, log clipping rate.
- **Calibrator monotonicity:** `softplus(alpha)+1e-4`; knots fixed; intercept initialized from Train prevalence. Test strict monotonicity every optimizer step in debug mode.
- **Calibration no-gradient guarantee:** separate `no_grad()` score pass for primary. Never call `.backward()` on calibration loss through the ranker.
- **EMA calibration pairing:** keep scalar calibrator EMA parameters in memory only; pair with corresponding online/EMA rank scores according to explicit evaluation view. Do not serialize state tensors.
- **RNG isolation:** independent pair, calibration-subset, dropout, initialization and epoch-order streams.

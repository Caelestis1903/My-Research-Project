# Scheme 1 — Field-Interaction Dual-Stream Network

**Arm IDs:** `S1_DUAL_INTERACTION`, `S1_LINEAR_PAIR_REPLACE`, `S1_NO_CONDITION_STREAM`  
**Model family:** shared explicit field interactions + sample/domain-conditioned interaction stream + six independent task heads.

## 1. Positioning and falsifiable hypotheses

### H1 — Explicit field-pair interactions add ranking information
The multiplicative pair tensor `e_f * e_g` improves selected Macro AUC over an equal-shape additive pair replacement, on both KR and ML.

### H2 — Conditional stream reallocates shared field relations
A sample/domain-conditioned affine transform improves KR small-domain cells while preserving d1 and Traffic, and improves ML age-domain/task cells.

### H3 — Online semantic supervision keeps the fusion gate useful
A detached-feature auxiliary BCE keeps gate output sample-dependent and non-collapsed without allowing the auxiliary objective to rewrite the representation.

**Matched controls**
- `S1_LINEAR_PAIR_REPLACE`: same tensors, modules, widths, losses, optimizer and parameter count; replace every `e_f * e_g` with `(e_f + e_g)/sqrt(2)`. The control is a matched interaction-operator ablation.
- `S1_NO_CONDITION_STREAM`: Stage-2 core ablation; retain explicit interaction shared stream and six heads, replace conditional-stream input to each tower with zeros; retain the gate and auxiliary branch only for diagnostic comparability, but main prediction concatenates `[hG; zeros]`. The ablation answers whether conditional interaction contributes.

## 2. Exact PyTorch architecture

### 2.1 Input adapter

Common schema returns sparse IDs by field. KR: `F=34`, all 34 categorical, each embedding dimension 16; `E:[B,34,16]`, flatten `544`. ML: 7 categorical fields at 16 dimensions plus age token `[B,1,16]`; `F=8`, flatten `128`. Domain field is retained as a normal token and separately returned as `domain:[B]`.

Embedding tables use `nn.Embedding(V_f,16)` initialized `Normal(0,0.02)`; padding index, if present in manifest, is fixed zero and excluded from WD. Age uses `age_norm=(age-train_mean)/(train_std+1e-8)` and `age_norm * age_w + age_b`, with `age_w ~ Normal(0,0.02)`, `age_b=0`.

### 2.2 Module table

| Module | Exact dimensions | Norm/activation/dropout | Initialization |
|---|---|---|---|
| Domain code | `Embedding(D,16)` | none | Normal(0,.02) |
| Task code | `Embedding(T,16)` | none | Normal(0,.02) |
| Field code | `Embedding(F,16)` | none | Normal(0,.02) |
| Condition MLP | `64→64→32` | LN64 + ReLU after first; no dropout | Xavier; final weight/bias zero |
| Conditional affine | output split `alpha,beta` each 16 | `gamma=2*sigmoid(alpha)` | identity at init |
| Pair coefficient | `[2,8,C(F,2)]` | no norm; aggregate `/sqrt(J)` | Normal(0,1) |
| Linear path | `P→128` per stream | LN128 | Xavier |
| Stream projection | `256→128` per stream | LN128 + ReLU + Dropout(.3) | Kaiming |
| Residual block | `128→128→128` per stream | LN, ReLU, Dropout(.3), residual, final LN | Kaiming |
| Fusion gate | `288→64→128` | LN64 + ReLU + sigmoid; no dropout | Xavier; final bias 0 |
| Main tower | `256→64→1`, six independent | LN64 + ReLU + Dropout(.3) between linears | Xavier/Kaiming |
| Auxiliary head | six `128→1` | linear only | Xavier |

### 2.3 Forward equations

For stream `s in {G,C}`, pair index `j=(f,g)`:

`pair_s = E_s[:,:,None,:] * E_s[:,None,:,:]`, gather only `f<g`, shape `[B,J,16]`.

`cross_s = einsum("bjd,kj->bkd", pair_s, A_s) / sqrt(J)`, shape `[B,8,16]`, then flatten to `[B,128]`.

Shared stream uses `E_G=E`. Conditional context:

`ctx = cat(domain_code[domain], mean(E,dim=1).detach())`, `[B,32]`.

For each field:
`cond_in = cat(E[:,f].detach(), ctx, field_code[f])`, `[B,64]`;
`alpha_beta = condition_mlp(cond_in)`, `[B,32]`;
`E_C[:,f] = 2*sigmoid(alpha)*E[:,f] + beta`.

The conditional transform's content input is detached only for the conditioner. The transformed `E[:,f]` remains live, so main loss gradients reach original embeddings through the affine transform.

For each stream:
`linear = LN128(Linear(P,128)(flatten(E_s)))`;
`cross = LN128(flatten(cross_s))`;
`u = cat(linear,cross)`, `[B,256]`;
`v = Dropout(.3)(ReLU(LN128(Linear(256,128)(u))))`;
`r = Dropout(.3)(ReLU(LN128(Linear(128,128)(v))))`;
`h_s = LN128(v + Linear(128,128)(r))`, `[B,128]`.

Gate:
`g_in = cat(hG.detach(), hC.detach(), domain_code[domain].detach(), task_code[t])`, `[B,288]`;
`rho = sigmoid(Linear(64,128)(ReLU(LN64(Linear(288,64)(g_in)))))`.

Main tower input per task:
`z_in = cat(hG, rho*hC)`, `[B,256]`.
Each domain-task pair has its own `Linear(256,64) -> LN64 -> ReLU -> Dropout(.3) -> Linear(64,1)`. Return logits `[B,T]` with invalid task cells masked by worker.

Auxiliary logits:
`aux_logit = Linear(128,1)(rho * hC.detach())`, one head per cell. The `detach` prevents auxiliary loss from changing `hC`; auxiliary loss still updates `rho`, domain/task codes, and auxiliary head.

### 2.4 PyTorch-style forward pseudocode

```python
def forward(self, sparse_ids, age, domain, training=True):
    E = self.embed_fields(sparse_ids, age)             # [B,F,16], live
    B, F, Dm = E.shape
    J = F * (F - 1) // 2

    dcode = self.domain_code(domain)                   # [B,16]
    tcode = self.task_code.weight                      # [T,16]
    fcode = self.field_code.weight                     # [F,16]

    ctx = torch.cat([dcode, E.mean(1).detach()], -1)   # [B,32]
    cond_fields = []
    for f in range(F):
        ci = torch.cat([E[:, f].detach(), ctx, fcode[f].expand(B,-1)], -1)
        ab = self.condition_mlp(ci)                    # [B,32]
        alpha, beta = ab.chunk(2, -1)
        cond_fields.append(2.0 * alpha.sigmoid() * E[:, f] + beta)
    EC = torch.stack(cond_fields, 1)                   # [B,F,16]

    def encode(E_stream, stream_id):
        pairs = torch.stack(
            [E_stream[:, f] * E_stream[:, g]
             for f in range(F) for g in range(f+1,F)], dim=1
        )                                               # [B,J,16]
        cross = torch.einsum("bjd,kj->bkd", pairs,
                             self.pair_coef[stream_id]) / (J ** 0.5)
        cross = self.cross_norm[stream_id](cross.flatten(1))  # [B,128]
        lin = self.linear_norm[stream_id](
            self.linear[stream_id](E_stream.flatten(1)))     # [B,128]
        u = torch.cat([lin, cross], -1)                 # [B,256]
        v = self.drop(F.relu(self.proj_norm[stream_id](
            self.proj[stream_id](u))))
        r = self.drop(F.relu(self.block_norm[stream_id](
            self.block1[stream_id](v))))
        h = self.out_norm[stream_id](
            v + self.block2[stream_id](r))              # [B,128]
        return h

    hG = encode(E, 0)
    hC = encode(EC, 1)
    logits, aux = [], []
    for t in range(self.num_tasks):
        gt = torch.cat([hG.detach(), hC.detach(),
                        dcode.detach(),
                        self.task_code.weight[t].expand(B,-1)], -1)
        rho = self.gate(gt).sigmoid()                  # [B,128]
        zi = torch.cat([hG, rho*hC], -1)               # [B,256]
        logits.append(self.towers[self.cell_index(domain, t)](zi))
        aux.append(self.aux_heads[self.cell_index(domain,t)](
            rho * hC.detach()))
    return logits, aux, {"rho": rho, "hG": hG, "hC": hC}
```

Implementation must vectorize the `D×T` tower dispatch without using Python per-row scalar GPU synchronization. Return raw logits.

### 2.5 Parameter estimate

Approximate non-vocabulary parameters:
- two stream encoders, pair coefficients, condition MLP: 0.27M;
- six towers: 0.10M;
- gates, auxiliary heads and codes: 0.05M;
- norms/biases included in total.

KR expected total non-vocabulary parameter count: **0.42M ± 5%**. ML: **0.30M ± 5%** due to smaller `J` and `P`. Add `16*sum(V_f)` embedding parameters. Unit test asserts actual count falls within ±5% of computed architecture formula.

## 3. Loss, optimizer groups and special steps

### 3.1 Loss

For valid cells only:

`L_main = sum(valid_mask * BCEWithLogits(main_logits,y)) / valid_mask.sum()`.

`L_aux = sum(valid_mask * BCEWithLogits(aux_logits,y)) / valid_mask.sum()`.

`L_total = L_main + L_aux`. No domain reweighting. Tail batch uses its actual number of valid entries. If a batch lacks a positive for a cell, BCE remains valid and uses all observed labels; no pair sampling occurs.

### 3.2 Optimizer groups

Adam: `lr=1e-3`, `betas=(0.9,0.999)`, `eps=1e-8`.

| Group | Parameters | WD |
|---|---|---:|
| `embedding_full` | all categorical embeddings and age affine weight | `1e-5` KR / `1e-4` ML |
| `pair_coefficients` | direct `A_s[k,j]` coefficients | `1e-5` KR / `1e-4` ML |
| `dense_weights` | all Linear weights except explicitly listed below | same |
| `no_decay` | all biases, LayerNorm weights/biases, domain/task/field codes | `0` |
| `condition_final` | final zero-init conditioner projection | `0` |

No multiplicative low-rank factors exist. Direct pair coefficients receive ordinary WD; they cannot enter a two-factor all-zero stationary trap. Conditioner final projection has WD=0 to preserve its identity initialization during the first updates.

No LR scheduler in the 50-epoch tournament; fixed LR keeps comparison aligned with frozen protocol. EMA `rho=.999` updates after optimizer step. EMA is never used by gate or loss.

### 3.3 Single-step pseudocode

```python
optimizer.zero_grad(set_to_none=True)
main_logits, aux_logits, diag = model(batch)
loss_main = masked_bce(main_logits, batch.y, batch.valid_mask)
loss_aux  = masked_bce(aux_logits, batch.y, batch.valid_mask)
loss = loss_main + loss_aux
assert torch.isfinite(loss)
loss.backward()
assert_all_finite_grads(model)
optimizer.step()
ema.update(model)  # after optimizer.step
```

All pair indexing is deterministic and consumes no RNG. Dropout uses the scheme's isolated Torch generator. Validation runs in `eval()` under `no_grad()`.

## 4. Arms, budgets and CLI

### Stage 1 arms

| Arm | Dataset × seeds | Trajectories | Purpose |
|---|---|---:|---|
| `S1_DUAL_INTERACTION` | KR/ML × 2022,2023 | 4 | full model |
| `S1_LINEAR_PAIR_REPLACE` | KR/ML × 2022,2023 | 4 | matched interaction control |

Stage 1 total: 8 trajectories. KR 8–14 GB, 0.8–1.6 h/trajectory; ML 5–9 GB, 0.35–0.8 h/trajectory.

### Stage 2 arms

| Arm | Dataset × seeds | Trajectories |
|---|---|---:|
| `S1_DUAL_INTERACTION` | KR/ML × 2022–2026 | 10 |
| `S1_LINEAR_PAIR_REPLACE` | KR/ML × 2022–2026 | 10 |
| `S1_NO_CONDITION_STREAM` | KR/ML × 2022–2026 | 10 |

Stage 2 total: 30 trajectories. Expected 12–25 h per GPU-balanced scheme queue, based on Stage-1 measured throughput.

### CLI

```bash
python experiments/mdmt_architecture_tournament/scheme_1/examples/train.py \
  --dataset kuairand --arm S1_DUAL_INTERACTION --seed 2022 \
  --epochs 50 --batch-size 1024 --lr 1e-3 --ema-rho 0.999 \
  --precision fp32 --disable-amp --disable-tf32 \
  --data-manifest DATA_MANIFEST.json \
  --output experiments/mdmt_architecture_tournament/scheme_1/runs/kr_s1_dual_2022
```

ML uses `--dataset movielens`; control uses `--arm S1_LINEAR_PAIR_REPLACE`. The CLI rejects any `--test` or checkpoint-save option.

## 5. Per-epoch activation diagnostics

| Module | Scalar(s) | Alert |
|---|---|---|
| Explicit interaction | `cross_energy_ratio = ||cross||²/(||cross||²+||linear||²+1e-12)` | `<1e-4` or `>0.95` |
| Conditional affine | mean `abs(gamma-1)+abs(beta)` | `<1e-4` after E5 = silent identity; `>3` = unstable |
| Fusion gate | mean gate SD over batch; mean entropy normalized by `log(128)` | SD `<1e-4` or normalized entropy `>0.999` for 3 epochs |
| Shared stream | mean `||hG||₂` | `<1e-4` or nonfinite |
| Conditional stream | mean `||hC||₂` | `<1e-4` or nonfinite |

These are computed from tensors already produced by forward; no extra forward. Alerts mark run status `MODULE_COLLAPSE`, not automatic deletion.

## 6. Pre-launch tests (`tests/test_scheme_1.py`)

1. KR real first batch: logits `[B,2]`, aux `[B,2]`, finite forward/backward.
2. ML real first batch: only valid `00/10/11` cells, no `01` tensor contribution; finite gradients.
3. Pair count assertion: KR `561`, ML `28`; pair tensor exact ordering `f<g`.
4. Pair formula test against manually computed two-field example.
5. Conditional input detach: conditioner input has no gradient to its detached content/context copies; transformed live embedding receives nonzero main-loss gradient.
6. Auxiliary detach: auxiliary loss produces no gradient in `hC` or embedding through auxiliary path, but does produce gate and auxiliary-head gradients.
7. Gate detach: main gate input does not backpropagate through detached `hG/hC`; main prediction path still updates both streams.
8. Identity init: initial `gamma==1`, `beta==0` within `1e-7`.
9. WD exemption: one optimizer step with zero data gradient leaves `condition_final`, biases, LN affine and codes unchanged; pair coefficients and embeddings follow configured decay.
10. `S1_LINEAR_PAIR_REPLACE` changes only pair operator; parameter count and output shape equal primary.
11. `S1_NO_CONDITION_STREAM` yields exactly the shared-stream-only tower input.
12. Same seed/batch produces bitwise-identical eval logits on deterministic CPU; CUDA deterministic smoke test within exact supported kernel set.
13. Fast EMA first update equals `rho*initial + (1-rho)*updated_online`.
14. Nonfinite inputs, out-of-range domain, and invalid categorical IDs raise explicit errors.

## 7. Engineering and numerical risk controls

- **Pair tensor peak memory:** create `[B,J,16]` in FP32 and stream each stream sequentially; do not materialize `[B,F,F,16]`. For KR B=1024, one pair tensor is about 36.8 MiB. Reuse buffer after shared stream before conditional stream.
- **Python loop overhead:** precompute pair index tensors and use `index_select`/`einsum`; do not loop over pairs in Python on GPU.
- **Cross scale:** divide by `sqrt(J)`, LayerNorm each cross vector, monitor energy ratio.
- **Gate saturation:** sigmoid output clamp only for numerical stability `[1e-6,1-1e-6]`; do not add entropy regularization.
- **Gradient spikes:** assert finite gradients; deterministic global norm clip at 5.0 for this scheme only, report pre/post norm. If clipping occurs in >20% of steps, set run flag `FREQUENT_CLIP`.
- **Data type:** force embedding IDs int64 and activations float32.
- **Cell dispatch:** precompute row indices per domain; avoid `.item()` inside forward.
- **Atomic outputs:** write epoch JSON to temp then `os.replace`; `_SUCCESS.json` only after all 50 epochs and CSV flush.

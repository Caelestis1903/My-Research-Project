# Scheme 2 — Input-Diverse Conditional Function Ensemble

**Arm IDs:** `S2_FUNCTION_ENSEMBLE`, `S2_EQUAL_CAPACITY_SINGLE_WIDE`, `S2_NO_ROUTER`  
**Model family:** three input-diverse neural functions, each with independent deep weights and six independent heads; sample-conditioned logit mixture.

## 1. Positioning and falsifiable hypotheses

### H1 — Input-level diversity creates useful ranking complementarity
Three functions with shared/private embedding coordinates and independent deep weights produce a fused selected Macro AUC above the strongest individual member.

### H2 — Conditional logit fusion exploits cross-domain function complementarity
The learned router improves KR d2 while retaining d1/Traffic and improves ML task/domain cells relative to equal-weight function averaging.

### H3 — Multiple narrow functions beat one equally sized dense function
The ensemble improves over a single-wide control with matched or slightly larger total parameter count, showing that function decomposition contributes beyond raw capacity.

**Matched controls**
- `S2_EQUAL_CAPACITY_SINGLE_WIDE`: one model with 32-dimensional embeddings and one deep trunk; width chosen to match or exceed total dense parameters; six independent towers. Full formula in Section 2.5.
- `S2_NO_ROUTER`: Stage-2 ablation; retain all three members and replace learned weights with exact `1/3` logits averaging. Same forward cost for members, no router contribution.

## 2. Exact PyTorch architecture

### 2.1 Input adapter

KR `F=34` categorical fields, ML 7 categorical + one age token (`F=8`). Each member receives 16 dimensions per field:
- shared embedding: 8 dimensions per field;
- member-private embedding: 8 dimensions per field;
- concatenated member token: 16 dimensions.

For each categorical field:
`E_shared[f] = Embedding(V_f,8)`, `E_private[k,f] = Embedding(V_f,8)`.
`e_f^(k) = cat(E_shared[f](id), E_private[k,f](id))`.
Age token similarly concatenates shared 8-D and member-private 8-D affine projections of standardized age.

Member input `x_k = flatten(E_k)`: KR `[B,544]`, ML `[B,128]`.

### 2.2 Module table

| Module | Dimensions | Norm/activation/dropout | Initialization |
|---|---|---|---|
| Shared embeddings | `V_f×8` | none | Normal(0,.02) |
| Private embeddings | `3×V_f×8` | none | Normal(0,.02) |
| Age shared/private | `1→8` each | none | Normal(0,.02), bias 0 |
| Member layer 1 | `P→192` | LN192, GELU, Dropout(.3) | Xavier |
| Member layer 2 | `192→128` | LN128, GELU, Dropout(.3) | Xavier |
| Member residual projection | `192→64` | linear shortcut | Xavier |
| Member layer 3 | `128→64` plus projected residual | LN64, GELU, Dropout(.3) | Xavier |
| Independent towers | six/member: `64→64→1` | LN64, ReLU, Dropout(.3) | Xavier/Kaiming |
| Router input projection | `P→32` | LN32, GELU, no dropout | Xavier |
| Router hidden | `56→32` | LN32, GELU, no dropout | Xavier |
| Router output | `32→3` | softmax | Xavier, zero bias |

### 2.3 Member forward

For each `k∈{0,1,2}`:

`h1_k = Dropout(.3)(GELU(LN192(W1_k x_k+b1_k)))`, `[B,192]`.

`h2_k = Dropout(.3)(GELU(LN128(W2_k h1_k+b2_k)))`, `[B,128]`.

`h3_k = Dropout(.3)(GELU(LN64(W3_k h2_k + R_k h1_k+b3_k)))`, `[B,64]`.

Each member has six independent towers:
`z_kdt = Linear(64,1)(Dropout(.3)(ReLU(LN64(Linear(64,64)(h3_k)))))`.

Tower selection uses `domain` and task index. Output member logits `Z:[B,T,K]` after stacking member axis; invalid ML `01` masked by worker.

### 2.4 Router and fused logits

Router input:
`xbar = mean_k(x_k)` with shape `[B,P]`.
`u = GELU(LN32(Linear(P,32)(xbar.detach())))`.
For each domain/task cell:
`g = cat(u, domain_code[domain], task_code[t])`, dimension `32+16+8=56`.
`pi = softmax(Linear(32,3)(GELU(LN32(Linear(56,32)(g)))))`.

Fused raw logit:
`z_fused[b,t] = sum_k pi[b,t,k] * Z[b,t,k]`.
Return fused logits, member logits and `pi`. The router reads detached member input and never backpropagates into member embeddings through its conditioning path. The member logits in the fusion loss remain live in the representation branch.

### 2.5 Capacity control architecture

Single-wide control uses:
- embedding dimension 32 per categorical field (same total embedding table parameters as 8 shared + 3×8 private);
- one input vector `P=F×32`;
- one trunk `P→w→256→128` with LN/GELU/Dropout(.3), plus residual `w→128`;
- six independent towers `128→64→1`.

Choose width:
- KR `w=320`;
- ML `w=336`.

The parameter-count test asserts control dense parameters are within `[-2%,+8%]` of ensemble dense parameters. Embedding parameter count is exactly equal, excluding padding rows which follow same rule.

### 2.6 PyTorch-style forward pseudocode

```python
def forward(self, ids, age, domain, training=True):
    member_inputs = []
    for k in range(3):
        toks = []
        for f in range(self.num_sparse_fields):
            es = self.shared_emb[f](ids[:, f])          # [B,8]
            ep = self.private_emb[k][f](ids[:, f])      # [B,8]
            toks.append(torch.cat([es, ep], -1))        # [B,16]
        if self.has_age:
            a = self.standardize_age(age)
            es_a = a[:,None] * self.age_shared_w + self.age_shared_b
            ep_a = a[:,None] * self.age_private_w[k] + self.age_private_b[k]
            toks.append(torch.cat([es_a, ep_a], -1))
        E = torch.stack(toks, 1)                        # [B,F,16]
        xk = E.flatten(1)                               # [B,P]
        member_inputs.append(xk)

    member_logits = []
    for k, xk in enumerate(member_inputs):
        h1 = self.drop(F.gelu(self.ln1[k](self.fc1[k](xk))))
        h2 = self.drop(F.gelu(self.ln2[k](self.fc2[k](h1))))
        h3 = self.drop(F.gelu(self.ln3[k](
            self.fc3[k](h2) + self.skip[k](h1))))
        member_logits.append(self.dispatch_six_towers(k,h3,domain))
    Z = torch.stack(member_logits, dim=-1)              # [B,T,3]

    xbar = torch.stack(member_inputs,0).mean(0).detach()
    u = F.gelu(self.router_ln0(self.router_in(xbar)))   # [B,32]
    pi_list = []
    for t in range(self.num_tasks):
        g = torch.cat([u, self.domain_code(domain),
                       self.task_code[t].expand(len(domain),-1)], -1)
        pi_list.append(self.router_out(
            F.gelu(self.router_ln1(self.router_hidden(g)))).softmax(-1))
    pi = torch.stack(pi_list,1)                         # [B,T,3]
    fused = (pi * Z).sum(-1)                            # [B,T]
    return fused, Z, pi
```

Router hidden and output have no dropout. Return raw logits; no sigmoid in model.

### 2.7 Parameter estimate

Dense non-vocabulary parameters:
- three member trunks: approximately 0.30M KR / 0.24M ML;
- 18 towers: approximately 0.20M;
- router and codes: approximately 0.05M.
Expected total **0.55M KR / 0.30M ML ±5%** (actual count must be calculated from instantiated model).

Embedding parameters: `32*sum(V_f)` for both datasets, exactly twice the original 16-D table size.

## 3. Loss, optimizer groups and special training steps

### 3.1 Ordinary member step schedule

Every four optimizer steps:
- steps with `global_step % 4 != 3`: ordinary single-member step;
- step with `global_step % 4 == 3`: joint ensemble step.

Member assignment for each row is deterministic and domain/label independent:

`member = hash64(seed, epoch, row_id, namespace="member_assign") % 3`.

Use a cryptographic or fixed integer hash with specified byte order; never Python's randomized `hash()`. This sampler consumes its own deterministic stream.

Ordinary step computes only assigned member logits. For each valid row/task:
`L_ordinary = sum BCEWithLogits(z_assigned,y) / valid_count`.
Shared embeddings receive gradients from assigned member; private embeddings and trunk of that member receive gradients. Router is not run.

### 3.2 Joint step

Compute all member logits `Z`. Define:

`L_members = mean_{b,t,k valid} BCEWithLogits(Z[b,t,k], y[b,t])`.

For representation gradient:
`z_rep = sum_k pi.detach()[...,k] * Z[...,k]`.

For router gradient:
`z_router = sum_k pi[...,k] * Z[...,k].detach()`.

Detached member utility:
`q = softmax(-detach(BCEWithLogits(Z,y))/0.5, dim=-1)`.

`L_sem = -mean(sum_k q*log(pi+1e-8))`.

`L_model = 0.5*L_members + 0.5*masked_BCE(z_rep,y)`.
`L_router = 0.5*masked_BCE(z_router,y) + 0.5*L_sem`.
`L_joint = L_model + L_router`.

This guarantees every member receives direct label supervision; router gets current-example semantic supervision; no auxiliary gradient leaks through detached logits or detached input features.

### 3.3 Optimizer groups

Adam `lr=1e-3`, betas `(0.9,0.999)`, eps `1e-8`.

| Group | Parameters | WD |
|---|---|---:|
| `shared_embeddings` | all shared 8-D tables | `1e-5` KR / `1e-4` ML |
| `private_embeddings` | all three private 8-D tables | same |
| `dense_weights` | all member linear weights | same |
| `tower_weights` | all tower weights | same |
| `router_no_decay` | router biases, LN affine, domain/task codes | `0` |
| `bias_no_decay` | all other biases | `0` |
| `age_bias_no_decay` | all age biases | `0` |

There are no low-rank multiplicative factors. Full shared and private embedding tables receive WD. Fixed LR, no scheduler. EMA `rho=.999` updates after each optimizer step; it is not used for member routing or utility labels.

### 3.4 Full step pseudocode

```python
if global_step % 4 != 3:
    assigned = deterministic_member_assignment(batch.row_id, seed, epoch)
    optimizer.zero_grad(set_to_none=True)
    logits = model.forward_members(batch, members=assigned)
    loss = masked_bce(logits, batch.y, batch.valid_mask)
else:
    optimizer.zero_grad(set_to_none=True)
    fused, Z, pi = model(batch)
    L_members = masked_member_bce(Z, batch.y, batch.valid_mask)
    z_rep = (pi.detach() * Z).sum(-1)
    z_router = (pi * Z.detach()).sum(-1)
    q = softmax(-per_member_bce(Z,batch.y).detach()/0.5, dim=-1)
    L_sem = -(q * (pi+1e-8).log()).sum(-1).mean()
    loss = (0.5*L_members + 0.5*masked_bce(z_rep,batch.y)
            + 0.5*masked_bce(z_router,batch.y)
            + 0.5*L_sem)
loss.backward()
assert_all_finite_grads(model)
optimizer.step()
ema.update(model)
```

The exact ordinary-step subset forward must not allocate outputs for unassigned members. Joint-step extra compute is limited to 25% of steps.

## 4. Arms, budgets and CLI

### Stage 1

| Arm | Dataset × seeds | Trajectories |
|---|---|---:|
| `S2_FUNCTION_ENSEMBLE` | KR/ML × 2022,2023 | 4 |
| `S2_EQUAL_CAPACITY_SINGLE_WIDE` | KR/ML × 2022,2023 | 4 |

### Stage 2

| Arm | Dataset × seeds | Trajectories |
|---|---|---:|
| `S2_FUNCTION_ENSEMBLE` | KR/ML × 2022–2026 | 10 |
| `S2_EQUAL_CAPACITY_SINGLE_WIDE` | KR/ML × 2022–2026 | 10 |
| `S2_NO_ROUTER` | KR/ML × 2022–2026 | 10 |

KR memory 8–14 GB, 0.8–1.6 h/trajectory; ML 5–10 GB, 0.35–0.9 h/trajectory. Full ensemble inference costs three members; training average compute is reduced by member assignment.

### CLI

```bash
python experiments/mdmt_architecture_tournament/scheme_2/examples/train.py \
  --dataset kuairand --arm S2_FUNCTION_ENSEMBLE --seed 2022 \
  --epochs 50 --batch-size 1024 --lr 1e-3 --ema-rho 0.999 \
  --joint-period 4 --member-count 3 \
  --precision fp32 --disable-amp --disable-tf32 \
  --output experiments/mdmt_architecture_tournament/scheme_2/runs/kr_s2_2022
```

For control use `--arm S2_EQUAL_CAPACITY_SINGLE_WIDE`; Stage 2 ablation uses `--arm S2_NO_ROUTER`.

## 5. Per-epoch activation diagnostics

| Module | Scalar(s) | Alert |
|---|---|---|
| Member diversity | mean pairwise cosine of centered member logits per cell | `>0.995` for 5 epochs = function collapse |
| Member quality | per-member Macro AUC and BCE | any member worse than random AUC `<0.5` at E10 |
| Router | mean normalized entropy `H(pi)/log(3)` and per-member mean weight | entropy `>0.999` or any member mean `<1e-4` for 3 epochs |
| Private embeddings | ratio `||E_private||₂/(||E_shared||₂+1e-12)` | `<1e-4` for any member after E5 |
| Assignment | fraction rows assigned to each member | deviation from `1/3` greater than 0.03 per epoch |

All values derive from existing logits, parameters and assignment counts; no extra forward.

## 6. Pre-launch tests (`tests/test_scheme_2.py`)

1. KR forward produces member logits `[B,2,3]`, fused logits `[B,2]`, `pi [B,2,3]`.
2. ML valid cells `00/10/11`; invalid `01` excluded from all loss denominators.
3. All three members receive finite gradients on joint step.
4. Ordinary step updates only assigned member private embeddings/trunk plus shared embeddings; other private members remain bitwise unchanged.
5. Router input detach: router conditioning loss has no gradient through `xbar` into any embedding.
6. Router BCE gradient updates router weights; detached member logits receive no router-loss gradient.
7. Representation fusion gradient updates member logits but not router through `pi.detach`.
8. `q` is detached; no gradient to per-member utility calculation.
9. Assignment is stable across repeated calls and independent of Python hash randomization; all members are within 3% of one-third over a large synthetic row set.
10. Equal-capacity control embedding parameter count equals ensemble embedding count exactly; dense count within declared tolerance.
11. `S2_NO_ROUTER` equals arithmetic mean of member logits exactly within `1e-7`.
12. WD=0 biases/LN/router codes unchanged under zero-gradient step; all embedding tables decay according to configured WD.
13. Same seed yields deterministic eval outputs and member assignments.
14. EMA update follows post-step formula and does not alter online weights.

## 7. Engineering and numerical risk controls

- **Three-member memory:** sequentially construct/forward each member in ordinary steps; joint step holds all member activations. Use `torch.utils.checkpoint` only if Stage-0 measured activation memory exceeds 12 GB, and apply identically to primary/control.
- **Sparse embedding gradients:** use dense embeddings and FP32 to preserve Adam/WD semantics; do not switch to sparse Adam.
- **Member starvation:** deterministic row hash assignment is domain/label independent; assert per-member coverage every epoch.
- **Router collapse:** direct member BCE on every joint step plus detached current-example utility labels; no entropy bonus.
- **Correlated functions:** monitor centered logit cosine and individual AUC; do not add random perturbation to force diversity.
- **Output scale:** fuse raw logits, not probabilities; report member and fused LL/AUC.
- **Gradient imbalance:** record member gradient norms; clip global norm at 5.0 only if any member exceeds threshold, and record clipping frequency.
- **RNG isolation:** member assignment hash, dropout generator, initialization generator and validation are separate namespaces.
- **Deterministic dispatch:** group rows by domain with stable index order; no GPU `.item()` branching.

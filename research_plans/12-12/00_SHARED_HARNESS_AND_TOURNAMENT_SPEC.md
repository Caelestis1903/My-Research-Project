# MDMT Architecture Tournament — Shared Harness & Tournament Specification

**Suite slug:** `mdmt_architecture_tournament`  
**Scope:** one immutable shared harness plus three isolated architecture implementations.  
**Primary endpoints:** Validation six-cell Macro AUC; LogLoss is a separate co-primary diagnostic.  
**Data access:** frozen Train/Validation inputs only; `test_access_count` must remain exactly zero.

## 0. Immutable research contract

### 0.1 Data and provenance locks

Read-only inputs are limited to:

- `DATA_MANIFEST.json`
- `train_validation_inputs/kuairand/{features.json,train_x.npy,train_y.npy,train_row_ids.npy,validation_x.npy,validation_y.npy,validation_row_ids.npy}`
- `train_validation_inputs/movielens/{features.json,train_x.npy,train_y.npy,train_row_ids.npy,validation_x.npy,validation_y.npy,validation_row_ids.npy}`

Expected hashes:

| Dataset | `data_hash` |
|---|---|
| KuaiRand-Pure | `d04c8460dea7b817ff99f30e4bb38922dece4b284b86ff46502c98ea1f33dca3` |
| MovieLens-1M | `1cdbb70149262dd98ec8147132d8573ba4c8da9a4a12142a1df55da0f409da8b` |

Before any tensor allocation, verify manifest hash, each file hash, row counts, schema, row-id uniqueness, label validity, and train/validation disjointness. Any mismatch is a hard error. The loader must not contain a Test path, Test filename glob, or Test dataset constructor. `test_access_count` is initialized to zero and never incremented; assert it remains zero at process exit.

KR schema is 33 non-domain sparse fields plus `domain_indicator`, 34 fields total. ML is 6 non-domain sparse fields plus `domain_indicator` and continuous `age`; represent age as one 16-dimensional token. The ML task `01` cell is structurally absent because labels are nested; do not synthesize it.

### 0.2 Write boundary

All new artifacts are confined to:

```text
experiments/mdmt_architecture_tournament/
research_report/mdmt_architecture_tournament/
```

Do not modify historical experiment directories, public data, source datasets, existing baseline code, or `mdmt_research_context`. Runtime outputs go under each scheme's `runs/` and `reports/` inside the suite. No model weights, gradients, optimizer states, or resumable checkpoints may be serialized. Allowed files are atomic JSON manifests, per-epoch JSON metrics, CSV metric tables, `_SUCCESS.json`, scalar diagnostics, and aggregate tables.

### 0.3 Numerical determinism

- All model and loss arithmetic is FP32.
- Disable AMP, autocast, TF32, cudnn benchmark, and nondeterministic kernels. Set deterministic algorithms where supported; fail loudly on unsupported nondeterministic operations.
- Per epoch row order is generated exactly by `np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,1,1,1,epoch])))`. Use a local generator; do not consume global RNG state.
- Initialization, dropout, sampler, pair sampler, and augmentation (none in these three schemes) use independent generators derived from stable seed namespaces. Never let validation evaluation consume training RNG.
- Set Python, NumPy, CPU Torch, and CUDA seeds. Record all generator seed derivations.
- Fast EMA is updated after each optimizer step, from updated online parameters: `ema <- rho*ema + (1-rho)*online`, `rho=0.999`. Buffers: copy integer buffers; EMA floating buffers only if explicitly declared. EMA is inference-only and never enters training, routing, auxiliary labels, or loss.
- EMA starts as an exact clone of initialized online parameters before the first update. Evaluate online and EMA separately. EMA metrics never replace the online checkpoint-selection decision unless the run configuration explicitly declares `selection_view="ema"`; all tournament arms use online selection and report EMA as a secondary paired readout.

## 1. Directory tree and interface contract

```text
experiments/mdmt_architecture_tournament/
├── common/
│   ├── __init__.py
│   ├── config.py                  # frozen protocol constants and schema
│   ├── data_whitelist.py          # hash-checked, read-only loader
│   ├── row_order.py               # exact PCG64 epoch permutations
│   ├── seed_streams.py            # namespace-separated RNG
│   ├── baseline_lock.json         # hashes, protocol IDs, reusable baseline IDs
│   ├── baseline_reuse.py          # validates and imports historical metric records
│   ├── model_api.py               # Protocol / dataclasses
│   ├── worker.py                  # single shared train/eval loop
│   ├── ema.py                     # common Fast EMA
│   ├── metrics.py                 # six-cell AUC/LL + aggregate metrics
│   ├── selection.py               # earliest maximum unrounded Macro AUC
│   ├── paired_stats.py            # paired seed statistics and leave-one-out
│   ├── tournament.py              # Stage 0/1/2 routing
│   ├── atomic_io.py               # atomic writes and schema validation
│   └── tests/
│       ├── test_data_whitelist.py
│       ├── test_row_order.py
│       ├── test_ema.py
│       ├── test_metrics_selection.py
│       ├── test_paired_stats.py
│       └── test_no_test_access.py
├── scheme_1/
│   ├── model.py
│   ├── losses.py
│   ├── optimizer.py
│   ├── diagnostics.py
│   ├── config.yaml
│   ├── examples/train.py
│   ├── tests/test_scheme_1.py
│   ├── runs/
│   └── reports/
├── scheme_2/
│   ├── model.py
│   ├── losses.py
│   ├── optimizer.py
│   ├── member_schedule.py
│   ├── diagnostics.py
│   ├── config.yaml
│   ├── examples/train.py
│   ├── tests/test_scheme_2.py
│   ├── runs/
│   └── reports/
├── scheme_3/
│   ├── model.py
│   ├── losses.py
│   ├── pair_sampler.py
│   ├── optimizer.py
│   ├── diagnostics.py
│   ├── config.yaml
│   ├── examples/train.py
│   ├── tests/test_scheme_3.py
│   ├── runs/
│   └── reports/
└── tournament/
    ├── tournament_routing.json
    ├── run_matrix.json
    └── final_comparison.csv

research_report/mdmt_architecture_tournament/
├── 00_TOURNAMENT_PROTOCOL.md
├── stage_0_preflight.json
├── stage_1_screening_summary.md
├── stage_2_confirmation_summary.md
└── final_decision.md
```

### 1.1 Shared model API

All schemes implement this exact API; the shared worker imports only this interface:

```python
@dataclass
class Batch:
    x: torch.Tensor             # [B,F] integer IDs plus continuous fields in schema-defined columns
    y: torch.Tensor             # [B,T], absent cells masked by valid_mask
    domain: torch.Tensor        # [B], int64 in [0,D)
    row_id: torch.Tensor        # [B], int64
    valid_mask: torch.Tensor    # [B,T], bool

@dataclass
class ModelOutput:
    logits: torch.Tensor        # [B,T], raw logits; invalid cells set to 0 and masked in loss
    aux: dict[str, torch.Tensor]
    diagnostics: dict[str, torch.Tensor]

def build_model(dataset_spec, scheme_config, seed, device) -> torch.nn.Module: ...
def forward_batch(model, batch, *, training: bool) -> ModelOutput: ...
def compute_loss(output, batch, model, loss_config, step_context) -> tuple[torch.Tensor, dict]: ...
def build_optimizer(model, optimizer_config) -> torch.optim.Optimizer: ...
def post_optimizer_step(model, optimizer, step_context) -> None: ...
def collect_diagnostics(model, output, batch, loss_parts, epoch) -> dict[str, float]: ...
```

`forward_batch` returns raw logits, never sigmoid probabilities. `compute_loss` returns a scalar mean loss over the exact declared reduction denominator and detached scalar parts. Scheme-specific state (pair indices, member schedule) lives in `step_context`, never in global mutable state. Worker owns optimizer stepping, EMA stepping, validation, atomic logging, and selection.

### 1.2 Worker step order

1. Fetch batch from frozen Train row permutation.
2. Build scheme-specific step context from independent RNG namespace.
3. `optimizer.zero_grad(set_to_none=True)`.
4. Run `forward_batch(training=True)`.
5. Run `compute_loss`; assert finite scalar and finite component scalars.
6. `loss.backward()`; assert all present gradients finite.
7. Optional deterministic global grad-norm clip only where scheme spec says so; record pre/post norms.
8. `optimizer.step()`.
9. Run `post_optimizer_step` (no extra training feedback).
10. Update Fast EMA from updated online model.
11. Accumulate diagnostics without extra model forward.
12. At epoch end, evaluate online and EMA on Validation in fixed row-id order, no shuffle, `eval()` and `no_grad()`. No Test call exists.

## 2. Unified evaluation protocol

### 2.1 Training

| Setting | KR | ML |
|---|---:|---:|
| Batch | 1024 | 1024 |
| Tail batch | natural remainder, never drop | natural remainder, never drop |
| Epochs | 50 | 50 |
| Optimizer base LR | `1e-3` | `1e-3` |
| Dropout | scheme-specific fixed positions | scheme-specific fixed positions |
| Precision | FP32 | FP32 |
| Fast EMA | `rho=0.999` | `rho=0.999` |
| Train shuffle | exact PCG64 rule | exact PCG64 rule |

No class balancing, domain reweighting, row duplication, or domain-specific hard-coded logic. Missing labels are represented by `valid_mask`; ML's absent `01` cell is excluded from all denominators.

### 2.2 Metrics and selection

At each epoch, compute each valid cell's ROC AUC and mean binary log loss. Macro AUC is the arithmetic mean of the six KR cells and the five valid ML cells (ML `01` omitted from numerator and denominator). Use unrounded float64 accumulator values for selection. Ties select the earliest epoch.

Report:
- per-cell AUC and LogLoss;
- domain means `d0/d1/d2`;
- task means `t0/t1`;
- Macro AUC and Macro LogLoss (unweighted valid-cell means);
- Traffic AUC using natural validation row counts;
- Pooled AUC over all valid predictions, with dataset/task definition explicit;
- E10 and E50 values;
- selected epoch, online and EMA;
- paired seed deltas, sample SD, nominal two-sided 95% t interval, win count, and leave-one-seed-out means.

For KR, Traffic AUC is computed on all valid validation rows with their original natural frequency. For ML, report the analogous natural-frequency pooled/traffic metric, clearly labeled. Never combine task logits into one pooled AUC without recording task identity.

### 2.3 Validation split for Stage 1

Stage 1 uses:
- KR: a deterministic internal holdout carved only from Train, stratified by domain × task label pattern and row-id hash; 5% of Train rows, fixed once for all schemes and baselines. The remaining 95% is the Stage-1 fitting set. This split is not the official 80/10/10 Validation.
- ML: the frozen official Validation split, as requested.
- Stage 2: full frozen Train and official frozen Validation on both datasets.

The KR internal holdout is created using a dedicated split seed `20261212`; it must be disjoint from fitting rows and Test remains inaccessible. Record its row-id hash. All schemes share exactly the same internal holdout.

### 2.4 Reusable and one-time baselines

**Zero-retrain historical KR references** (reuse only after validating protocol ID, SHA-256, row-order hash, seed set, metric definition, and selected-epoch rule):
- `S2_M3_WD`
- `A2_HG_SHADOW_EMA`
- `S2_HG_WD1E5_MS`

The exact source artifacts and hashes are captured in `common/baseline_lock.json`; no path or hash may be guessed. If any artifact fails validation, mark it unavailable and report the failure. Do not silently retrain it.

**Global one-time new same-protocol baselines:**
- ML `M3 WD` (batch 1024, LR 1e-3, dropout 0.3, 50 epochs, Fast EMA 0.999).
- ML `HyperGate WD` under the same protocol.
- KR internal-holdout baseline versions of the above only if the historical artifacts do not include the exact Stage-1 fitting/holdout protocol.
- Any baseline needed by multiple schemes is run once by `common/baseline_worker.py` (add this file to `common/`), then all schemes read the immutable result record.

The supplied KR HyperGate WD Fast value `0.697946` and M3 WD Fast value `0.697741` are reference checks, not substitutes for row-hash-verified paired seed artifacts. ML's `M3oE Online 0.756665` and historical Test number are contextual references; do not treat a historical Test metric as a Stage-2 result.

## 3. Three-stage tournament matrix

### Stage 0 — shared harness and scheme pre-flight

GPU long training: **0 trajectories**. Run CPU unit tests and one-batch forward/backward on CPU where possible; then optional single-batch CUDA smoke test (not an epoch). Required:
- all common tests pass;
- all three scheme tests pass on KR and ML synthetic + real first batch;
- raw logits finite and shape-correct;
- gradient boundary tests exact;
- no Test path opened;
- write boundary verified by a filesystem allowlist test;
- same input batch yields deterministic output under fixed seed;
- optimizer group audit passes;
- EMA update ordering test passes.

Stage 0 produces `stage_0_preflight.json`. A scheme failing tests is blocked from Stage 1 until fixed; the other schemes proceed independently.

### Stage 1 — equal-budget screening

Seeds: `2022, 2023`. Each scheme runs exactly:
- KR internal-Train-holdout: full primary arm + one key matched control.
- ML official Validation: full primary arm + one key matched control.

That is **8 trajectories per scheme**, **24 scheme trajectories total**. Global one-time baselines are excluded from the 24 and run once only if not reusable. Each trajectory is 50 epochs, so 1,200 scheme-epochs total.

| Scheme | Primary | Matched control |
|---|---|---|
| 1 | `S1_DUAL_INTERACTION` | `S1_LINEAR_PAIR_REPLACE` |
| 2 | `S2_FUNCTION_ENSEMBLE` | `S2_EQUAL_CAPACITY_SINGLE_WIDE` |
| 3 | `S3_RANK_CAL_DECOUPLED` | `S3_RANK_CAL_COUPLED_GRAD` |

Two RTX 3090 cards: assign one complete dataset/seed worker per GPU; never split one model across GPUs. Target per trajectory:
- KR S1/S2/S3: 0.8–1.6 h, 8–14 GB;
- ML S1/S2/S3: 0.35–0.9 h, 5–10 GB.
The 24 trajectories represent 12 dataset/seed/arm pairs per scheme. At two GPUs with balanced queueing, estimated wall time is **8–12 h** including validation and one-time baseline gaps, assuming measured Stage-0 throughput is at least 1,000 KR rows/s per GPU and 1,500 ML rows/s per GPU. These are planning estimates; Stage 0 must benchmark 200 warm-up steps and update the queue estimate before launch. If measured throughput misses the envelope, preserve equal trajectories and report the recalculated wall time rather than reducing epochs.

### Stage 1 routing rules

Machine-readable defaults in `tournament/tournament_routing.json`:

- Scheme passes only if, on **both datasets**, primary minus its matched control is positive in both seeds for Macro AUC, and mean paired gain is at least `+0.0010`.
- Both datasets must have all valid cells above `-0.0010` mean paired delta.
- At least one dataset must show mean primary-vs-control `>= +0.0015`.
- At least one of the two seeds on each dataset must improve Macro AUC by `>= +0.0010`.
- The primary must also be positive against the strongest same-protocol baseline on both datasets, with mean delta `>= +0.0005`; this is a screening gate, not the final SOTA gate.
- No NaN/Inf, no data hash mismatch, no test access, and no silent module-collapse alarm.

Rank passing schemes by (1) minimum of the two dataset mean gains over matched control, (2) mean of the two gains, (3) six-cell minimum delta, (4) lower measured wall time. If all pass, advance the top two by default; the third advances only if GPU budget remains after preserving both top candidates' full Stage-2 core arms. A scheme that fails its own gate is stopped independently and cannot block another.

### Stage 2 — five-seed confirmation

Seeds `2022–2026`; both datasets; full Train and official Validation; all runs 50 epochs. Each qualified scheme runs:
- primary arm, 5 seeds × 2 datasets = 10 trajectories;
- its matched control, 5 × 2 = 10 trajectories;
- one core ablation, 5 × 2 = 10 trajectories.

Thus **30 trajectories per scheme**, **60 if two schemes advance**, **90 if all three advance**. Core ablation:
- S1: `S1_NO_CONDITION_STREAM` (retain explicit interaction + shared stream + six towers).
- S2: `S2_NO_ROUTER` (equal-weight logit mean, retain three input-diverse members).
- S3: `S3_NO_SHARED_GRADIENT_BRIDGE` (same ranking objective, remove `D*q_d` scaling; forward unchanged).

Final qualification against the strongest published baseline on each dataset:
- paired mean `ΔMacro AUC >= +0.0030`;
- at least 4/5 paired seeds positive;
- every leave-one-seed-out mean positive;
- all six KR cell mean deltas `>= -0.0010`; all five valid ML cell mean deltas `>= -0.0010`;
- positive net increment against same-protocol strong baseline and matched-capacity control;
- report LogLoss independently; a LogLoss gain cannot compensate for an AUC failure.
A scheme is called **dual-dataset SOTA-qualified** only if it passes both datasets independently.

### Stage 2 compute budget

Planning estimate per scheme:
- KR 30 trajectories × 0.8–1.6 h;
- ML 30 trajectories × 0.35–0.9 h.
For two schemes on two GPUs, balanced wall clock is approximately **24–40 h**, plus one-time baselines if missing. Three schemes: **36–60 h**. GPU memory target 8–14 GB KR, 5–10 GB ML. Actual measured Stage-1 throughput replaces these estimates before Stage-2 launch. Runs are sequentially queued per GPU; do not oversubscribe VRAM.

## 4. Tournament routing JSON contract

` t ournament_routing.json` (filename has no spaces) must contain:
- `stage`, `seeds`, `datasets`, `arms`, `paired_control`, `baseline_ids`;
- `stage1_gates` exactly as above;
- `stage2_gates` exactly as above;
- `advance_limit`, default 2;
- `per_scheme_status` in `{BLOCKED_PREFLIGHT, READY, RUNNING, ADVANCE, STOPPED, CONFIRMED, SOTA_QUALIFIED}`;
- `test_access_count_required: 0`;
- `data_hashes`;
- `artifact_write_allowlist`.

Tournament logic reads JSON only; it does not infer missing values. Missing metrics produce `INCOMPLETE`, never implicit pass.

## 5. Independent reviewer public acceptance gate

Reviewer checks before any Stage 1 GPU launch:
1. Only the two declared datasets and exact frozen files are loaded.
2. Hashes and row IDs match.
3. `test_access_count == 0` in every manifest and aggregate.
4. FP32; AMP/TF32 disabled.
5. Exact epoch row-order generator and independent RNG streams.
6. Natural tail batches retained.
7. ML `01` excluded everywhere.
8. Online selection uses unrounded Macro AUC and earliest tie.
9. E10/E50 reported; six-cell AUC/LL present.
10. Traffic/Pooled/Macro definitions are explicit.
11. EMA update is post-optimizer and inference-only.
12. No model/gradient/optimizer checkpoint is written.
13. Atomic file writes; interrupted run cannot leave `_SUCCESS.json`.
14. All three schemes use the same worker, data loader, metric implementation and validation schedule.
15. Same-protocol baselines are globally shared and trained once.
16. Each scheme's matched control preserves its declared parameter/capacity budget.
17. Scheme-specific stop-gradient tests are exact.
18. Optimizer WD exemptions are tested by one-step parameter-delta assertions.
19. No hidden domain-frequency weighting or domain-index-specific architecture branch.
20. Runtime/VRAM measured and recorded before launching all trajectories.

Reviewer checks after each run:
- every epoch record is parseable and complete;
- epoch count exactly 50;
- selected epoch recomputes from unrounded values;
- seed pairing and row hashes match;
- no missing valid cell;
- diagnostic collapse flags are surfaced;
- no Test path or metric exists;
- tournament decision is reproducible from CSV/JSON alone.

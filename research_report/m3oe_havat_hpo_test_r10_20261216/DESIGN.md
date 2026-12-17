# R10 design specification — five-seed Validation selection and frozen Test

**Status:** plan for Gemini approval; no implementation or training in this round. R10 evaluates 35 registered trajectories on seeds 2022–2026. Validation selection is completed and frozen before any R10 Test access. The primary HPO selection criterion is the five-seed mean of each configuration's selected Validation Macro AUC.

## Question and registered roster

Does the R9 Phase-A operating-point search improve the selected Validation result over the R5 KuaiRand or 7R MovieLens incumbent, and how do the Validation-selected checkpoints compare on the user-authorized natural Test split and historical Test references?

| Dataset | Arm | Profile and changes from incumbent | Runs |
|---|---|---|---:|
| KuaiRand-Pure | `KR_R5_DEFAULT` | R5 fixed1 HA-VAT: batch 1024, lr .001, wd 1e-5, dropout .30, eps .10, lambda max 1, teacher rho .9995 | 5 |
| KuaiRand-Pure | `KR_RHO_T_9998` | Same R5 recipe, teacher rho .9998 | 5 |
| MovieLens-1M | `ML_7R_DEFAULT` | 7R fixed1 HA-VAT: batch 1024, lr .001, wd 1e-4, dropout .30, eps .10, lambda max 1, teacher rho .9995 | 5 |
| MovieLens-1M | `ML_LAM_200` | 7R recipe, lambda max 2 | 5 |
| MovieLens-1M | `ML_EPS_004` | 7R recipe, eps .04 | 5 |
| MovieLens-1M | `ML_HAVAT_COMBO` | 7R recipe, eps .04, lambda max 2, teacher rho .998 | 5 |
| MovieLens-1M | `ML_A00_HAVAT_005` | Native A00 profile with eps .05: batch 40960, lr .01, wd 1e-4, dropout 0, Fast rho .9828205985452511, Teacher rho .9913731318 | 5 |

All arms use unmodified fixed1 (1,614,254 KuaiRand / 773,470 MovieLens parameters), FP32, AMP/TF32 off, 50 epochs, evaluation batch 40960, Adam betas (.9,.999), eps 1e-8, natural 80/10/10 data, and no baseline retraining. Standard profiles use 1,960 KuaiRand or 782 MovieLens updates per epoch and retain the natural short tail (116 / 423). A00 has 20 updates/epoch and a 21,927-row tail. For non-A00, R5/R7 values are preserved except the registered search axis. A00 uses its native RNG/order and dropout-free model path.

## Training and readouts

Use the exact approved R5 or 7R train step and evaluation route for each incumbent replay; extend readouts without changing those kernels. R5 uses native probability BCE/evaluation; 7R uses its routed-logit training and validation path. E1–E3 are clean supervised epochs; verify required incumbent parity at E1/E3 and at the final selected Fast endpoint. E4–E9 use `lambda(e)=lambda_max*clamp((e-3)/6,0,1)`; E10–E50 use `lambda_max`. HA-VAT is a single global L2 perturbation on the non-domain embedding (`d_nd=528` KuaiRand, 96 MovieLens), with `xi=.01`, `eps_rel` as registered, `T=1`, clean pre-update Teacher target, detached eval-mode probe direction, and isolated adversarial dropout. Keep the domain embedding and MovieLens dense age feature unchanged. After each Adam step update Fast and Teacher shadows and update the inference-only Slow shadow using the registered three-epoch half-life.

Record five Validation readouts each epoch: `online`, `ema_fast`, `ema_teacher`, `ema_slow`, and `mh_logit = sigmoid(0.5*(z_fast+z_slow))`. Fast/Teacher rates use the incumbent profile. Slow uses a three-epoch half-life: `rho_slow=0.5**(1/(3*steps_per_epoch))` (A00 uses 20 updates/epoch). The R7 historical `mh_logit` averaged Fast and Teacher and is a different readout; R10 `mh_logit` must combine Fast and Slow. Select each readout's earliest exact maximum of six-cell equal-weight Validation Macro AUC independently. Ties retain the earlier epoch.

At every new strict Validation maximum, capture only detached CPU float32 state in RAM and store its digest. For `mh_logit`, capture Fast and Slow states from the same epoch, hash each, and derive the pair digest in fixed `(fast,slow)` order. Never combine independently selected Fast and Slow checkpoints. At E50, write an atomic per-trajectory `validation_frozen.json` with the selected epoch, hashes, six-cell AUC/LogLoss, Macro/Traffic/Pooled metrics, readout identities, and `test_access_count=0`. An R10 global `VALIDATION_SELECTION_FROZEN.json` then records all 35 trajectories and ranks fixed `(arm, readout)` candidates by five-seed mean selected Validation Macro AUC. The same readout is used across all five seeds for each candidate pair; ties use mean selected Macro LogLoss ascending, then arm ID and readout name. Freeze the winner and all source hashes before Test can be opened.

The incumbent replay must match frozen Validation `ema_fast` selected epoch, model hash, and full metrics on all five seeds. Frozen sources: R5 `research_report/m3oe_havat_r5_20261215/tables/endpoints.csv` SHA-256 `9308746e2be20eacd58aebe83bd443b6244cb4ba710432a1b45c2a19bf22f0e1`; R7 `research_report/m3oe_dsmh_cross_r7_20261215/tables/endpoints.csv` SHA-256 `7b355c8b144706f0171fa0343a67ff5d7a86b2c049165329195b86ba0ebac26a`. Filter R7 to `dataset=movielens, arm=M3_HAVAT_EMA, split=validation, readout=ema_fast`; that endpoint table also includes copied KuaiRand rows. Expected Fast selected epochs are R5 `[42,48,39,45,46]` and 7R `[8,7,18,8,12]` in seed order 2022–2026. Exact per-seed hashes are recorded in `r10_plan.json`.

## Test authorization, data identity, and RAM custody

Keep the Test split sealed throughout all E1–E50 training, Validation passes, endpoint aggregation, and five-seed configuration selection. Train and Validation load only the pinned `train_validation_inputs` caches. No raw CSV Test rows, Test arrays, Test metrics, or Test paths are opened in Phase 1. Freeze Validation selection before launching Test evaluation for any arm.

After the global freeze, check both workspace stop controls and the explicit R10 user authorization. Use an R10-scoped authorization/freeze wrapper with the same required gates as `sources.load_authorized_test`; do not call its old study-specific policy unchanged or bypass its checks. Then invoke the pinned `sources.py` `_population`, `_encode(dataset,path,bounds,('test',))`, and `_verified` primitives once per dataset. Verify raw CSV SHA-256, Train-only encoder/scaler hashes, Test x/y array hashes, split row fingerprint, row-ID hash, and population count against `DATA_MANIFEST.json` and the resolved v3 protocol. Only after these checks, materialize one read-only in-RAM Test cache per dataset and use it for the 5 selected readouts of each trajectory. Record one `test_access_count` per trajectory and a source/cache receipt. If any pin, freeze, authorization, or selected-state digest fails, stop Test evaluation for that affected dataset and preserve the failure receipt.

R10 must retain selected states in supervised CPU RAM across the global barrier, never on disk. A simple upper bound for four single-readout states plus the two `mh_logit` components across 35 trajectories is about 851,502,960 bytes (812 MiB), before staging. Use a bounded supervised memory channel, verify digest on deposit and readback, release each CUDA process/reservation at E50, and measure host RAM before and during custody. The Test cache adds about 38 MiB KuaiRand and 5 MiB MovieLens. Source preparation is post-freeze: `_population` hashes the full CSV; KuaiRand encoding parses its Train vocabulary and then the full source in chunks (~4.51M rows across passes), while MovieLens parses about 1M rows. Record elapsed time. Preflight pinned code/dependencies without invoking a restore path that could alter frozen sources.

## Provenance and historical comparisons

Use R7/R8 five-seed initialization/order helpers for ordinary profiles; R9 provenance is pinned to seed 2022 and is not the R10 seed authority. For A00, use its native dedicated CPU generator seeded `seed+11000`, advance one `randperm(800167)` per epoch, and verify the five aggregate order hashes recorded in `r10_plan.json`. R7 small-batch MovieLens order hashes are pinned per seed there as well. Freeze all source, data, order, initialization, model, and receipt hashes.

Historical selected-Test comparison sources are scalar receipts; do not load historical Test arrays. Use explicit selectors by dataset, arm/readout, seed, split=`test`, checkpoint=`selected`:

- EXP068 consolidated endpoints: `research_reports/2026-11-03_overnight_AB/ENDPOINTS.csv`, SHA-256 `eb260009b1172f3fb4ed25a12cc1836c06a1ffb24bf583cea1e7e08de4943fce`. This includes reused `GAUSSIAN_A1` fixed-EMA rows used for the EXP069 MovieLens G-D0 reference, as well as the EXP068 published endpoints.
- Frozen shared historical published endpoints: `artifacts/history_information_20261124/TEST_ENDPOINTS.csv`, SHA-256 `0127c1053467be56bcd84e96da4a6d00d6764f19e6dda16434a14eb5634d61a3` (HyperGate/AutoIFS rows).
- EXP080 endpoints and A21/A22: `artifacts/conditional_history_shared_update_20261122/S5/endpoints.csv`, SHA-256 `81c49bdef44e121e11538761327b296b122879e62f56bd02aecf0861c9439f32`; corroborating `tables/A_HISTORY/endpoints.csv`, SHA-256 `7d22cf5c76480d40108dfea4b73bce5f6a380fa3bf21b4923445bd534c77b570`.

Use EXP068 selectors `arm=A0,model_kind=online` for M3oE Online, `arm=A0,model_kind=fixed_ema` for A00, `arm=HYPERGATE` / `AUTOIFS` for published methods, and `arm=GAUSSIAN_A1,model_kind=fixed_ema` for the reused MovieLens G-D0 rows. Use EXP080 selectors `arm=A21` / `A22,readout=fixed_ema,checkpoint_rule=selected`. The consolidated endpoint rows are selected Test scalar results; do not regenerate or reselect their checkpoints.

Authenticate each selected per-seed historical row through its recorded source path/hash and metric identity before aggregation. Keep baseline protocol identities and the R10 natural 80/10/10 protocol explicit; do not describe cross-protocol totals as matched training effects.

## Modules, outputs, and acceptance

Add only after Gemini approves this design under `experiments/m3oe_havat_hpo_test_r10_20261216/`: `provenance.py` (roster/source/order pins), `models.py` (pinned R5/R7 paths and readouts), `worker.py` (train/Validation selection), `selection.py` (RAM state custody and freeze receipts), `test_evaluation.py` (post-freeze authorization, cache, one-shot inference), `examples/train.py`, `dispatch.py` (per-class calibration and global barrier), `check_training.py`, and `build_tables.py`. Write outputs only under `research_report/m3oe_havat_hpo_test_r10_20261216/`.

Deliver per-trajectory Validation freezes, global Validation selection freeze, Test receipts, `tables/validation_epochs.csv`, `validation_selected.csv`, `test_selected.csv`, `paired_seed.csv`, `paired_summary.csv`, `availability.json`, `trajectory_costs.csv`, `REPORT.md`, and audit logs. Expected coverage: 35 trajectories, 1,750 training epochs, 8,750 Validation readout rows, 175 selected Validation readout endpoints, and 175 corresponding selected-Test endpoints. Include all five readouts and all six cells, Macro, Traffic (`sample_weighted_cell_*`), Pooled (`pooled_task_mean_auc`, `pooled_logloss`), and LogLoss.

For each arm/readout, compare paired seed outcomes to the registered dataset incumbent and each available historical selected-Test reference. Report paired mean, sample SD, 95% t interval (`mean ± 2.7764451051977987 × SD/√5`), and direction wins out of five for Macro/cell AUC and LogLoss. Report all arms/readouts. Determine the single R9 HPO winner from five-seed mean selected Validation Macro AUC before Test results are read; report its selected Test result as frozen generalization evidence. There is no R10 algorithm adaptation after Test access.

Before implementation approval, require: exact R5 and 7R per-seed Validation parity; 20 KuaiRand E1/E3 parity proofs; exact selected state digests and in-RAM readback; A00 order hashes; all Test data pins; correct 35-row roster; no disk weights; and dispatcher calibration by dataset/memory class on each GPU UUID. Admit workers only when current per-card memory and power are each below 85%, host RAM below 90%, and session memory per card at most 8192 MiB; resample after each admission. No batch-size change after OOM.

## Evidence provenance note

The local `01`–`03` context has no `EXP089` entry. The R9 Phase A table is the local source for the one-seed operating-point selection; its results are selection evidence, not five-seed evidence. The dedicated EXP069 Gaussian artifact directory is absent, but the exact reused MovieLens G-D0 Test rows are represented by `GAUSSIAN_A1` in the hash-pinned EXP068 consolidated table. `r10_plan.json` records this source mapping and all known source hashes.

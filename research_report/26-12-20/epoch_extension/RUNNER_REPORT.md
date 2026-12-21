# EXPERIMENT EXECUTION REPORT — EXP094

2026-12-21 UTC. Epoch extension for the certified patience-policy roster of EXP088 and EXP093.

## 1. Experiment ID and worktree

- Experiment ID EXP094 (`experiments/va_hat_epoch_20261221`).
- Worktree `/home_new/xzf/va_hat_20261220`. Git HEAD at dispatch `ca1e65f629aac9095c358c352a0a367256fde3f6`. Final source passed independent implementation/key-fix review at `d072fdf87`. HEAD at reporting `021d31eee3edc76dcaeaf19e39ea7ffbe49e002c` records concurrent orchestrator report/design updates. Runner made no source or Git changes.
- Implementation review and inventory review both PASS. Independent register `runs/registered_787f1f1b7635423097cca4b85af04cfa.json` binds 21 source, resource and approval files. Post-run SHA-256 verification matched all 21 pins.
- Manifest `7f61b973cce4245e7505c811437c3835560ecaa16d78149211953ca282d7c8a9` and inventory review JSON `935f7c44b971eba160cea46e8ce426026129f1129eeb23df0e4a8a6e26c8a4cf` matched before dispatch and after completion.
- Main-study Test completion receipt certified 585 prior endpoints, zero remaining states and zero saved weights before this session started.

## 2. Configuration and seeds

The approved `DESIGN.md` and `trigger_manifest.json` specify the model, dataset, original LR, native schedule horizon, configuration and source identity for all 24 keys. Full freeze and attempt metadata record these values. Original batches and training/selection policy were preserved. MPT-Rec retained original horizon 10. The job roster used seeds 2022–2026 as registered, with three seed-2022 exploratory fits, 13 formal fits and eight single-domain diagnostics. The eight diagnostics covered KR/S/d2 MMoE seeds 2022/2023/2024/2026 and PLE seeds 2022/2023/2025/2026. MMoE 2023 reused the original complete Validation curve.

The environment was `/home_new/xzf/envs/va_hat_epoch_20261221/phase0-3-env/bin/python`, Python 3.13.5, PyTorch 2.9.0+cu126 and CUDA 12.6. Both NVIDIA GeForce RTX 3090 cards were visible with 24,135 MiB CUDA-usable memory each. The runtime recorded GPU0 `GPU-4ac4b341-3045-1093-fec3-492516863e5a` and GPU1 `GPU-2a59fb49-6bef-5320-74ab-ffb24d056908`. Preflight stop marker was clear across W, P, historical TVG workspace and B as evaluated by the approved dispatch stop controls. A nested, retired TVG attempt marker was outside the current stop-control locations.

From the approved examples directory the foreground command used the absolute cloned Python, `-B -m experiments.va_hat_epoch_20261221.examples.run --manifest "$ER/trigger_manifest.json" --inventory-review "$ER/inventory_review.json"` with `CONDA_ENVS_PATH=/home_new/xzf/envs/va_hat_epoch_20261221`, the approved B/W/P `PYTHONPATH`, bytecode disabled, and one thread for OPENBLAS/OMP/MKL. All run status and results belong to the same supervisor session `787f1f1b7635423097cca4b85af04cfa`, Python PID 1871896, foreground command session 30304.

## 3. Run status and timing

**COMPLETE.** 24/24 final accepted, 35/35 attempt receipts complete (34 actual CUDA training attempts and one historical-curve reuse). All 35 prefixes were exact and verified. Every final selected epoch b is strictly less than the actual last epoch L. There were 11 intermediate cap-boundary extensions, zero failed attempts, no unresolved reviews and no missing jobs.

| Event (UTC) | Record |
|---|---|
| 04:52:51.697602 | CUDA preflight and certified 24-job roster |
| 04:52:51.909559 | First curve-reuse attempt launched |
| 04:52:52.110632 | First CUDA attempt launched |
| 07:29:18.459137 | Last Validation attempt accepted |
| 07:29:21.381018 | All 24 Validation readouts frozen, Test access count 0, 369,327,056 bytes selected RAM held |
| 07:30:33.893302 | Independent supplemental one-shot Test claim (`TEST_ACCESS.json`) |
| 07:30:33.988992 | Supervisor `test_claimed` event |
| 07:31:49.327502 | Supervisor completion, 70 logical formal Test endpoints, 13 new natural inferences |
| 07:31:55 | Original shell exit status collected, code 0 |
| 07:32:24 | Approved table-builder exit status collected, code 0 |

The total supervised attempt wall-duration sum was 11.348172 process-hours, including concurrent training, dispatch bookkeeping and any time awaiting reaping during supervisory pauses. The Test completion receipt reports 57 untouched original formal endpoints and 13 new natural Test inferences, 13 new endpoint claims, zero errors, zero remaining states and zero saved weights. RAM_READBACK verified all 13 selected formal states. The 11 screen/domain diagnostic keys have zero Test access and zero rows in the Test panel. The approved table builder’s `--include-test --require-complete` result is `inventory_complete=true`, `expected_extensions=24`, `accepted_extensions=24`, `test_status=complete`.

## 4. Actual cap paths and raw metrics

All values come from `validation_selected.csv` and `test_selected.csv` after successful completion and certification. AUC and logloss values are the selected endpoint macro metrics. The domain-local rows use the two-task d2 macro metric. Full-precision values, original/prefix metrics, per-domain/per-task and per-cell AUC/logloss/support, Traffic and Pooled metrics and training-route objectives are in the tables listed in section 7. Screen/domain Test cells are sealed.

| Key | Role | Cap path | b | L | Stop | Validation AUC | Validation logloss | Test AUC | Test logloss |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `EXP088-AREAD-kuairand-2026-0.0005` | primary | 70 | 23 | 26 | patience | 0.6802675903890694 | 0.4363519734869137 | 0.6681581609032188 | 0.4463896902793743 |
| `EXP088-HiNet-kuairand-2022-0.0001` | screen | 70 | 32 | 35 | patience | 0.6907464875072922 | 0.4286230503348721 | sealed | sealed |
| `EXP088-MPT-Rec-kuairand-2022-0.0001` | screen | 60 → 110 → 160 | 158 | 160 | max_budget | 0.6287750634431037 | 0.43373061729585105 | sealed | sealed |
| `EXP088-MPT-Rec-kuairand-2022-0.001` | primary | 60 | 36 | 39 | patience | 0.634236152314437 | 0.4358426959672803 | 0.641276507142288 | 0.4408180059802305 |
| `EXP088-MPT-Rec-kuairand-2023-0.001` | primary | 60 → 110 | 60 | 63 | patience | 0.6608771622563495 | 0.4427063103866707 | 0.6412210829722987 | 0.4505154501592095 |
| `EXP088-MPT-Rec-kuairand-2025-0.001` | primary | 60 → 110 | 62 | 65 | patience | 0.6429990207646908 | 0.45195437918183834 | 0.6493541576962079 | 0.45366384397456105 |
| `EXP088-MPT-Rec-kuairand-2026-0.001` | primary | 60 | 48 | 51 | patience | 0.6479157472102207 | 0.438674089443936 | 0.6508522202607332 | 0.4406588387048231 |
| `EXP088-MPT-Rec-movielens-2022-0.0001` | screen | 60 → 110 → 160 → 210 → 260 → 310 → 360 → 410 | 365 | 368 | patience | 0.741747218678114 | 0.5356746530114949 | sealed | sealed |
| `EXP088-MPT-Rec-movielens-2022-0.001` | primary | 60 | 38 | 41 | patience | 0.7421788438199189 | 0.5433847586669529 | 0.751544440525366 | 0.5121979654371428 |
| `EXP088-MPT-Rec-movielens-2023-0.001` | primary | 60 | 38 | 41 | patience | 0.7396144987315605 | 0.5374143510967786 | 0.7529688079287958 | 0.5056610279492766 |
| `EXP088-MPT-Rec-movielens-2024-0.001` | primary | 60 | 35 | 38 | patience | 0.7361460637446916 | 0.547360102211912 | 0.7478750651522841 | 0.5142019662853493 |
| `EXP088-MPT-Rec-movielens-2025-0.001` | primary | 60 | 49 | 52 | patience | 0.7402018062548628 | 0.5402287776386606 | 0.7569818157407201 | 0.5121693911860229 |
| `EXP088-MPT-Rec-movielens-2026-0.001` | primary | 60 | 45 | 48 | patience | 0.7389647737822779 | 0.5428348546801509 | 0.755138347331366 | 0.5082243366148982 |
| `EXP088-SDSP-kuairand-2022-0.001` | primary | 70 | 21 | 25 | patience | 0.6489543569869476 | 0.4387884329623508 | 0.6501320111308194 | 0.4402412582680211 |
| `EXP088-SDSP-kuairand-2024-0.001` | primary | 70 | 33 | 37 | patience | 0.663514199147459 | 0.4374360582704326 | 0.656824305838906 | 0.44187586612051266 |
| `EXP088-SDSP-kuairand-2025-0.001` | primary | 70 | 43 | 47 | patience | 0.6635826765553531 | 0.43766704244396376 | 0.6593564029124986 | 0.4426718670038592 |
| `EXP093-domain-kuairand-S-MMoE-2022-d2` | domain | 100 | 63 | 73 | patience | 0.6600406950751818 | 0.6750023163332088 | sealed | sealed |
| `EXP093-domain-kuairand-S-MMoE-2023-d2` | domain/reuse | 100 | 54 | 64 | patience | 0.6608499808186372 | 0.6607002899274605 | sealed | sealed |
| `EXP093-domain-kuairand-S-MMoE-2024-d2` | domain | 100 | 56 | 66 | patience | 0.660785541078752 | 0.6683607748051664 | sealed | sealed |
| `EXP093-domain-kuairand-S-MMoE-2026-d2` | domain | 100 | 59 | 69 | patience | 0.6604428342225392 | 0.6853367517105161 | sealed | sealed |
| `EXP093-domain-kuairand-S-PLE-2022-d2` | domain | 100 | 62 | 72 | patience | 0.659210567754712 | 0.6729913632382512 | sealed | sealed |
| `EXP093-domain-kuairand-S-PLE-2023-d2` | domain | 100 | 65 | 75 | patience | 0.6619659904050104 | 0.6794136833957889 | sealed | sealed |
| `EXP093-domain-kuairand-S-PLE-2025-d2` | domain | 100 | 62 | 72 | patience | 0.6559964952493484 | 0.6694510127291844 | sealed | sealed |
| `EXP093-domain-kuairand-S-PLE-2026-d2` | domain | 100 | 69 | 79 | patience | 0.6600705955274532 | 0.6851326868100875 | sealed | sealed |

## 5. Resource policy and supervised interventions

Before the user’s new limit, approved per-GPU current memory and power <85%, host RAM <90%, startup resampling and full-process physical-fit checks governed admissions. Two independent GPUs could admit jobs as their current telemetry permitted. Historical full-process measurements informed baseline residency. The first MMoE S worker calibrated on an idle GPU. Four PLE jobs awaited an idle-card measurement because both GPUs were used by external jobs. External compute processes remained untouched.

At **07:05:34 UTC**, the user added a **10 GiB (10,240 MiB) per-GPU maximum combined residency for this conversation's processes**, effective through Test. Current85/host90 and physical-fit admission checks continued. The runner enforced the new quota through direct supervision of the existing supervisor and foreground NVML process-residency metering. Evidence is in `RUNNER_QUOTA_EVIDENCE.json`, a scalar extract of 54 post-rule dispatcher samples and the independent foreground meter receipts. The original `runs/dispatch.events.jsonl` has all 1,410 dispatcher resource samples.

| UTC | Action and measurement |
|---|---|
| 07:05:34–07:06:35 | Effective quota verified against 10 dispatcher samples. Own GPU0 PID1966633 resident 400 MiB, GPU1 zero. At 07:06:35, SIGSTOP applied only to supervisor PID1871896 to hold new admissions. The active ML worker continued. |
| 07:08:51.844880 | SIGCONT under a foreground launch guard. Meter observed the ML worker at 400 MiB GPU0 and zero GPU1. |
| 07:09:54.349523 | First PLE S seed2022 worker PID1982762 launched on idle GPU1. SIGSTOP of supervisor followed 24.610 ms later, preserving original worker and selected RAM. |
| 07:10:04–07:11:30 | Direct 0.1-second-interval foreground PLE meter measured peak full-process residency 2,556 MiB. Worker recorded 2,242 MiB peak reserved allocator memory and complete exact result b62/L72. |
| 07:12:09.481973 | SIGCONT permitted remaining three PLE and one ML worker. Conservative per-card bound was 3 × max(2,592 historical full-process, 2,556 observed full-process, 2,242 allocator + 370 context) + 456 ML = 8,292 MiB. Independent foreground meter sampled at approximately 0.2-second intervals. |
| 07:12:33.979843 | Last PLE accepted. All eight S keys complete. |
| 07:14:12 | User's prospective budget amendment specified cap doubling on a subsequent boundary, first cap >500 terminal. Supplementary approved `BUDGET_AMENDMENT.md`, SHA-256 `c14bde0c9ed9ffed08498f720fcacbe4b56526b0beca845043051e9d93466eac`. |
| 07:15:05 | Supervisor SIGSTOP held possible stale +50 admission while final ML attempt cap410 PID1985657 continued. |
| 07:29:18 | Final ML cap410 receipt b365/L368 satisfied early stopping. SIGCONT original supervisor, so no new cap was triggered and no source deployment was needed. |
| 07:31:51.507823 | Independent quota meter ended with 4,672 samples through Test and supervisor exit. |

| Phase / GPU | Combined observed peak MiB | Session process evidence |
|---|---:|---|
| Training GPU0 | 5,112 | PLE PIDs1985553 and 1985649, 2,556 each. Prior ML PID1966633 had 400 MiB resident after quota start. |
| Training GPU1 | 2,954 | PLE PID1985568 overlapping ML PID1985657. First PLE PID1982762 measured separately at 2,556 MiB. |
| Test GPU0 | 386 | Supervisor PID1871896, serial authorized Test evaluation. |
| Test GPU1 | 0 | No session residency observed. |

No quota-reaching sample occurred. Maxima above are actual combined NVML residency by supervisor/child PID, with sampled observations and coverage gaps recorded in the evidence file. The dispatch ledger's allocator-derived peak estimates for some PLE attempts also include a context-offset estimate. Direct NVML residency was used for the quota. Original dispatcher samples and per-attempt worker allocator logs are preserved.

## 6. Runtime errors and missing runs

- CUDA OOM 0, failed workers 0, failed Test endpoints 0, unresolved prefix mismatch 0, missing jobs 0.
- The original PyTorch TF32 API deprecation warning appears in the dispatch log during the authorized phase. The supervisor and table generation both exited 0.
- All 35 attempts retain original execution logs, Validation events, prefix parity and completion receipts. 105 SHA-256 comparisons across these three hashed artifacts per attempt matched the ledger. The final report folder has no `.pt`, `.pth`, `.ckpt`, `.pkl`, `.safetensors` or `.npz` files.

## 7. Log locations, data products and provenance

All paths below are relative to the epoch-extension report directory.

| Path | Record |
|---|---|
| `RUNNER_DISPATCH.log` | Full foreground supervisor stdout/stderr |
| `runs/dispatch.events.jsonl` | Admission, sampled resources, attempts, authorization and logical endpoint event history |
| `runs/<key>/attempt_N/` | 35 attempt directories with `execution.log`, `events.jsonl`, `prefix_parity.json`, model-specific receipt and allocator/worker telemetry where applicable |
| `runs/extension_path.json` and `extension_path.csv` | All 35 attempts and cap/selection path |
| `RUNNER_QUOTA_EVIDENCE.json` | Post-user-directive measured per-PID/combined residency, interventions and acquisition coverage |
| `RUNNER_TABLES.log` | Successful certified table-generation output |
| `validation_epochs.csv` | 3,466 per-epoch rows with raw Validation AUC, logloss and support |
| `validation_selected.csv` | 3,514 selected/reference rows, including all 24 extensions, per-domain/task/cell metrics and scalar provenance |
| `test_selected.csv` | 360 rows, two 180-endpoint historical/extended panels containing 70 EXP088 and 110 EXP068 formal endpoints each |
| `epoch_routes.csv` | 9,053 route records with BCE/objective, update counts and LR/GRL as recorded |
| `native_stages.csv` | 597 native-stage records |
| `attempt_events.csv` and `attempt_cost.csv` | Raw attempts and cost metadata |
| `prefix_parity.csv` | 35 exact-prefix records |
| `selected_summary.csv`, `paired_seed.csv`, `paired_summary.csv`, `availability.json` | Certified registered summaries, pair rows, uncertainty and availability |
| `VALIDATION_SELECTION_FROZEN.json`, `RAM_READBACK.json`, `TEST_ACCESS.json`, `TEST_COMPLETION.json` | Supplemental selection freeze, selected-state RAM readback, one-shot claim and final release receipts |

The tables preserve all raw per-domain and task metrics, training losses, prior values, evidence paths, state/route hashes and seeds. The frozen selection binds the independently certified manifest and actual selected states. SHA-256 identifiers follow.

| File | SHA-256 |
|---|---|
| `DESIGN.md` | `93b21756385927940337d13d345e580d89566444ef0f6c8f5034b00817363dd6` |
| `BUDGET_AMENDMENT.md` | `c14bde0c9ed9ffed08498f720fcacbe4b56526b0beca845043051e9d93466eac` |
| `trigger_manifest.json` | `7f61b973cce4245e7505c811437c3835560ecaa16d78149211953ca282d7c8a9` |
| `inventory_review.json` | `935f7c44b971eba160cea46e8ce426026129f1129eeb23df0e4a8a6e26c8a4cf` |
| `RUNNER_DISPATCH.log` | `7ffd4b1f7ebc5c0fa5ff69355eed410524db86067090eb4f12cda5e2187ee8d9` |
| `RUNNER_TABLES.log` | `5ec1149e0d0e7c0d7e8ecc1bff18c47371789b9369181edf76f1aa9ae96a5736` |
| `RUNNER_QUOTA_EVIDENCE.json` | `d4c42d09483b80095aa21fb29b70c570778dbe63d060fbddbee5e1463fedfc5a` |
| `runs/dispatch.events.jsonl` | `76265cf74b536b2148c1858e9211434e7e155bfdea9c3c3875413cf02cc101a1` |
| `runs/extension_path.json` | `e275d0553e87a0c244f09571b947154f4b4136ba78ce7edfdada271a8a844f1a` |
| `VALIDATION_SELECTION_FROZEN.json` | `b5496f3aa7e82da7dc275d9734b5f5e8984e0c3404c37a13bd2e5d1c14605625` |
| `RAM_READBACK.json` | `75b4e7bb36d3ad0f91de3bb2de1910478e184ffefdbd7b6498bf2e3b406cce00` |
| `TEST_ACCESS.json` | `5853cd078d6546def03437741126f152e8566183b654e4a22b54a77c99252ad6` |
| `TEST_COMPLETION.json` | `adaa70454b0a02d6abd7a791f7cf15cbabd16e3fc9d8263860ea479ae7f104e0` |
| `validation_selected.csv` | `4d1d9e02159b8e30462b53309eb8c40330b536e8700636446b7a121d5cd72663` |
| `test_selected.csv` | `95743a26ea9771eec3fb559b03fee4d3464eec58fbcf72aac82717ad12fc2cfd` |

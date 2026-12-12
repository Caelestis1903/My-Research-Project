# Scheme 1 Stage 0 RAM review

## 1. Verdict

**PASS.** Stage 0 requalified the RAM-aware dispatcher at `fa6826424`. The registered 40-trajectory Stage 1 queue may start under the current-conversation runner with the declared restart reason below.

## 2. Requirement verification

| Requirement | Verified evidence |
| --- | --- |
| Reviewed source and live device identity | All 38 fingerprinted files matched the reviewed commit byte for byte. `common.dispatch.checked_preflight` accepted the recomputed source ID `9b1ace32f052c7c9592be9f60efd24adebcecdecfbe0df7acd90affe4a06e876` against live telemetry for both recorded RTX 3090 UUIDs. The invocation and suite receipt copies matched byte for byte. The dispatch receipt and final event both recorded `COMPLETE`. Both CUDA probes reported 24,135 MiB usable, PyTorch 2.9.0+cu126 and CUDA 12.6. [Preflight](stage_0_preflight.json) · [Dispatch closure](dispatch/stage0-9kf98104/dispatch.json) |
| Correctness and bounded workload | The CPU suite passed 70 tests and skipped the dedicated CUDA case, which passed in its opt-in invocation. All ten smokes and two primary benchmarks matched their registered launch commands and manifests at seed 2022, batch 1024 and FP32 with AMP and TF32 disabled. Each benchmark completed 200 optimizer and EMA steps over 204,800 training rows. The online and EMA evaluation passes together covered 200,614 KuaiRand holdout rows and 200,042 MovieLens Validation rows. [CPU checks](dispatch/stage0-9kf98104/cpu-pytest.log) · [CUDA check](dispatch/stage0-9kf98104/cuda-deterministic-pytest.log) · [Worker receipts](stage_0_preflight.json) |
| Lifetime host RSS | All 12 starts matched 12 completions and the 12 fresh `attempt2` records. The dataset maxima recomputed to 1,929,456 KiB for KuaiRand and 1,647,888 KiB for MovieLens, both from the full-validation benchmarks. The event stream contains zero `host_ram_shed` events, zero requeues and zero exceptional joins. All 12 completing PIDs used normal `wait4` reaping, which captures lifetime HWM even when a child exits between live samples. [Events](dispatch/stage0-9kf98104/events.jsonl) · [Reaping](../../experiments/mdmt_architecture_tournament/common/dispatch.py#L292) |
| Independent GPU admission and host headroom | Every start immediately followed its own matching admission sample. The maximum selected-card readings were 20.25% GPU memory and 64.76% GPU power, below 85%. Host RAM peaked at 46.27% at admission and 46.39% across retained samples, below 90%. Each admission left at least 16,769.9 MiB of headroom below 90% after its candidate estimate, outstanding active RSS growth and the 4 GiB shared margin. Six starts qualified on one card while the other card was blocked. [Events](dispatch/stage0-9kf98104/events.jsonl) · [Admission](../../experiments/mdmt_architecture_tournament/common/dispatch.py#L446) |
| Session GPU budget | Each card ran six bounded jobs, with one bounded job at a time on that card for calibration. The maximum full-process peaks were 802 MiB on GPU A and 808 MiB on GPU B. The Stage 1 dispatcher applies the 8,192 MiB budget per card to the supervisor's worker PIDs, with allocator high-water accounting. Host-wide and unrelated GPU use enter through the current telemetry gates. The formal calibrations including validation allowance range from 478 to 808 MiB. No earlier formal job log recorded a CUDA OOM. The post-OOM physical-fit rule remains in the source. [Events](dispatch/stage0-9kf98104/events.jsonl) · [Budget and physical fit](../../experiments/mdmt_architecture_tournament/common/dispatch.py#L214) · [Formal footprints](../../experiments/mdmt_architecture_tournament/common/dispatch.py#L773) |
| Test and artifact boundaries | The top-level receipt and all 12 worker records and manifests reported zero Test access. Dataset hashes and six-cell KuaiRand and five-cell MovieLens masks matched the registered identities. Each bounded result directory held its scalar preflight record and manifest. [Preflight](stage_0_preflight.json) · [Input allowlist](../../experiments/mdmt_architecture_tournament/common/data_whitelist.py) |
| Restart roster | The read-only roster matched the existing 40-row matrix. It returned 25 fresh `attempt2` rows covering all 20 KuaiRand rows and five MovieLens rows, plus 15 MovieLens `attempt1` rows. Zero formal completions were reusable. Each resolved command retained 50 epochs, batch 1024, FP32, Adam LR 0.001 and EMA 0.999. The old dispatch terminated on host RAM and its 25 started jobs exactly matched the retry set. Omitting the retry reason was rejected. Both stop paths were clear during review. [Run matrix](../../experiments/mdmt_architecture_tournament/tournament/run_matrix.json) · [Interruption](dispatch/stage1-m0ftxxvz/dispatch.json) |
| Full five-seed aggregate | Both datasets require the primary, matched control and two baselines at seeds 2022–2026. The read-only Stage 1 replay returned `INCOMPLETE` with all 40 records outstanding. The pair code rejected a missing seed and computed the equal-weight mean for a mixed-sign five-seed check. The Stage 1 performance gates take complete paired means. The RAM repair leaves model, baseline and comparison source paths outside its code diff. [Pairing](../../experiments/mdmt_architecture_tournament/common/paired_stats.py) · [Routing](../../experiments/mdmt_architecture_tournament/common/tournament.py#L348) · [Implementation review](../../experiments/mdmt_architecture_tournament/REVIEW_RAM.md) |

### Bounded worker measurements

GPU A is `GPU-4ac4b341-3045-1093-fec3-492516863e5a`. GPU B is `GPU-2a59fb49-6bef-5320-74ab-ffb24d056908`.

| Dataset | Arm | Mode | GPU | Host RSS HWM (KiB) | Sampled GPU peak (MiB) | Full GPU peak (MiB) |
| --- | --- | --- | --- | ---: | ---: | ---: |
| KuaiRand | `S1_DUAL_INTERACTION` | Smoke | A | 1,913,384 | 802 | 802 |
| KuaiRand | `S1_LINEAR_PAIR_REPLACE` | Smoke | B | 1,905,548 | 662 | 662 |
| KuaiRand | `S1_NO_CONDITION_STREAM` | Smoke | B | 1,908,064 | 690 | 690 |
| KuaiRand | `BASE_M3_WD` | Smoke | A | 1,844,176 | 496 | 496 |
| KuaiRand | `BASE_HYPERGATE_WD` | Smoke | A | 1,675,628 | 514 | 514 |
| KuaiRand | `S1_DUAL_INTERACTION` | Benchmark | B | 1,929,456 | 808 | 808 |
| MovieLens | `S1_DUAL_INTERACTION` | Smoke | B | 1,632,096 | 434 | 500 |
| MovieLens | `S1_LINEAR_PAIR_REPLACE` | Smoke | B | 1,634,104 | 480 | 480 |
| MovieLens | `S1_NO_CONDITION_STREAM` | Smoke | A | 1,634,640 | 474 | 474 |
| MovieLens | `BASE_M3_WD` | Smoke | B | 1,577,532 | 478 | 478 |
| MovieLens | `BASE_HYPERGATE_WD` | Smoke | A | 1,410,632 | 492 | 492 |
| MovieLens | `S1_DUAL_INTERACTION` | Benchmark | A | 1,647,888 | 504 | 504 |

## 3. Bugs and deviations

**MINOR.** The implementation review documented a race in which `Popen.terminate()` can reap an already-exited child before the supervisor's `wait4` records its final host HWM. The Stage 0 event stream has zero shed signals, so that path affected zero calibrations in this receipt. No blocking findings. [Implementation review](../../experiments/mdmt_architecture_tournament/REVIEW_RAM.md) · [Events](dispatch/stage0-9kf98104/events.jsonl)

## 4. Corrections made

Receipt review report only.

## 5. Remaining risks

The receipt qualifies bounded workloads. Formal supervision updates the dataset RSS estimates from live workers and applies the 90% pressure recovery path if needed. External host allocations can change between samples. The primary-throughput projection is 37.54 GPU-hours, or 18.77 hours at one worker per card with balanced work. It uses same-dataset primary rates for all arms. [Preflight](stage_0_preflight.json) · [Supervisor](../../experiments/mdmt_architecture_tournament/common/dispatch.py#L379)

## 6. Run clearance

Stage 1 may start after the fresh stop and resource checks with `--attempt-reason "Fresh Stage 1 after host RAM pressure in stage1-m0ftxxvz and Stage 0 requalification on fa6826424."` The routing receipt requires all 40 audited endpoints and the complete paired five-seed means. Stage 2 requires an agreeing `ADVANCE` receipt. Test remains sealed.

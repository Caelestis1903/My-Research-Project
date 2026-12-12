# Scheme 1 Stage 0 review

## 1. Verdict

**PASS.** The live Stage 0 receipt clears the registered 40-trajectory Stage 1 queue under foreground supervision.

## 2. Requirement verification

| Requirement | Verified evidence |
| --- | --- |
| Source and GPU identity | `common.dispatch.checked_preflight` passed against live telemetry for both recorded RTX 3090 UUIDs. All 38 fingerprinted files match reviewed commit `238c58143` byte for byte. The recomputed SHA-256 was `c71921ea45514cbbee91978b32a4795e3734f31b9cdc2bcf9589c1605a3bbdb6`. The suite and invocation receipt copies match, and dispatch closed `COMPLETE`. Both CUDA probes reported 24,135 MiB usable, PyTorch 2.9.0+cu126 and CUDA 12.6. [Preflight](stage_0_preflight.json) · [Dispatch closure](dispatch/stage0-jbwlp1ai/dispatch.json) |
| Correctness and real-data CUDA coverage | The CPU suite passed 66 tests with the CUDA opt-in skipped. The dedicated deterministic CUDA case passed. All ten distinct dataset-by-arm smokes performed one update at batch 1024. The primary benchmark performed 200 optimizer and EMA updates and trained on 204,800 rows for each dataset. Its online and EMA passes together evaluated 200,614 KuaiRand holdout rows and 200,042 MovieLens official Validation rows. Worker manifests and commands confirm FP32, AMP and TF32 disabled, and the frozen data identities, supports and six-cell KuaiRand and five-cell MovieLens masks. [CPU checks](dispatch/stage0-jbwlp1ai/cpu-pytest.log) · [CUDA check](dispatch/stage0-jbwlp1ai/cuda-deterministic-pytest.log) · [Worker receipts](stage_0_preflight.json) |
| Resource admission | All 12 starts match a fresh admission sample for the chosen GPU and a completed worker. The maximum admission readings were 10.58% GPU memory, 84.95% GPU power, and 17.69% host RAM. Six launches admitted one card while the other card's decision blocked admission. The bounded workers ran in isolation per card for footprint calibration, with full-process peaks of 802 and 808 MiB against the 8,192 MiB session cap per card. Formal admission uses current per-card thresholds, current host RAM, and session PID residency with post-startup resampling. [Event log](dispatch/stage0-jbwlp1ai/events.jsonl) · [Supervisor](../../experiments/mdmt_architecture_tournament/common/dispatch.py#L343) |
| Test and artifact boundaries | The top-level receipt and every bounded worker record and manifest report zero Test access. The manifest audit reverified the pinned Train/Validation allowlist, provenance, row identities and supports. Each bounded worker directory contains only its manifest and preflight scalar record. [Input loader](../../experiments/mdmt_architecture_tournament/common/data_whitelist.py) · [Preflight](stage_0_preflight.json) |
| Stage 1 entry and comparison contract | Read-only roster resolution returned 40 fresh first attempts. Both datasets include the primary, matched control, `BASE_M3_WD` and `BASE_HYPERGATE_WD` once each at seeds 2022–2026. Resolved commands retain 50 epochs, batch 1024, FP32, Adam LR 0.001 and EMA 0.999. Screening uses equal-weight paired means over all five seeds. Both workspace stop controls were clear at review. [Run matrix](../../experiments/mdmt_architecture_tournament/tournament/run_matrix.json) · [Routing](../../experiments/mdmt_architecture_tournament/common/tournament.py#L383) |

## 3. Bugs and deviations

No blocking findings.

## 4. Corrections made

Review report only.

## 5. Remaining risks

The measured projection is 17.07 GPU-hours, or 8.53 hours at one worker per card with balanced work. It uses each dataset's primary benchmark rate for all of its arms. GPU power varied across review samples, including one reading above the admission threshold on one card. Each launch remains subject to fresh telemetry. [Benchmark and ETA](stage_0_preflight.json)

## 6. Run clearance

Stage 1 is eligible to start under the current-conversation runner after the launch-time stop and resource checks. Test remains sealed.

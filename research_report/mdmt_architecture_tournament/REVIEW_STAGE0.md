# Scheme 3 Stage 0 review

**PASS. Scheme 3 is cleared to launch Stage 1 through the reviewed foreground supervisor.** A read-only readiness replay returned `READY` with zero issues and matched the Stage 0 evidence at `c6a03d1cd`. Runtime code, configuration and tests match the revision cleared by the corrective review. [Stage 0 evidence](stage_0_preflight.json) · [Code review](../../experiments/mdmt_architecture_tournament/scheme_3/REVIEW_FIXES.md)

| Public gate | Verification |
|---|---|
| Frozen inputs and Test access (§5.1–3) | The replay verified the KuaiRand holdout and MovieLens official Train/Validation file and row hashes, fit and evaluation supports, and fitting class counts and domain masses. All eight manifests, bounded receipts and the aggregate record `test_access_count=0`. The 20 imported baseline manifests also passed the zero-access check. |
| Numerical protocol, natural tails and masks (§5.4–7) | The 66-check CPU pass is bound to the reviewed sources and log digest. Code and receipts agree on FP32 with AMP and TF32 disabled, exact PCG64 row order and separate RNG streams. The Stage 1 tails are 161 KR and 423 ML rows, and the benchmark views carry null ML `d0t1` metrics. |
| Evaluation, EMA, artifact boundaries and shared harness (§5.8–15) | The pinned loader, metrics, row-order, seed, selection and EMA modules match byte for byte. The reviewed worker uses the earliest unrounded online Macro AUC maximum, paired EMA and E10/E50 with the registered cell, Macro, Traffic and pooled definitions. Every bounded update has one corresponding EMA update after Adam. Stage 0 has eight bounded receipts and zero formal trajectories or checkpoint artifacts. The CPU pass covers atomic interruption and the write allowlist. The replay verified 20 unique five-seed panel trajectories against their original Scheme 1 producer and pinned Scheme 2 copy, including 54 byte-bound files per trajectory. Stage 1 queues 20 new Scheme 3 runs. |
| Control capacity, gradients and weighting (§5.16–19) | Arms have identical parameter counts within dataset. CPU checks cover exact stop-gradient and bridge behavior and one-step Adam decay and exemption deltas. The CUDA calibration ranker-gradient probe is zero in detached arms and positive in both coupled smokes. Eligible pair-score gradients are finite. Scored extras stay within 192 KR and 160 ML per step. The rank loss uses the registered equal-cell mean and the only domain-mass multiplier is the declared shared-gradient bridge. |
| Bounded execution and resources (§5.20) | Six one-update CUDA smokes exercised online and EMA inference. Each primary benchmark completed 200 updates at batch 1,024 and both full validation views. Both RTX 3090s passed the isolated CUDA probe. Observed full-process peaks across all eight jobs were 476–482 MiB against the 8,192 MiB session cap. Dispatch events confirm independent card admission using current memory and power and host RAM below 90%. |

| Benchmark | Train rows/s | Validation rows/s | First update startup | Full-process peak |
|---|---:|---:|---:|---:|
| KuaiRand holdout | 31,107 | 354,295 | 3.84 s | 482 MiB |
| MovieLens official | 32,968 | 425,881 | 1.82 s | 480 MiB |

The replayed Stage 1 estimate is **12.06 GPU-hours**, or **6.03 hours** on two balanced GPUs using primary benchmark throughput as the proxy. Actual wall time depends on admission and contention. The registered budget remains 50 epochs for seeds 2022–2026. [Dispatch closure](dispatch/stage0-timp1lsr/dispatch.json) · [CPU log](dispatch/stage0-timp1lsr/cpu-pytest.log) · [Resource events](dispatch/stage0-timp1lsr/events.jsonl)

**Findings and corrections.** Zero critical, major or minor findings. The review used existing execution receipts and read-only replay. The published MovieLens pool is empty, so that Stage 2 comparison remains `INCOMPLETE` if the pool stays empty. Stage 2 launch requires an audited Stage 1 `ADVANCE`.

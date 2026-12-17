# R10 independent code review

**Verdict — PASS WITH FIXES.** The dispatcher correction passed independent review and synthetic preflight. The formal run may proceed.

## Corrected finding

**MAJOR, resolved — Budget eviction waited for a training epoch to finish.** The dispatcher now sends `SIGKILL` on a measured breach of the 8,192 MiB session GPU budget or when host RAM reaches 90%. It checks caps before calibration and completion processing and records the measurement, budget, reason, PID, and signal. The dispatcher reaps interrupted workers and requeues their trajectories. A retry after a shared GPU budget breach runs in isolation. If an isolated worker itself exceeds the GPU budget, the dispatcher kills it before recording a technical stop. User stops still use `SIGTERM` for graceful shutdown, with escalation after the cleanup timeout. Reviewed `dispatch.py` at lines 198, 226, and 276.

## Verified implementation

| Requirement | Evidence |
| --- | --- |
| Roster, data and optimizer | Seven registered profiles yield 10 KuaiRand and 25 MovieLens trajectories, each on seeds 2022–2026. Direct preflight reads the pinned Train and Validation arrays. Ordinary and A00 profiles use their registered seeds, row orders, batch geometry and optimizer options. |
| R5 and 7R training | KuaiRand uses the pinned R5 clean WD path at E1–E3 and the pinned R5 active objective thereafter. MovieLens uses the 7R BCEWithLogits path with each arm’s registered epsilon, ramp and Teacher EMA rate. The probe uses a detached embedding direction, and the perturbed forward retains the gradient through the student embedding. |
| Parity and readouts | The worker enforces exact KuaiRand WD parity at E1/E3 and exact selected Fast epoch, hash and Validation metrics for the R5 and 7R replays. Both phases call the same evaluator. KuaiRand E1–E3 uses the native forward and later checkpoints use routed logits. `mh_logit` averages co-epoch Fast and Slow logits before sigmoid, and its receipt binds the component hashes in that order. |
| Selection and RAM custody | A strict AUC increase replaces a selection, preserving the earliest tie. CPU FP32 states cross an anonymous pipe as bounded tensor buffers. The supervisor verifies digests, reaps all worker processes and freezes all 35 receipts and both five-seed Validation rankings before running Test in the same process. |
| Test gate and source identity | The claim requires the committed global freeze, exact roster, live state readback, pinned approval and clear workspace stop controls. Source preparation follows the claim. The source code verifies raw identity and the Train-fitted encoder/scaler and checks Test arrays, row hashes, and counts against the resolved protocol. One read-only cache is prepared per dataset. Each selected Test readout has one inference pass and a digest-checked Validation identity. |
| GPU admission | Current memory and power are checked per UUID, host RAM is checked independently, and the three memory classes calibrate on an isolated worker through active E4 and Validation. The session reservation is checked before co-scheduling with no worker count cap. The observed breach path sends `SIGKILL` before proceeding with calibration or completion. |
| Aggregation | The builder verifies run and epoch receipts, re-derives strict earliest peaks and uses the pinned historical scalar schemas and selectors. It keeps Validation and Test separate, pairs the same five seeds, and computes sample SD, paired t intervals and directional wins for the registered metrics. |

## Checks and disposition

Independently reran the project `check_training.py` entry point after the fix. It exited 0 at source digest `693ee37b5bb2261aeb36365999f0855ea4f3ccb478ff3299ee12396bc1ca22ed`. The run verified 35 registrations, 750 row order hashes, 15 initialization checks, synthetic gate denial and RAM readback, and three synthetic release cases covering shared GPU residency, host RAM, and isolated GPU overage. Test access and saved weights were both zero. In the initial review, a separate CPU check sent the full KuaiRand and MovieLens fixed1 tensor layouts through the pipe and verified the returned digests. Synthetic metrics at E1 and E4 matched the aggregation schema. Read-only checks matched the shared preprocessing source blobs and the canonical path, encoder and scaler pins.

This review made no implementation changes. The formal run must verify all 20 WD parity proofs and the 10 selected incumbent parity proofs. Real Test populations and historical Test scalar results remain unread by this review.

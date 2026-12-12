# Scheme 2 implementation re-review

## 1. Verdict

**PASS WITH FIXES** for commit `3b02dd5d9`. Both findings from the [initial review](REVIEW.md) are closed. Stage 0 is cleared to run.

## 2. Requirement verification

| Requirement | Evidence |
|---|---|
| Architecture, dispatch, and masks | The backend is unchanged since the initial review. CPU tests reconfirmed the KR and ML dimensions, parameter counts, task-major dispatch, exact uniform fusion, and zero outputs and gradients for ML `d0t1`. Assigned subset logits match full-forward logits with dropout disabled. |
| Objectives, gradients, and update order | Independent autograd tests verified the representation, router BCE, semantic, and router conditioning paths. The suite also covered assignment coverage, inactive private branches with primed Adam, weight decay, zero OOV rows, conditional clipping, matching member initialization and dropout streams, validation RNG isolation, and post-step EMA. |
| Shared protocol and reuse | The five-seed run matrix, shared baseline imports, ML carry-forward, split and row identities, selected/E10/E50 endpoints, and completion audit retain their reviewed semantics. The updated timing validator requires fields already emitted by both the local worker and the shared producer. |
| Alert replay | Trajectory and aggregate alert rows fit the strict CSV schema. Trajectory rows retain `scope=trajectory`, trajectory ID, carry-forward flag, and expected and collapse flags. Run receipts retain artifact hashes and import provenance. The regression writes an expected uniform-router alert and both Stage 2 decision receipts through the replay CLI. [Alert collection and replay](../common/tournament.py#L686) |
| Confirmation queue estimate | Replay sums the audited Stage 1 timings by dataset, arm, and seed. The estimate scales training and validation costs with official split row counts and adds recorded epoch overhead. It uses the same-seed primary as the no-router proxy. Completed and carried-forward runs are excluded from pending work. Dispatch writes the estimate to the queue event before supervision and retains it in the dispatch receipt. [Timing summary](../common/tournament.py#L649) [Dispatch](../common/dispatch.py#L435) |

All 68 common and Scheme 2 CPU tests passed with the isolated interpreter and dispatcher import paths. This included real KuaiRand and MovieLens first-batch ordinary and joint forward/backward, the replay and dispatch regressions, and atomic completion checks.

## 3. Bugs and deviations

- **CRITICAL, closed.** Trajectory alert fields now match the strict CSV schema, allowing the decision receipts to be written.
- **MAJOR, closed.** Stage 2 now records the pending queue estimate using audited Stage 1 timings before launch.

## 4. Corrections made

The coder applied both corrections in `3b02dd5d9`. This re-review adds the verification record.

## 5. Remaining verification

Stage 0 must record six CUDA smokes, two 200-step primary benchmarks, allocator and NVML residency, and the measured queue estimate. Production routing depends on audited completion receipts. The current lock leaves the published MovieLens comparison incomplete. The Stage 2 wall-time estimate assumes balanced GPU load.

## 6. Run clearance

Run Stage 0. Stage 1 requires an audited `READY` preflight, and Stage 2 requires the audited five-seed Stage 1 `ADVANCE` decision.

# REVIEW REPORT · EXP068 RAM recovery

## 1. Verdict

**PASS** for the reviewed CPU entry point. Reviewed companion receipt SHA-256 `d61fb1cc126d7f832d276105a2b26496e88158eeda2a5c89578bf612aca38b9a`.

## 2. Requirement verification

| Requirement | Independent evidence |
| --- | --- |
| Exact update and resume | The companion takes snapshots after accounted steps and at route, epoch and candidate boundaries. It restores Adam, route RNG, member steps and the partial objective tensor with its original dtype and order. It recreates the shuffle using a scratch generator and resumes at the original batch index. The update path preserves the reviewed loss, backward pass and clipping. |
| Routing and native hooks | Fixture row traces, scientific state digests, objective records and six-cell validation matched the reviewed runner. Forced replacement preserved MPT-Rec’s completed native reassignment, MMFI’s BatchNorm state and MGOE’s graph cache keys. Route order, batch tails and selected optimizer counts matched. |
| Learning-rate search and selection | Candidate two resumed after candidate one’s completion. Candidate one’s selected weights reached the stub endpoint when it led and when it tied. Curves, plateau state, selected steps and fit counts reconciled without duplicate validations. A seed-2023 fixture reused the frozen rate and incurred zero search cost. |
| Temporary storage and provenance | The same seed lock covers the companion. Private `/dev/shm` generations use a digest-verified atomic pointer with source, execution and run bindings. A forced exit during staging left the previous generation usable. A backend mismatch was rejected. Completion and abandonment removed the fixture RAM state. The original runner, entry point, model files, data loader and frozen dependencies have an empty Git diff against HEAD. |
| Test and receipts | The companion verifies the promoted state and current source receipts before handing off to the existing EXP068 per-seed gate. A crash after authorization yielded one stub endpoint call and an indeterminate receipt. A legacy authorization blocked entry before setup. Reopening a completed fixture returned the authoritative result. |
| Accounting | The committed route records reconcile rows, labels and optimizer calls. Candidate phase times reconcile to tuning and extra-search totals. The companion tracks invocation wall times, rebuild and restore costs, peak RSS and commit cursors separately. |

The four repository tests passed independently. Additional forced-exit comparisons passed for STEM at one thread, MGOE at two threads and MMFI at two and four threads. MPT-Rec’s multi-route refresh passed at one thread in the repository suite. Verification used controlled CPU fixtures and a stub endpoint.

## 3. Bugs and deviations

No critical, major or minor issues found in the reviewed paths.

## 4. Corrections made

Review findings recorded here. No implementation changes were needed.

## 5. Remaining limits

Host reboot or tmpfs loss removes recovery state. Time after a worker’s last observation is unmeasured unless the supervisor recorded it. The fixtures qualify continuation on the tested CPU settings. Formal-population runs and Test scoring remain part of the supervised experiment.

## 6. Run decision

Safe to launch eligible CPU trajectories through `examples/train_recovery.py` under the current supervisor, using the tested thread settings and checking available host and tmpfs capacity before dispatch. Keep the same settings and logical seed directory for replacement workers. Use the existing per-seed EXP068 authorization after the matrix and selected checkpoint are frozen.

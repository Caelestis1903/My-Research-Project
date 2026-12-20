# CODER IMPLEMENTATION REPORT — EXP094 §7 C

2026-12-21

## Implementation

The approved DESIGN.md has SHA-256 `93b21756385927940337d13d345e580d89566444ef0f6c8f5034b00817363dd6`. The supervisor uses the P-scope roster and the canonical worker interfaces from A and B. It begins after the main 195 trajectory supervisor has released its run-directory lock and its complete Validation freeze and Test completion receipts show 585 logical endpoints, zero failed endpoints and no remaining selected states. It holds that released lock while the supplement runs.

| File | Responsibility | SHA-256 |
|---|---|---|
| dispatch.py | Foreground scheduling, process and RAM custody, cap loop, retries, telemetry, final release | 7ab5d24597f31b2b75d656dd70a2c5d476c2411dbe38af96319ff7762a54b6f0 |
| selection.py | Final reviewed inventory, complete attempt authentication, independent parity disposition, freeze and RAM readback | 6870d1bbaefaf3a2e5e5b43e7f43deb3c26c5e8a8a4505dac5a9243a23e400b2 |
| test_evaluation.py | Independent one-shot authorization, official scalar endpoint authentication, new Test evaluation | 94b9b5c35ede75538f859283697e767292bef745f91b6bef74bee7080053d2fc |
| check_ops.py | Synthetic CPU checks | 0f37cdc423754c1ba78e79872b0f1bed81af0a1d6566e6dfe6706fbb73dd161c |
| examples/run.py | Module entry point | cc3bee53b1f4f5aa1237eee191bff8e5b4fff20dc5c2de823de3c2193a07ef95 |

All files are in `W/experiments/va_hat_epoch_20261221/`. The implementation accepts the complete reviewed final inventory with 13 baseline primary, three baseline screen and eight domain keys, including one domain curve reuse. It validates every trigger against the P policy, actual last epoch, original cap and original selected epoch. The scheduler starts each trigger at original cap + 50. A complete selection at the new cap queues another +50 replay from the original initial state after parity disposition. A strict earlier best accepts the final result, including a domain cap-return with a different actual returned epoch.

The supervisor verifies completed baseline receipts against the original configuration, population, source and Validation event prefix. It recomputes the strict earliest best and patience trace from sequential Validation events. It verifies the domain callback decision, actual returned and best epochs, the complete event curve and prefix result. Both kinds use receipt and evidence SHA-256 pins in each accepted selection. All 13 primary states are transferred over anonymous process pipes using typed in-memory pickle and checked by B's `verify_payload` on deposit and final readback. Domain and screening workers deposit only scalar completion evidence. The supervisor retains discrepant baseline payloads in RAM pending an independently reviewed prefix disposition. A failed domain replay remains failed until an independent review authorizes a new same-cap attempt.

## Resource scheduling

The per-card current admission predicate is measured memory below 85%, measured power below 85%, and host RAM below 90%. A separate physical-fit check uses the actual CUDA-usable total reported by each RTX 3090, with measured full-process NVML residency and available allocator/context observations. It accounts for current external usage and potential growth of active supervised processes using measured class occupancy. Startup protection lasts until model allocation and nonzero NVML residency. GPU decisions are independent and re-sampled after each launch. Historical same-model/population baseline observations are loaded from the archived supplement NVML samples and authenticated replay launch/sample metadata. Their full-process observation must cover the original fit's recorded allocator maximum. The supervisor measures an unobserved class on an otherwise idle card and updates occupancy from actual live samples. The archived KuaiRand domain resource samples covered the A-arm 2048-batch geometry, whereas the actual S trigger has batch 40960. The first actual S-arm domain fit supplies its own residency evidence. AREAD has initial launch priority. Allocation/sampling observations, process IDs, actual peaks and wall times are recorded. Worker telemetry also records CUDA allocator peaks at model setup and epoch events without changing native training, optimizer, model configuration or batch size.

Host RAM pressure suspends admission and releases one newest in-flight attempt to protect existing CPU selected states, preserving its failure evidence and requeueing the same cap. Actual CUDA OOM records the requested allocation and updates the physical-fit measurement. A failed co-resident job is eligible for retry, and an idle-card OOM enters a technical pause for diagnosis. A stop marker or terminal interrupt suspends new admission and drains already started atomic attempts, subject to measured RAM pressure.

## Test authorization and raw outputs

After all 24 selections are accepted, the supervisor publishes `VALIDATION_SELECTION_FROZEN.json` and `RAM_READBACK.json`. It revalidates the final independently reviewed inventory, source/evidence pins, primary release receipt and actual selected payloads before committing the supplement's distinct `TEST_ACCESS.json` one-shot claim under the authorization already recorded in the approved design. It authenticates all 70 original EXP088 primary scalar results against the official CUDA publication's exact canonical receipt, selection and Test authorization hashes, original state, split, epoch, LR, configuration and source. Original untouched endpoints carry their original scalars. An exactly identical selected scoring identity references the original result without an inference call. New exact duplicates may reference an already evaluated new state. The committed global Test claim permits the gate's cache accessor to open held-out data, with hashes and row identity verified by B. New selected identities receive one durable endpoint claim immediately before the native evaluation call. The full selected state and result identity are checked, with raw claims, inference counts, provenance and costs retained. Successful endpoint states are released from CPU RAM.

The raw interface provided to table aggregation is:

- `runs/<key>/attempt_N/{FIT_COMPLETE.json or RESULT.json, events.jsonl, prefix_parity.json}`, plus process/allocator evidence.
- `runs/extension_path.json` contains attempt rows with key, cap, path, status, receipt/event/parity SHA-256, actual selected and last epochs, stop reason, accepted_final, wall seconds, full process peak, optional next_cap and parity disposition.
- `VALIDATION_SELECTION_FROZEN.json` has `selections` keyed by all 24 unique job keys and binds the final manifest path/hash, independent inventory review path/hash, source pins, primary release and per-selection receipts/evidence hashes/dispositions.
- `RAM_READBACK.json` identifies each of the 13 primary payload digests and ordered state hashes, bound to the freeze file SHA.
- `TEST_ACCESS.json` binds the freeze, RAM readback, manifest, user authorization and live session. It remains the independent one-shot claim. `TEST_COMPLETION.json` records status, successful logical count, per-source counts, actual completed new inference count, durable new claims, errors and remaining RAM keys.
- `test_results/<key>.json` is produced for each of the 70 formal EXP088 primary keys with key/model/dataset/seed/lr, original_epoch/original_metrics, selected_epoch/metrics, source (`untouched`, `historical_reuse`, `same_state_alias`, `new_test`), inference_count, selected state hashes, canonical historical scalar receipt SHA and freeze SHA. A new endpoint also has `<key>.claim.json`. Failure receipts remain separately numbered. The D code consumes these records for the registered comparisons.

## Runner commands

Use the cloned environment and the existing W/P/B identities.

```bash
cd /home_new/xzf/va_hat_20261220/experiments/va_hat_epoch_20261221/examples
export CONDA_ENVS_PATH=/home_new/xzf/envs/va_hat_epoch_20261221
export PYTHONPATH=/home/xzf/Code/othermodels/baselines_20261217:/home_new/xzf/va_hat_20261220:/home/xzf/Code/phase0-3
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ER=/home_new/xzf/va_hat_20261220/research_report/26-12-20/epoch_extension
PY=/home_new/xzf/envs/va_hat_epoch_20261221/phase0-3-env/bin/python
# Preliminary Validation-only inventory may run during the main study.
"$PY" -B -m experiments.va_hat_epoch_20261221.inventory --output "$ER/preliminary"
# Final inventory after all 195 primary Validation completion receipts exist.
"$PY" -B -m experiments.va_hat_epoch_20261221.inventory --output "$ER" --require-current
# After independent final inventory certification and release of primary supervisor.
"$PY" -B -m experiments.va_hat_epoch_20261221.examples.run --manifest "$ER/trigger_manifest.json" --inventory-review "$ER/inventory_review.json"
```

The independent inventory reviewer supplies `inventory_review.json` with `verdict` equal to PASS or PASS WITH FIXES, nonempty `reviewer` identity, `blocking_issues_resolved: true`, and `manifest_sha256` matching the final manifest. The human-facing review remains in `inventory_review.md`.

A baseline attempt with a differing prefix is held in the live supervisor at `PREFIX_REVIEW.json` pending the independent review. The receipt includes `verdict`, `reviewer`, `blocking_issues_resolved: true`, `receipt_sha256`, `prefix_parity_sha256`, `disposition: "accepted_same_protocol_nondeterminism"` and `reason`. Acceptance continues the approved cap logic.

Retry of a blocked attempt uses `runs/retry/<request>.json` with the current session, key, same cap and reason. If the attempt failed prefix verification or is waiting on a prefix disposition, include the independent reviewer verdict, blocking_issues_resolved, reviewer, attempt_path, receipt_sha256 and prefix_parity_sha256. The request is consumed by the original live supervisor. Freeze and pre-inference technical recovery in the original process use `runs/retry_freeze.json` or `runs/retry_test.json` with session, stage (`freeze` or `test`) and reason. The Test gate resumes only unclaimed endpoints, authenticating already completed results and retaining claimed/failed states for disposition. A durable inference claim with no successful result requires independent disposition because the scoring call may already have occurred.

The foreground process is the RAM custody owner. If it is explicitly stopped before the freeze, verified diagnostic scalar completions can be recovered from the previous ledger and missing primary RAM is obtained by replaying the same last accepted cap or its recorded next cap. A restart after publication of the freeze or Test claim requires the original live custody session and independent recovery of the recorded evidence. This preserves the once-only endpoint authorization. The runner monitors `runs/supervision_status.json`, `runs/dispatch.events.jsonl` and the attempt logs for the current session.

## Checks

The specified cloned Python successfully imported the normal module entry point and rendered its CLI help. All five files passed AST syntax checks. The CPU-only check, run from examples with the specified PYTHONPATH and cloned Python, passed:

```
PASS: cap repetition, independent GPU admission and physical fit, typed RAM pipe, receipt/prefix checks, one-shot Test gate
```

The check covers 50→100, 75→125, repeated cap growth, early best, invalid completed-last metadata, independent GPU current thresholds, measured usable capacity, startup protection, unknown-class idle calibration, typed CPU tensor/NumPy/tuple transfer and tamper rejection, strict earliest tie and patience receipts, independent prefix review hash binding, incomplete RAM readback, stop and duplicate Test authorization rejection, and stale claim identity. The two prepared cache directories contain the expected held-out filenames. Actual array materialization remains gated by the authorized Test entry point.

Formal CUDA replay, full final inventory authentication, actual Test materialization and endpoint evaluation await the independent reviewer and current-conversation runner. The scheduler starts after main release and does not exercise the optional main-tail handoff. Historical resource measurements have the sampling coverage preserved in the archived receipts and live observations update them. True domain S residency is measured during the approved job. CUDA replay parity differences and once-only inference failures may require an independent disposition in the live RAM session. No project model-state files, training runs or Test scores were produced by this implementation check.

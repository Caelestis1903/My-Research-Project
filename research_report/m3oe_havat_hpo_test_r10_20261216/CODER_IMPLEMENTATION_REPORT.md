# R10 coder implementation report

Implemented the nine approved modules under `experiments/m3oe_havat_hpo_test_r10_20261216/`.

| Modules | Implementation |
| --- | --- |
| `provenance.py` | Authenticates the approved documents, Train/Validation cache, frozen dependencies, selected R5/7R Validation endpoints, and WD warmup references. Registers seven arms and seeds 2022–2026. |
| `models.py`, `worker.py`, `examples/train.py` | Replay the registered fixed1 kernels with the independent Slow EMA readout. Record five Validation metrics per epoch, retain the first exact Macro AUC peak for each readout, and check warmup and incumbent parity. Validation and Test share one evaluation function and the same per-epoch kernel selection. |
| `selection.py`, `dispatch.py` | Transfer detached FP32 CPU states over bounded anonymous pipes with hashes verified at deposit and readback. Release worker processes after E50. Enforce independent GPU admission and active E4 calibration for three memory classes. Keep the 35 selections and both Validation rankings in one supervised invocation and atomically publish the global Validation freeze. |
| `test_evaluation.py` | Requires the committed freeze, verified RAM states, scoped authorization, and clear stop controls. Claims Test once, authenticates one read-only in-memory cache per dataset, and evaluates each frozen readout once. |
| `check_training.py`, `build_tables.py` | Check pinned Validation inputs, order and initialization hashes, replay forwards and objective, synthetic RAM custody and Test denial. Build paired tables from authenticated completion receipts and the selected historical scalar endpoints after the run. |

Project Python `-B -m experiments.m3oe_havat_hpo_test_r10_20261216.check_training` exited 0 against source digest `3d928db0e7e1823561c3e88a4b5576d6616105c92020b039609ce3e14de33cb6`. It checked all 35 roster entries, verified 750 order hashes and 15 initialization profiles, identified the frozen references for all 20 warmup proofs, and passed synthetic CPU model, RAM custody, and Test gate checks. The synthetic KuaiRand native and routed logits and probabilities were bit exact. The synthetic MovieLens incumbent losses matched the R7 objective exactly. Test access count and saved weight count were both zero.

Formal GPU training and exact historical selected Validation parity remain to be verified during the supervised run. Review should confirm the switch from KuaiRand native clean evaluation at E1–E3 to routed evaluation at E4–E50, as required by DEC-021. Exact historical selected Fast metrics and model hashes remain the gates for entering Test. The historical scalar aggregation has not run.

## Code review fix

`dispatch.py` now sends `SIGKILL` to a worker selected for release when measured session GPU residency exceeds 8192 MiB or host RAM reaches 90%. It checks the hard limits before calibration and completion processing and logs the measured value, limit, release reason, PID, and signal. The existing retry path requeues interrupted attempts and requires an isolated retry after a shared GPU budget breach. A single worker above the GPU limit is killed before the run stops with a technical error. User stops continue to use the graceful epoch boundary shutdown.

`check_training.py` passed three synthetic regressions for a shared GPU limit breach, a host RAM limit breach, and a single worker above the GPU limit. The full preflight exited 0 against source digest `693ee37b5bb2261aeb36365999f0855ea4f3ccb478ff3299ee12396bc1ca22ed`. Test access and saved weight counts remained zero.

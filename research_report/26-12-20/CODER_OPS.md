# CODER IMPLEMENTATION REPORT — §9.3

## Implementation

- `selection.py` tracks the first strict maximum Validation Macro AUC independently for Online, Fast EMA and Teacher EMA. Each selected FP32 CPU state is detached, bounded on anonymous-pipe transfer, and digested after receipt. The freeze reconstructs selections from all 50 epoch receipts, verifies the registered identities, diagnostics, clean warmup and RAM state, and commits all 195 trajectories and 585 selections using an exclusive JSON publication. It ranks the three operating points for each preregistered search arm using five-seed Fast Validation Macro AUC, tied mean selected logloss and BASE/EPS_UP/LAM_UP order.
- `dispatch.py` runs the registered workers as children of one foreground supervisor. Each GPU is admitted independently using current sampled memory/power below 85% and host RAM below 90%. Initial first-step allocation receipts and nonzero measured residency protect pending startups. KR A5 starts on both cards, with A5 ML_A00 and ML_7R launched early. The queue interleaves profiles while weighting long KR jobs. Actual CUDA OOM enables an additional physical-fit check using measured CUDA-usable capacity and observed full process residency (allocator peaks and measured context overhead). Within one profile a measured active BASE high-water mark covers smaller objective/no-diagnostic classes. Unmeasured classes are admitted when physical capacity can be established. A measured host RAM overage releases and requeues the newest worker. Batch size and seed stay registered on retry. The ledger and supervision status record actual resource samples, worker identities, failures, readiness and retained selected bytes.
- `test_evaluation.py` authenticates the committed complete freeze, current source/environment identities, active RAM selections and current stop controls before the exclusive study-scoped Test claim. It obtains one verified cache per dataset through the historical pinned population and preprocessing primitives. The current raw paths are explicitly bound to the original protocol SHA and split fingerprints. It verifies and joins the R10 historical scalar Test table using its published SHA only after the new claim. Exact historical A5 replay receipts, old freeze, original Test result and cache proofs determine historical reuse. A8 Fast/Teacher identity determines the shared inference alias. Each endpoint has an exclusive claim and result receipt. Completed states are released, while a failed readout's state is retained for inspection. Full matching replay yields 45 historical reuse rows, 10 A8 aliases and 530 real new inference passes out of 585 logical rows.
- `check_ops.py` exercises actual synthetic CPU tensor pipe transport, identity corruption/truncation, strict ties, independent admission, physical fit, full-roster mock freeze, HPO tie precedence, stopped/missing and fabricated authorization rejection, duplicate claim rejection and a mocked one-shot cache acquisition.

## Checks

The clone interpreter is Python 3.13.5, PyTorch 2.9.0+cu126, CUDA runtime 12.6, cuDNN 91002 and GPU driver 570.144. The lock snapshot hash is `5ca1c78d5a1f58636eb3a23b51fd2dbd550c9b2619b9fd918882d622070ebb13`.

- CPU `check_ops` completed with PASS.
- `provenance.preflight_inputs()` returned 115 verified source identities. Both Train/Validation data hashes match their registered values.
- The dispatcher CLI imports from the approved examples directory and displays its deadline option. Invoking from the workspace root can resolve historical source replicas from the wrong directory. Use the command below to ensure the approved import origins.

Test data acquisition and endpoint inference are mocked in the implementation check. Real training and frozen Test execution are assigned to the reviewed runner stage.

## Foreground runner entry and live recovery

Run after independent implementation review from the current workspace examples directory.

```bash
cd /home_new/xzf/va_hat_20261220/experiments/va_hat_20261220/examples
export PYTHONPATH=/home_new/xzf/scheme1_decoupled_anchor_20261209:/home/xzf/Code/phase0-3:/home_new/xzf/va_hat_20261220
export PYTHONDONTWRITEBYTECODE=1
export CONDA_ENVS_PATH=/home_new/xzf/envs/va_hat_20261220
/home_new/xzf/envs/miniconda3/bin/conda run --no-capture-output -n phase0-3-env python -B -m experiments.va_hat_20261220.dispatch --deadline 2026-12-21T11:53:00+00:00
```

Monitor `runs/dispatch.events.jsonl` and `runs/supervision_status.json` under this report directory. Startup records carry the exact roster, configs, runtime and source pins. The supervisor handles OOM requeue and host RAM releases automatically. A failed worker or A5 parity discrepancy can be retried in the original supervision session by placing a JSON request in `runs/retry/<unique-name>.json` containing `{"session": "<live session>", "key": ["<profile>", "<arm_variant>", 2022]}` with the actual registered seed. The supervisor consumes the request and preserves the original attempt directory. An independent reviewer may explicitly approve an A5 replay as a new trajectory under the design's hardware/runtime discrepancy rule, writing `replay_dispositions/<profile>/<arm_variant>/s<seed>.json` containing the exact key, `disposition: "new_trajectory"`, `parity_hash` computed with provenance.digest over the replay parity receipt, `review_verdict: "PASS"`, and concrete `hardware_or_library_evidence`. The freeze embeds the reviewed disposition and its SHA.

An endpoint failure produces a durable claim and failure receipt. The supervisor continues other eligible endpoints, retains unfinished states and reports incomplete Test coverage. Once-only cache or endpoint claims prevent reopening those operations. The supervised session and all RAM custody are process-local. A process exit loses its RAM state, so preserve the foreground supervision process through recovery and release.

## Reviewer focus

The first real allocation checks, R5/R7 matching replay, diagnostic completeness, runtime admission and one-shot Test endpoint identities must be verified in the approved RUN. Historical Test table and raw population cache access remain subject to the new global freeze and claim gates. The runtime output counts must be checked against actual claims and reuse or alias receipts.

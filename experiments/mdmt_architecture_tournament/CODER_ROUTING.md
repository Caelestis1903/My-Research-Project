# CODER IMPLEMENTATION REPORT

## Dispatch and routing

- Implemented the Scheme 3 matrix on branch `26-12-14` from design commit `8ca2b4e3614b1d8341ab3ce364c201cb1fad9b35`. Stage 0 schedules six CUDA smoke updates and two 200-step benchmarks. Stage 1 schedules 20 Scheme 3 trajectories. A Stage 1 `ADVANCE` enables the 30-trajectory Stage 2 matrix, with 20 launches and ten identity-matched MovieLens carry-forwards.
- Stage 0 audits all 20 shared baseline imports in the Scheme 2 workspace `/home_new/xzf/scheme2_20261212` at `f16c200bd29e6ef953a90f8b685e6606bce32b4d` on branch `26-12-12_v2`. Each pinned `common/runs/.../_IMPORT.json` binds the artifact hashes and trajectory to the original producer in `/home_new/xzf/scheme1_20261212` at `b0b766b686d85a167865068a7ed051439113cab5` on branch `26-12-12`. The audit resolves the pinned producer configuration, verifies the original 50-epoch record, and compares its bytes to the Scheme 2 import. Reports link both paths and their hashes.
- Dispatch checks both stop controls and samples every card independently against the 85% memory and power limits and the 90% host RAM limit. It holds new admissions during first-update allocation, then refreshes telemetry. The 8,192 MiB cap uses the supervisor's worker PIDs and measured full-process footprints. For a CUDA OOM retry, the supervisor also checks usable card capacity with the original batch settings and a fresh attempt.
- Formal replay verifies artifact digests, fitting row order, training and pair counts, selection, and scalar diagnostics. The gate uses equal five-seed comparison and diagnostic means. Reports include calibrated and raw AUC, their difference at the same forward, both smallest KuaiRand fitting-support cells, and selected, E10 and E50 results for online and EMA. Stage 2 verifies the persisted Stage 1 receipt and each carried trajectory's identity and artifact hashes.
- The pinned published MovieLens pool is empty. Stage 2 can complete execution with qualification `INCOMPLETE` if the pool remains empty.

## Runner commands

After independent review clearance and closure of blocking fixes, execute the Stage 0 and Stage 1 commands in order. Proceed after each successful command.

```bash
cd /home_new/xzf/scheme3_20261214/experiments/mdmt_architecture_tournament
py=/home_new/xzf/envs/scheme3_20261214/phase0-3-env/bin/python
"$py" -B -m common.dispatch stage0
"$py" -B -m common.dispatch stage1
"$py" -B -m common.tournament --stage 1
```

The Stage 0 supervisor runs the CPU tests, verifies CUDA visibility on the selected cards, and writes its bounded evidence and queue estimate. Stage 1 replay produces the screening receipt. With `ADVANCE`, execute the following commands.

```bash
"$py" -B -m common.dispatch stage2
"$py" -B -m common.tournament --stage 2
```

With `STOPPED`, the Stage 1 replay writes the final mechanical decision and comparison. A retry after an interrupted attempt uses the same dispatch command with `--attempt-reason 'reason'`.

## Checks and pending evidence

All 19 CUDA-hidden tests passed. They cover the matrix and CLI budgets, producer binding, calibration and pair denominators, five-seed gate replay, diagnostic streaks, Stage 1 receipt binding, admission limits, and stop controls. The read-only audit verified 20 imports and 54 artifact files per import. The routing auditor also accepted in-memory worker manifests for both datasets and all three arms.

CUDA Stage 0 receipts, measured queue estimates and formal replay remain for the reviewed run stage.

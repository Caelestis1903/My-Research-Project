# R9 Phase A Aggregation Report

**Stage:** PHASE_A_SELECTION_ONLY / VERIFICATION_INCOMPLETE (1/5 seeds)  
**Scope:** DEC-019 Phase A, seed 2022, Validation-only aggregation.  
**Ranking rule:** DEC-017 selected checkpoint six-cell equal-weight Macro AUC; ties use selected Macro LogLoss ascending, then arm ID. The selected checkpoint's six cell AUC/LogLoss values and Macro LogLoss are retained. E10/E50 are auxiliary training-dynamics fields only.

## Command and execution

Executed from the project root with the project Python environment and required `PYTHONPATH`:

```bash
PYTHONPATH=/home_new/xzf/scheme1_decoupled_anchor_20261209:/home/xzf/Code/phase0-3 \
  /home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -B \
  -m experiments.m3oe_hparam_search_r9_20261215.build_tables
```

**Exit code:** 0. The captured command output is in `build_tables.execution.log`. The builder source hash remained `9661adac742f07fd349f6663fb8e43e4aa67fc0696a30f5eb60c7b3dfbb082e1`, matching the reviewed digest in `REVIEW.md`.

The first invocation also exited 0 and created the output directory, but `tee` could not open its log because that directory did not yet exist. The builder was rerun after directory creation; the successful captured invocation above exited 0.

## Receipt and table checks

- All 28/28 registered seed-2022 trajectories were accepted: 11 KuaiRand and 17 MovieLens. The run record reports `phase_end=complete`, 28 completed, no failures, and no pending work; dispatcher exit code was 0.
- The builder verified 1,400/1,400 candidate epoch receipts, 7,000/7,000 candidate readout rows, and 22/22 KuaiRand parity proofs. `availability.json` records `complete=true`.
- There are 28 `_SUCCESS.json` receipts under the R9 run tree and zero saved weight/checkpoint files (`.pt`, `.pth`, `.ckpt`, `.pkl`, `.safetensors`).
- `availability.json` records `test_access_count=0`, with KuaiRand 0 and MovieLens 0. No Test paths were opened.
- The ranking order in `search_summary.csv` was checked within each dataset using full-precision selected Macro AUC descending, selected Macro LogLoss ascending, and arm ID. It contains 34 rows, including candidates and frozen references.
- Every row in the CSV outputs, including historical/frozen rows, carries `PHASE_A_SELECTION_ONLY_VERIFICATION_INCOMPLETE` and `PHASE_A_SELECTION_ONLY / VERIFICATION_INCOMPLETE (1/5 seeds)`.

## Outputs

| File | Rows / status |
| --- | ---: |
| `search_summary.csv` | 34 |
| `endpoints.csv` | 438 |
| `validation_epochs.csv` | 7,206 total: 7,000 candidate readout rows plus 206 frozen reference rows |
| `trajectory_costs.csv` | 43 |
| `availability.json` | Complete; 28 accepted trajectories |
| `build_tables.execution.log` | Captured successful command output; exit code 0 |

No formal GO/NO-GO/PASS/FAIL, retain, or reject judgments are made from this one-seed Phase A aggregation.

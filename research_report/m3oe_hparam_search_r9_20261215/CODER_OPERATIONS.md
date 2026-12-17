# Round 9 dispatcher implementation handoff

**PHASE_A_SELECTION_ONLY / VERIFICATION_INCOMPLETE (1/5 seeds)**

[dispatch.py](../../experiments/m3oe_hparam_search_r9_20261215/dispatch.py) supervises the 28 registered Validation trajectories for seed 2022. It derives the worker arguments from the registered arm configuration and checks authenticated completions before populating the queue. Workers run from the Round 9 `examples` directory on their assigned GPU UUID and write to `runs/<dataset>/<arm>/s2022/attemptN`. The run lock and active-process check protect against duplicate launches during reentry.

The dispatcher prioritizes the three A00 trajectories and starts KuaiRand alongside MovieLens when a second card is eligible. It calibrates by GPU UUID, dataset and memory class. Ordinary EPS, LAM, RHO and WD configurations share one class within a dataset. The two ASAM radii share a class, and the three A00 radii share another. PGD2 and SYM_HIST each have their own class.

Each initial calibration uses a roster trajectory isolated among this session's workers on its GPU through active epoch 4. The dispatcher authenticates E1–E4 training and all five Validation readouts, including KuaiRand's E1 and E3 parity and A00's native row orders. A subsequent telemetry sample must confirm the same live PID before the dispatcher stacks workers. The trajectory then continues its registered 50 epochs. Reentry authenticates the original calibration, later increases to the class residency bound, CUDA OOM placement evidence and budget releases.

Admissions use current GPU memory and power below 85% independently per card and current host RAM below 90%. The inclusive 8,192 MiB session limit uses sampled full-process residency and observed allocator growth. The supervisor refreshes telemetry after each start or exit. Following a CUDA OOM it also checks measured CUDA-usable physical fit and preserves the original batch size. It checks both workspaces' stop controls and records final completion and interruption outcomes after workers finish their current epoch.

## Foreground runner command

Run from `/home/xzf/Code/phase0-3` after the independent implementation review.

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=/home_new/xzf/scheme1_decoupled_anchor_20261209:/home/xzf/Code/phase0-3 \
    /home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -B -m \
    experiments.m3oe_hparam_search_r9_20261215.dispatch
```

The foreground supervisor records preflight, admission, calibration, and completion in `runs/dispatch.events.jsonl`. Each worker's execution log sits beside its attempt directory.

## Verification

- Compiled the dispatcher source in memory with the project interpreter. The actual worker parser accepted all 28 generated commands with CUDA discovery stubbed.
- CPU fixtures checked A00 priority, KuaiRand and MovieLens interleaving, class sharing, isolation across GPU UUIDs and datasets, fresh PID sampling, strict GPU and RAM thresholds, the inclusive session budget, and post-OOM physical fit.
- Temporary receipt fixtures checked A00 and KuaiRand order and parity routing, rejection of incomplete E4 readouts, replay after completion annotations, later per-class peaks, and cleanup OOM evidence. Supervisor fixtures covered both workspace stop controls, interruption during startup and after worker initialization, technical failure, skipping an existing completion, and rejection of duplicate completion receipts. Calibration fixtures stubbed the table validators to exercise the dispatcher contract.
- CUDA telemetry, training, and full Validation receipt authentication remain for the reviewed foreground run.

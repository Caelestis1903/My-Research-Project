# CODER IMPLEMENTATION REPORT

The EXP088 recheck has a separate scalar export for persisted attempts abandoned before Test authorization. After the 30 official seed results and their successful launcher exits are available, run the following from the repository root.

```sh
CUDA_VISIBLE_DEVICES='' /home_new/xzf/envs/exp088_recheck_20261217/phase0-3-env/bin/python -B \
  -m research_report.published_models_20261215.recheck.interrupted \
  --stage /tmp/exp088-recheck-20261217
```

[interrupted.py](interrupted.py) writes `tables/interrupted_attempts.csv` with one row per abandoned attempt. Each row links the official replacement, scalar event logs, source receipts, and launch and sampling ledgers. The launch binding uses the exit's attempt path when available and exact echoed events in retained console logs when they identify an otherwise unbound launch. A sole compatible earlier launch also resolves a missing exit. The CSV retains the original stage identity from the launch environment and links records relative to the CSV, including after stage relocation.

Candidate progress records the exact IDs, completed setup, Validation epochs, fits, diagnostics timing, and last recorded stage. Training, refresh, and Validation times for a partial fit sum its completed epoch events. The wall duration stays blank without an exit record. The last sample that places the process on the selected GPU provides a recorded lower bound, and NVML peak means the maximum observed numeric sample. CUDA allocator and host RSS peaks come from available completed fit receipts. Observed graph build time sums cache misses. Cache access, graph build, and the enclosing preprocessing and model setup times overlap.

[test_interrupted.py](test_interrupted.py) passed four engineering fixtures in the dedicated environment with CUDA hidden. The fixtures cover a relocated stage, completed and partial fits, cold and reused graphs, post-relaunch sample exclusion, a recorded failure exit, missing exit records, console disambiguation, and the authorization and completion checks.

The live stage was inspected for schema only. The formal CSV awaits completion of the official cohort.

# CODER IMPLEMENTATION REPORT · EXP068 RAM recovery

## Implementation

- The opt-in entry point is `experiments/published_models_20261215/examples/train_recovery.py`. Use the same experiment arguments as `examples/train.py` with `--device cpu`. Repeating the command resumes the logical run under its seed lock. For explicit abandonment, pass `--abandon` with the same `--output`, `--model`, `--dataset` and `--seed`.
- `recovery.py` commits private tmpfs generations at setup, timed batch boundaries, route completion, validation and candidate completion. Resume reconstructs the original permutation and first unfinished batch, restores each route’s model, optimizer and RNG state, and reconciles the scalar event log.
- The companion retains both candidate curves and costs and the strict winner’s inference state. It checks the rebuilt route graph keys and winning hashes, then uses the reviewed matrix, selection and Test functions. The companion publishes `RECOVERY_SOURCE.json` and tracks process invocations, commit/restore times, cursor, counts and observed wall time in `RECOVERY.json`. A previous Test authorization without a scalar endpoint produces `TEST_INDETERMINATE`.
- The shared runner, data path, design, model adapters and original entry point are byte-identical to HEAD. The companion enforces the CPU scope supplied for this recovery.

## Checks

- The entry point’s help command, syntax compilation and whitespace checks passed in the isolated published-model environment.
- The focused CPU suite passed all four checks. MMFI recovered a shuffled partial route in candidate two while candidate one retained its lead. MPT-Rec recovered after a multi-route native refresh. MGOE recovered in candidate two and kept candidate one on an exact tie. These fixtures compared the reviewed path, an uninterrupted companion and a fresh process replacing a forcibly exited worker.
- The comparisons matched row order, scientific state digests, objective aggregates, validation and selection, including MMFI BatchNorm buffers, MPT-Rec latent state and MGOE graph/cache keys. Fixture costs reconciled to route counts and the two fit durations. The staged-write and authorization fixture retained the preceding commit, rejected a backend mismatch, opened the stub endpoint once and removed private RAM state on abandonment. Reinvoking a completed fixture reused its official result.

```bash
/home_new/xzf/envs/published_models_20261215/phase0-3-env/bin/python -B -m pytest -q -p no:cacheprovider experiments/published_models_20261215/tests/test_recovery.py
```

## Scope and limitations

The fixture suite uses small CPU populations and a stub endpoint. Host reboot or loss of `/dev/shm` loses the recoverable state. A terminated worker’s interval after its last recorded observation is unmeasured. Independent review precedes formal execution.

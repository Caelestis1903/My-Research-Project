# CODER IMPLEMENTATION REPORT — pre-freeze acceptance

## M1 — trajectory and global diagnostic acceptance

- `selection.verify_trajectory` now calls the shared `build_tables.validate_metrics`, `validate_diagnostics` and `validate_dose` functions on every applicable epoch. These checks operate both when the supervisor accepts an individual trajectory and when it freezes the complete roster. Every BASE epoch requires the complete diagnostic grids and every active A1–A8 epoch requires the full four-group training dose records.
- A dataset panel registry persists across the full freeze loop. Each dataset entry begins with the canonical deterministic panel derived from authenticated Validation inputs. Every BASE arm, seed and epoch, including both ML profiles, must match its dataset panel. Each diagnostic probe key must match the registered dataset, seed and epoch.
- The shared diagnostic validator checks the panel hash, unique support, direction and task grids, required metric names, decomposition records and summary sample/zero/undefined counts. The shared dose validator checks the existing worker's fixed bin edges, domain and all-row totals, bin counts, actual radius summaries, gradient zero/clamp counts and the defined A1 random-direction null fields. The shared six-cell validator requires all metric and count columns, finite values, integral nonnegative counts, positive/negative totals and equal task population sizes within a domain.

## M2 — warmup and A8 identity

- Clean E1–3 Online and Fast comparisons include every registered arm/setting of each profile and seed. The independent Teacher comparisons include all matching configurations except A8, whose Teacher is the shared Fast.
- A8 requires identical Fast and Teacher evaluation records at every epoch, including model hash. Reconstructed earliest strict-max selections must agree on selected epoch, model hash, component hash and metrics. Each readout retains its own role labels. Validation state readback retains the existing digest verification.

## m1 — Test evidence accounting

`build_tables.validate_test_completion` reconciles the actual exclusive dataset cache claims and the supervisor's `TEST_COMPLETION.json` with the authenticated endpoint rows. Final aggregation verifies the expected claim file set, claim identities, session/freeze, complete dataset coverage, empty remaining RAM state list, zero failures and all per-dataset inference, logical, historical reuse and alias totals. Availability reports the observed count of verified cache claims. Validation-only aggregation reports zero and uses Validation receipts alone.

## Basic verification

Both checks ran successfully in the approved Conda clone from the experiment's examples directory, with the approved PYTHONPATH, bytecode disabled and CPU thread limits.

- `python -B -m experiments.va_hat_20261220.check_ops` — PASS, exit 0. Actual trajectory verification accepted synthetic complete epochs and distinct A8 readout role labels. Negative checks rejected a missing diagnostic direction, a missing metric, an inconsistent undefined count, incorrect dose-bin totals, incorrect six-cell counters, per-epoch A8 model and metric discrepancies, a changed selected epoch and a cross-trajectory panel discrepancy. Warmup accepted an A8 shared Teacher alongside separate independent Teachers and rejected an independent Teacher discrepancy. The existing full-roster mocked freeze, RAM and authorization checks passed.
- `python -B -m experiments.va_hat_20261220.check_tables` — PASS, exit 0. Synthetic diagnostic geometry and streaming Validation aggregation passed with complete native dose records. Mock completion reconciliation accepted matching claims and rejected incorrect completion counts, mismatched cache claim identity and missing cache claim files.
- `provenance.verify_sources()` — 115 verified source identities, source-map digest `4afa699302aacd241ee134ecffbfca64cbb6783515822692b2cc42114e025c0f`. The stop-marker check was clear.

The implementation changes are confined to `selection.py`, `build_tables.py`, `check_ops.py` and `check_tables.py`. Tests used constructed data, synthetic model states and mocked Test receipts. Full historical replay and complete real 195-trajectory acceptance remain RUN-stage tasks following independent review. Real Test data remained sealed.

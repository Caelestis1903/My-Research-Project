# CODER IMPLEMENTATION REPORT — diagnostics and tables (§9.2)

## Implementation

- `experiments/va_hat_20261220/diagnostics.py` implements the SHA256-selected natural Validation panel, a private diagnostic generator, shared Student probe gradients for joint and per-task local/history/HA terms, shared-embedding Teacher VAT, and native and equal-radius diagnostics. It records scalar summaries, decomposition residuals, task and direction relationships, support and exclusions, actual radii, and label/target reliability. Module modes are restored on exit. The panel identity is cached per dataset and Validation row sequence.
- `build_tables.py` independently reconstructs earliest strict Validation maxima from epoch receipts, verifies the frozen selection and five-seed Fast HPO ranking, and builds all §7 endpoint, trajectory, paired, factorial, stage, domain, mechanism, dose and availability tables. The BASE A5−A2 contrast is included for KR_R5, ML_A00 and ML_7R. Within-trajectory readout differences use both independent selected endpoints and the common Fast-selected Validation epoch. The 2×2 effects are calculated within each seed.
- The table builder checks each diagnostic grid and sample count, actual training dose coverage, Test cache and endpoint receipts, source-specific inference claims, historical reuse, and A8 alias identities. Final historical reference joins use the pinned R10 scalar reference reader after all new Test receipts have been authenticated. The intermediate `--validation-only` mode uses the completed Validation receipts and writes to `tables/validation_only`.
- Raw mechanism and stage tables use lossless gzip CSV. The manifest records each table or size-bounded shard's columns, row count and SHA256. Panel row IDs and their hashes are recorded in `diagnostic_panels.json`. Each raw epoch and mechanism row links to the epoch JSON and receipt hashes. Undefined numerical values remain empty with validity and zero counts.
- `check_tables.py` exercises a constructed linear model with a private diagnostic probe, constructed five-seed metric arrays, and a temporary four-epoch Validation receipt.

## Basic verification

The following invocation succeeded from the new experiment's examples directory, using the version-specific Python environment.

```bash
PYTHONPATH=/home_new/xzf/scheme1_decoupled_anchor_20261209:/home/xzf/Code/phase0-3:/home_new/xzf/va_hat_20261220 \
/home_new/xzf/envs/va_hat_20261220/phase0-3-env/bin/python -B \
  -m experiments.va_hat_20261220.check_tables
```

Checks passed for panel repeatability, component and task decomposition, equal radii, unchanged synthetic model states and CPU RNG, restored modes, JSON serialization, complete diagnostic dimensions, undefined values, paired sign and CI calculations, five-seed ranking and ties, all three A5−A2 BASE contrasts, the 2×2 formulas, stage identities, compressed CSV, earliest selection at a tied Validation peak, and trajectory forward/backward counter aggregation.

## Review scope

Formal runs and actual Test acquisition remain pending. The synthetic checks exercise CPU geometry and the Validation-only streaming entry point. Real GPU kernel parity, optimizer-step instrumentation checks and Test authorization checks are covered by the corresponding algorithm and operations coder handoffs. The final large-table path and historical Test scalar joins require frozen real receipts. No historical result files or raw Test inputs were accessed in these checks.

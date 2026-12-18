# EXP093 coder correction for repeated event identity

## Implementation

The supervised preflight's duplicate audit found 203 repeated keys (443 rows), including 180 keys (391 rows) wholly in author Train/Validation. One eligible two-row key required a source auxiliary field to establish its correspondence. The approved DESIGN §5.2 permits identifiable source fields for this purpose.

- `alignment.disambiguate_play_time` applies after the existing distinct-X mapping and boundary check. It selects wholly eligible repeated keys still requiring occurrence resolution. P3 auxiliary reads use the reconstructed sidecar's `log_file` and `log_row`; author reads use `load_source`'s original filtered CSV row numbers. Each read verifies the four event-key fields against the corresponding existing identity.
- The reader selects those source rows and the event-key and `play_time_ms` columns. Finite nonnegative decimal values establish correspondence when each value is unique within its original repeated key and the two sources have equal multisets. The corresponding permutation is fixed before the mapped P3 target read and the cross-source label comparisons. Unresolved groups retain the existing within-source X/y equivalence requirement. Test-only groups retain the existing exclusion receipt, and unresolved role-straddling groups remain blocked by the preceding X check.
- The duplicate verifier checks that each mapped group retains its original canonical row multiset and that a play-based mapping agrees with the mapping established before target selection. It verifies eligible binary targets independently and records checked/disambiguated key and row counts, the auxiliary method, the full permutation hash, and the existing X/y-equivalent and Test-only counts. The population's hashed alignment audit and existing permutation file carry this identity evidence. Raw play values are temporary to the resolver. Model input columns, support variables, encoders and training use the existing population interface.
- `population._prepare_kr` invokes the resolver between distinct-X resolution and selection of mapped P3 labels. It continues to use P3 X/y for E_order, author X/y for A, and the existing role/domain, raw-field, label-difference and encoded-input comparisons.

## Checks

Executed from `baselines_20261217` in the pinned environment:

```bash
export CONDA_ENVS_PATH=/home_new/xzf/envs/ple_protocol_20261218 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
conda run --no-capture-output -n phase0-3-env python -B -m pytest -p no:cacheprovider -q experiments/ple_protocol_20261218/tests/test_population.py
```

**18 passed in 1.64 seconds.** `git diff --check` also passed.

Four synthetic regression cases cover equal distinct values in reversed source order (including decimal representations), mismatched auxiliary values, nonunique auxiliary values, and an invalid auxiliary value. The successful case verifies canonical identities across the Train/Validation boundary, a retained actual target disagreement, the raw-X comparison, the permutation hash and duplicate counts. The latter three cases reach the existing ambiguous-label rejection. The synthetic CSV parser inspection checks the original source-row selection and selected columns, including gaps in filtered author rows and different raw-log ordering. It establishes that auxiliary access excludes Test-only occurrences and that the eligible equivalent group retains X/y equivalence. The existing population tests also pass, including the authorized Test exclusion regression and the unresolved boundary-straddling check.

## Remaining verification

The real preflight remains for the supervised RUN stage following independent review. This implementation used the supplied aggregate audit and synthetic fixtures. Actual read scope, accepted duplicate counts, source mapping, and population identity receipts require that preflight.

# EXP093 coder corrections for REVIEW findings 1 and 2

## Finding 1 — CSV source inference

- `population.load_source` uses source-default pandas CSV inference on X-only `usecols` for MovieLens, P3 typed KuaiRand and author KuaiRand. ML D inherits the default inference used by historical ML. KR D retains its explicit historical dtype map.
- The actual preflight reader records the parser mode, inferred raw column dtypes and any `DtypeWarning` in the source-parser receipts in population manifests and `AUDIT.json`. D also records its encoder-source parser. Warnings include the input path in the emitted diagnostic. Failed typed encoders identify the field, dtype and underlying error, retaining the current error-handling procedure.
- Full-domain typed sparse encoding invokes sklearn `LabelEncoder.fit_transform` directly. The existing `MinMaxScaler.fit`/`transform` path, encoder and scaler fingerprints, fit identities and per-field dtype receipts remain available for preflight review.

## Finding 2 — unresolved held-out occurrences

- `alignment.verify_duplicate_groups` records the canonical P3 IDs of unresolved repeated-key occurrences wholly in E_order/A Test, along with verified matched and excluded ambiguous counts. The receipt is embedded in the existing hashed `AUDIT.json` through `prepare_all`.
- `alignment.compare_sources` excludes those canonical IDs from all raw-field difference, missing-value and category correspondence calculations. Each field records verified matched support and excluded ambiguous support. A category bijection is NA if verified support is empty.
- Authorized A Test readout uses the same canonical-ID receipt. Its P3 label audit compares only verified matched occurrences from the union of G and D Train/Validation. Each domain reports the native A Test population, candidate lawful P3 overlap, verified matched support, total excluded ambiguous rows, the intersection of excluded ambiguity and lawful P3 support, and both task disagreement counts. Native Test predictions and labels use the complete authorized A population and original ordering.
- The occurrence permutation, native role assignment, fitted population, and Test authorization are preserved. Distinct X or permitted within-source X/y equivalence continues to establish correspondence under the approved design.

## Checks

Executed in the designated environment from `baselines_20261217`:

```bash
export CONDA_ENVS_PATH=/home_new/xzf/envs/ple_protocol_20261218 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
conda run --no-capture-output -n phase0-3-env python -B -m pytest -p no:cacheprovider -q experiments/ple_protocol_20261218/tests/test_population.py
```

Result: **14 passed in 1.62 seconds**.

- A 160,001-record synthetic ML CSV reproduces the mixed ZIP chunk inference identified by the reviewer. X-only default inference matches the full default source read, including the integer `5`, trailing string `ABC`, and the recorded mixed-type warning.
- Synthetic KR CSV verifies both typed source reads against default pandas and direct sklearn encoding, and KR D's historical string and float32 parse types.
- The held-out duplicate fixture establishes two indistinguishable P3 occurrences with distinct labels in G/D permitted roles. Their A matches remain in the natural Test population. The raw category comparison excludes both and the authorized A Test audit has three candidate lawful P3 rows, one verified matched row, two excluded ambiguous rows and zero verified label disagreements. The comparison without exclusions produces a different raw category correspondence and row-difference count. The authorized native Test arrays retain every row, original order and original A label, and unauthorized Test access raises.
- The existing split, encoder/scaler, repeated-key, source reconstruction, role-limited label reading and cache checks also pass. The first duplicate fixture had an empty physical-domain global Validation role, which was corrected by providing all three domains in each global role.

## Remaining verification

The approved supervised preparation will establish actual parser receipts, source counts, raw source reconstruction, author mapping, duplicate support and actual encoder/scaler identities. A genuine parser ambiguity incompatible with source sklearn behavior requires the existing affected-population correction procedure. Checks here used synthetic input exclusively. Real data preparation, real label reads and formal runs remain pending.

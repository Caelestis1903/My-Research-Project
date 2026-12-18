# EXP093 independent review of repeated-event source matching

## 1. Verdict

**PASS.** The new source-auxiliary resolution implements the event identity requirement in DESIGN §5.2.2 and preserves the accepted population, model, training, scoring and isolation guarantees in REVIEW_2. Fresh supervised PREPARE may proceed. Training and diagnostic Test readout retain their existing population and group-specific authorization gates.

## 2. Requirement-by-requirement verification

I inspected the approved DESIGN, original coder implementation reports, REVIEW_2, CODER_FIXES_2, actual source and diff against `c84db14c7`, and the supervised aggregate `supervision/duplicate-auxiliary-audit.json` under the designated run root. The diff affects `alignment.py`, the integration in `population.py`, and `tests/test_population.py` only.

| Requirement | Independent code verification | Result |
| --- | --- | --- |
| Identifiable source field, §5.2.2 | The existing occurrence permutation establishes a four-field key multiset bijection (`alignment.py:135–159`). The new resolver (`190–250`) uses equality of finite nonnegative `Decimal` play times within the original repeated key. Equal sets with cardinality equal to the group size imply equal multisets and a unique mapping of every occurrence. Values are read from the reconstructed raw-log `log_file`/`log_row` and the author's original filtered source row positions. The reader verifies the selected four event-key columns against existing identities and restores request order after the CSV read. | Pass |
| Eligibility and isolation, §5.2.2, §7 | `population.py:468–500` computes eligibility from the author-order per-domain Train/Validation partitions. The new resolver selects only wholly eligible repeat groups that lack a distinct-X mapping. CSV `skiprows` selects exactly their source rows and `usecols` is restricted to the four keys and `play_time_ms`. Wholly Test groups contribute zero new auxiliary reads. Existing distinct-X resolution and unresolved role-boundary rejection precede this operation. | Pass |
| Independent target comparison, §5.2.2–4 | Source auxiliary correspondence is fixed before the E_order candidate target rows are selected (`population.py:503–525`). P3's targets are separately checked against the reconstructed source log, and each matched source retains its own targets. `verify_duplicate_groups` checks binary eligible labels and unchanged auxiliary mapping, then accepts source-identified pairs regardless of target disagreement. Per-domain/role/task disagreement counts independently compare actual matched P3 and author targets. | Pass |
| Unresolved occurrences and row identity, §5.1–2 | `alignment.py:270–312` checks each repeat stays within its original canonical row multiset and the final permutation is globally bijective. Absent a valid auxiliary mapping, wholly eligible unresolved groups continue to require within-source complete X/y equivalence. Unresolved Test-only groups retain occurrence IDs and the explicit exclusion receipt, with no target consultation. The receipt records key/row counts, checked and disambiguated auxiliary counts, mapping method, permutation hash, excluded count/list and verified matched support. | Pass |
| Source and population lineage, §5.2, §9 | `population.py:519–568,682–731` uses the duplicate exclusion receipt for raw-field statistics, persists the permutation and event sidecars, and compares E_order/A raw and encoded identities. E_order gathers P3 X/y through the permutation. A retains its source X/y, source row order and the matched canonical IDs. Independent A population fallback and E_order unavailability continue on a genuine mapping failure. The alignment receipt enters the hashed population audit and the preparation source receipt covers the changed code. | Pass |
| No feature or training leakage, §3–6, §8 | `play_time_ms` is local to the resolver. The mapping output consists of canonical row IDs, and no raw auxiliary values enter the model frame, encoding, schema, support masks, training, scoring or saved population arrays. `load_source` still selects only the fixed X/identity columns, `_write_arm` encodes the designated original model fields and saves role-limited targets, and the existing physical-domain sidecar controls routing. | Pass |
| Previously approved held-out handling, §7 | `population.py:751–817` still consumes the admitted canonical exclusion receipt in A's authorized comparison with the lawful G/D Train/Validation union. A's complete native Test endpoint is preserved. The earlier rejection of unauthorized Test reads and the runner's five-seed freeze and selected-RAM verification remain in place. | Pass |
| Recipes, gradients, scoring and baselines, §3–4, §5.4, §6–10 | The diff leaves the fixed matrix, training runner, model code, loss/optimizer and metric/table code intact. REVIEW_2's verification of the 120 trajectories, five seeds, independent physical-domain routing, historical G replay, gradient paths, earliest strict Validation peak, fixed S settings, score formulas and aggregate comparisons remains applicable. The full synthetic suite also reruns these checks against the corrected population code. | Pass |

## 3. Bugs and deviations

| Classification | Finding | Disposition |
| --- | --- | --- |
| MAJOR | The supervised preflight found an eligible repeated key containing two rows with different targets, so source-verified identity was required for the E_order permutation. | Corrected by the coder through the approved source-auxiliary matching mechanism. |
| CRITICAL / MAJOR / MINOR | Current implementation issues | None found in this focused review. |

The supervised aggregate establishes the concrete source conditions for the correction. There are 203 repeated keys covering 443 rows, of which 180 keys covering 391 rows lie wholly in eligible author Train/Validation. The base audit finds 179 X/y-equivalent collisions covering 389 rows and one target-ambiguous collision covering two rows. The `play_time_ms` augmentation gives one uniquely matched base group (two unique occurrences); the other 179 groups retain their X/y-equivalent collision status. All eligible augmented multisets match. The remaining 23 repeated keys (52 rows) lie wholly in Test and were excluded from the auxiliary and label audit.

## 4. Corrections and verification

The coder's changes are present in the actual code. This reviewer wrote only `REVIEW_3.md`.

The complete synthetic suite passed **35/35 tests in 3.81 seconds** in the pinned environment, with `git diff --check c84db14c7` also passing.

```bash
export CONDA_ENVS_PATH=/home_new/xzf/envs/ple_protocol_20261218 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
conda run --no-capture-output -n phase0-3-env python -B -m pytest -p no:cacheprovider -q experiments/ple_protocol_20261218/tests
```

The added regression cases exercise reversed source order across the Train/Validation boundary, equivalent decimal representations, mismatched and nonunique play times, and invalid values. The successful case checks the exact original-source row selections and auxiliary columns, an independently retained target disagreement, permutation hash, group counts, raw-field comparison and Test-only exclusion IDs. Invalid or non-distinct auxiliary matching reaches the existing ambiguity rejection for unequal labels. Deliberately reverting the resolved permutation after target selection is rejected. The prior held-out exclusion/readout, typed parsing, local-domain routing, historical replay, trainer and scoring tests all pass in the same run.

## 5. Remaining verification

Fresh supervised PREPARE must establish the corrected actual population audit. The supplied aggregate predicts 180 checked eligible repeated keys (391 rows), one play-time-disambiguated key (two rows) and 179 X/y-equivalent groups. Confirm the full permutation's identity, the matched E_order/A row-order hashes by role, independent target disagreement counts and unresolved held-out exclusions in the new receipt. The aggregate establishes 23 Test-only keys (52 rows). For those groups still unresolved by the existing X matcher, the exclusion list must cover their canonical IDs. If all 52 remain unresolved, verified cross-source comparison support is 2,507,614 of the 2,507,666 canonical rows.

The author KR CSV provenance is user-confirmed; the author's PLE script, exact Table 2 split and scoring version remain unknown as recorded in DESIGN. Actual input/fit identities, G CUDA replay, resource measurements, and endpoint state/readout evidence remain part of the approved RUN stage. This review used the supplied aggregate, source inspection and synthetic tests.

## 6. Safe to run?

**Yes.** Fresh supervised population preparation is approved. Proceed with the fixed diagnostic matrix following the existing population approval, source/data identity and resource gates. The four eligible ML E/KR A model groups may access their own diagnostic Test targets after their respective five-seed Validation runs, budget and selected-state verification, and explicit group authorization.

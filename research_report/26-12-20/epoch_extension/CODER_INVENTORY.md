# CODER IMPLEMENTATION REPORT — Inventory and domain workers

Scope A of the approved supplementary DESIGN SPECIFICATION, sections 3–7 and 9–10. Implementation lives in the separate `experiments/va_hat_epoch_20261221` directory.

## Changes

| File | Implementation |
|---|---|
| `inventory.py` | Validation-only inventory, completion and boundary certification, source receipts, frozen configuration and candidate matching, stable job keys, historical role aliases and explicit missing coverage |
| `domain_worker.py` | Parameterized source domain callback, original EXP093 receipt and coverage authentication, exact original-prefix checks, independently routed replay with original model/optimizer/order/data, original longer-curve reuse, atomic completion and parity receipts |
| `check_inventory.py` | Five synthetic CPU checks covering strict ties, loss tolerance, real completion versus sparse records, P/V/F scope, domain callback branch ordering, repeated cap eligibility and the event boundary |

The inventory reads the registered R5, 7R, R9, R10 and current VA-HAT Validation records, EXP068 frozen comparisons and archives, EXP080 S5 and history references, legacy SOTA loss-selected trajectories, EXP088 canonical CUDA configurations and archived backend variants, EXP091 and EXP092 candidate pools, EXP093 synchronized configurations and all 120 original domain-stop records. The EXP088 publication manifest supplies the original receipt hashes, including the dedicated MGOE KR2026 original CUDA selection freeze. The inventory retains the previous CPU/backend variants under their historical identities. It records selected and fixed-stage endpoint semantics, links reused full-budget references through their original receipt, and restricts extension eligibility to the approved P window.

The physical-domain worker invokes the original EXP093 history and data identity checks and reuses the original independent route construction, packing, training and evaluation functions. It preserves the source callback's strict improvement comparator, patience of ten, priority of patience at the cap and its distinct returned epoch. Each requested cap is an independently initialized attempt. The original complete domain curve is recomputed through the new callback to determine whether it provides a sufficient stopping history. Replay compares all available original prefix training scalars, Validation metrics and original synchronous peak state digests. Domain state hashes for a reused original curve retain the original synchronous peak coverage.

## Interfaces

`inventory.build(output, require_current=False)` returns a JSON-compatible manifest and writes `trigger_manifest.json` and `inventory.csv`. The CLI accepts `--output PATH` and `--require-current`. The manifest contains:

- `jobs`, `rows`, `aliases`, `source_sha256`, `scope_counts`, `errors` and `pending`.
- `certified` identifies a successful audit with no recorded errors. `current_complete` identifies the absence of pending VA-HAT completion keys. `complete` requires both.
- Preliminary mode permits pending current VA-HAT keys. Full mode requires all 195 original completion receipts.
- Each baseline trigger has `key`, `kind=baseline`, `source`, `model`, `dataset`, `seed`, `lr`, `role`, `original_cap`, `reuse=false`, selected/last epochs, original validation, original fit and event curve, original configuration and attempt/freeze/selection paths and identity digests.
- Each domain trigger has `kind=domain`, `role=domain`, source group, physical-domain index, seed/freeze SHA-256, original domain decision, original synchronized last epoch, longer-curve decision, and reuse eligibility.

`domain_worker.run(job, cap, output, device)` returns the completed receipt for one cap. The supervisor owns cap iteration and retry. The unified receipt gives `key`, `cap`, `status`, `selected_epoch=b`, `last_epoch=H`, `returned_epoch=r`, `validation`, `returned_validation`, `last_validation`, `stop_reason`, `domain_macro_auc`, `domain_macro_logloss`, `prefix_verified`, `prefix_verified_epochs` and original lineage. Its Validation dictionary contains the two physical-domain task metric sets, with AUC and LogLoss summaries recorded separately. The worker writes `events.jsonl`, `RESULT.json` and `prefix_parity.json` under a fresh attempt directory.

## Implementation checks

Executed in the specified independent Conda environment through the prescribed command from the supplementary examples directory. All five CPU-only checks passed. The tests parse the three new files and verify that a synthetic stream stops at its freeze boundary or Test-start record before parsing a deliberately malformed remainder. They exercise the 75→125 boundary eligibility, domain cap return versus patience restoration, and censored versus fully observed domain histories.

## Remaining verification

The independent reviewer and runner must exercise the actual Validation source inventory after review, including the published and archived receipt joins, original sparse EXP068/S5 completion joins, original R5/7R/R9 reference receipt paths, and the live VA-HAT completion set. The coder inspected file schemas and pinned metadata to implement the readers. No actual inventory result or new experimental trajectory was produced. The current 195-run production queue remained active. Full certification requires the actual runner audit to return no errors, all approved counts and trigger keys to match, and the current completion set to be complete in full mode. The new GPU replay requires the original backend and exact prefix; a difference is recorded and fails the attempt pending independent inspection. Source files that expose only sparse state hashes retain that coverage in their receipts.

Training, Test access and scientific result analysis were outside this implementation stage. Original research sources and results were kept intact.

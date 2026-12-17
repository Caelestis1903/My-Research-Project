# EXP088 scalar export re-review

## 1. Verdict

**FAIL.** The six checks required in the first review now pass. The official cost table undercounts measured MGOE seed 2022 search CUDA time because it omits the three additional Validation diagnostics. The data required to correct the table are already in the verified diagnostic receipts.

## 2. Requirement verification

| Requirement | Verification |
| --- | --- |
| Candidate Test isolation | Each official fit requires one candidate start, model setup, ordered Validation curve, fit completion, and candidate completion. The pre-Test insertion and inconsistent-completion tests reject the altered logs. The seed-level join requires the sole authorization file and the corresponding authorized and completed events. |
| Executable provenance | The exporter reconstructs the original and recheck source inventories through the runner, including declared dependencies, and checks equality with both attempt receipts. The independent candidate resolution matched all six approved lists and full effective configurations. Same-LR candidates have distinct IDs and logs. |
| MGOE graph population | The fit receipt matches the matrix, and the fit and Test source maps agree. The pinned role receipts bind source labels and hashes, ordered rows, keys, and KuaiRand projections. The archived mutation tests reject changes to these fields, and the recorded KuaiRand fit identities match the pinned receipt. |
| MGOE diagnostics and MMFI masks | Required MGOE seed 2022 sidecars match their fit paths, domain and subgroup counts, Train time boundaries, and measured timing. MMFI checks six sparse-mask numerators, denominators and fractions at each Validation epoch. Denominators use domain support times 21 or 528 pairs. These checks accepted the corresponding recorded scalars. |
| Routing, exposure, stopping and phase timing | Independent domain routes and the joint MMFI route use the canonical Train counts, two labels per row and ceiling division by the configured batch. The exporter recomputes strict patience, selected cumulative steps, phase totals and graph cache costs. Completed MovieLens records passed seed, fit, launch and cost verification. Available KuaiRand curves passed the applicable prefix checks. |
| Foreground admission and retry | All 15 recorded admissions matched their measured samples and passed the RAM, resident, reservation and physical capacity checks. The exporter joins an official completion to the sole exit covering its attempt and to the launch for that exit PID. Synthetic retries for all three models selected the fresh PID, excluded stale NVML samples, and kept exactly three official seed 2022 fits per group. Removing the fresh exit caused rejection. |
| Selection, paired statistics and historical comparators | Ordered strict comparisons preserve the earliest exact Validation peak, the candidate-order tie rule and the actual promoted seed 2022 state. The recommendation requires all five pairs, a positive Validation mean delta and at least four positive deltas. Reversing the synthetic Test direction preserved the Validation decision CSV. Independent arithmetic confirmed sample SD, paired 95% t intervals and the AUC and LogLoss win rules for both seed subsets. Historical inputs resolve from the pinned EXP088 commit and EXP068 endpoint blob, including the original MGOE KuaiRand 2026 seal. The historical runner, model modules, data loader and table code match the pinned files. |

## 3. Bugs and deviations

**MAJOR.** The public design charges additional Train and Validation diagnostics to search and calls for available CUDA time. The exporter verifies each MGOE diagnostic's CUDA time, then fills `search_accelerator_seconds` from discarded fit costs alone. The completed MovieLens 2022 group has positive measured CUDA time in all three sidecars. The official cost row omits all three CUDA durations, including the extra diagnostic of the promoted candidate. Add the verified sidecar CUDA sum to the search CUDA total and expose the diagnostic component so it can be reconciled with the fit-level records. Keep each formal fit duration charged once. [Design](../../../experiments/published_models_20261215/recheck/DESIGN.md#9-预期日志与报告) · [Search accounting](export.py#L631) · [CUDA total](export.py#L697)

## 4. Corrections made

This review adds this report. The code correction requires a coder handoff.

## 5. Remaining verification

The 43 exporter and launcher tests passed with CUDA hidden in the dedicated interpreter. Read-only checks covered five completed MovieLens endpoints and available KuaiRand scalar records. The complete 30-endpoint stage awaits its final foreground exits and formal export.

The three earlier KuaiRand attempts are safe to retain alongside the completed runs. Each has preauthorization records only and lacks a launcher exit. Their paths and process costs stay outside the 42-fit tables. The separate aborted-attempt ledger should preserve available measured costs and mark unavailable exit durations as unknown.

## 6. Readiness

Continue approved training. Fix the MGOE search CUDA total before official export and publication. Existing endpoints and authorizations supply the required evidence.

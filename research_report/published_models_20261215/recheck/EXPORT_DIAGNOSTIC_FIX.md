# CODER IMPLEMENTATION REPORT

## Change

The EXP088 exporter now carries each candidate’s verified `VALIDATION_DIAGNOSTICS.json` value from `cost.accelerator_seconds` into `validation_diagnostics_accelerator_seconds` in `fit_cost.csv`. The same column in `seed_cost.csv` sums that value across the seed’s candidates.

`search_accelerator_seconds` adds the complete diagnostic sum to the CUDA time of the discarded fits. The promoted candidate’s diagnostic contributes to search and its fit contributes once to formal CUDA time. The fit-level `accelerator_seconds` column still reports the fit duration alone. Seeds without diagnostics report zero diagnostic CUDA time. [Exporter](export.py#L323) · [Cost accounting](export.py#L636)

## Checks

Syntax checks passed for both Python files. In the dedicated EXP088 interpreter with CUDA hidden, 29 synthetic exporter tests passed. Six tests that use pinned repository records were deselected. The synthetic CSV check covered the following totals in seconds. [Synthetic export check](test_export.py#L487)

| MGOE seed 2022 fixture | Per-candidate diagnostic CUDA in candidate order | Seed diagnostic CUDA | Search CUDA | Formal CUDA |
| --- | --- | ---: | ---: | ---: |
| MovieLens | 0.1875, 0.375, 0.5625 | 1.125 | 6.0 | 2.4375 |
| KuaiRand | 0.09375, 0.1875, 0.28125 | 0.5625 | 5.4375 | 2.4375 |

The synthetic checks also verified zero diagnostic CUDA for MMFI, MPT-Rec and the later MGOE seeds, the existing fit and wall-time accounting, and rejection when the sidecar CUDA total disagreed with its member measurements. [Receipt verification check](test_export.py#L382)

## Review status

The patch is ready for independent review. Official export remains pending review.

# CODER IMPLEMENTATION REPORT — EXP093 domain-stop supplement

## Implementation

The implementation follows the approved [DESIGN.md](DESIGN.md) and adds a separate Validation-only entry point. The original EXP093 source and run directories are unchanged.

| File | Responsibility |
| --- | --- |
| `history.py` | Fixed eight-group matrix, source callback, original preparation and approval verification, original freeze/seed/event-prefix verification, per-domain coverage classification and replay cost estimates. |
| `replay.py` | Single physical-domain construction and cached Train/Validation loading, pinned training loop, exact prefix and selected/peak-state checks, source stop and returned-state hash. |
| `tables.py` | Original and source endpoint extraction, KR S cap-50 sensitivity, coverage-aware aggregation, paired D/C/I and recipe interactions, five- and four-seed summaries. |
| `runner.py`, `examples/run.py` | `scan`, `replay`, and `export` commands, independent attempt logs and atomic JSON receipts. |
| `tests/test_domain_stop.py` | Synthetic callback, routing, metric, coverage, event-prefix and endpoint checks. |

`DomainStop` applies the strict AUC comparison against initial best value zero, ten consecutive non-improvements, and the 50-epoch cap, in that order. A patience trigger at epoch 50 therefore returns the best epoch. An observed source horizon needs zero replay. Right-censored domains restart from the original route initialization and continue beyond the original prefix only after exact equality has been established. A missing domain retains its available support and other domain cells, with incomplete regional metrics emitted as NA.

The original commit is pinned to `79bd289f9b27504a4a6aa59caf99ecfe99846f33`. The source receipt checks the original internal digest, every archived file SHA-256, original explicit matrix path/hash, raw input stat identities, preparation/audit/approval hashes, and original frozen group provenance. Archived historical logs are accessed for their receipt hashes. Original EXP093 events are consumed only through `configuration_frozen`. The new receipt includes hashes of the explicit supplement source files and the design, the original source and approval identities, and the current repository HEAD. Its digest excludes the current HEAD so an unrelated commit can coexist with unchanged original and supplement files. Run/analysis artifacts and this report are excluded from the source digest.

Replay preserves the physical domain and route seed, original model constructors, Adam settings, generator order, RNG state, precision, and `train_epoch`. Its score loop evaluates the single physical domain with the original batching and sigmoid semantics and `exp068.metrics`. It compares all specified per-epoch training and Validation fields and all original synchronous peak hashes, including the frozen selected epoch. It records source best, terminal, and returned-state hashes. It records a mismatch's first field and epoch, expected/actual values, environment, and verified prefix length. Only a successful first source termination can provide extended metrics to export.

The runner writes per-group coverage receipts and `SCAN.json` to the supplement raw directory. Pending groups remain explicitly represented in the full 120-key scan. A censored-domain attempt has its own `events.jsonl` and `RESULT.json` under `dataset/arm/model/seed/dN/attempt_NNN`. Failed or interrupted attempts can be retried explicitly; a successful effective replay cannot be repeated. Export independently checks a stored replay's prefix and terminal rule before use. Each export writes `coverage.csv`, `endpoints.csv`, `paired.csv`, `endpoint_summary.csv`, `paired_summary.csv` and `SUMMARY.json`. Endpoint rows record fixed Validation support, Train counts and training objectives, actual evaluation epochs and source branches. Paired raw values and summary direction counts retain missing-seed coverage, using EXP093's existing sample SD and t-interval helper. A t interval is stated for a complete planned pair set, consistent with the original helper.

## Reproducible commands

From the repository root, use the dedicated Conda clone. The supervisor admits replay workers under the resource thresholds and physical fit rule in §7.3. The CLI handles one prescribed domain per invocation and takes no scheduling action itself. The original physical GPU is preferred; another index of the same recorded device type is eligible when backend identity and the exact original prefix both match.

```bash
cd /home/xzf/Code/othermodels/baselines_20261217
export CONDA_ENVS_PATH=/home_new/xzf/envs/ple_domain_stop_20261218
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
entry=experiments/ple_domain_stop_20261218/examples/run.py
report_root=/home/xzf/Code/othermodels/baselines_20261217/research_report/ple_protocol_20261218
common=(
  --cache-dir /home_new/xzf/ple_protocol_20261218_run/checked_cache
  --population-approval /home_new/xzf/ple_protocol_20261218_run/preflight/POPULATION_APPROVED.json
  --original-raw "$report_root/raw"
  --output "$report_root/domain_stop/raw"
)
conda run --no-capture-output -n phase0-3-env python -B "$entry" scan "${common[@]}"
```

`SCAN.json` contains the prescribed tasks and original device. For each available censored task, use its exact key and the supervisor-admitted device. The placeholders below represent fields from that task and the admitted CUDA index.

```bash
conda run --no-capture-output -n phase0-3-env python -B "$entry" replay "${common[@]}" \
  --dataset "$task_dataset" --arm "$task_arm" --model "$task_model" \
  --seed "$task_seed" --domain "$physical_domain" --device "$cuda_device" --threads 1
```

Use the same command with `--retry` after a failed or interrupted attempt is inspected. Re-run `scan` as each original group freezes. Export after coverage is resolved, or use the same export command for an explicitly incomplete table during supervision.

```bash
conda run --no-capture-output -n phase0-3-env python -B "$entry" export "${common[@]}" \
  --analysis "$report_root/domain_stop/analysis"
```

## Basic implementation checks

In the dedicated clone, `conda run --no-capture-output -n phase0-3-env python -B -m pytest -p no:cacheprovider experiments/ple_domain_stop_20261218/tests -q` passed all ten synthetic tests. They cover strict ties, counting from epoch one, the ninth/tenth non-improvement boundary, unavailable initial-zero best weights, patience at epoch 50, natural cap returning epoch 50, improvement reset, right censoring, the Validation event cutoff, exact two-epoch synthetic CPU equivalence for PLE/MMoE E/S route 2 (including state hashes and metric equality), role restriction, incomplete aggregation, cap-50 endpoints and the 120-key missing-freeze export. The entry-point help command also exercises all runtime imports.

## Reviewer handoff and unresolved checks

- Independent acceptance of the real frozen-group coverage recalculation is pending the REVIEW stage. The coder inspected original schemas and source configuration metadata. All executed model checks used synthetic arrays.
- Actual CUDA prefix reproducibility and original-hardware matching remain empirical RUN prerequisites. A mismatch will reject that replay and provide the first failing field, then require a supervised correction/retry before its extension is admitted.
- Original frozen groups can become available independently. The scan records pending groups until their five-seed freeze event appears. All eight groups and 120 keys are required for final coverage accounting.
- Scientific interpretation of the paired tables and evidence strength is reserved for ANALYZE. No new formal training or real-data coverage scan was executed during IMPLEMENT.

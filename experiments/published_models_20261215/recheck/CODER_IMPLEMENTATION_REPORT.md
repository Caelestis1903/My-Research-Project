# CODER IMPLEMENTATION REPORT

## Shared runner and MPT-Rec

- The registry defines all six model and dataset groups in approved candidate order. Each candidate has an ID, a learning rate, overrides, a builder, routing, and a complete effective configuration. Nested MGOE L2 overrides preserve the rest of the architecture.
- The recheck uses the original EXP068 population, graph-key alignment, metric calculation, fit loop, and Test gate. Seed 2022 runs the approved candidates in order, selects the earliest maximum within each fit, and uses candidate order for tied scores. The matrix freezes the winner, the actual seed 2022 selected model state digests, and the five seed entries. Later seeds verify the seed 2022 promotion and start the winning configuration from fresh model and optimizer initialization.
- The preauthorization checks bind the matrix, effective configuration, model and shared sources, population, and graph receipts. The original gate verifies the selected weights and writes Test authorization before reading Test. Per-seed locks and authorization discovery enforce one official Test endpoint per seed. Model snapshots stay in process memory. A seed 2022 attempt that ends before authorization can repeat the search because the selected snapshot was in memory.
- The MPT-Rec wrapper sets the original builder's local GRL horizon to 10 while the shared fit uses a maximum of 60 epochs, minimum of 15 epochs, and patience of 8. Each build records the two settings. The original routing, optimizer, losses, batch order, latent assignment, and even-epoch reassignment remain in the call path.
- The MGOE seed 2022 hook runs one validation diagnostic on each candidate's selected state. Its JSON, path, and wall time are distinct from the original fit and Test records. Diagnostic time contributes to the search cost.

## Launch and artifacts

Run from `recheck/examples` with the versioned interpreter. The entry accepts `--model --dataset --data --seed --device --output --config --cache-dir --threads` and optional `--graph-source`. Set `--output` to the recheck raw root and give absolute data and graph-source paths. The launch plan can call `recheck.run.recheck_source_receipt(model, dataset, config_path)` to obtain the group receipt before starting the CLI. The receipt covers the original model receipt, shared executable files, the candidate modules and their declared dependencies, and the ordered effective candidate configurations for that group.

| Path under `<raw>/<model>/<dataset>` | Contents |
| --- | --- |
| `CONFIGURATION_FROZEN.json` | Original and recheck sources, configuration and population identities, ordered `candidate_selection`, `selected_id`, `promoted_selection`, and the five matrix rows |
| `seed_<seed>_attempts/<attempt>/events.jsonl` | Command, hardware, scope, preparation, Test authorization, completion or caught failure |
| `<attempt>/SOURCE.json`, `RECHECK_SOURCE.json`, `POPULATION.json` | Source and population receipts |
| `<attempt>/CANDIDATE_SEARCH.json` | Search order, candidate summaries and winning ID. Later seeds reference the frozen search at seed 2022 |
| `<attempt>/candidates/<id>/events.jsonl` | Original setup, per-epoch fit and Validation, effective candidate configuration and summary |
| `<attempt>/candidates/<id>/TRAJECTORY.json` | Validation records with per-route cumulative optimizer calls and cumulative measured time. Measured time sums model build, training, refresh, Validation forwards, and metrics |
| `<attempt>/candidates/<id>/VALIDATION_DIAGNOSTICS.json` | MGOE seed 2022 selected-state Validation diagnostic |
| `<attempt>/SELECTION_FROZEN.json`, `TEST_AUTHORIZED.json` | Selected state hashes, matrix and selection digests, optimizer steps, graph cache keys, and authorized Test fingerprints |
| `seed_<seed>.json` | Candidate ID, fit, authorized Test, preparation, training and search costs, hardware, and command |

## Checks and review handoff

- Python AST and registry JSON parsing passed. The MPT-Rec CLI printed the approved effective MovieLens candidates.
- Six tests passed in the existing version-matched `published_models_20261215/phase0-3-env` interpreter. The checks exercised the original and recheck MPT-Rec loss and GRL through epoch 10, later GRL behavior, reassignment, exact ties, group configuration isolation, matrix tampering, and seed 2022 promotion followed by seed 2023 through the original Test gate on toy arrays. An existing PyTorch TF32 deprecation warning came from the reused backend.
- CUDA integration, adapter-specific tests, and formal trajectories are pending the separate adapter review and run stages. The toy checks used CPU arrays.

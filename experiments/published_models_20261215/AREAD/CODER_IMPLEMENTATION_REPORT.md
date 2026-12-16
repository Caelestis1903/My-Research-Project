# CODER IMPLEMENTATION REPORT · AREAD · EXP088

## Implementation

- The model-local package exports the common builder and fits one three-domain AREAD member per binary task. The predictor combines the four MMoE experts, three HEI levels, learned domain and group gate inputs, DCN, the shared linear term and the mean of the active terminal probabilities. The committed Boolean masks and BatchNorm buffers are part of the selected model state. The metadata records the release's discarded attention output and inactive optional final gate as omitted from the active parameter count. [Predictor](model.py) · [Configuration](config.json)
- Native training runs 100 natural warm-up updates, the first HEMP search, and natural masked-fit epochs with complete domain tails. Recurring search uses global masked steps and the preceding 100 natural batches. Each candidate starts from the same full model and normalization state, takes five augmented adaptation updates and prunes after each, then scores five natural Train batches. The search restores the full model state, preserves outer Adam, and commits the three winning masks together. Candidate and outer sampling streams have independent cursors. RAM snapshots capture these cursors, seed streams, gate history, augmentation identity and native progress. [Training](training.py)
- The item adapter verifies MovieLens item IDs against the frozen encoded Train feature and verifies the KuaiRand P3 projection at the requested Train positions. Augmentation samples positive eligible donor rows with replacement and changes the domain indicator and routing domain together. It preserves the task label and all other fields. Source and recipient assignments use a seed stream independent of the learning rate. [Augmentation](augmentation.py)
- The local CLI installs AREAD hooks for the duration of the frozen runner invocation. The existing optimizer construction, fit and selection functions, Test gate, raw writer and table reader keep their common contracts. The additional source receipt covers both reviewed MGOE identity helpers and includes them in the composite source digest. The pinned author source hashes, reviewed paper digest and Apache-2.0 license are included. [CLI](run.py) · [Upstream source receipt](upstream_source.json) · [License](LICENSE)

## Receipts and cost accounting

Standard route counts and selected optimizer steps describe natural masked fit. Each route's `native_stages` records Train item identity, augmentation construction, warm-up, mask search, candidate adaptation and candidate scoring where applicable. Candidate and refresh events preserve progress in interrupted attempts. Refresh receipts include the gate window, annealing, candidate losses, pruning steps and mask identities.

Fit costs aggregate native stages and report the native and combined optimizer-call counts. The seed completion adds `native_cost` with `promoted_fit`, `extra_search` and `all_fits`. The shared Train item projection is charged once to the first fit that uses it. The preprocessing receipt keeps its separately measured wall time and the cost exclusive of that projection. Route resource records include host peak RSS, CUDA allocation and reservation peaks, and sampled device-wide residency on CUDA.

## Engineering checks

Eight CPU fixtures cover full MovieLens and KuaiRand predictor column sets, an independent unmasked and masked recurrence, L2 and both probability BCE objectives, finite Adam updates, OOV and singleton handling, mixed-domain scatter and exact sigmoid endpoints. Mask tests cover path closure, ties, a unit gate, pruning retention and the global refresh schedule. The native stage fixtures exercise all 100 warm-up updates, all 27 initial candidates with five updates, prunes and scores each, full candidate rewind, unchanged outer Adam moments, natural row coverage and sampler continuation across epochs. The CLI fixture round-trips both rates and the selected state through the unchanged reader and checks that a mutated selected mask fails the gate before a synthetic Test read. [Fixtures](test_aread.py)

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home_new/xzf/envs/published_models_20261215/phase0-3-env/bin/python -B -m pytest \
  -q --import-mode=importlib -o consider_namespace_packages=true -p no:cacheprovider \
  experiments/published_models_20261215/AREAD/test_aread.py
```

A read-only check on the existing EXP068 Train cache verified both item projections and the augmentation support and draw counts for task order 0, 1.

| Dataset | Eligible donor rows | Draws per member | Donors | Recipients |
| --- | ---: | ---: | --- | --- |
| MovieLens-1M | 201 / 70 | 80,016 | d1, d2 | d0 |
| KuaiRand-Pure | 157 / 3,466 | 200,613 | d1 | d2, d0 |

The KuaiRand Train P3 projection receipt has 36 verified columns and SHA-256 `e8ecbb192aea347dc714cf94e7ce6098f2820a08ae203849f06abc3ed4e93b6a`. The ordered Train item SHA-256 is `5ad6b63ef3b0068796b7526775563c6c40f35f74b41cba92eeea24ea44c44c8e` for MovieLens and `27ced2dbf18386f1eb2f283ff32dcdb9bf78e4642749ad57ef3555145fa1aa23` for KuaiRand.

## Review handoff

The checks used CPU fixtures and read-only Train identity and augmentation verification. Actual Test access, formal training and GPU throughput and capacity measurements are pending their respective stages. The synthetic CLI fixture emitted the frozen runner's PyTorch 2.9 TF32 deprecation warning.

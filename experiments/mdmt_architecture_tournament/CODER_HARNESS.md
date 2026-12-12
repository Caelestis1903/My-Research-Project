# CODER IMPLEMENTATION REPORT

## Source and shared protocol

The Scheme 2 harness is a local port of the shared source at `/home_new/xzf/scheme1_20261212/experiments/mdmt_architecture_tournament/common`, whose checkout was at `6e7092ffb`. The copied source was present in its working tree. The upstream SHA-256 values for the adapted runtime modules and the unchanged baseline lock are recorded below.

| Source | SHA-256 before adaptation |
|---|---|
| `common/config.py` | `16cf40fa88858c8752c5acc3a60e879fbdd6a3efc546ded51aa03ce7c3c57fb9` |
| `common/model_api.py` | `6e24c9cc4dfdb6b0e758e97498a924d4e9639ef15960af7304b25d924d36fbcf` |
| `common/worker.py` | `82a5657b8c24c6113afb376ea92eede6e1fe706a18ce383e7f7ab3dc34769cab` |
| `common/atomic_io.py` | `2926671b4d0147fa367c98cef8ac01c9b8cb89cdd23ae47016ca87001d03025a` |
| `common/baseline_lock.json` | `e6fbe01b7e9f03bc5729befe1fd307c9b0d1e10fec634e8f1da2d38e94cb1975` |

The worker uses the copied hash-checked Train and Validation loader, PCG64 row order, seed derivation, metric calculations, online selection and Fast EMA. The baseline lock and importer retain the official KR archive paths and recipes. Stage 1 baseline configuration resolution preserves the producer’s configuration identity. The shared baseline producer owns the one-time launches. Scheme 2 records bind the local common source and all Scheme 2 backend modules, including the assignment implementation.

## Worker contract

- `Batch.step_context` defaults to `None`. Scheme 2 training creates one dict per update and supplies the same object to the batch and loss. It contains one-based `epoch`, `batch_ordinal` and `optimizer_step`, plus the aligned NumPy `int64` arrays `row_id_cpu` and `domain_cpu`. Evaluation uses the common precomputed domain indices.
- The worker computes FP32 L2 norms for parameters with live gradients. It applies the common global clip coefficient if any backend trigger norm exceeds five. The optimizer, backend post-step hook and EMA update follow in that order. Epoch records contain global pre/post and private preclip norm means over updates, clipped update count and fraction, and the eligible-label-weighted objectives.
- Epoch records place additive integer phase and coverage counts under `diagnostics.sums`, the epoch snapshot under `diagnostics.private_shared_norm_ratio_{k}`, and assignment fractions under `diagnostics.assignment_fraction_{k}`. The worker verifies the global joint schedule and ordinary row coverage, including tail batches. `train.grad_norm_private_{k}_pre_mean` covers three member groups for an ensemble and one predictor group for wide.
- For each view the worker gathers the named validation auxiliaries from its existing forwards in split order. The hook receives full-split device tensors and aligned NumPy labels, domains and mask. Its scalar output appears under `diagnostics.validation.online` and `diagnostics.validation.ema`. Wide uses empty view maps. The one-batch smoke exercises inference without full-split ranking. The scalar CSV uses `sum_` and `validation_{view}_` prefixes. Null values produce empty cells.
- The manifest adds `assignment_hash`, `member_count`, `joint_period` and dense/vocabulary `parameter_counts`. Optimizer provenance lists parameter names, sizes and decay for `embedding_full`, `dense_weights` and `no_decay`. Formal `_SUCCESS.json` binds the validation CSV, diagnostic CSV and all 50 epoch JSON files. It includes selected, E10 and E50 online and EMA readouts.

## Runner CLI

Run from `scheme_2/examples/`. This example runs the registered KR Stage 0 benchmark.

```bash
suite=/home_new/xzf/scheme2_20261212/experiments/mdmt_architecture_tournament
cd "$suite/scheme_2/examples"
/home_new/xzf/envs/scheme2_20261212/phase0-3-env/bin/python -B train.py \
  --dataset kuairand --arm S2_FUNCTION_ENSEMBLE --stage 0 --seed 2022 --device cuda:0 \
  --epochs 50 --batch-size 1024 --lr 1e-3 --ema-rho 0.999 --precision fp32 \
  --disable-amp --disable-tf32 --member-count 3 --joint-period 4 \
  --data-manifest /home/xzf/Code/phase0-3/artifacts/history_information_20261124/DATA_MANIFEST.json \
  --output "$suite/scheme_2/runs/kr_holdout_20261212/kuairand/S2_FUNCTION_ENSEMBLE/s2022/attempt1/stage0_bench" \
  --preflight-steps 200
```

Stage 0 smoke uses `--smoke` and `attemptN/stage0_smoke`. Stage 0 writes the manifest and `preflight.json`, including phase counts, throughput, allocation/reserve peaks, `current_cuda_reserved_bytes` and NVML process residency. Formal launches use `attemptN` without a Stage 0 flag. KR uses `kr_holdout_20261212` in Stages 0–1 and `official` in Stage 2. ML uses `official` throughout. Attempts after the first require `--attempt-reason`. The count and period flags may be omitted because the resolved settings are fixed at three and four.

## Checks and pending verification

- The isolated CPU environment passed 34 common tests covering loader and archive boundaries, row order, metrics, EMA, conditional clipping, inactive gradients, context alignment, joint steps across epoch boundaries, validation reuse and atomic receipts.
- AST parsing passed. The actual Scheme 2 launcher displayed all registered flags. The 20 one-time baseline launch configurations matched the Scheme 1 producer after relocating the output root.
- All six dataset/arm combinations passed the routing implementation’s capacity, optimizer and RNG manifest audit against the real frozen feature schemas on CPU.
- The reviewer and runner own the CUDA smoke, throughput and residency checks after implementation review.

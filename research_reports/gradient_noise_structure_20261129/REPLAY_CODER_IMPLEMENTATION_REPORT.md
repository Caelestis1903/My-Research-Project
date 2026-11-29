# CODER IMPLEMENTATION REPORT

**Status `IMPLEMENTED_CPU_CHECKS_PASSED_REVIEW_AND_SMOKE_PENDING`.** The foreground worker implements the approved AXIS-IID2 replay, S1 and gated S2. It calls the frozen EXP075 training and loss code and writes numerical receipts. Formal replay and the full natural-batch CUDA smoke remain pending independent approval.

Design SHA-256 `530b276dffab632f02f010750a6c464dcdbf26d29d8d305fc2f318d168c1648d`. [Approved design](REPLAY_DESIGN_SPECIFICATION.md)

Implementation SHA-256 `a2873bbd9e7587e30546608d193ba1c7a020f4958a0297a7130f8fa2952d92bb`. The worker computes this digest over sorted compact JSON mapping the six Python filenames in the package to their SHA-256 byte hashes.

## Implementation

- `source.py` verifies all 79 EXP075 source files against the formal receipt and both historical Git trees. The explicit historical namespace binds the transitive imports, including the differing vendored objective. It checks formal dispatch, completion, environment, and archive identities and verifies the local result, epoch and batch receipts against archive member hashes. The loader opens the pinned schema and the three read-only Train arrays. It hashes the raw CSV as bytes and checks Train data, IDs, schema encoders and scalers, split fingerprints and domain counts. The coder verified the observed `features.json` byte hashes and bound them at runtime. [S0 source and data chain](S0_SOURCE_STATE_MANIFEST.json) · [Source loader](../../experiments/gradient_noise_structure_20261129/source.py)
- `replay.py` follows the canonical CPU permutation and source setup, once-per-batch Adam and fixed EMA calls, including natural tails. It checks per-batch receipt facts, the registered BCE and diagnostic gates, per-parameter Adam clocks, selected-epoch hashes, and exact discrete identities. It labels each epoch and artifact as exact or eligible same-protocol non-bitwise. It freezes the first two canonical epoch-1 full batches in memory and invokes the anchor callback after the final Adam and EMA update of E10 and E50. A Train-only forward check confirms the fixed1 eval/restore path preserves predictions, state and RNG. [Worker](../../experiments/gradient_noise_structure_20261129/replay.py)
- `diagnostics.py` and `rv_stats.py` implement direct canonical per-draw VJPs with an anchor-fixed detached probe, S1 fit and task summaries, independent private reference and control streams, and interleaved block uncertainty. S2 uses real Adam on a fresh jointly cloned model and optimizer, preserves active, explicit-zero and absent-gradient behavior, and evaluates logits, probabilities and rank flips on the second fixed Train batch. The Gaussian tiers use frozen input and output criteria. A fit refit regenerates candidate outputs from the same indexed random draws and uses a single variance target at every look. The live source fingerprint, module modes and existing gradients are checked at the callback boundary. [Diagnostics](../../experiments/gradient_noise_structure_20261129/diagnostics.py) · [Statistics](../../experiments/gradient_noise_structure_20261129/rv_stats.py)
- `higher.py` runs after a qualified coordinate rejection. It tests fit-derived directional variance and independently centered marginal tails, uses fresh keyed confirmation references and applies the same output gate. The higher confirmation keeps the selected fit model frozen and appends matched reference and candidate draws through the allowed looks. The direction factor retains the fitted diagonal. The marginal resampler draws indices independently by coordinate for the eligible target. A function-cell-only failure with no registered parameter-group mapping is recorded as requiring a targeted design. A targeted fit exceeding 64 MiB is recorded as `UNRESOLVED_FIT_CAPACITY` with coverage and required bytes. [Higher controls](../../experiments/gradient_noise_structure_20261129/higher.py)

## Runner commands and records

Run from the RV worktree after review approval. The example is MovieLens seed 2022 on an independently admitted GPU. For the second reviewed smoke use `--dataset kuairand` and a fresh KuaiRand output directory. In formal replay launch one invocation for each of the two datasets and five mandated seeds, assigning devices through current foreground admission. The absolute historical root is `/home/xzf/Code/phase0-3_tvg_rm_20261116`. The Train-only cache root is `/home/xzf/Code/phase0-3/artifacts/history_information_20261124/train_validation_inputs`.

```bash
rv=/home/xzf/Code/phase0-3_gradient_noise_structure_20261129
historical=/home/xzf/Code/phase0-3_tvg_rm_20261116
py=/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python
study="$rv/artifacts/26-11-29_gradient_noise_structure"

"$py" -B "$rv/experiments/gradient_noise_structure_20261129/replay.py" \
  --dataset movielens --seed 2022 --device cuda:0 \
  --historical-source "$historical" --output "$study/smoke/movielens_2022_attempt01" --smoke

"$py" -B "$rv/experiments/gradient_noise_structure_20261129/replay.py" \
  --dataset movielens --seed 2022 --device cuda:0 \
  --historical-source "$historical" --output "$study/runs/movielens_2022_attempt01"
```

The worker requires a fresh output directory. It writes `REPLAY_MANIFEST.json`, `VALIDATION_OMISSION.json`, atomic `PROGRESS.json`, per-epoch Train receipts and `COST_STAGE_LEDGER.json`. Each `E10` and `E50` directory contains immutable `IDENTITY.json`, `S1.json` and `S2.json`. The smoke writes a distinct `SMOKE` directory. The ledger records status counts, gradient draws, forwards/backwards, elapsed CPU and CUDA event time, peak allocated/reserved GPU memory, sampled full process residence and host RAM. CUDA event intervals measure elapsed device-clock time through the recorded block. Foreground admission and live whole-process residency monitoring belong to the runner. The allocation phases appear in `PROGRESS.json` after the first real training batch and during the audit and shadow steps.

Exit `0` means the worker completed its scope. Consult the anchor stage statuses for scientific gates. Exit `10` is a stop or pause, `20` is a replay identity mismatch, and `30` is a technical failure with a separate CUDA OOM field. The worker checks both workspaces' current root and RV study controls between atomic operations and records the retired Cycle05 stop separately. For a retry after exit, use a fresh attempt directory and add `--reuse-from /absolute/prior/attempt` to compare already completed anchor artifacts to the newly reached state. A changed state fingerprint causes a fresh audit. The worker keeps individually distinguishable attempts and writes numerical JSON rather than weights, checkpoint tensors, optimizer dumps or residual arrays.

## Checks

| Check | Result |
| --- | --- |
| Source, setup, Train mapping and receipt preflight | Exit 0. All 79 source byte hashes match both commits, 34 imported modules match packet entries, and all 20 registered IID2 and EVEN numeric trajectories have 50 verified epoch and batch files. The Train caches contain 800,167 MovieLens and 2,006,132 KuaiRand rows with 21,927 and 40,052 tail rows. Package-lock verification found Python 3.13.5 and PyTorch 2.9.0+cu126. Current cross-root stop controls were clear. |
| Focused CPU pytest | Exit 0. Eight tests cover source and Train identities, initial state and canonical epoch-1 permutation and row digests, eval/restore invariance, clock and selected receipt guards, exact CLEAN routing, task additivity and a smooth finite-difference direction, shadow Adam state/counters, private RNG, known-equivalent and known-failing statistical gates, conditional trigger helpers, and the live audit callback on a small natural Train fixture. PyTorch emitted its legacy TF32 API deprecation warning from the deliberately reused source setup. |
| In-memory Python compilation and command help | Exit 0. All six files compiled and the absolute-script CLI parsed. |
| Review and full natural CUDA smoke | Pending. Runner must check its full-size first canonical step and callback, full-process GPU and host residency, and first archived numerical comparison on both datasets before formal dispatch. |

```bash
conda run --no-capture-output -n phase0-3-env python -B -m pytest -q -p no:cacheprovider \
  experiments/gradient_noise_structure_20261129
```

The direct source route keeps one in-process anchor and uses FP64 host block summaries. Before temporary reduction buffers, simultaneous fit, IID2, and candidate summaries require roughly 0.8 GiB for MovieLens and 1.6 GiB for KuaiRand if all registered coordinates are active. The reviewed GPU smoke supplies practical cost and full-process memory evidence. The runtime does not use optional endpoint graph reuse or reduced Train batches. EVEN-history transfer, S3, S4 and L6 require their applicable scientific trigger and separately authorized review. Analysis and cohort decisions remain with the orchestrator.

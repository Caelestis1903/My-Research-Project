# Round 9 provenance implementation

**PHASE_A_SELECTION_ONLY / VERIFICATION_INCOMPLETE (1/5 seeds)**

The registry defines 28 fixed1 Validation trajectories at seed 2022, with 11 KuaiRand and 17 MovieLens recipes. All three A00 recipes appear first in `ROSTER`. The worker and dispatcher share the flat R8-style configuration returned by `arm_config(dataset, arm)`, including the protocol overrides, EMA coefficients, population and update locks, and Phase A labels. [Design specification](DESIGN.md) · [Implementation](../../experiments/m3oe_hparam_search_r9_20261215/provenance.py)

| Profile | Batch | Updates per epoch | Tail | Fixed1 parameters |
| --- | ---: | ---: | ---: | ---: |
| KuaiRand small batch | 1,024 | 1,960 | 116 | 1,614,254 |
| MovieLens small batch | 1,024 | 782 | 423 | 773,470 |
| MovieLens A00 | 40,960 | 20 | 21,927 | 773,470 |

## Interfaces

- `arm_recipe(arm)` exposes schedule inputs shared across datasets. `memory_class(dataset, arm)` returns `ordinary`, `asam`, `pgd2`, `sym_hist`, or `a00`.
- `load_inputs(dataset, data_root=INPUT_ROOT, *, train_only=False)` reuses the authenticated R7 Train/Validation-only loader through R8. `preflight()` returns `(document, kr_groups, kr_costs)` with 20 inherited readout curves and 10 trajectory cost records.
- `expected_orders(document, dataset, arm, seed)` returns 50 hashes in epoch order. `verify_reference_receipt(dataset, receipt_path, seed, *, arm)` preserves the inherited reference identity and returns the profile's one-indexed `order_hashes` for worker assertions.
- `make_order_generator(dataset, arm, seed)` returns the native private CPU generator for A00 and `None` for small batches. The A00 worker passes the same generator to each sequential `epoch_order(dataset, seed, epoch, bundle, arm=arm, loader=loader)` call. The generator starts at 13022 and advances once per epoch with `torch.randperm(800167)`.
- `verify_local_sources()` authenticates the prompt, design, native order source, frozen Validation receipts, and R8 source chain. It includes the seven current R9 Python file hashes in the returned source manifest. [Native A00 order source](../../experiments/conditional_history_shared_update_20261122/runner.py) · [R8 provenance](../../experiments/m3oe_havat_cur_asam_r8_20261215/provenance.py)

## Verified digests

| Artifact | SHA-256 |
| --- | --- |
| R9 prompt | `6f3cef05bdd7b3cfc1cabcd61dd8945f91e82d3d88314845d77765a6944a3882` |
| R9 design | `d3fa9fb8ce44698bef0d69a0e023ba698a4fd35e16340869673e0099884180a9` |
| Native A00 order source | `c645a2afb2ae342a9b736232cc12c2a168788f145940bb59bc65c5ab46099104` |
| Inherited canonical reference document | `e904a8a6022f8c483c71d67f1892de9e9779bd22d4315df3956eb47de2d7f612` |
| KuaiRand 50-order list | `e1d26882733d75d3cdd2b88a29a568845c2222b4c2b9bf5bb4a57d2e863b8366` |
| MovieLens small-batch 50-order list | `20120f284430b3cbaa07f6a05e920332c6bc2890c7f1b8e917751f27e214e73f` |
| MovieLens A00 50-order list | `e5df38916be54a076706252e6f930258ebfaa76ace646e6a5d7b976e6662fcfd` |
| KuaiRand fixed1 initialization | `612c8306c152c8761c34b5e8590c04536c55608deda99163224a078484d94388` |
| MovieLens fixed1 initialization, both profiles | `8387180ab1f32c53f109695dd24a350afc17230cd2c6d15855fe45543905dadb` |

## Verification

- Source verification resolved 109 entries. Full preflight authenticated the inherited reference document and all three profile order lists. The worker receipt for each profile reproduced the preflight order hashes, the same reference identity and the expected initialization.
- CPU reconstruction from pinned feature metadata matched the fixed1 state digest and parameter count for all 28 arms. The three A00 models contained zero dropout modules.
- The first two A00 orders matched an independent native CPU generator exactly and preserved the process-global Torch RNG. All 28 configurations satisfied the expected row totals, update totals, batch tails and Adam settings.
- This handoff covers CPU provenance checks. Test access was zero. The shared CUDA check and the per-trajectory receipts verify KuaiRand E1/E3 parity against the archive.

Reproduce the provenance preflight from the project root.

```bash
PYTHONPATH=/home_new/xzf/scheme1_decoupled_anchor_20261209:/home/xzf/Code/phase0-3 PYTHONDONTWRITEBYTECODE=1 \
  /home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python -B \
  -m experiments.m3oe_hparam_search_r9_20261215.provenance
```

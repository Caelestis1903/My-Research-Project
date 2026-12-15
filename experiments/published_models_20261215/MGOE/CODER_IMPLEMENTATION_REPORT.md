# CODER IMPLEMENTATION REPORT · MGOE

## Changes

- Added the MGOE model and frozen configuration. Each of the three domain members predicts two tasks. The model includes three macro experts, weighted two-hop neighbor attention, dual-direction histories, a shared expert and four experts per task, stopped cross-task expert gradients, Dice towers, a trainable cascade and probability calibration. The native objective is two summed mean BCE terms plus explicit L2, with Adam weight decay also enabled.
- Added chronological Train-only graph snapshots with tie-preserving boundaries, sparse task merging, deterministic alignment of macro clusters, event frequencies, and exposure or task-positive histories. Small graphs use scikit-learn weighted KMeans on sparse Gram rows. Large graphs use FP64 implicit Gram distances and weighted Lloyd updates. Immutable graph arrays are cached outside the repository and omitted from model checkpoints.
- Added identity keys and receipts for the original MovieLens CSV and the KuaiRand P3 reconstruction. The initial alignment parses only requested Train and Validation projection rows. The held-out alignment is a separate Test-only request from the shared authorized endpoint. The schema contains 36 projected fields, which the verifier compares in order. The design's earlier count of 38 was corrected to match the checked-in P3 script and frozen CSV header.
- Added `run.py` as the independent entry point, and documented source provenance, configuration, adaptation and cost accounting in `README.md`. The original KDD paper DOI and fixed repository commit are in the exported configuration. [ACM paper](https://doi.org/10.1145/3770854.3783958) · [Upstream commit](https://github.com/RainmannnnN/MGOE/tree/5766bc4ccd34e7ffe191bc8cb1b2d50ce6d5ca28)

## Checks

The five focused CPU checks passed in the repository's `phase0-3-env`. They cover hand-computed graph quantities and time ties, Train prediction-window label independence, explicit versus implicit Gram distances, the batched expert and attention calculations, calibrated logits, blocked opposite-expert gradients, gradient-driven Q/K/V and cascade updates, singleton cold-start output, optimizer and model RAM restore, and P3 keyed alignment including rejection of a modified projection value. The tiny graph fixtures contain duplicate Gram rows, which scikit-learn reported as fewer occupied clusters than requested. Cache hits and stable source fingerprints were checked on the fixtures.

Python compilation and `../MGOE/run.py --print-config` from `examples/` passed. The configuration command prints metadata without loading data.

## Review handoff

The implementation checks used small fixtures. Full Train and Validation source verification, dataset-scale graph resource measurements, and the authorized Test endpoint remain in the formal run stage. No dataset-specific implementation blocker was observed in scope.

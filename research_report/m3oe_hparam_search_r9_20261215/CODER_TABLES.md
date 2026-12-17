# Round 9 table builder implementation

**PHASE_A_SELECTION_ONLY / VERIFICATION_INCOMPLETE (1/5 seeds)**

[build_tables.py](../../experiments/m3oe_hparam_search_r9_20261215/build_tables.py) retains the R8 dispatcher interfaces. Manifest and epoch validation enforce the registered seed, recipe, initialization, row order, five readouts, four Validation forward passes per batch, coupled Adam groups, training counters, objective arithmetic, stage labels, and zero Test accesses. The profile-specific counters cover A00's 20-update epochs and 21,927-row tail, two active PGD2 probes, and ASAM's second student pass with one optimizer update. The KuaiRand validator checks exact archived E1 and E3 parity for Online and Fast. Completion validation also checks the CSV digest and exact earliest per-readout selection against all epoch receipts.

The frozen input verifier pins the four R8 Validation cache files and checks their provenance against the authenticated reference document. It recovers the six registered seed-2022 readouts, verifies their selected AUCs and original source digests, and cross-checks the KuaiRand WD and A2 curves against the preflight archives. The MovieLens M3oE Online E10/E50 endpoints come from A_HISTORY A00 Online after matching the selected trajectory ID, epoch, model hash, metrics and support to the pinned S5 selected endpoint. Both source identities remain in the output. Historical diagnostics without recorded values remain null.

The builder emits `search_summary.csv`, `endpoints.csv`, `validation_epochs.csv`, `availability.json` and `trajectory_costs.csv`. The 34-row search summary ranks selected AUC descending, then selected log loss ascending and arm ID within each dataset. Readout ties use earliest selected epoch and registered readout order. The same readout supplies each row's selected, E10 and E50 values. Deltas are candidate minus reference. The matched Fast comparison uses the dataset-specific incumbent for small-batch candidates and historical A00 fixed EMA for A00 candidates. The output includes recipe values, best-readout comparisons and the difference between each candidate's best readout and its own Fast readout. Availability preserves incomplete attempts and counts accepted trajectories, candidate epochs, readout rows and KuaiRand parity receipts.

CPU verification under the pinned Python environment

- Parsed and imported the module. Reconstructed the KuaiRand, small-batch MovieLens and native A00 initializations and matched the frozen base and full state digests.
- Ran the inherited preflight and frozen input verifier. Authenticated three references per dataset, 18 endpoint records, 206 unique frozen epoch/readout records and six cost records.
- Checked synthetic epoch payloads spanning seven representative recipes, including all four methods and the A00 profile. An altered probe count was rejected.
- Replayed the pinned E1 and E3 parity evidence for all 11 KuaiRand arm identities and confirmed rejection of all 22 altered train-loss proofs. These are receipt replays. Evidence from the 22 live run epochs is checked during completion aggregation.
- Exercised the 34-row ranking and readout tie rules in memory. Formal aggregation and performance interpretation follow supervised execution.

# Round 5 table implementation

[build_tables.py](../../experiments/m3oe_havat_r5_20261215/build_tables.py) exports the Validation tables and shares manifest and epoch checks with the dispatcher's isolated E4 calibration.

## Receipt checks

- The manifest binds each registered arm and seed to the current source digest, approved training configuration, frozen Train and Validation inputs, reference manifest, and attempt path. Fixed1 uses the frozen same-seed WD initialization and has 1,614,254 parameters. ResLive uses its independently reconstructed seed initialization and has 1,182,730 parameters. Both initial shadow digests must match the online digest.
- Each epoch checks the authenticated WD row order, batch sizes, optimizer and EMA counts, five path-specific row and forward counts, objective diagnostics, timings, and allocator fields. Fixed1 E1 and E3 require exact frozen WD Online and Fast model hashes, training loss and counters, and Validation scalars. Candidate receipts contain Online, Fast, and Teacher. Frozen receipts retain Online and Fast.
- ResLive epoch rows carry the Online parameter-group RMS values and separate matrix RMS values for the domain gamma and domain expert linear layers. Each ResLive Validation readout carries its own nine gate masses. The verifier checks finite RMS values, gate bounds and a unit sum for each domain. VAT-only fields are null in E1–E3.
- Completion binds all 50 epoch receipts to the Validation CSV and checks both parity proofs, the three independent selections, training totals, and zero Test access. Availability and cost rows retain failed, interrupted, invalid, and completed attempts, including recorded batch sizes and dispatcher memory measurements.

## Output contract

- A complete build exports 3,000 epoch rows and 180 endpoint rows. Selected endpoints use the earliest exact Macro AUC maximum per seed and readout. E10 and E50 use the designated common epochs.
- Each of the Fast, Online, and Teacher exports covers nine contrasts at selected, E10, and E50. The contrasts compare both arms to WD Fast, A2 Fast, A2 Online, and R1 NAT Fast, then compare ResLive with fixed1 on the same readout. Each export has 135 seed rows and 891 summary rows spanning 33 metrics.
- `ema_bonus_seed.csv` and `ema_bonus_summary.csv` contain Fast minus Online for both candidates and all three historical arms. `teacher_bonus_seed.csv` and `teacher_bonus_summary.csv` contain Teacher minus Online for both candidates. Selected bonuses use the independently selected endpoints of each readout.
- Paired summaries use all five seeds, sample standard deviations, paired 95% t intervals, and strict win, tie, and loss counts. The selected Fast gate compares with A2 Online at a Macro AUC delta of at least +0.0030 and all six cell deltas of at least −0.0010. LogLoss remains a separate metric. Incomplete matrices withhold the gate and aggregates that lack a complete seed pairing.
- `domain_attributes.csv` retains size, positive rates, and historical cell AUC and LogLoss by seed, stage, and readout. `trajectory_costs.csv` retains worker and dispatcher costs. `availability.json` records acceptance, source and reference digests, paired row-order checks, and gate status.

## Verification

- The pinned preflight authenticated 20 WD and A2 Validation curves across 10 frozen trajectories. The Round 1 NAT acceptance record and five archived trajectories also passed authentication. CPU initialization replay produced the registered ResLive digest for each fixture seed.
- Temporary fixtures exercised 10 complete candidate receipts and both arms' E4 calibration interface. The fixtures used frozen WD E1 and E3 scalar and model-hash records to check exact parity. Additional checks rejected changed parity hashes, wrong shadow initialization, invalid Teacher gate mass, a missing active probe count, and an altered Validation CSV.
- Temporary table builds verified the complete and incomplete row matrices, the earliest tie rule, gate pass, fail, and withheld outcomes, exact gate boundaries, omitted summaries for insufficient pairs, and a retained failed attempt with its batch size and memory costs. Formal table generation remains pending the experiment run.

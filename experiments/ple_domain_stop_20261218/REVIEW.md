# REVIEW — EXP093 Validation-only domain-stop supplement

## 1. Verdict

**PASS. Safe to enter supervised RUN.**

The supplement implements the approved stopping and return-state diagnostic. The original EXP093 source receipt, approved population chain, and all seven available group freezes passed review. Real CUDA replay acceptance remains conditional on the exact prefix and state-hash checks specified in DESIGN §7.2.

## 2. Requirement-by-requirement verification

| Requirement | Review finding | Status |
| --- | --- | --- |
| Fixed population, model recipes and matrix (§3–4) | `history.py:16–25,89–123,237–290` fixes the eight groups, five seeds and three physical domains. The 120 keys are unique. `original.config_for` selects the approved original configurations. `Population` checks the audited manifest and S resolves to ML E or KR A. | PASS |
| Original source identity and approval (§7.1) | The original source digest recomputes, all 82 listed dependency/archive hashes and explicit matrix hash match, raw-input stat identities match, and preparation, audit and approval identities agree. The supplement receipt hashes its design/code/test files and links the verified original source digest. HEAD is recorded separately. | PASS |
| Validation-only role and endpoint isolation (§4, §7.1) | `replay.py:19–25` admits only Train/Validation x/y/rows for the selected physical domain and uses the original array hash checks. `history.py:130–160` stops parsing original events at `configuration_frozen`. Frozen seed records contain the Validation curves; original Test reader, authorization and preparation entry points are outside the supplement call path. `runner.py:128–145` requires independent output paths. | PASS |
| Source callback (§5.1–5.2) | Confirmed the public `EarlyStopper` source and `CTRTrainer.fit` call sequence at commit `1b30217477836cac8f9bb68329a91e1c805aa4f5`. The strict comparison, zero initialization, E1 counting, tenth non-improvement, best recovery, natural cap and patience precedence at E50 match `history.py:38–86`. The reported non-improvement count includes the trigger epoch as specified. Covered histories terminate at their first decision and only censored histories become replay tasks. | PASS |
| True single-domain initialization (§7.2) | `replay.py:28–50` duplicates the original per-route constructor ordering from `ple_protocol_20261218/runner.py:183–211` with explicit d, `seed+100000*d`, Python/NumPy/Torch CPU and target CUDA RNG, identical model builder/SourcePLE/SourceMMoE, FP32 Adam, independent CPU shuffle generator, and domain/task `(d,None)`. It builds one Member. Geometry, initial state, optimizer and shuffle/row-order hashes must match the original route. | PASS |
| Training, prediction, masks and gradient paths (§7.2) | The original `train_epoch` applies the unchanged model forward, original BCE/training_loss and Adam backward/update path. PhysicalPacked provides a distinct physical d sidecar. Member.positions selects that route, the original random permutation consumes complete natural batches and two labels per row. The replay evaluator follows original batch order and FP32 logit-to-sigmoid once under eval/no_grad. Original `exp068.metrics` single-domain and six-cell branches use the same per-cell float64 probability BCE with the −100 log floor and binary AUC. | PASS |
| Prefix and returned-state acceptance (§7.2) | `replay.py:101–187` compares initial identities, each prefix epoch's entire specified training fields, six metric/support fields per task, all logged synchronous peak hashes and frozen selected-state hash for d. New epochs follow the same live Member, optimizer and private RNG state. Best/terminal hashes identify the returned epoch without persistent weights. `tables.py:42–92` independently rechecks prefix records and hashes, extension counts, first termination and returned-state identity before admitting extended metrics. | PASS |
| Five source/synchronous endpoints and KR S cap50 (§5.3) | `tables.py:124–186` uses the frozen synchronous selected/last epochs and actual r, b and H per domain. KR S uses earliest maximum on the original prefix through E50 and E50 last only when present. Distinct actual domain epochs and branches are recorded. Aggregation requires all constituent cells and preserves fixed supports when a cell is unavailable. Macro AUC uses `math.fsum`; other aggregates use equally weighted cell means. | PASS |
| Paired arithmetic, recipe interaction and diagnostics (§5.4, §8–9) | `tables.py:189–272` computes D as endpoint minus reference, C as PLE minus MMoE, I as PLE D minus MMoE D, actual-minus-best/last and KR S actual-minus-cap50, and appropriately oriented S−E/A recipe and recipe-stop interactions. Seed rows identify physical region, endpoint, coverage and source; synchronous MMoE cell metrics and train population counts are retained as distinct difficulty and size variables. The original summary helper computes sample SD and 95% t intervals on complete planned pairs and retains means, missing seeds and direction counts for incomplete pairs. Both seed ranges are emitted. | PASS |
| CLI and supervised execution (§7.3, §9–10) | `examples/run.py` invokes scan/replay/export; the replay parser restricts the fixed group, seed, d, explicit CUDA device and dedicated clone. Scan records all 120 tasks including pending freezes, replay requires matching coverage receipt and a censored record, and export accepts verified group receipts and valid attempts. Attempt events, failures/mismatch fields and elapsed cost remain independent from the original run. GPU admission and recovery belong to the current-conversation runner as specified. | PASS |

## 3. Independent verification against actual frozen records

Read the approved preparation receipt and group Validation aggregates in memory using the dedicated clone. Independently iterated every observed domain curve with a separate strict AUC comparison and patience/cap loop. Compared H, b, r, branch, non-improvement count and synchronous selected epoch against implementation records. Checked original real `fit_start`, peak, complete and configuration freeze schemas, five seed file hashes, source/manifest compatibility, training counts and Validation support. Seven groups were frozen when the check ran.

| Group | Patience | Cap | Right-censored | Pending |
| --- | ---: | ---: | ---: | ---: |
| ML E PLE | 15 | 0 | 0 | 0 |
| ML E MMoE | 12 | 0 | 3 | 0 |
| ML S PLE | 7 | 0 | 8 | 0 |
| ML S MMoE | 6 | 0 | 9 | 0 |
| KR A PLE | 0 | 0 | 0 | 15 |
| KR A MMoE | 12 | 0 | 3 | 0 |
| KR S PLE | 6 | 9 | 0 | 0 |
| KR S MMoE | 10 | 5 | 0 | 0 |
| Total | 68 | 14 | 23 | 15 |

All 105 available domain classifications agreed. The KR S PLE and MMoE histories contain three and two original extension seeds, respectively. The independent prefix selection agrees with the cap50 readout. In-memory endpoint construction matched the frozen per-cell values and the original synchronous Macro values and produced 2,640 unique endpoint keys, 7,260 unique paired rows and 5,808 summary rows with pending and censored source endpoints retained as missing.

Original training source: `79bd289f9b27504a4a6aa59caf99ecfe99846f33`.

Original source receipt SHA-256: `6fc3f4f71d335d6d60d0e701a2777c6ac3a62349ba0b507301ac365822a577ed`.

Reviewed supplement receipt SHA-256: `703904b7529891951719511926b248a36c0e79773eaaf929eaa9c80bd7965396`.

## 4. Tests and implementation issues

In the dedicated clone with the specified thread and bytecode settings, `conda run --no-capture-output -n phase0-3-env python -B -m pytest -p no:cacheprovider -q experiments/ple_domain_stop_20261218/tests` returned **10 passed**. This independently exercised strict ties, zero-best failure, E1 counting, nine/ten boundary, reset, natural cap and E50 patience, physical route 2, exact CPU state/metric equality across both architectures and recipe paths, role restriction, event cutoff, missing-cell aggregation and cap50 logic. The actual CLI and replay subcommand help also exited successfully.

- Critical — none identified.
- Relevant — none identified in the implementation. Actual CUDA exact-prefix admission and the pending KR A PLE freeze are RUN checks.
- Irrelevant — none identified.

## 5. Corrections made

None. The implementation and original run artifacts retain their existing identities. This review used frozen Validation aggregates and synthetic tests.

## 6. Remaining risks and RUN acceptance

The CUDA replay must match original hardware/backend metadata, initial identities, every observed prefix metric/count/objective and synchronous peak/selected state hash exactly. The replay and export paths enforce this criterion. If an actual mismatch occurs, the attempt must be investigated and excluded until an admitted run reproduces the prefix and terminates at the first source callback decision. The final scan must include KR A PLE once its five-seed freeze appears and cover all 120 prescribed domains, with unresolved domains explicitly accounted for. The runner must apply the existing GPU/RAM admission rules while preserving the original supervision and live states.

The supplement is approved for supervised RUN under these existing design criteria. Scientific interpretation remains the ANALYZE stage.

# Round 6 field-aware HA-VAT on KuaiRand-Pure

**Both variants failed the registered five-seed Validation gate.** FIELD fell short on Macro AUC and five cells. FSD preserved both `d1` cells against A2 Online and improved Macro LogLoss in all five seeds. It fell short on Macro AUC, both `d0` cells and `d2t0`. Frozen Round 5 `M3_HAVAT_EMA` (R5) leads both variants on Macro AUC, Macro LogLoss and all six mean cell AUCs. R5 remains the incumbent for MovieLens-1M transfer comparison. Its own `d2t0` miss leaves the registered gate-based advance on hold. [Round 6 gate](tables/availability.json) · [Frozen R5 gate](../m3oe_havat_r5_20261215/tables/availability.json)

## Protocol

Ten trajectories used the natural KuaiRand-Pure Train and Validation splits and seeds 2022–2026. Both arms used unmodified `m3oe-fixed1-a1` with 1,614,254 trainable parameters, frozen WD initialization and 250 matching seed–epoch row orders per arm. Each run used 50 epochs, FP32 with AMP and TF32 off, dropout .30, batches 1,024/40,960, and coupled Adam with learning rate .001, weight decay 1e−5, betas (.9, .999) and epsilon 1e−8. Each trajectory consumed 100,306,600 rows and 98,000 updates. The native WD path ran through E3 with exact WD parity at E1 and E3 for all ten trajectories. [Blueprint](../../research_automation/runs/m3oe-pert-hist-20261214/rounds/r008_17acbd/prompt.md) · [Design](DESIGN.md) · [Code-fidelity review, PASS](REVIEW.md)

From E4, one update combined clean supervised BCE with a VAT BCE against the pre-update clean Teacher EMA (.9995). The VAT weight rose from 1/6 at E4 to 1 at E9 and stayed at 1 through E50. Each Adam step was followed by both EMA updates. Fast EMA (.999) served inference only. FIELD used detached per-field scales and normalized probe and adversarial directions within each of the 33 non-domain feature fields, with relative radius .12 and zero field deletion. FSD dropped each field with probability .06 in the auxiliary branch, applied inverse keep scaling, and used row-global normalization on kept coordinates at relative radius .10. The probe scale was .01 in both arms, and the domain embedding retained its clean values. [Design](DESIGN.md) · [CUDA checks](check_training.log)

Each seed and readout selected its own earliest exact Validation Macro AUC peak. E10 and E50 compare common epochs. Macro equally weights the six domain–task cells. Traffic weights cells by Validation rows. Pooled AUC averages the two task AUCs computed across domains. Paired deltas subtract the reference. A strict win is higher AUC or lower LogLoss. The 95% paired t intervals describe variation across the five seeds on this fixed split. [Endpoints](tables/endpoints.csv) · [Per-epoch Validation and training diagnostics](tables/validation_epochs.csv)

## Registered gate and three blueprint questions

The selected Fast gate requires a paired Macro AUC gain of at least `+0.0030` over A2 Online (`0.6956003222399485`), giving a Macro floor of `0.6986003222399485`. Every cell requires a paired gain of at least `−0.0010`. The table gives the recorded precision of the gate inputs. LogLoss is evaluated independently. [Round 6 gate](tables/availability.json) · [Frozen R5 gate](../m3oe_havat_r5_20261215/tables/availability.json)

| Gate input | FIELD | FSD | Frozen R5 |
| --- | ---: | ---: | ---: |
| Selected Fast Macro AUC | 0.6841045120047768 | 0.6940818570806293 | 0.7025807826708769 |
| Δ Macro AUC | −0.01149581023517168 | −0.00151846515931916 | +0.00698046043092844 |
| Δ `d0t0` | −0.0056343877968024 | −0.00280510078980506 | +0.01533606331784864 |
| Δ `d0t1` | −0.04077213201829638 | −0.0119190189956857 | +0.01071301649655514 |
| Δ `d1t0` | −0.00745501176004386 | +0.00280104312893564 | +0.0060980338338047 |
| Δ `d1t1` | −0.00877824154634768 | +0.00225231183158898 | +0.00602729074487398 |
| Δ `d2t0` | −0.00764985406565828 | −0.004167330004583 | −0.00315121692355934 |
| Δ `d2t1` | +0.0013147657761187 | +0.00472730387363406 | +0.00685957511604728 |
| Macro / cells passing / verdict | Fail / 1 of 6 / Fail | Fail / 3 of 6 / Fail | Pass / 5 of 6 / Fail |

1. **FIELD lost AUC on the cells it was meant to protect.** Its `d2t0` AUC was 0.67486371, below the 0.68151357 floor by 0.00664985. Its `d0t1` dropped 0.05148515 versus R5, and Macro LogLoss rose from 0.42246093 to 0.42679966. [Fast paired summary](tables/paired_summary.csv)
2. **FSD preserved `d1` against A2 Online and lost both `d0` cells.** Its `d2t0` AUC was 0.67834624, below the floor by 0.00316733. Both `d1` AUCs also fell versus R5. Its `d0t1` AUC fell 0.02263204 versus R5, and its selected `d2t0` AUC fell 0.00241757 versus R5 in seed 2024. [Fast paired summary](tables/paired_summary.csv) · [Fast pairs by seed](tables/paired_seed.csv)
3. **R5 ranks first for transfer among the three fixed1 configurations.** R5 beat each new arm on Macro AUC and Macro LogLoss in every seed and led on all six mean cell AUCs and LogLosses. The mean of the per-seed worst-cell AUCs was 0.679324 for R5, 0.670410 for FSD and 0.662441 for FIELD. R5's `d2t0` mean of 0.67936235 remains 0.00215122 below the floor. [Fast paired summary](tables/paired_summary.csv) · [R5 report](../m3oe_havat_r5_20261215/REPORT.md)

## Selected Fast paired results

All comparisons pair five seeds at independently selected endpoints. Each entry gives the mean delta and strict wins out of five. The tables retain the seed differences, exact means, sample SD and intervals for all 33 metrics. [Fast pairs by seed](tables/paired_seed.csv) · [Fast paired summary](tables/paired_summary.csv)

| Reference | FIELD Δ Macro AUC | FIELD Δ Macro LogLoss | FSD Δ Macro AUC | FSD Δ Macro LogLoss |
| --- | ---: | ---: | ---: | ---: |
| A2 Online | −0.011496 (0) | −0.003154 (4) | −0.001518 (2) | −0.006167 (5) |
| A2 Fast | −0.012949 (0) | −0.002261 (4) | −0.002972 (1) | −0.005274 (5) |
| WD Fast | −0.013636 (0) | +0.000791 (2) | −0.003659 (0) | −0.002222 (5) |
| R1 NAT Fast | −0.013674 (0) | +0.003463 (0) | −0.003697 (0) | +0.000450 (2) |
| R5 Fast | −0.018476 (0) | +0.004339 (0) | −0.008499 (0) | +0.001326 (0) |
| FIELD Fast (head-to-head) | | | +0.009977 (5) | −0.003013 (3) |

**STRONG** evidence favors R5 over both variants in selected Macro AUC and LogLoss. The AUC intervals for FIELD and FSD versus R5 were [−0.028358, −0.008595] and [−0.010292, −0.006706]. The corresponding LogLoss intervals were [+0.000600, +0.008077] and [+0.000256, +0.002396]. FSD beat FIELD on all six mean cell AUCs and LogLosses and had a Macro AUC interval of [+0.001128, +0.018827]. Its Macro LogLoss interval versus FIELD crossed zero [−0.007179, +0.001154]. FSD's loss improvement versus A2 Online was consistent [−0.009325, −0.003009]. Its AUC interval versus A2 Online crossed zero [−0.005354, +0.002317]. R5's gain over A2 Online was +0.006980 AUC and −0.007493 LogLoss, both 5/5. [Fast paired summary](tables/paired_summary.csv) · [Frozen R5 paired summary](../m3oe_havat_r5_20261215/tables/paired_summary.csv)

| Cell | FIELD AUC / LogLoss | FSD AUC / LogLoss | R5 AUC / LogLoss |
| --- | ---: | ---: | ---: |
| `d0t0` click | 0.670538 / 0.290311 | 0.673367 / 0.289186 | 0.691508 / 0.285658 |
| `d0t1` long view | 0.664277 / 0.153954 | 0.693130 / 0.151900 | 0.715762 / 0.149660 |
| `d1t0` click | 0.692289 / 0.499925 | 0.702545 / 0.493761 | 0.705842 / 0.493568 |
| `d1t1` long view | 0.718488 / 0.344214 | 0.729519 / 0.338446 | 0.733294 / 0.337717 |
| `d2t0` click | 0.674864 / 0.636236 | 0.678346 / 0.634902 | 0.679362 / 0.634697 |
| `d2t1` long view | 0.684171 / 0.636159 | 0.687584 / 0.634527 | 0.689716 / 0.633465 |

FSD's selected Macro deficit of −0.001518 versus A2 Online coexisted with higher Traffic AUC (+0.002404), higher Pooled AUC (+0.002462), and lower Pooled LogLoss (−0.013447). Its pooled AUC gains were +0.002703 for click and +0.002220 for long view, each 4/5. Across equally weighted domains, those tasks lost 0.001390 and 0.001646 AUC respectively. FIELD lost Traffic and Pooled AUC (−0.008242 and −0.007759) while lowering Pooled LogLoss (−0.007561). R5 led both variants in Traffic AUC, Pooled AUC, and both task Macro and Pooled AUC and LogLoss means. [Fast paired summary](tables/paired_summary.csv)

## Stage, EMA and the `d2t0` result

Selected Fast and common E10/E50 Macro AUC favor R5 in every seed. Across both common epochs, every candidate readout also fell below R5 Fast in all five Macro AUC pairs. R5's Macro LogLoss was lower on average at both stages. FIELD's E50 Fast LogLoss was lower than R5 in seed 2024, the one reversal in the fixed-epoch Fast pairs. [Fast paired summary](tables/paired_summary.csv) · [Online paired summary](tables/online_paired_summary.csv) · [Teacher paired summary](tables/teacher_paired_summary.csv)

| Stage | FIELD Fast AUC / LogLoss | FSD Fast AUC / LogLoss | R5 Fast AUC / LogLoss |
| --- | ---: | ---: | ---: |
| E10 | 0.670210 / 0.433771 | 0.672093 / 0.432827 | 0.679512 / 0.430222 |
| E50 | 0.682958 / 0.426827 | 0.691343 / 0.424890 | 0.700026 / 0.422822 |

At selected epochs, FSD led FIELD in all five Macro AUC pairs for Online, Fast and Teacher. Its mean Macro LogLoss was lower for all three readouts with 3/5 wins each. Selected Online and Teacher AUC were 0.683680 and 0.683965 for FIELD and 0.692989 and 0.693917 for FSD. The table gives the within-arm EMA differences as AUC / LogLoss. The selected AUC gains were 4/5 for both shadows in both arms, with intervals spanning zero. FIELD's Fast E50 AUC gain was 5/5 with interval [+0.000056, +0.004413]. At E50 both FSD shadows gained mean AUC and had slightly higher mean LogLoss than FSD Online. [Online seed pairs](tables/online_paired_seed.csv) · [Teacher seed pairs](tables/teacher_paired_seed.csv) · [Fast − Online seeds](tables/ema_bonus_seed.csv) · [Fast − Online summary](tables/ema_bonus_summary.csv) · [Teacher − Online seeds](tables/teacher_bonus_seed.csv) · [Teacher − Online summary](tables/teacher_bonus_summary.csv)

| Stage | FIELD Fast − Online | FIELD Teacher − Online | FSD Fast − Online | FSD Teacher − Online |
| --- | ---: | ---: | ---: | ---: |
| Selected | +0.000424 / −0.000272 | +0.000285 / −0.000240 | +0.001093 / −0.000790 | +0.000928 / −0.000521 |
| E10 | +0.000605 / −0.000302 | +0.001020 / −0.000428 | +0.002365 / −0.001172 | +0.001250 / −0.000797 |
| E50 | +0.002234 / −0.001517 | +0.002494 / −0.001589 | +0.001403 / +0.000168 | +0.001861 / +0.000145 |

**WEAK** evidence for repeatable `d2t0` recovery. FIELD and FSD trailed R5 on selected mean AUC by 0.004499 and 0.001016, with 1/5 and 2/5 wins and intervals [−0.012051, +0.003054] and [−0.005663, +0.003631]. Both trailed R5 on mean `d2t0` AUC at E10 and E50. At E50, FSD's mean gap to common-epoch A2 Online narrowed to −0.001045 with 3/5 wins. The registered gate uses selected epochs. [Fast paired summary](tables/paired_summary.csv)

Seed 2024 accounts for FIELD's sole selected `d2t0` win versus R5 (+0.00354524 at E49 versus E39). FSD's selected E24 was 0.66971561 versus R5's E39 at 0.67213317. The common-epoch FSD − R5 gaps were +0.00150879 at E24 and +0.00071580 at E39, then −0.00137130 at E50. This seed illustrates sensitivity of `d2t0` to the Macro-selected epoch. Earlier R1 NAT and R4 FRDrop both cleared the mean `d2t0` floor under their own objectives. On that cell, NAT reached 0.68256109 AUC and 0.63234299 LogLoss, ahead of all three HA-VAT configurations, and reached 0.68531913 AUC in seed 2024. Both R6 variants fell below the two historical field-regularization results on `d2t0`. [Fast pairs by seed](tables/paired_seed.csv) · [Epoch curves](tables/validation_epochs.csv) · [R4 FRDrop report](../m3oe_pert_ema_r4_20261214/REPORT.md)

## Diagnostics and interpretation

FIELD's mean raw non-domain embedding norm increased from 7.65486 at E10 to 9.63467 at E50. R5's fell from 5.37593 to 4.34136 and FSD's fell from 5.83915 to 4.96128. Both variants had higher clean training BCE than R5 in all five seeds at E10 and E50. Both also had higher mean VAT and total losses at those stages. The active probe-gradient row fraction was effectively 1 for all three arms. The empirical FSD mask fraction was 0.06000145 over E4–E50. FIELD's was zero. At E50 mean absolute adversarial prediction discrepancies for `d0`, `d1`, `d2` were .02314/.07408/.08618 for FIELD, .02576/.07614/.08933 for FSD, and .02379/.06038/.07714 for R5. [Epoch diagnostics](tables/validation_epochs.csv)

**MEDIUM** evidence for altered optimization under the R6 objectives. FIELD's larger embedding norms, higher supervised BCE and poorer AUC across readouts and epochs are consistent with the auxiliary objective changing feature learning. Changes in perturbation magnitude, feature direction, auxiliary field deletion, and training trajectory are competing explanations. FIELD changes radius and normalization together. FSD combines masking, inverse scaling and a changed perturbation input. The R6 auxiliary RNG namespace also differs from R5. These comparisons estimate complete training configurations. A matched-RNG comparison that varies global versus per-field direction at the same perturbation norm, with a crossed on/off FSD mask, would distinguish direction and deletion effects from magnitude and RNG effects. [Design](DESIGN.md) · [R5 report](../m3oe_havat_r5_20261215/REPORT.md)

**WEAK** evidence for domain size as the main explanation. `d0`, `d1` and `d2` supply 8.61%, 86.93% and 4.46% of Train rows and 1.07%, 98.19% and 0.73% of Validation rows. The smallest domain, `d2`, has 1,063 click positives in Validation versus 245 for `d0`, and its click prevalence is 57.68% versus 9.10%. At the same `d0` row count, long view has 101 positives and higher A2 Online AUC than click (0.70505 versus 0.67617). The two `d2` tasks share the same rows yet moved in opposite AUC directions against A2 Online. FSD improved the largest domain's Macro AUC by +0.002527, with a −0.007362 change on `d0`. FIELD lost Macro AUC on all three domains. Both variants lost on all three domain means versus R5. Evidence for a small-domain improvement paired with a large-domain decline is weak. Validation support, task prevalence, baseline discrimination and differences in model and training objective between fixed1 and HyperGate can each affect this pattern. [Domain attributes](tables/domain_attributes.csv) · [Fast paired summary](tables/paired_summary.csv)

## Evidence and execution record

The foreground run completed all ten first attempts in 7,629 seconds, 08:30:41–10:37:50 CST on 2026-12-15. Aggregation verified 500 new epoch receipts, 20 exact E1/E3 parity proofs, 3,250 combined Validation rows, 195 endpoints and 3,960 paired and EMA-bonus summary rows. The twenty frozen trajectories provided WD, A2 and NAT Online/Fast and R5 Fast curves. The R5 source and availability hashes are pinned. The run recorded zero baseline retrains, Test accesses, saved weights, checkpoints, OOMs and retries. GPU placement differed by arm, so trajectory timings describe the realized run. [Runner report and raw per-attempt Validation links](RUNNER_REPORT.md) · [Dispatcher output](runs/dispatch.execution.log) · [Telemetry ledger](runs/dispatch.events.jsonl) · [Aggregation log](build_tables.log) · [Trajectory costs](tables/trajectory_costs.csv)

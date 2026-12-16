# Round 5 · HA-VAT and dual-horizon EMA on KuaiRand-Pure

Both arms failed the registered five-seed Validation gate. Fixed1 with HA-VAT recovered long-view AUC in `d0t1` and reached **0.7025807827** selected Fast Macro AUC. Its `d2t0` deficit failed the cell floor. ResLive retained all three FiLM gamma matrices through E50 and improved traffic-weighted performance over fixed1, while missing both the Macro threshold and the `d0t1` floor. [Gate record](tables/availability.json)

| Arm | Selected Fast Macro AUC | Δ vs A2 Online | Cell failures, Δ AUC | Gate |
| --- | ---: | ---: | --- | --- |
| `M3_HAVAT_EMA` (fixed1) | 0.7025807827 | +0.0069804604 | `d2t0` −0.0031512169 | Fail |
| `M3_RESLIVE_HAVAT` (ResLive) | 0.6985690496 | +0.0029687274 | `d0t1` −0.0020753484 | Fail |

The gate required a Macro gain of at least +0.0030 over A2 Online (0.6956003222), giving an absolute threshold of 0.6986003222, and a gain of at least −0.0010 in each of six cells. ResLive missed the Macro threshold by 0.0000312726. Its two `d2` cells cleared the floor by 0.0000866440 and 0.0000216582, respectively. LogLoss was evaluated independently. [Gate record](tables/availability.json)

## Design and comparison scope

The two arms trained for 50 epochs on the frozen natural KuaiRand-Pure split and the same 250 seed–epoch Train row orders, with seeds 2022–2026. Both used FP32, dropout 0.30, batches of 1,024 for training and 40,960 for evaluation, and coupled Adam with learning rate 0.001, weight decay 0.00001, betas (0.9, 0.999) and epsilon 0.00000001. Fixed1 used the native 1,614,254-parameter M3oE architecture. The 1,182,730-parameter ResLive used width-32 embeddings, a width-320 trunk with residual FiLM domain modulation, width-128 experts and six-way fusion gates. HyperGate has 1,266,898 parameters. [Blueprint](../../research_automation/runs/m3oe-pert-hist-20261214/rounds/r007_e8d447/prompt.md) · [Design](DESIGN.md) · [Round 5 source](../../experiments/m3oe_havat_r5_20261215)

Both arms retained full-feature supervised BCE. After clean E1–E3, HA-VAT added an adversarial BCE term against the clean pre-update Teacher target. The adversarial step used a single evaluation-mode gradient probe at 1% of the per-row non-domain embedding norm, then perturbed the non-domain embedding by 10% of that norm. The domain embedding and all fields remained present. The consistency weight ramped from 1/6 at E4 to 1 at E9 and stayed at 1 through E50. Fast EMA (0.999) was inference-only. Teacher EMA (0.9995) supplied targets and a secondary readout. Both shadows started from the Online initialization and updated after every Adam step. [Design](DESIGN.md) · [Training checks](check_training.log)

The archive supplied WD Fast (clean fixed1 with coupled Adam), NAT Fast (Round 1 fixed1 with FieldDrop and historical EMA), and A2 Online and Fast (HyperGate). The fixed1 comparisons assess the Round 5 training package, and the head-to-head assesses the ResLive architecture as a package under the shared training protocol. Field perturbation, teacher horizon and the consistency schedule changed together relative to NAT. ResLive also changed the embeddings, trunk and expert routing together, so component-level attribution is weak. Each selected endpoint is the earliest maximum Validation Macro AUC for its own seed and readout. E10 and E50 compare the same epoch across runs. Macro equally weights six domain–task cells. Traffic weights cell metrics by Validation row count. Pooled AUC averages task-wise AUC computed across domains. Deltas subtract the reference, and wins count strictly higher AUC or strictly lower LogLoss. The paired 95% t intervals describe variation across the five paired seeds. [Design](DESIGN.md) · [Endpoints](tables/endpoints.csv) · [Table builder](../../experiments/m3oe_havat_r5_20261215/build_tables.py)

## Selected Fast results

| Arm | Reference | Δ Macro AUC [95% CI] | Wins / 5 | Δ Macro LogLoss [95% CI] | Wins / 5 |
| --- | --- | ---: | ---: | ---: | ---: |
| Fixed1 | WD Fast | +0.004840 [+0.001817, +0.007863] | 5 | −0.003548 [−0.004942, −0.002154] | 5 |
| Fixed1 | NAT Fast | +0.004802 [+0.001374, +0.008229] | 5 | −0.000876 [−0.003485, +0.001734] | 3 |
| Fixed1 | A2 Online | +0.006980 [+0.001836, +0.012125] | 5 | −0.007493 [−0.010348, −0.004638] | 5 |
| Fixed1 | A2 Fast | +0.005527 [+0.000090, +0.010964] | 5 | −0.006600 [−0.008629, −0.004571] | 5 |
| ResLive | WD Fast | +0.000828 [−0.004464, +0.006121] | 4 | −0.001797 [−0.003612, +0.000018] | 4 |
| ResLive | NAT Fast | +0.000790 [−0.002161, +0.003742] | 3 | +0.000875 [−0.002242, +0.003992] | 1 |
| ResLive | A2 Online | +0.002969 [−0.001462, +0.007400] | 3 | −0.005742 [−0.006894, −0.004591] | 5 |
| ResLive | A2 Fast | +0.001515 [−0.003567, +0.006598] | 3 | −0.004849 [−0.006657, −0.003041] | 5 |
| ResLive | Fixed1 Fast | −0.004012 [−0.007341, −0.000682] | 0 | +0.001751 [−0.000225, +0.003727] | 1 |

**STRONG** evidence for a fixed1 Macro AUC gain against the four frozen readouts in these runs and for fixed1 ahead of ResLive in selected Macro AUC. ResLive also trailed fixed1 on selected Online and Teacher Macro AUC in all five seeds, by −0.005635 and −0.003698 on average. Fixed1 reached 0.422461 Macro LogLoss versus NAT's 0.423337. The 3/5 paired wins and interval spanning zero make the improvement over NAT **WEAK**, even though fixed1 improved over both A2 readouts and WD Fast in all five seeds. ResLive's loss improvement over both A2 readouts was consistent, while its loss comparison with NAT favored NAT in four seeds. [Fast paired summary](tables/paired_summary.csv) · [Online paired summary](tables/online_paired_summary.csv) · [Teacher paired summary](tables/teacher_paired_summary.csv)

### Cells and per-seed effects

Each delta below includes the number of strict wins across five seeds.

| Cell | Fixed1 AUC | Fixed1 − A2 Online | ResLive AUC | ResLive − A2 Online | ResLive − fixed1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| d0t0 | 0.691508 | +0.015336 (5/5) | 0.682355 | +0.006183 (5/5) | −0.009153 (0/5) |
| d0t1 | 0.715762 | +0.010713 (3/5) | 0.702974 | −0.002075 (1/5) | −0.012788 (2/5) |
| d1t0 | 0.705842 | +0.006098 (5/5) | 0.707437 | +0.007694 (5/5) | +0.001596 (4/5) |
| d1t1 | 0.733294 | +0.006027 (5/5) | 0.735169 | +0.007903 (5/5) | +0.001875 (4/5) |
| d2t0 | 0.679362 | −0.003151 (3/5) | 0.681600 | −0.000913 (2/5) | +0.002238 (3/5) |
| d2t1 | 0.689716 | +0.006860 (4/5) | 0.681878 | −0.000978 (2/5) | −0.007838 (1/5) |

- **MEDIUM** evidence for the fixed1 `d0t1` recovery. AUC rose from NAT Fast's 0.696876 to 0.715762, above the 0.7040 target. The paired gain was +0.018886 [0.000177, 0.037596], 4/5 wins. Its LogLoss also improved by −0.001890 [−0.003664, −0.000116], 4/5 wins. The AUC gain versus WD Fast was +0.007871 with 3/5 wins. [Fast paired summary](tables/paired_summary.csv)
- **STRONG** evidence that both arms retained `d1` performance against A2 Online. Both task AUCs improved in every seed. Fixed1 `d1` Macro AUC was +0.000617 versus WD Fast (3/5) and +0.002163 versus NAT Fast (4/5). Its `d1` cell losses fell versus both. ResLive gained on both `d1` tasks over fixed1, with lower LogLoss in all five seeds. [Fast paired summary](tables/paired_summary.csv)
- **MEDIUM** evidence for a task-specific `d2` response. Fixed1 `d2t1` gained +0.009238 versus WD Fast (4/5) and +0.000879 versus NAT Fast (3/5). Its `d2t0` gained +0.000970 versus WD Fast (4/5), while losing −0.003199 to NAT Fast (2/5) and −0.005180 to A2 Fast (2/5). Fixed1 `d2` Macro AUC was +0.005104 versus WD Fast and −0.001160 versus NAT Fast. Relative to NAT, `d2t0` LogLoss increased +0.002354 and `d2t1` was essentially flat (−0.000029). [Fast paired summary](tables/paired_summary.csv)

| Seed | Fixed1 − A2 Online Macro AUC | Fixed1 − A2 Online d2t0 AUC | Fixed1 − NAT Fast d0t1 AUC | ResLive − A2 Online Macro AUC | ResLive − A2 Online d0t1 AUC | ResLive − fixed1 Macro AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2022 | +0.011441 | −0.002131 | +0.023035 | +0.006864 | +0.020541 | −0.004577 |
| 2023 | +0.006720 | +0.003109 | −0.006798 | +0.006113 | −0.007001 | −0.000607 |
| 2024 | +0.002060 | −0.018801 | +0.029218 | −0.000350 | −0.000061 | −0.002410 |
| 2025 | +0.003860 | +0.000359 | +0.018931 | −0.000884 | −0.013688 | −0.004745 |
| 2026 | +0.010821 | +0.001708 | +0.030047 | +0.003101 | −0.010168 | −0.007720 |

The largest fixed1 `d2t0` loss versus A2 Online was −0.0188008 in seed 2024. It remains in the five-seed mean. The paired cell interval of [−0.014276, +0.007973] and 3/5 wins qualify the evidence for a repeatable AUC deficit. The registered mean still fails the floor. [Fast paired seed rows](tables/paired_seed.csv)

### Traffic and pooled performance

| Selected Fast metric | Fixed1 | ResLive | ResLive − fixed1 [95% CI] | Wins / 5 |
| --- | ---: | ---: | ---: | ---: |
| Traffic AUC | 0.719139 | 0.720705 | +0.001566 [−0.001931, +0.005062] | 4 |
| Pooled AUC | 0.724063 | 0.725692 | +0.001630 [−0.001825, +0.005084] | 4 |
| Traffic and pooled LogLoss | 0.415123 | 0.413474 | −0.001648 [−0.002837, −0.000459] | 5 |

Both arms improved Traffic and pooled AUC and LogLoss over A2 Online in all five seeds. ResLive's Traffic and pooled AUC gains versus A2 Online were +0.007672 and +0.007502, compared with +0.006106 and +0.005872 for fixed1. Against fixed1, ResLive's click and long-view pooled AUCs gained +0.001539 and +0.001720 (4/5 each), while their task Macro AUCs fell −0.001773 and −0.006250. The two pooled task losses fell −0.001632 and −0.001665 (5/5 each). The evidence is **STRONG** for the traffic-weighted loss advantage and **MEDIUM** for a head-to-head traffic-weighted AUC gain. [Fast paired summary](tables/paired_summary.csv)

## EMA readouts and training stage

Each score is five-seed mean Macro AUC / Macro LogLoss. Each bonus is the paired AUC / LogLoss delta from Online, with the number of wins in parentheses.

| Arm and stage | Online | Fast | Teacher | Fast − Online | Teacher − Online |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed1 selected | 0.702238 / 0.422700 | 0.702581 / 0.422461 | 0.702190 / 0.422568 | +0.000343 (3) / −0.000239 (2) | −0.000048 (3) / −0.000132 (2) |
| Fixed1 E10 | 0.678095 / 0.431172 | 0.679512 / 0.430222 | 0.677360 / 0.431009 | +0.001417 (4) / −0.000950 (4) | −0.000735 (1) / −0.000163 (2) |
| Fixed1 E50 | 0.695632 / 0.426023 | 0.700026 / 0.422822 | 0.700394 / 0.422825 | +0.004394 (5) / −0.003201 (5) | +0.004762 (5) / −0.003198 (5) |
| ResLive selected | 0.696604 / 0.426327 | 0.698569 / 0.424212 | 0.698492 / 0.424574 | +0.001965 (5) / −0.002115 (5) | +0.001889 (5) / −0.001753 (5) |
| ResLive E10 | 0.663864 / 0.435187 | 0.666482 / 0.434105 | 0.667913 / 0.433953 | +0.002618 (4) / −0.001083 (5) | +0.004049 (5) / −0.001235 (5) |
| ResLive E50 | 0.684601 / 0.435810 | 0.689522 / 0.434411 | 0.690316 / 0.434059 | +0.004921 (5) / −0.001399 (4) | +0.005715 (5) / −0.001751 (4) |

Fixed1's selected Fast bonus was +0.00034265 [−0.001213, +0.001898], smaller than NAT's +0.001174 and WD's +0.003502. At matched E50 it grew to +0.004394 [+0.003497, +0.005290], above NAT's +0.002504 and below WD's +0.006073. The selected rule gives each readout its own peak, so the E50 gain describes smoothing at a common late stage. Fast had the highest selected Macro AUC and lowest selected Macro LogLoss in both arms. Teacher had the highest E50 Macro AUC in both. ResLive's selected Fast and Teacher AUC bonuses were positive in all five seeds, with intervals [+0.000392, +0.003539] and [+0.000123, +0.003655], respectively. **STRONG** evidence supports a matched-E50 AUC benefit from both shadows over Online for both arms. Evidence that decoupling restored the selected fixed1 Fast bonus is **WEAK**. [Fast bonus summary](tables/ema_bonus_summary.csv) · [Teacher bonus summary](tables/teacher_bonus_summary.csv) · [Endpoints](tables/endpoints.csv)

The fixed1 Macro AUC gain already appears in Online versus WD Fast (+0.004497, 5/5), NAT Fast (+0.004459, 5/5), A2 Online (+0.006638, 5/5) and A2 Fast (+0.005185, 4/5). Fixed1 Teacher also beat the four references on AUC in all five seeds, by +0.004449, +0.004411, +0.006590 and +0.005137, respectively. Relative to the same references, ResLive Online AUC deltas were −0.001137, −0.001175, +0.001003 and −0.000450 (2/5, 3/5, 3/5 and 2/5). Teacher deltas were +0.000752, +0.000713, +0.002892 and +0.001439 (4/5, 3/5, 3/5 and 3/5). ResLive's Macro LogLoss was higher than fixed1's for selected Online (+0.003627, 0/5 wins), Fast (+0.001751, 1/5) and Teacher (+0.002006, 1/5). [Online paired summary](tables/online_paired_summary.csv) · [Teacher paired summary](tables/teacher_paired_summary.csv)

Fixed1 Fast trailed all four references in mean Macro AUC at E10, then beat each in all five seeds at E50. Against A2 Online the gain moved from −0.006661 at E10 to +0.012146 at E50, where `d2t0` cleared the cell floor at +0.001345. At E50 ResLive Fast gained +0.001642 in Macro AUC and +0.007566 in Traffic AUC over A2 Online. Both `d2` cell means trailed A2 Online by more than 0.0108, with losses in all five seeds. Relative to fixed1 Fast, ResLive Macro AUC was lower at E10 and E50 in all five seeds (−0.013031 and −0.010504). Selected Fast epochs were 42, 48, 39, 45 and 46 for fixed1 and 24, 41, 31, 36 and 41 for ResLive, in seed order. [Fast paired summary](tables/paired_summary.csv) · [Endpoints](tables/endpoints.csv)

**STRONG** evidence locates a late-stage ResLive deterioration. From E20 to E50, Fast `d2t0` and `d2t1` AUC fell from 0.682217 and 0.685132 to 0.667147 and 0.668665, with both cells declining in every seed. Supervised Train BCE fell from 0.499907 to 0.479182 and Fast Validation Macro LogLoss rose from 0.423700 to 0.434411, both in every seed. Fixed1 Fast improved Macro AUC and LogLoss over the same interval in every seed. The stage-matched curves distinguish deterioration during training from a gap caused solely by selecting separate peaks. The Train/Validation divergence supports overfitting as an explanation. Routing changes and the interaction of the backbone with the shared HA-VAT schedule remain competing explanations. [Validation epoch curves](tables/validation_epochs.csv)

## Support, difficulty and model diagnostics

| Domain | Train rows | Validation rows (% of traffic) | Validation positives t0 / t1 | A2 Online selected AUC t0 / t1 |
| --- | ---: | ---: | ---: | ---: |
| d0 | 172,782 | 2,692 (1.0735%) | 245 / 101 | 0.676172 / 0.705049 |
| d1 | 1,743,898 | 246,232 (98.1915%) | 51,644 / 27,460 | 0.699744 / 0.727267 |
| d2 | 89,452 | 1,843 (0.7349%) | 1,063 / 829 | 0.682514 / 0.682857 |

The two small domains represent different prediction settings. `d0t1` has 4.12% positives in Train and 3.75% in Validation, with only 101 positive Validation rows, while `d2t0` and `d2t1` have 57.68% and 44.98% Validation positives. A2 Online ranks `d0t0` below both `d2` cells and `d0t1` above them. The equal row support within `d2` accompanies opposing selected fixed1 AUC shifts against A2 Online. Evidence for domain size as the main explanation is **WEAK**. Support, class prevalence, reference difficulty and training stage vary across these cells. ResLive's head-to-head gains on the largest domain and losses on `d0` and `d2t1` produced a Traffic–Macro trade-off. Fixed1's `d0` gains alongside preserved `d1` argue against a general small-domain gain at the expense of the large domain. [Domain attributes](tables/domain_attributes.csv) · [Fast paired summary](tables/paired_summary.csv)

**STRONG** evidence for persistent ResLive parameter scale. Five-seed mean E50 gamma matrix RMS was 0.04179, 0.08436 and 0.04356 for `d0`, `d1` and `d2`, respectively. The smallest gamma matrix RMS across all seeds and epochs was 0.00869. Mean embedding RMS peaked at 0.14014 at E9 and was 0.11596 at E50. Mean shared projection RMS was 0.06167 at E50, and the three domain expert matrix RMS values were 0.00585, 0.03440 and 0.00645. ResLive maintained nonzero domain modulation weights at a total parameter count above the historical fixed1 estimate of 500,142 active parameters. The RMS diagnostic measures parameter magnitude. Functional use and the contribution of FiLM to predictions remain unresolved within this architecture comparison. [Validation epoch diagnostics](tables/validation_epochs.csv) · [Blueprint](../../research_automation/runs/m3oe-pert-hist-20261214/rounds/r007_e8d447/prompt.md)

| ResLive Fast E50 gate mass | d0 | d1 | d2 |
| --- | ---: | ---: | ---: |
| Four shared experts | 0.7303 | 0.8279 | 0.7552 |
| Own domain expert | 0.1214 | 0.0707 | 0.1137 |
| Own task expert | 0.1483 | 0.1014 | 0.1311 |

Shared-expert mass increased from E20 to E50 in all three domains on average. For `d2`, it rose from 0.7077 to 0.7552 as own-domain expert mass fell from 0.1636 to 0.1137. This routing shift coincided with the `d2` AUC declines and a rise in its gamma matrix RMS from 0.02925 to 0.04356. Across active epochs, adversarial probe gradients were nonzero on effectively all rows. Mean absolute perturbed prediction–Teacher differences for `d0/d1/d2` were 0.0224 / 0.0667 / 0.0784 for fixed1 and 0.0249 / 0.0721 / 0.0890 for ResLive, over seed–epoch means. These gaps reflect the joint effects of perturbation and disagreement with the Teacher. [Validation epoch diagnostics](tables/validation_epochs.csv)

## Execution and artifacts

All ten trajectories completed on their first attempt with all 250 WD row-order locks verified per arm. All five fixed1 seeds matched the WD initialization and passed bit-for-bit E1/E3 parity on row order, supervised loss, counters, Online and Fast hashes and Validation metrics. Each trajectory processed 100,306,600 training rows over 98,000 optimizer steps. Both EMA shadows updated 98,000 times. The active phase used 92,120 probe, adversarial and Teacher forwards each. Zero baselines were retrained, zero Test accesses were recorded, and zero weight or checkpoint files were saved. [Runner report](RUNNER_REPORT.md) · [Availability and exposure locks](tables/availability.json)

The prelaunch implementation review found an active-E4 calibration blocker. The correction required authenticated E4 receipts and a fresh same-PID, same-GPU measurement covering the allocator reservation. The final independent review issued **PASS**. Its nonblocking coverage note identified ten historical imports outside the source manifest, all byte-matched to the pinned revision. The single utility helper among them was bypassed by fixed1's explicit embedding width. Isolated active-E4 calibration measured 990 MiB for fixed1 on GPU 0 and 1,254 MiB for ResLive on GPU 1. The formal run reported zero OOMs or retries. [Initial review](REVIEW_INITIAL.md) · [Final review](REVIEW.md) · [Dispatcher events](runs/dispatch.events.jsonl)

| Arm | Mean training per run | Mean Validation per run | Mean worker elapsed | Measured process peak |
| --- | ---: | ---: | ---: | ---: |
| Fixed1 | 5,704.7 s | 128.7 s | 5,861.2 s | 990 MiB |
| ResLive | 6,686.5 s | 115.2 s | 6,836.2 s | 1,254 MiB |

The concurrent run took 2 h 55 min 49 s from first worker start to final completion. Worker times reflect observed GPU assignment and concurrency. Archived timings and timing scopes are in the cost table. The table build reconciled 3,000 epoch readouts, including 1,500 candidate readouts, and 3,366 paired metric and bonus summaries. [Trajectory costs](tables/trajectory_costs.csv) · [Runner report](RUNNER_REPORT.md) · [Table build log](build_tables.log)

- [Validation epochs](tables/validation_epochs.csv) · [Selected, E10 and E50 endpoints](tables/endpoints.csv) · [Domain attributes and frozen baselines](tables/domain_attributes.csv) · [Gate, roster and provenance](tables/availability.json)
- [Fast paired seed rows](tables/paired_seed.csv) · [Fast paired summaries](tables/paired_summary.csv) · [Online paired seed rows](tables/online_paired_seed.csv) · [Online paired summaries](tables/online_paired_summary.csv) · [Teacher paired seed rows](tables/teacher_paired_seed.csv) · [Teacher paired summaries](tables/teacher_paired_summary.csv)
- [Fast − Online seed rows](tables/ema_bonus_seed.csv) · [Fast − Online summaries](tables/ema_bonus_summary.csv) · [Teacher − Online seed rows](tables/teacher_bonus_seed.csv) · [Teacher − Online summaries](tables/teacher_bonus_summary.csv)
- [Training implementation handoff](CODER_TRAINING.md) · [Operations handoff](CODER_OPERATIONS.md) · [Calibration correction](CODER_CALIBRATION.md) · [Aggregation handoff](CODER_TABLES.md)
- [Raw run receipts](runs) · [Dispatcher log](runs/dispatch.execution.log) · [Dispatcher events](runs/dispatch.events.jsonl) · [Trajectory costs](tables/trajectory_costs.csv)

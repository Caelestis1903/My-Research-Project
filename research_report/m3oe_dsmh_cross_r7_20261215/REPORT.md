# Round 7 Validation report

**No arm advanced through the dual-dataset gate.** The incumbent reached 0.758886 Macro AUC on MovieLens-1M (ML) and historical R5 Fast reached 0.702581 on KuaiRand-Pure (KR). Every candidate and readout missed the +0.0100 AUC requirement on each dataset. The 7A package reduced AUC and increased LogLoss against the incumbent across all five seeds in every readout on both datasets. [Gate results](tables/availability.json)

## Design and readouts

R7 ran 15 ML and 10 KR trajectories for 50 epochs with seeds 2022–2026. 7R (`M3_HAVAT_EMA`) completed the embedding-only HA-VAT incumbent at temperature 1.0 on ML. KR uses the frozen R5 Fast curve. 7A (`M3_DS_MH_HAVAT`) combines Train-derived OOV masking, joint embedding and trunk perturbations, and full-input teacher distillation at temperature 1.5. Its EMA coefficient is exactly `rho(tau) = 0.5 ** (1 / (tau * steps_per_epoch))` for half-lives of 0.5 and 2.5 epochs and 782 ML or 1,960 KR steps per epoch. 7B (`M3_CROSS_HAVAT`) adds the normalized FM and rank-32 Cross residual to the same protocol, increasing parameters from 773,470 to 809,374 on ML and from 1,614,254 to 1,789,694 on KR. The `mh_logit` readout averages the two raw shadow logits before sigmoid. [Design](DESIGN.md) · [Implementation review](REVIEW.md)

Each readout selects the earliest exact Validation Macro AUC peak independently per seed. LogLoss is measured at that checkpoint. Published ML references are selected endpoints, and the internal A00 reference also has E10 and E50. The primary references are KR A2 (`A2_HG_SHADOW_EMA`) Online at 0.695600 AUC / 0.429954 LogLoss and ML `M3OE_FIXED1_ADAPTED` Online at 0.756665 / 0.526497. KR WD denotes `S2_M3_WD`. The gate requires at least +0.0100 Macro AUC and at least −0.0100 AUC in every cell, relative to the reference. The same arm and readout must pass on both datasets. The Macro AUC targets are 0.7056003222 on KR and 0.7666651238 on ML. [Endpoints](tables/endpoints.csv) · [Availability](tables/availability.json)

## Five-seed selected results

Values are Macro AUC / Macro LogLoss. Fast and Teacher denote `ema_fast` and `ema_teacher`.

| Dataset / arm | Online | Fast | Teacher | mh_logit |
| --- | ---: | ---: | ---: | ---: |
| ML 7R | 0.758728 / 0.519265 | 0.758886 / 0.518369 | 0.758764 / 0.519131 | 0.758818 / 0.518837 |
| ML 7A | 0.744613 / 0.530798 | 0.745653 / 0.531843 | 0.748136 / 0.542726 | 0.747020 / 0.535054 |
| ML 7B | 0.742493 / 0.533233 | 0.746119 / 0.527330 | 0.748081 / 0.532311 | 0.746801 / 0.533408 |
| KR R5 incumbent | — | 0.702581 / 0.422461 | — | — |
| KR 7A | 0.687798 / 0.429699 | 0.692069 / 0.427070 | 0.691111 / 0.427566 | 0.691924 / 0.427026 |
| KR 7B | 0.685007 / 0.428170 | 0.688938 / 0.427927 | 0.687952 / 0.427414 | 0.688753 / 0.436680 |

Each entry below is the mean of five seed-paired differences, ΔAUC / ΔLogLoss. Positive AUC and negative LogLoss favor the first arm. [Paired summary](tables/paired_summary.csv) · [Seed pairs](tables/paired_seed.csv)

| Paired contrast | Online | Fast | Teacher | mh_logit |
| --- | ---: | ---: | ---: | ---: |
| ML 7R − M3oE Online | +0.002063 / -0.007232 | +0.002221 / -0.008128 | +0.002099 / -0.007366 | +0.002153 / -0.007660 |
| ML 7R − A00 fixed_ema | -0.000783 / -0.006700 | -0.000626 / -0.007597 | -0.000748 / -0.006834 | -0.000694 / -0.007129 |
| ML 7R − HyperGate Online | +0.004099 / -0.005098 | +0.004257 / -0.005995 | +0.004135 / -0.005232 | +0.004189 / -0.005526 |
| ML 7R − AutoIFS Online | +0.006280 / -0.008787 | +0.006437 / -0.009684 | +0.006315 / -0.008921 | +0.006369 / -0.009215 |
| ML 7A − 7R | -0.014115 / +0.011533 | -0.013233 / +0.013475 | -0.010628 / +0.023595 | -0.011798 / +0.016217 |
| ML 7B − 7A | -0.002120 / +0.002435 | +0.000466 / -0.004513 | -0.000054 / -0.010415 | -0.000220 / -0.001646 |
| ML 7A − M3oE Online | -0.012052 / +0.004301 | -0.011012 / +0.005346 | -0.008529 / +0.016229 | -0.009645 / +0.008557 |
| ML 7B − M3oE Online | -0.014172 / +0.006736 | -0.010547 / +0.000833 | -0.008584 / +0.005814 | -0.009864 / +0.006911 |
| ML 7A − A00 fixed_ema | -0.014899 / +0.004833 | -0.013859 / +0.005878 | -0.011376 / +0.016760 | -0.012491 / +0.009088 |
| ML 7B − A00 fixed_ema | -0.017019 / +0.007267 | -0.013393 / +0.001365 | -0.011430 / +0.006345 | -0.012711 / +0.007442 |
| ML 7A − HyperGate Online | -0.010016 / +0.006435 | -0.008976 / +0.007480 | -0.006493 / +0.018363 | -0.007609 / +0.010691 |
| ML 7B − HyperGate Online | -0.012136 / +0.008870 | -0.008511 / +0.002967 | -0.006548 / +0.007948 | -0.007828 / +0.009044 |
| ML 7A − AutoIFS Online | -0.007835 / +0.002746 | -0.006796 / +0.003791 | -0.004313 / +0.014674 | -0.005428 / +0.007001 |
| ML 7B − AutoIFS Online | -0.009956 / +0.005180 | -0.006330 / -0.000722 | -0.004367 / +0.004259 | -0.005648 / +0.005355 |
| KR R5 Fast − A2 Online | — | +0.006980 / -0.007493 | — | — |
| KR 7A − R5 Fast | -0.014782 / +0.007238 | -0.010512 / +0.004609 | -0.011469 / +0.005105 | -0.010656 / +0.004565 |
| KR 7B − 7A | -0.002792 / -0.001529 | -0.003131 / +0.000856 | -0.003159 / -0.000152 | -0.003172 / +0.009654 |
| KR 7A − A2 Online | -0.007802 / -0.000255 | -0.003531 / -0.002884 | -0.004489 / -0.002389 | -0.003676 / -0.002929 |
| KR 7B − A2 Online | -0.010593 / -0.001784 | -0.006663 / -0.002027 | -0.007648 / -0.002540 | -0.006848 / +0.006726 |
| KR 7A − A2 Fast | -0.009255 / +0.000638 | -0.004984 / -0.001991 | -0.005942 / -0.001495 | -0.005129 / -0.002035 |
| KR 7B − A2 Fast | -0.012047 / -0.000891 | -0.008116 / -0.001134 | -0.009102 / -0.001647 | -0.008301 / +0.007619 |
| KR 7A − WD Fast | -0.009942 / +0.003690 | -0.005672 / +0.001061 | -0.006629 / +0.001557 | -0.005816 / +0.001017 |
| KR 7B − WD Fast | -0.012734 / +0.002161 | -0.008803 / +0.001918 | -0.009789 / +0.001405 | -0.008988 / +0.010671 |
| KR 7B − R5 Fast | -0.017574 / +0.005709 | -0.013643 / +0.005466 | -0.014629 / +0.004953 | -0.013828 / +0.014219 |

**STRONG — Incumbent advantage and package regression.** All four ML 7R readouts beat published M3oE, HyperGate and AutoIFS on both metrics in all five seeds. For Fast versus M3oE, the paired AUC gain was +0.002221 (95% paired t interval +0.001558 to +0.002883). Fast trailed A00 by 0.000626 AUC (one win, interval −0.001274 to +0.000023) and lowered LogLoss by 0.007597 in all five seeds. KR R5 Fast beat A2 Online on both metrics in all five seeds. The 7A Fast AUC declines versus the incumbents were −0.013233 on ML (interval −0.014842 to −0.011624) and −0.010512 on KR (−0.015494 to −0.005529). KR 7A Fast led R5 Fast at E10 by +0.005483 AUC in five seeds and trailed at E50 by −0.012073 in five seeds. KR 7A Fast and `mh_logit` also improved LogLoss against A2 Online in all five seeds while their mean AUC fell. [Paired summary](tables/paired_summary.csv)

The cell table uses the highest mean AUC readout of each arm. Deltas are against the dataset's published gate reference. The worst column identifies the largest mean cell regression or smallest gain.

| Dataset / arm / readout | d0t0 | d0t1 | d1t0 | d1t1 | d2t0 | d2t1 | Worst Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ML 7R Fast | +0.002561 | +0.001217 | +0.001869 | +0.001358 | +0.005016 | +0.001302 | d0t1 +0.001217 |
| ML 7A Teacher | -0.013838 | -0.010813 | -0.013614 | -0.008523 | -0.000327 | -0.004061 | d0t0 -0.013838 |
| ML 7B Teacher | -0.010264 | -0.010147 | -0.014856 | -0.011400 | +0.000586 | -0.005422 | d1t0 -0.014856 |
| KR R5 Fast | +0.015336 | +0.010713 | +0.006098 | +0.006027 | -0.003151 | +0.006860 | d2t0 -0.003151 |
| KR 7A Fast | +0.003693 | -0.004716 | -0.004489 | -0.004605 | -0.008196 | -0.002875 | d2t0 -0.008196 |
| KR 7B Fast | -0.005126 | -0.010510 | -0.004974 | -0.005692 | -0.009293 | -0.004380 | d0t1 -0.010510 |

The cell floor passed for all ML 7R readouts and KR R5 Fast, 7A Fast and 7A `mh_logit`. All ML 7A/7B readouts and every KR 7B readout breached at least one floor. [Gate results](tables/availability.json)

## Domains, tasks and training stage

**STRONG — Baseline difficulty has different size rankings across datasets.** KR Train domain counts (d0, d1, d2) were 172,782 / 1,743,898 / 89,452, with Validation counts of 2,692 / 246,232 / 1,843. Its smallest domain, d2, had the lowest A2 Online domain AUC (0.682685) and highest LogLoss (0.638111). ML's largest domain, d2, was also hardest by published M3oE Online AUC (0.750865) and LogLoss (0.533215). ML Train and Validation counts were 155,949 / 318,599 / 325,619 and 27,111 / 35,523 / 37,387. ML d0 was smallest and had the highest baseline AUC (0.765203). The 7A Fast losses versus the incumbent spanned all three domains on both datasets, with the smallest AUC decline in d2 in each case (KR −0.007390, ML −0.007748). Both task averages also fell in all five seeds. The t0/t1 AUC changes were −0.009092/−0.011932 on KR and −0.014668/−0.011798 on ML. Corresponding LogLoss increases were +0.004591/+0.004628 and +0.017703/+0.009247. Evidence for a general small-domain gain at large-domain expense is **WEAK**. At KR E50, Cross Fast gained +0.001198 in the largest domain d1 while d0 and d2 fell. [Population counts](tables/availability.json) · [Paired summary](tables/paired_summary.csv)

**MEDIUM — Cross shows late d2 deterioration relative to 7A.** KR Cross-minus-7A d2 AUC moved from +0.002950 to −0.006630 on Fast and +0.002857 to −0.006183 on `mh_logit` from E10 to E50. The relative change worsened in all five seeds for both readouts. Cross Fast d2 itself moved 0.674689→0.672149 while 7A rose 0.671740→0.678779. ML Cross-minus-7A d2 moved −0.003625→−0.005741 on Fast and −0.000587→−0.005215 on `mh_logit`. ML Cross d2 AUC decreased and d2 LogLoss increased in all five seeds for both readouts. At E50, t1 accounted for the larger d2 AUC deficit in ML (Fast d2t0 −0.003068, d2t1 −0.008413). The KR Fast deficit covered both d2 tasks (−0.006988/−0.006273). Both datasets' E50 Fast and `mh_logit` Macro AUC contrasts favored 7A in four seeds. E50 d2 intervals include zero, and the deterioration extends beyond d2. [Epoch curves](tables/validation_epochs.csv) · [Seed pairs](tables/paired_seed.csv)

**WEAK — The selected shadows offer readout-specific gains.** ML Cross Fast improved +0.000466 AUC and −0.004513 LogLoss versus 7A (three wins for each, AUC interval −0.000977 to +0.001909), while its selected Online AUC fell −0.002120 and its E50 Fast LogLoss rose +0.008404. Relative to Fast at each readout's own peak, `mh_logit` increased ML 7A/7B AUC by +0.001368/+0.000682 but increased LogLoss by +0.003210/+0.006077. On KR its AUC was lower on both arms. KR 7A's LogLoss was near Fast (−0.000045), while KR Cross's was +0.008753 higher, with selected E11/E10 LogLoss of 0.450338/0.452031 in seeds 2023/2024. KR Cross `mh_logit` had better LogLoss than 7A at matched E10 in five seeds. Its selected loss increase describes the AUC-selected readout and stage. [Endpoints](tables/endpoints.csv) · [Paired summary](tables/paired_summary.csv)

## Mechanism evidence and decision

**STRONG — Supervised masking changed the early ML online path.** Train-only churn was 0.791557 for `user_id` and 0.345951 for `zip`, yielding supervised/auxiliary mask probabilities 0.197889/0.593668 and 0.086488/0.259464. Active mask fractions over all six sparse fields were about 4.74% and 14.22%, with identical draws for 7A and 7B. At matched ML E1/E3, 7A Online was already −0.007721/−0.016345 AUC and +0.006613/+0.013044 LogLoss versus 7R, worse in every seed. Supervised OOV perturbation was the only change to this online training path before VAT and teacher feedback began. KR's maximum churn was 0.000366 and both mask probabilities were zero for all fields. Its 7A Online exactly matched native WD at E1/E3 in all five seeds, yet the active package later trailed R5. The KR result rules out masking as the sole explanation of the shared package regression. The selected ML comparison measures the joint package, with **WEAK** evidence for assigning its full effect to masking or any individual active component. [Training checks](CODER_CHECKS.md) · [Epoch curves](tables/validation_epochs.csv)

**MEDIUM — Cross fit the training objective more closely while late Validation weakened.** Five-seed mean supervised/VAT/total losses at E50 were 0.434620/1.253679/1.688299 for ML Cross versus 0.455132/1.290337/1.745469 for ML 7A, and 0.501232/1.319164/1.820396 versus 0.503808/1.326347/1.830155 on KR. VAT losses across 7R and 7A use different temperature scaling. Cross residual RMS fell from E4 to E50 on ML (0.195566→0.042802) and KR (0.111243→0.010941). At E4, E10 and E50, over 99.99% of active rows had nonzero embedding and trunk probe gradients in both 7A and 7B on both datasets. At E50, the absolute adversarial-versus-teacher prediction difference was largest in KR d2 for both arms (7A 0.096360, Cross 0.075187). Lower Cross RMS and widespread nonzero gradients describe the active paths. They leave **WEAK** evidence for attributing Validation decline to residual suppression or gradient magnitude. [Epoch curves](tables/validation_epochs.csv) · [Diagnostic definitions](CODER_TRAINING.md)

Retain the incumbent as the comparison point. The remaining discriminating question is whether the selected ML gap is mainly the persistence of the supervised OOV effect already visible at E1/E3, or reflects the active perturbation and teacher dynamics that can also erode KR performance with zero masking.

## Operational evidence

The distinct code-fidelity review passed. The dispatcher authenticated 25/25 first attempts, 1,250 epoch receipts and 5,000 R7 Validation readout rows, including five exact KR E1/E3 native WD parity checks. The formal run had zero CUDA OOMs, retries, saved weights, checkpoints and Test accesses on either dataset. [Implementation review](REVIEW.md) · [Runner report](RUNNER_REPORT.md) · [Dispatch events](runs/dispatch.events.jsonl) · [Execution log](runs/dispatch.execution.log) · [Trajectory costs](tables/trajectory_costs.csv)

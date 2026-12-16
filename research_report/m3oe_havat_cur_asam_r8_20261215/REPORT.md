# Round 8 Validation report

**DEC-014 · `r010_e8b079` · 2026-12-15 · NO-GO on the registered dual-dataset gate**

The curriculum reduced the initial KuaiRand perturbation discrepancy and deepened the subsequent AUC dip. Both training arms fell below the frozen HA-VAT incumbent in selected Macro AUC on both datasets. The CUR Fast–Slow logit mix ranked first by mean AUC, reaching **0.698988 on KuaiRand-Pure** and **0.757569 on MovieLens-1M**, short of the registered targets by **0.006612** and **0.009096**. All 24 dataset–arm–readout combinations cleared all six cell floors. Zero cleared the Macro AUC threshold, and zero of 12 arm–readout combinations passed jointly. The strongest late result was on MovieLens at E50, where ASAM beat CUR and remained below the incumbent. [Gate records](tables/availability.json)

## Protocol

Both arms used unmodified `m3oe-fixed1-a1`, with 1,614,254 parameters on KuaiRand (KR) and 773,470 on MovieLens (ML). All five seeds (2022–2026) completed 50 epochs on each dataset and arm. The two datasets used frozen natural Train and Validation populations, respectively 2,006,132 and 250,767 rows for KR and 800,167 and 100,021 for ML. Preflight authenticated the caches and 250 row orders per dataset. KR reused same-seed `S2_M3_WD` initialization and matched its E1 and E3 Online and Fast readouts exactly for all ten trajectories. ML reused the frozen R7 7R base initialization and row orders. Both arms used FP32, train and evaluation batches of 1,024 and 40,960, dropout 0.30, and coupled Adam with learning rate 0.001 and weight decay `1e-5`. The frozen ML 7R incumbent used `1e-4` at the same train batch size. [Design](DESIGN.md) · [Independent code-fidelity PASS](REVIEW.md) · [Execution receipts](RUNNER_REPORT.md)

E1–E3 were supervised. From E4, both arms used one global L2 HA-VAT probe on the non-domain embedding coordinates at temperature 1 and `xi=0.01`. CUR (`M3_HAVAT_CUR_SWA`) ramped the consistency weight as `clip((e−3)/3,0,1)` and used `eps_rel=0.02+0.14*clip((e−4)/8,0,1)`. ASAM (`M3_HAVAT_ASAM`) used the R5 weight ramp `clip((e−3)/6,0,1)` and radius 0.10, with upper-weight ascent at `rho=0.05*lambda` on 33 trainable non-embedding tensors of dimension at least two. The second pass reused the detached teacher target and embedding perturbation, and restored the weights before Adam. The head-to-head contrast therefore includes the different VAT schedules and the second optimization pass. KR ASAM versus R5 Fast holds the registered VAT schedule and weight decay fixed. ML contrasts against 7R include the weight-decay change. [Design](DESIGN.md) · [Implementation review](REVIEW.md)

Fast EMA and the pre-update training Teacher used coefficients 0.999 and 0.9995. Inference-only Slow used the exact formula `rho_slow = 0.5 ** (1.0 / (3.0 * steps_per_epoch))`, with 1,960 KR and 782 ML steps per epoch (coefficients 0.9998821247742657 and 0.9997045844875092). Mix averages the Fast and Slow logits equally. SWA averages the most recent five epoch-end Fast weight states in CPU memory, using all available states before E5. The six readouts share a training trajectory. Each selected endpoint is the earliest exact Validation Macro AUC peak for that seed and readout, with LogLoss (LL) taken at that epoch. Macro metrics weight the six domain–task cells equally. Deltas below are candidate minus reference. Wins favor higher AUC and lower LL. The tables provide five-pair sample SDs and unadjusted paired 95% t intervals. [Design](DESIGN.md) · [Endpoints](tables/endpoints.csv) · [Paired seeds](tables/paired_seed.csv) · [Paired summary](tables/paired_summary.csv)

## Selected endpoints and frozen references

The AUC gates use KR A2 Online at 0.6956003222 and ML M3oE Online at 0.7566651238, with required gains of +0.0100 (targets 0.7056003222 and 0.7666651238) and a floor of −0.0100 for each mean cell change. The worst cell across the KR gate comparisons was ASAM Slow `d0t1` at −0.007810. On ML it was ASAM Online `d1t1` at −0.001977.

| Arm | Readout | KR AUC / LL | KR gate ΔAUC | ML AUC / LL | ML gate ΔAUC |
| --- | --- | ---: | ---: | ---: | ---: |
| CUR | Online | 0.694846 / 0.425006 | −0.000754 | 0.757166 / 0.519050 | +0.000501 |
| CUR | Fast | 0.698868 / 0.423823 | +0.003268 | 0.757537 / 0.518138 | +0.000872 |
| CUR | Teacher | 0.698818 / 0.423958 | +0.003218 | 0.757438 / 0.518338 | +0.000773 |
| CUR | Slow | 0.698331 / 0.424643 | +0.002731 | 0.757186 / 0.519314 | +0.000521 |
| CUR | Mix | **0.698988** / 0.423862 | +0.003388 | **0.757569** / 0.519960 | +0.000904 |
| CUR | SWA | 0.698573 / 0.424143 | +0.002973 | 0.757446 / 0.518544 | +0.000781 |
| ASAM | Online | 0.695929 / 0.423343 | +0.000329 | 0.756839 / 0.520131 | +0.000174 |
| ASAM | Fast | 0.697532 / 0.423377 | +0.001932 | 0.757236 / 0.519257 | +0.000571 |
| ASAM | Teacher | 0.697263 / 0.423457 | +0.001663 | 0.757270 / 0.518658 | +0.000605 |
| ASAM | Slow | 0.696821 / 0.423843 | +0.001221 | 0.757040 / 0.519161 | +0.000374 |
| ASAM | Mix | 0.697345 / 0.423342 | +0.001745 | 0.757439 / 0.519575 | +0.000774 |
| ASAM | SWA | 0.696767 / 0.423627 | +0.001167 | 0.757174 / 0.519703 | +0.000509 |

Each arm’s best mean-AUC readout is compared with every frozen reference below. The study reused the reference records without retraining. Parentheses give wins out of five for AUC and LL, respectively.

| Dataset and frozen reference | Reference AUC / LL | CUR best ΔAUC / ΔLL (wins) | ASAM best ΔAUC / ΔLL (wins) |
| --- | ---: | ---: | ---: |
| KR · A2 Online | 0.695600 / 0.429954 | +0.003388 / −0.006092 (4, 5) | +0.001932 / −0.006578 (3, 5) |
| KR · A2 Fast | 0.697054 / 0.429061 | +0.001935 / −0.005199 (3, 5) | +0.000479 / −0.005684 (2, 5) |
| KR · S2_M3_WD Fast | 0.697741 / 0.426009 | +0.001248 / −0.002146 (4, 5) | −0.000208 / −0.002632 (3, 5) |
| KR · R5 HA-VAT Fast | 0.702581 / 0.422461 | −0.003592 / +0.001401 (1, 1) | −0.005049 / +0.000916 (0, 2) |
| ML · M3oE Online | 0.756665 / 0.526497 | +0.000904 / −0.006537 (5, 5) | +0.000774 / −0.006922 (4, 5) |
| ML · A00 fixed_ema | 0.759512 / 0.525966 | −0.001943 / −0.006006 (0, 5) | −0.002072 / −0.006391 (0, 5) |
| ML · HYPERGATE Online | 0.754629 / 0.524363 | +0.002940 / −0.004403 (5, 5) | +0.002810 / −0.004788 (5, 5) |
| ML · AUTOIFS Online | 0.752449 / 0.528052 | +0.005120 / −0.008093 (5, 5) | +0.004991 / −0.008477 (5, 5) |
| ML · 7R HA-VAT Fast | 0.758886 / 0.518369 | −0.001317 / +0.001591 (0, 0) | −0.001447 / +0.001206 (0, 0) |

The CUR Mix AUC intervals versus the published gate references were [−0.001605, +0.008382] on KR and [−0.000375, +0.002183] on ML. Its LL intervals against those references were [−0.008325, −0.003858] and [−0.010116, −0.002958]. Against HA-VAT, all six ML readouts in both arms lost AUC on all five seeds. The AUC intervals for CUR Mix and ASAM Mix versus 7R were [−0.002089, −0.000545] and [−0.002172, −0.000721]. On KR, 11 of the 12 selected readouts recorded zero AUC wins versus R5, and CUR Mix recorded one. The intervals for CUR Mix and ASAM Fast versus R5 spanned zero. [Paired summary](tables/paired_summary.csv)

ML CUR Fast posted the lowest selected mean LL (0.518138). Against 7R its mean change was −0.000230, with interval [−0.001395, +0.000935]. Seed 2024 supplied the entire mean improvement (−0.001890), and the other four seeds had higher LL. KR’s best R8 LL was ASAM Mix at 0.423342, above the R5 Fast reference. [Paired seeds](tables/paired_seed.csv) · [Paired summary](tables/paired_summary.csv)

## Training arms and historical readouts

For selected ASAM−CUR comparisons on KR, Online AUC gained +0.001083 (3/5) and the five historical readouts lost 0.001336–0.001806 (2/5 wins each). ASAM had lower mean LL for all six, by 0.000446–0.001663. Every KR head-to-head Macro interval spanned zero. On ML, all six selected AUC changes favored CUR by 0.000130–0.000327. The ASAM Fast difference was −0.000301 (0/5, interval [−0.000464, −0.000137]) and its LL difference was +0.001118 (0/5, [+0.000572, +0.001665]). Slow and Mix were the two ML readouts with lower mean LL under ASAM. [Paired summary](tables/paired_summary.csv)

| Within-arm selected changes vs Fast | Slow ΔAUC / ΔLL | Mix ΔAUC / ΔLL | SWA ΔAUC / ΔLL |
| --- | ---: | ---: | ---: |
| KR CUR | −0.000537 / +0.000821 | +0.000120 / +0.000040 | −0.000295 / +0.000320 |
| KR ASAM | −0.000711 / +0.000466 | −0.000187 / −0.000035 | −0.000765 / +0.000250 |
| ML CUR | −0.000351 / +0.001175 | +0.000032 / +0.001821 | −0.000091 / +0.000405 |
| ML ASAM | −0.000197 / −0.000096 | +0.000203 / +0.000318 | −0.000062 / +0.000446 |

CUR Mix beat Fast on three seeds per dataset, with AUC intervals spanning zero. On ML it increased LL on all five seeds. ML ASAM Mix beat its Fast AUC on all five seeds (interval [+0.000051, +0.000356]). That gain left the selected readout below CUR Mix and 7R in mean AUC. KR ASAM SWA lost AUC on all five seeds. Slow and SWA gave lower mean selected AUC than Fast in all four dataset–arm groups. [Paired summary](tables/paired_summary.csv)

## Cells, domains and tasks

Support is per task within each domain. Positive rates below are for Validation in task order `t0/t1`. Gate reference AUC is the mean across both tasks in the domain.

| Dataset | Domain | Train / Validation rows | Validation positive rate | Gate reference AUC |
| --- | --- | ---: | ---: | ---: |
| KR | d0 | 172,782 / 2,692 | 9.10% / 3.75% | 0.690611 |
| KR | d1 | 1,743,898 / 246,232 | 20.97% / 11.15% | 0.713505 |
| KR | d2 | 89,452 / 1,843 | 57.68% / 44.98% | 0.682685 |
| ML | d0 | 155,949 / 27,111 | 53.98% / 21.32% | 0.765203 |
| ML | d1 | 318,599 / 35,523 | 59.19% / 24.04% | 0.753927 |
| ML | d2 | 325,619 / 37,387 | 59.24% / 23.78% | 0.750865 |

| ΔAUC vs gate reference at each arm’s best mean-AUC readout | d0t0 | d0t1 | d1t0 | d1t1 | d2t0 | d2t1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| KR CUR Mix | +0.008349 | −0.000625 | +0.004760 | +0.004638 | −0.001761 | +0.004969 |
| KR ASAM Fast | +0.004499 | −0.004369 | +0.005118 | +0.004813 | −0.002463 | +0.003994 |
| ML CUR Mix | +0.000790 | +0.000003 | +0.000445 | −0.001488 | +0.004951 | +0.000723 |
| ML ASAM Mix | +0.000746 | −0.000214 | +0.000362 | −0.001451 | +0.004684 | +0.000518 |

KR’s largest domain, d1, had the highest baseline domain AUC and gained in both cells for both arms. CUR Mix improved both KR task averages by +0.003782 and +0.002994 versus A2 Online, with lower LL in all six cells. Versus R5 Fast, KR d0 accounted for the largest domain deficits (−0.009163 CUR Mix and −0.012960 ASAM Fast), and both arms lost more mean AUC on t1 than t0. The d2t0 exceptions (+0.001390 and +0.000688 versus R5) coexisted with small mean AUC declines in d2 overall. KR d2 had the smallest support and lowest baseline domain AUC, and d0t1 had only 101 Validation positives.

On ML, the largest domain d2 had the lowest baseline domain AUC and gained most, driven by d2t0 (5/5 in both arms). d1t1 lost on all seeds for both top readouts. Task-average AUC changes were +0.002062 / −0.000254 for CUR Mix and +0.001931 / −0.000382 for ASAM Mix, with lower LL in all six cells versus M3oE Online. Against 7R, both Mix readouts lost mean AUC in all six cells, with the largest decline at d1t1. Domain support alone fits these patterns poorly. The sign changes by task within the same domain, the baseline AUC ordering differs between datasets, and the comparison against the stronger incumbent changes the apparent gains. The results show no consistent small-domain gain with a large-domain decline. [Population attributes](tables/availability.json) · [Cell and task contrasts](tables/paired_summary.csv)

## Training stage and diagnostics

| Dataset and Fast readout | E10 AUC / LL | E50 AUC / LL |
| --- | ---: | ---: |
| KR CUR | 0.672898 / 0.432452 | 0.695781 / 0.424689 |
| KR ASAM | 0.676495 / 0.430789 | 0.695616 / 0.423821 |
| KR R5 | 0.679512 / 0.430222 | 0.700026 / 0.422822 |
| ML CUR | 0.757108 / 0.519452 | 0.703576 / 0.781654 |
| ML ASAM | 0.756805 / 0.520854 | 0.729913 / 0.603779 |
| ML 7R | 0.758661 / 0.518621 | 0.757086 / 0.522538 |
| ML A00 fixed_ema | 0.751097 / 0.522878 | 0.755541 / 0.541051 |

**KuaiRand early dip.** E4 mean absolute d1 adversarial discrepancy fell from 0.133490 in R5 to 0.060173 in CUR and was 0.133331 in ASAM. Fast AUC then fell from 0.676182 at E5 to 0.667229 at E9 in CUR (−0.008954, declines in all five paired seeds). The local fall was 0.673492 to 0.671454 at E6–E8 in R5 and 0.673334 to 0.669746 at E6–E9 in ASAM. CUR reached full consistency weight at E6 and d1 discrepancy climbed to 0.094052 at E8. Its Fast LL rose from 0.432279 at E6 to 0.434843 at E9 as supervised training loss rose from 0.510656 to 0.519168. CUR and ASAM recovered later, with every selected R8 readout peaking in E30–E50. E50 Fast AUC remained below R5 by 0.004245 for CUR and 0.004410 for ASAM. KR ASAM−CUR Fast was +0.003597 AUC at E10 (4/5 wins) and −0.000165 at E50 (3/5 wins). [Epoch curves](tables/validation_epochs.csv) · [Paired summary](tables/paired_summary.csv)

**MovieLens late deterioration.** All selected R8 readouts peaked in E5–E12. At E10 both Fast readouts remained above A00 in AUC and below 7R. At E50 both had lower AUC and higher LL than either frozen reference. ASAM beat CUR’s E50 AUC on all six readouts and all five seeds. The E50 Fast AUC difference was +0.026337 (interval [+0.011498, +0.041175]) and the LL difference was −0.177875 (5/5, [−0.240910, −0.114840]). ASAM improved E50 Fast AUC in all six cells against CUR (+0.021481 to +0.029330), and both arms lost AUC in all six cells against 7R. E10–E50 supervised losses fell from 0.444137 to 0.358856 in CUR and 0.440887 to 0.390298 in ASAM as Validation AUC fell and LL rose. This pattern is consistent with late overfitting. ML ASAM Slow, the best R8 E50 readout, reached 0.734738 AUC and 0.580098 LL. [Epoch curves](tables/validation_epochs.csv) · [Paired summary](tables/paired_summary.csv)

**Embedding and trunk scale.** At ML E8, the mean non-domain embedding norm was 0.653 in CUR and 0.695 in ASAM, compared with 0.420 in 7R. At E50 it was 1.352, 1.580 and 0.591, respectively. Larger embeddings accompanied lower selected and late AUC than 7R. The ML comparison bundles weight decay and training changes. On KR, E10 embedding norms were 6.550 for CUR and 5.587 for ASAM, versus 5.376 for R5. They reached 3.517, 4.763 and 4.341 at E50. Mean trunk norm fell during clean warmup (KR 11.494 to 2.962, ML 14.284 to 7.351 from E1 to E3). From E4 to E50, CUR/ASAM trunk norms went from 2.600/2.788 to 1.623/1.788 on KR and from 6.245/6.118 to 2.105/2.271 on ML. This trajectory differs in magnitude from the historical post-LayerNorm perturbation collapse to roughly 0.11 cited in the blueprint. [Epoch diagnostics](tables/validation_epochs.csv) · [Approved blueprint](../../research_automation/runs/m3oe-pert-hist-20261214/rounds/r010_e8b079/prompt.md)

The logged nonzero-direction fraction was at least 0.9999995 throughout the active R8 epochs. ASAM’s mean ascent norm grew from 0.001767 at E4 to 0.039876 at E50 on KR and from 0.001255 to 0.020233 on ML. At E50 its first- and second-pass total losses were 0.999495/1.000295 on KR and 0.854912/0.855739 on ML. The passes used distinct clean dropout streams, and the loss gap combines their variation with the weight perturbation. The discrepancy, schedule and embedding changes offer competing explanations for the early KR dip. The different late ML slopes are consistent with weaker overfitting in the ASAM bundle, with the VAT schedules and upper-weight ascent both contributing candidate explanations. [Epoch diagnostics](tables/validation_epochs.csv) · [Implementation review](REVIEW.md)

## Evidence strength and execution coverage

- **STRONG** for gate failure under the registered five-seed protocol, for the deeper CUR Fast dip following the lower initial discrepancy on KR, and for the ML E50 ASAM-bundle advantage over CUR alongside the advantage of 7R over both arms.
- **MEDIUM** for a readout- and stage-dependent benefit of historical averaging. ML ASAM Mix had a small paired selected AUC gain over Fast on all seeds. CUR’s gains were smaller and paired intervals spanned zero. At ML E50, ASAM Slow improved on ASAM Fast during the overall decline.
- **WEAK** for an isolated weight-decay, radius, curvature, or domain-size mechanism. The bundles change multiple training conditions, and the same domain’s two tasks can respond in opposite directions. The ML CUR Fast mean LL lead is seed-sensitive.

Mean training time (elapsed trajectory time) was 6,528 s (6,781 s) for KR CUR and 11,504 s (11,774 s) for KR ASAM, or 1.76× training time. ML used 2,299 s (2,394 s) and 3,496 s (3,593 s), or 1.52×. Each arm took 98,000 KR and 39,100 ML optimizer steps per trajectory. ASAM used 190,120 and 75,854 optimizer-loss backward calls, versus 98,000 and 39,100 for CUR. Probe and teacher work remained at 92,120 KR and 36,754 ML calls per trajectory. Logged Validation used five forwards per batch for six readouts. Calibrated per-process residency was 1,014/1,016 MiB on KR and 836/838 MiB on ML for CUR/ASAM. Peak sampled session residency was 5,070 and 5,080 MiB on the two cards. Observed timings include concurrent scheduling. [Trajectory costs](tables/trajectory_costs.csv) · [Runner report](RUNNER_REPORT.md)

All 20 first attempts completed, with 1,000 authenticated epoch receipts, 6,000 new readout rows, zero failures or OOMs, zero saved weights or checkpoints, and zero Test accesses on each dataset. Frozen coverage adds 1,000 KR curve rows, 250 ML 7R Fast curve rows and 30 published ML endpoint rows. E10 and E50 are available for all KR references and ML A00 and 7R. The published ML M3oE, HYPERGATE and AUTOIFS records provide selected endpoints. The authenticated source and reference SHA-256 digests are `09ae267131c9a07ac3fb8dc6de46c4ebab6837b22a97bc1bc16bc5009b9d91d0` and `e904a8a6022f8c483c71d67f1892de9e9779bd22d4315df3956eb47de2d7f612`. [Availability and provenance](tables/availability.json) · [Runner report](RUNNER_REPORT.md)

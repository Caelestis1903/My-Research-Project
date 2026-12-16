# History-Anchored Perturbation Self-Consistency on M3oE

KuaiRand-Pure Validation · Round `r003_85c046` · 14 December 2026

Neither HA-PSC arm cleared the preregistered selected Fast AUC gate. NAT reached **0.697779 Macro AUC and 0.423337 Macro LogLoss**, with a **+0.002179** AUC gain over published HyperGate (A2 Online) and a **−0.008173** AUC change in d0t1. DB reached **0.691480 Macro AUC and 0.426161 Macro LogLoss**. Equal domain weighting of consistency reduced prediction discrepancy in d0 and d2, while DB lost to NAT in Macro AUC and LogLoss in all five seeds. [Gate receipts](tables/availability.json)

## Design and execution

The naturally weighted arm (NAT) and the domain-balanced arm (DB) used M3oE fixed1 and the natural 80/10/10 KuaiRand-Pure split, with 2,006,132 Train and 250,767 Validation rows. Both arms used seeds 2022–2026, FP32 with AMP and TF32 disabled, batches of 1,024 for training and 40,960 for validation, dropout 0.30, and coupled Adam (learning rate 0.001, weight decay 0.00001, betas 0.9 and 0.999, epsilon 10⁻⁸). Fast is the exponential moving average (EMA) of the weights with decay 0.999. The frozen references are weight-decayed M3oE fixed1 (`S2_M3_WD`, WD) and HyperGate (`A2_HG_SHADOW_EMA`, A2). All ten attempts passed exact E1 parity with same-seed WD for initialization, both model digests, row order, training loss, Validation metrics, counts and update counters. Each completed 50 epochs and 98,000 updates at its first attempt. Test accesses and saved weight or checkpoint files both totaled zero. [Implementation review](REVIEW.md) · [Execution record](RUNNER_REPORT.md)

E1 used the original WD probability BCE. From E2, the natural and perturbed online views shared one embedding lookup. The perturbation independently dropped each of 33 eligible embedding fields with probability 0.15, rescaled kept fields by 1/0.85, and passed the domain indicator through. Both views used the original domain IDs and routed through the same M3oE, with independently seeded training dropout on the perturbed view. The clean online logits used fused binary cross-entropy (BCE) with logits against hard labels. The perturbed logits used fused BCE with logits against detached probabilities from the clean pre-update EMA model in evaluation mode. NAT averaged this consistency loss over sample-task elements. DB averaged tasks per row and gave the mean loss of each domain present in the batch equal weight. The coefficient on consistency was 0 at E1, then 0.25, 0.50, 0.75 and 1.00 at E2–E5, and 1.00 through E50. Each batch used one backward pass, one Adam step and one EMA update in that order.

NAT and DB used the frozen paired row orders and shared the perturbation seed schedule, so DB − NAT isolates the change in consistency weighting. Candidate − WD includes both the addition of consistency training and the E2–E50 change in the supervised BCE kernel. The execution took **1 h 34 min 10 s** on two RTX 3090 GPUs. Per-attempt wall times were 90.66–91.90 min for NAT and 86.53–88.45 min for DB on their respective cards. [Trajectory costs](tables/trajectory_costs.csv)

## Validation endpoints and gate

Every selected endpoint is the earliest epoch with the highest unrounded Validation Macro AUC for that seed and readout independently. Five-seed means below report AUC / LogLoss at those peaks and at the common epochs E10 and E50. Macro weights all six domain-task cells equally. Traffic weights cells by Validation row counts. Pooled combines domains within each task before averaging tasks. The two tasks share the same rows, so Traffic and Pooled LogLoss agree.

| Arm and readout | Stage | Macro | Traffic | Pooled |
| --- | --- | --- | --- | --- |
| NAT Online | Selected | 0.696605 / 0.423607 | 0.714076 / 0.416385 | 0.719254 / 0.416385 |
| NAT Online | E10 | 0.686409 / 0.428043 | 0.705641 / 0.423535 | 0.711129 / 0.423535 |
| NAT Online | E50 | 0.693806 / 0.424966 | 0.714735 / 0.418440 | 0.719966 / 0.418440 |
| NAT Fast | Selected | 0.697779 / 0.423337 | 0.716880 / 0.417075 | 0.722010 / 0.417075 |
| NAT Fast | E10 | 0.686543 / 0.427090 | 0.708343 / 0.420932 | 0.713808 / 0.420932 |
| NAT Fast | E50 | 0.696310 / 0.423404 | 0.717742 / 0.416632 | 0.722901 / 0.416632 |
| DB Online | Selected | 0.690423 / 0.426583 | 0.714371 / 0.418560 | 0.719705 / 0.418560 |
| DB Online | E10 | 0.681437 / 0.430286 | 0.706178 / 0.423064 | 0.711882 / 0.423064 |
| DB Online | E50 | 0.688269 / 0.427673 | 0.713896 / 0.420218 | 0.719268 / 0.420218 |
| DB Fast | Selected | 0.691480 / 0.426161 | 0.716858 / 0.417795 | 0.722168 / 0.417795 |
| DB Fast | E10 | 0.683394 / 0.428934 | 0.709793 / 0.420415 | 0.715425 / 0.420415 |
| DB Fast | E50 | 0.689806 / 0.426079 | 0.717727 / 0.417086 | 0.723064 / 0.417086 |
| WD Online | Selected | 0.694238 / 0.427094 | 0.713022 / 0.418612 | 0.718097 / 0.418612 |
| WD Online | E10 | 0.686202 / 0.428800 | 0.706984 / 0.420004 | 0.712391 / 0.420004 |
| WD Online | E50 | 0.688236 / 0.429942 | 0.713801 / 0.420615 | 0.718970 / 0.420615 |
| WD Fast | Selected | 0.697741 / 0.426009 | 0.718402 / 0.417872 | 0.723320 / 0.417872 |
| WD Fast | E10 | 0.690776 / 0.426369 | 0.711554 / 0.419781 | 0.716808 / 0.419781 |
| WD Fast | E50 | 0.694308 / 0.427437 | 0.718530 / 0.418212 | 0.723484 / 0.418212 |
| A2 Online | Selected | 0.695600 / 0.429954 | 0.713033 / 0.429057 | 0.718190 / 0.429057 |
| A2 Online | E10 | 0.686174 / 0.430447 | 0.706127 / 0.428735 | 0.711641 / 0.428735 |
| A2 Online | E50 | 0.687880 / 0.434762 | 0.712976 / 0.431911 | 0.718293 / 0.431911 |
| A2 Fast | Selected | 0.697054 / 0.429061 | 0.714205 / 0.429644 | 0.719362 / 0.429644 |
| A2 Fast | E10 | 0.688511 / 0.429940 | 0.708391 / 0.430188 | 0.713864 / 0.430188 |
| A2 Fast | E50 | 0.689916 / 0.432171 | 0.715283 / 0.431016 | 0.720531 / 0.431016 |

Selected epochs in seed order 2022, 2023, 2024, 2025 and 2026.

| Arm and readout | Selected epochs |
| --- | --- |
| NAT Online | 18, 32, 42, 50, 46 |
| NAT Fast | 40, 29, 27, 50, 47 |
| DB Online | 46, 45, 45, 31, 50 |
| DB Fast | 47, 44, 35, 38, 19 |
| WD Online | 37, 32, 15, 21, 43 |
| WD Fast | 40, 26, 50, 25, 50 |
| A2 Online | 21, 10, 43, 28, 30 |
| A2 Fast | 23, 9, 43, 28, 27 |

The selected Fast gate requires a Macro AUC gain of at least **+0.0030** over A2 Online (target **0.6986003222**) and a mean AUC change of at least **−0.0010** in every cell. NAT missed the Macro threshold by 0.000821 and failed the cell threshold only in d0t1. DB missed both criteria, with cell failures in d0t0, d0t1, d2t0 and d2t1. LogLoss was evaluated independently. The table reports selected Fast mean paired deltas, nominal two-sided 95% paired t intervals (five seeds, 4 degrees of freedom) and strict wins out of five. These intervals describe seed variation conditional on the single Validation split and are unadjusted for multiple comparisons.

| Selected Fast contrast | Macro AUC Δ [95% CI], wins | Macro LogLoss Δ [95% CI], wins |
| --- | --- | --- |
| NAT − WD Fast | +0.000038 [-0.004341, +0.004418], 3/5 | -0.002672 [-0.004909, -0.000436], 4/5 |
| NAT − A2 Fast | +0.000725 [-0.002786, +0.004237], 3/5 | -0.005724 [-0.008244, -0.003205], 5/5 |
| NAT − A2 Online | +0.002179 [-0.001312, +0.005670], 4/5 | -0.006617 [-0.010500, -0.002735], 5/5 |
| DB − WD Fast | -0.006260 [-0.012406, -0.000115], 0/5 | +0.000152 [-0.001748, +0.002052], 3/5 |
| DB − A2 Fast | -0.005573 [-0.012435, +0.001288], 1/5 | -0.002900 [-0.005303, -0.000497], 5/5 |
| DB − A2 Online | -0.004120 [-0.011219, +0.002978], 1/5 | -0.003793 [-0.007000, -0.000586], 5/5 |
| DB − NAT Fast | -0.006299 [-0.010316, -0.002282], 0/5 | +0.002824 [+0.001241, +0.004407], 0/5 |

At E10, NAT Fast trailed WD Fast by 0.004233 Macro AUC and had 0.000721 higher Macro LogLoss. At E50 the corresponding deltas were +0.002002 and −0.004033 (3/5 and 5/5 wins). NAT Fast led A2 Online by +0.008430 AUC and −0.011358 LogLoss at E50, versus +0.000369 and −0.003357 at E10. A2 Online fell from 0.695600 selected to 0.687880 at E50, while NAT Fast fell from 0.697779 to 0.696310. That difference in peak-to-E50 declines accounts for the larger fixed-E50 gap. The gate uses the independently selected peaks.

DB − NAT Fast was −0.003149 AUC and +0.001845 LogLoss at E10 (1/5 and 0/5 wins) and −0.006504 and +0.002675 at E50 (0/5 for both). Selected Online corroborated the Fast result, with DB − NAT of −0.006182 AUC and +0.002976 LogLoss, both 0/5. Selected Fast Traffic and Pooled AUC changes were −0.000023 and +0.000158, with intervals [−0.002130, +0.002085] and [−0.001896, +0.002212]. Traffic and Pooled LogLoss rose +0.000720 (0/5 wins, interval [+0.000067, +0.001374]). [Endpoints](tables/endpoints.csv) · [Fast paired summary](tables/paired_summary.csv) · [Online paired summary](tables/online_paired_summary.csv)

## Domain and task results

The six-cell tables show AUC / LogLoss and paired mean deltas in the same order. Positive AUC and negative LogLoss differences favor the candidate. Tasks t0 and t1 are click and long view.

| Cell | NAT Fast | Δ vs WD Fast | Δ vs A2 Fast | Δ vs A2 Online |
| --- | --- | --- | --- | --- |
| d0t0 | 0.683590 / 0.287393 | +0.001810 / -0.001148 | +0.007530 / -0.004280 | +0.007418 / -0.003646 |
| d0t1 | 0.696876 / 0.151551 | -0.011015 / +0.000151 | -0.011423 / -0.002095 | -0.008173 / -0.001401 |
| d1t0 | 0.703423 / 0.494696 | -0.001596 / -0.001885 | +0.002560 / -0.014412 | +0.003680 / -0.013726 |
| d1t1 | 0.731386 / 0.340543 | -0.001497 / +0.000373 | +0.002911 / -0.011101 | +0.004120 / -0.010547 |
| d2t0 | 0.682561 / 0.632343 | +0.004169 / -0.004995 | -0.001981 / -0.000011 | +0.000048 / -0.004925 |
| d2t1 | 0.688837 / 0.633494 | +0.008359 / -0.008531 | +0.004756 / -0.002446 | +0.005981 / -0.005459 |

| Cell | DB Fast | Δ vs WD Fast | Δ vs A2 Fast | Δ vs A2 Online | DB − NAT |
| --- | --- | --- | --- | --- | --- |
| d0t0 | 0.673270 / 0.290442 | -0.008510 / +0.001901 | -0.002790 / -0.001232 | -0.002902 / -0.000597 | -0.010320 / +0.003048 |
| d0t1 | 0.685864 / 0.152821 | -0.022028 / +0.001422 | -0.022435 / -0.000825 | -0.019186 / -0.000131 | -0.011012 / +0.001270 |
| d1t0 | 0.703879 / 0.495776 | -0.001141 / -0.000805 | +0.003015 / -0.013332 | +0.004135 / -0.012647 | +0.000455 / +0.001080 |
| d1t1 | 0.731244 / 0.340799 | -0.001639 / +0.000629 | +0.002768 / -0.010845 | +0.003977 / -0.010291 | -0.000143 / +0.000256 |
| d2t0 | 0.677412 / 0.635422 | -0.000980 / -0.001916 | -0.007130 / +0.003068 | -0.005101 / -0.001846 | -0.005149 / +0.003079 |
| d2t1 | 0.677213 / 0.641704 | -0.003265 / -0.000320 | -0.006869 / +0.005764 | -0.005644 / +0.002751 | -0.011625 / +0.008210 |

NAT raised d2t0 and d2t1 AUC by +0.004169 and +0.008359 over WD Fast, with 4/5 wins in each and intervals [−0.006202, +0.014540] and [−0.002255, +0.018973]. Against A2 Online, the d2t0 change was +0.000048, while d2t1 gained +0.005981 (5/5, [+0.002850, +0.009112]). The d0t1 ranking loss against A2 Online occurred in all five seeds even as LogLoss fell 0.001401 on average. Against WD Fast, d0t1 won in three seeds and its mean was driven downward by −0.024078 and −0.047075 in seeds 2025 and 2026. The two d1 cells declined by roughly 0.0015 AUC each versus WD Fast (1/5 wins each) and stayed above A2 Online (+0.003680 and +0.004120, both 4/5). NAT's changes versus WD Fast averaged +0.001461 AUC over click cells and −0.001384 over long-view cells, with 2/5 wins and intervals spanning zero for both tasks.

DB − NAT selected Fast AUC fell on both tasks, −0.005004 for click (1/5 wins, [−0.009301, −0.000708]) and −0.007593 for long view (0/5, [−0.014793, −0.000394]). The largest d2 decline was d2t1 (−0.011625, 0/5, [−0.022342, −0.000907]). DB had higher mean LogLoss in all six cells. Both candidates had lower Macro LogLoss than either A2 readout in all five seeds at their selected Fast endpoints, driven in part by the d1 losses in the table. [Fast paired seed results](tables/paired_seed.csv)

Domains d0, d1 and d2 correspond to original tabs 0, 1 and 4. The baseline columns use selected A2 Online.

| Cell | Train / Validation rows | Validation share | Validation positives (rate) | Baseline AUC | Baseline LogLoss |
| --- | --- | --- | --- | --- | --- |
| d0t0 | 172,782 / 2,692 | 1.07% | 245 (9.10%) | 0.676172 | 0.291039 |
| d0t1 | 172,782 / 2,692 | 1.07% | 101 (3.75%) | 0.705049 | 0.152952 |
| d1t0 | 1,743,898 / 246,232 | 98.19% | 51,644 (20.97%) | 0.699744 | 0.508422 |
| d1t1 | 1,743,898 / 246,232 | 98.19% | 27,460 (11.15%) | 0.727267 | 0.351090 |
| d2t0 | 89,452 / 1,843 | 0.73% | 1,063 (57.68%) | 0.682514 | 0.637268 |
| d2t1 | 89,452 / 1,843 | 0.73% | 829 (44.98%) | 0.682857 | 0.638953 |

## Training diagnostics

Training losses are row-weighted epoch means. Prediction discrepancy is the mean absolute difference between perturbed online and clean pre-update EMA probabilities within each domain, averaged across rows and both tasks. Values below average the five seeds. Each batch contained all three domains at the reported epochs and the observed field mask fraction was about 0.150 for both arms.

| Arm | Epoch | Supervised BCE | Consistency BCE | Total loss | d0 discrepancy | d1 discrepancy | d2 discrepancy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NAT | 2 | 0.529286 | 0.557364 | 0.668627 | 0.017971 | 0.054701 | 0.051364 |
| NAT | 5 | 0.508937 | 0.533169 | 1.042106 | 0.016339 | 0.057792 | 0.055152 |
| NAT | 10 | 0.497872 | 0.524027 | 1.021900 | 0.016867 | 0.063139 | 0.062190 |
| NAT | 50 | 0.485115 | 0.515704 | 1.000820 | 0.020112 | 0.068680 | 0.071759 |
| DB | 2 | 0.529433 | 0.498705 | 0.654109 | 0.016408 | 0.057628 | 0.040630 |
| DB | 5 | 0.509500 | 0.485235 | 0.994735 | 0.011135 | 0.063309 | 0.034725 |
| DB | 10 | 0.498389 | 0.479445 | 0.977834 | 0.010376 | 0.069189 | 0.036989 |
| DB | 50 | 0.484826 | 0.472494 | 0.957320 | 0.012130 | 0.077126 | 0.042493 |

Supervised BCE declined from about 0.529 at E2 to 0.485 at E50 in both arms. Total loss rose through E5 as the consistency coefficient reached 1.0, then fell. NAT and DB consistency BCE weight different populations. NAT weights sample-task elements equally, and DB weights the present domains equally within each batch. Their total losses inherit that difference. WD Train BCE also fell, from 0.529646 at E2 to 0.482662 at E50, with a slightly lower endpoint than either candidate even though NAT had lower E50 Validation Macro LogLoss than WD in all five seeds.

DB's discrepancy was lower than NAT's in d0 and d2 and higher in d1 in all 245 matched active seed-epoch pairs, which share five training seeds. In d2, DB tightened agreement sharply by E5 and stayed below NAT through E50 (0.042493 versus 0.071759). Over E2–E50, d2 Fast AUC rose from 0.648360 to 0.686293 for NAT and from 0.647258 to 0.676239 for DB. The d2 mean Validation LogLoss gap widened from +0.001322 at E2 to +0.005785 at E50 for DB − NAT, with +0.008287 in d2t1 alone at E50. Lower discrepancy in d0 also accompanied lower Fast AUC and higher LogLoss for DB at E2, E5, E10 and E50. In d1, DB's higher discrepancy accompanied a +0.001589 Fast AUC change and −0.000578 LogLoss change versus NAT at E10, followed by nearly equal AUC (+0.000166) and slightly higher LogLoss (+0.000399) at E50. These patterns show that closer training-view agreement and stronger held-out ranking or lower LogLoss can diverge. [Epoch metrics and diagnostics](tables/validation_epochs.csv)

## Evidence and interpretation

**STRONG** for the gate decision on this five-seed Validation benchmark and the Macro advantage of NAT over DB. The paired disadvantage for DB repeated at selected Fast, E50 Fast and selected Online. Its largest ranking losses were in d0 and d2. The nearly equal selected AUC in d1, which comprises 98.19% of Validation rows, kept Traffic AUC nearly equal.

**MEDIUM** for a NAT improvement in d2 relative to WD Fast and lower selected Macro LogLoss. Both d2 cells gained in four seeds, with wide AUC intervals, and Macro LogLoss fell in four seeds, with its interval below zero. The d0t1 shortfall versus A2 Online repeated across all seeds. The slight d1 ranking declines versus WD and the opposite d2 direction describe a trade-off in these comparisons. The d0t1 loss, the positive d1 comparisons against A2 Online and the wide small-domain intervals limit a general size-based interpretation.

**WEAK** for domain size as the primary cause or for attribution of NAT − WD effects to consistency alone. d2 was the smallest domain on both splits and had high label prevalence and low baseline AUC relative to d1. A2 Online's lowest AUC was d0t0, and d0t1 had higher baseline AUC than d2t1 despite only 101 Validation positives. Prevalence, baseline ranking difficulty and the number of Validation positives differ by task even within the same domain. The d0t1 seed spread is compatible with sampling uncertainty and training sensitivity. Equal domain weighting may alter how the shared model fits teacher targets across domains, and the discrepancy measures agreement with those targets, regardless of their accuracy. Checkpoint timing and the supervised BCE change also enter comparisons with the frozen references.

## Complete results

- Run coverage and gate decisions, execution and review. [Availability](tables/availability.json) · [Runner report](RUNNER_REPORT.md) · [Implementation review](REVIEW.md)
- Absolute results and domain context. [All Validation epochs](tables/validation_epochs.csv) · [Selected, E10 and E50 endpoints](tables/endpoints.csv) · [Domain attributes](tables/domain_attributes.csv) · [Trajectory costs](tables/trajectory_costs.csv)
- All stage, cell, domain, task and aggregate contrasts. [Fast paired seeds](tables/paired_seed.csv) · [Fast paired summary](tables/paired_summary.csv) · [Supplementary Online paired seeds](tables/online_paired_seed.csv) · [Supplementary Online paired summary](tables/online_paired_summary.csv)

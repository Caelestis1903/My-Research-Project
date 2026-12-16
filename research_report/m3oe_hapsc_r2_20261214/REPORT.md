# Delayed perturbation consistency and cosine learning-rate decay in M3oE

KuaiRand-Pure Validation · Round 2 `r004_5e842c` · 14 December 2026

Both candidates failed the five-seed gate against the published A2 Online readout. Delayed consistency at a constant learning rate (LATE) recovered early long-view AUC in `d0` relative to Round 1 NAT. Its selected Fast readout lost most of NAT’s gains in `d2` and gave back part of NAT’s log-loss improvement over WD. Adding cosine decay (COS) lowered selected Fast Macro AUC in four seeds and tied in the fifth, whose shared peak preceded treatment. At epoch 50 (E50), COS had lower Fast Macro AUC and higher Macro LogLoss in all five seeds.

## Methods and run integrity

The experiment ran `M3_HAPSC_LATE` (LATE) and `M3_HAPSC_LATE_COS` (COS) for 50 epochs each with seeds 2022–2026, FP32 `m3oe-fixed1-a1`, and Train/Validation batch sizes of 1,024/40,960. Both used coupled Adam with weight decay `1e-5`, dropout `0.30`, and EMA Fast with `rho=0.999`. Epochs 1–8 (E1–E8) followed the frozen WD supervised path with probability BCE and learning rate `0.001`. Starting at E9, training used fused logit BCE for supervision and for consistency with clean, detached EMA Fast predictions. FieldDrop independently masked the 33 non-domain sparse fields at `p=0.15`, rescaled survivors by `1/0.85`, and preserved the domain indicator and routing. The consistency weight rose linearly from `0.50/6` at E9 to `0.50` at E14, then held through E50. LATE kept learning rate `0.001`. COS used per-update cosine decay from `0.001` at update 15,681 to `0.0001` at update 98,000. The consistency-weight schedule, data order, and perturbation RNG keys matched across arms, isolating the learning-rate schedule in the COS minus LATE contrast. [Approved protocol](../../research_automation/runs/m3oe-pert-hist-20261214/rounds/r004_5e842c/prompt.md) · [Code-fidelity review](REVIEW.md)

All 10 trajectories passed the live E1 and E8 WD parity proofs and completed 50 epochs on their first attempt. Across the two arms and five seeds, all 80 E1–E8 epoch comparisons matched same-seed frozen WD. The two arms also had identical field-mask fractions for all 210 active seed–epoch pairs. Each trajectory used 98,000 updates and 100,306,600 natural Train row exposures, with 82,320 forwards and 84,257,544 row exposures for each active view. The reference set contains 15 frozen trajectories from WD (`S2_M3_WD`, M3oE fixed1), NAT (`M3_HAPSC_NAT`, Round 1 M3oE fixed1), and A2 (`A2_HG_SHADOW_EMA`, HyperGate). Baseline retrains, Test accesses, saved weights, and checkpoints were all zero. The run took 2h 38m 41s. [Runner report](RUNNER_REPORT.md) · [Trajectory costs](tables/trajectory_costs.csv) · [Availability and raw gate](tables/availability.json)

Online evaluates the trained model and Fast evaluates the EMA. Each arm, seed, and readout independently selects the earliest epoch with the highest unrounded Validation Macro AUC. Macro gives the six domain–task cells equal weight, Traffic weights cells by Validation count, and Pooled averages the two task AUCs computed across domains and pools LogLoss over all row–task pairs. Every reported outcome averages all five seeds. Paired deltas are candidate minus reference, matched by seed, with two-sided 95% paired t intervals (4 degrees of freedom). Wins use higher AUC or lower LogLoss and ties use exact equality. Cell intervals are individual. [Endpoints](tables/endpoints.csv) · [Fast paired summaries](tables/paired_summary.csv) · [Online paired summaries](tables/online_paired_summary.csv)

## Validation endpoints and gate

Selected epochs are listed in seed order 2022–2026. Fixed E10 and E50 comparisons use the same epoch in both arms. Each metric pair is AUC / LogLoss. [Endpoints and frozen reference values](tables/endpoints.csv)

| Arm | Readout | Epochs | Macro | Traffic | Pooled |
| --- | --- | --- | --- | --- | --- |
| LATE | Fast | Selected 35, 50, 43, 8, 40 | 0.697496 / 0.425198 | 0.715986 / 0.418026 | 0.721024 / 0.418026 |
| LATE | Fast | E10 | 0.691588 / 0.426212 | 0.711114 / 0.420242 | 0.716365 / 0.420242 |
| LATE | Fast | E50 | 0.695362 / 0.425284 | 0.718075 / 0.417099 | 0.723151 / 0.417099 |
| LATE | Online | Selected 39, 21, 42, 45, 43 | 0.695657 / 0.425465 | 0.714324 / 0.418282 | 0.719407 / 0.418282 |
| LATE | Online | E10 | 0.687816 / 0.428468 | 0.706923 / 0.421218 | 0.712322 / 0.421218 |
| LATE | Online | E50 | 0.691933 / 0.427311 | 0.714165 / 0.419894 | 0.719388 / 0.419894 |
| COS | Fast | Selected 24, 20, 24, 8, 36 | 0.695672 / 0.425806 | 0.714665 / 0.419192 | 0.719750 / 0.419192 |
| COS | Fast | E10 | 0.691144 / 0.426364 | 0.711255 / 0.420252 | 0.716517 / 0.420252 |
| COS | Fast | E50 | 0.687439 / 0.432665 | 0.715160 / 0.421518 | 0.720243 / 0.421518 |
| COS | Online | Selected 23, 32, 26, 11, 35 | 0.694507 / 0.426204 | 0.713085 / 0.419051 | 0.718152 / 0.419051 |
| COS | Online | E10 | 0.686376 / 0.428833 | 0.707120 / 0.421150 | 0.712551 / 0.421150 |
| COS | Online | E50 | 0.687247 / 0.432535 | 0.714825 / 0.421282 | 0.719943 / 0.421282 |

**Gate, STRONG.** Selected Fast must exceed selected A2 Online Macro AUC (`0.6956003222399485`) by at least `0.0030`, giving a floor of `0.6986003222399485`. All six mean cell AUC deltas must also be at least `−0.0010`. Both arms had five complete pairs and failed both parts. [Raw gate and failed cells](tables/availability.json)

| Arm | Candidate Macro AUC | Δ Macro AUC | Failed cells and Δ AUC | Result |
| --- | ---: | ---: | --- | --- |
| LATE | 0.697495954 | +0.001895631 | `d2t0` −0.007130038, `d2t1` −0.001438962 | Fail |
| COS | 0.695672414 | +0.000072092 | `d0t1` −0.002168206, `d2t0` −0.005125793, `d2t1` −0.001343317 | Fail |

### Selected Fast against the four references

Entries are paired mean Δ AUC / Δ LogLoss at each readout’s independently selected epoch. Task `t0` is click and `t1` is long view. [Fast paired summaries](tables/paired_summary.csv) · [Fast seed pairs](tables/paired_seed.csv)

| Candidate vs reference | Macro | d0t0 | d0t1 | d1t0 | d1t1 | d2t0 | d2t1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LATE vs WD Fast | −0.000245 / −0.000810 | +0.005925 / −0.001828 | −0.000359 / −0.000712 | −0.002474 / −0.000429 | −0.002492 / +0.000790 | −0.003009 / −0.000308 | +0.000940 / −0.002376 |
| LATE vs NAT Fast | −0.000283 / +0.001862 | +0.004116 / −0.000680 | +0.010656 / −0.000864 | −0.000878 / +0.001456 | −0.000995 / +0.000417 | −0.007178 / +0.004687 | −0.007420 / +0.006155 |
| LATE vs A2 Fast | +0.000442 / −0.003862 | +0.011646 / −0.004961 | −0.000767 / −0.002959 | +0.001682 / −0.012956 | +0.001916 / −0.010684 | −0.009159 / +0.004676 | −0.002664 / +0.003709 |
| LATE vs A2 Online | +0.001896 / −0.004756 | +0.011533 / −0.004326 | +0.002483 / −0.002265 | +0.002802 / −0.012271 | +0.003125 / −0.010130 | −0.007130 / −0.000238 | −0.001439 / +0.000696 |
| COS vs WD Fast | −0.002068 / −0.000203 | +0.000129 / −0.000435 | −0.005010 / −0.000393 | −0.003562 / +0.000886 | −0.003997 / +0.001836 | −0.001005 / −0.000882 | +0.001035 / −0.002229 |
| COS vs NAT Fast | −0.002107 / +0.002469 | −0.001681 / +0.000713 | +0.006005 / −0.000544 | −0.001965 / +0.002770 | −0.002501 / +0.001462 | −0.005173 / +0.004113 | −0.007324 / +0.006302 |
| COS vs A2 Fast | −0.001381 / −0.003255 | +0.005849 / −0.003567 | −0.005417 / −0.002639 | +0.000595 / −0.011642 | +0.000410 / −0.009639 | −0.007155 / +0.004102 | −0.002568 / +0.003856 |
| COS vs A2 Online | +0.000072 / −0.004148 | +0.005737 / −0.002933 | −0.002168 / −0.001945 | +0.001714 / −0.010956 | +0.001619 / −0.009085 | −0.005126 / −0.000812 | −0.001343 / +0.000842 |

## What LATE recovered and what it lost

**Early d0 long-view recovery, MEDIUM.** LATE Fast improved `d0t1` AUC over NAT Fast by `+0.004727` at E2, `+0.014822` at E5, `+0.017519` at E8, and `+0.015822` at E10. The last gain came mainly from seeds 2025 (`+0.022328`) and 2026 (`+0.056613`), with three of five seeds improving. At the independently selected peaks, the improvement was `+0.010656`, with four wins and a 95% CI of `[−0.013972, +0.035284]`. Against WD Fast, LATE was identical through E8, ahead by `+0.002183` at E10 with three wins, and behind by `−0.000359` at selection. For `d1t0` and `d1t1`, LATE’s E10 Fast gains over NAT were `+0.002544` and `+0.002841` (five wins each), while same-epoch WD led by `0.000577` and `0.000378` (five wins each). At selection, LATE’s `d1` AUC averaged `−0.002483` vs WD and lost in every seed. [Validation by epoch](tables/validation_epochs.csv) · [Fast paired summaries](tables/paired_summary.csv)

**Retention of NAT’s d2 gains and LogLoss, MEDIUM.** NAT Fast’s selected `d2t0` and `d2t1` AUC gains over WD Fast were `+0.004169` and `+0.008359`. LATE retained `+0.000940` on `d2t1` and dropped to `−0.003009` on `d2t0` vs WD. Against NAT, LATE’s selected `d2` AUC deltas were `−0.007178` and `−0.007420` with one and two wins, and both paired intervals cross zero. At E50 LATE still trailed NAT by `−0.004878` and `−0.007463` with one and zero wins. LATE’s selected Fast Macro LogLoss improved over WD by `0.000810` in four seeds, with an aggregate 95% CI of `[−0.003046, +0.001426]` for the delta. It was `0.001862` above NAT with two wins, and `0.001880` above NAT at E50 with zero wins. Both candidates improved selected Macro LogLoss against both A2 readouts in all five seeds. [Fast paired summaries](tables/paired_summary.csv)

**Early confirmation bias as a mechanism, WEAK.** LATE’s E2–E8 recovery follows exactly from running WD through that period. NAT activated the regularizer at E2 with weight `0.25` and reached `1.00` by E5, while LATE started at E9 with weight `0.083333` and reached `0.50` at E14. LATE also changed the perturbation RNG namespace and the epoch of the transition to logit BCE. The comparison estimates the combined effect of these changes. At E10 the absolute student–teacher prediction discrepancies in LATE were `0.021881`, `0.075425`, and `0.077312` in `d0`, `d1`, and `d2`. NAT’s were `0.016867`, `0.063139`, and `0.062190`, respectively. LATE improved early AUC over NAT with larger discrepancies in all three domains. This diagnostic measures prediction disagreement, so attribution to confirmation bias remains unresolved. [Validation by epoch](tables/validation_epochs.csv) · [Code-fidelity review](REVIEW.md)

## Incremental effect of cosine decay

The table gives mean COS minus LATE, paired 95% CI, and wins/ties/losses (`W/T/L`). The exact Fast tie in seed 2025 comes from both arms selecting E8, before cosine decay or consistency began. Selected Fast shows a directional Macro AUC decline with uncertainty in its mean (**MEDIUM**). Selected Online Macro AUC decreased in every seed and its interval excludes zero (**STRONG** for the tested runs). [Fast paired summaries](tables/paired_summary.csv) · [Online paired summaries](tables/online_paired_summary.csv)

| Metric | Selected Fast Δ [95% CI], W/T/L | Selected Online Δ [95% CI], W/T/L |
| --- | --- | --- |
| Macro AUC | −0.001824 [−0.004174, +0.000527], 0/1/4 | −0.001150 [−0.001766, −0.000534], 0/0/5 |
| Macro LogLoss | +0.000607 [−0.000350, +0.001564], 1/1/3 | +0.000739 [−0.001447, +0.002925], 1/0/4 |
| d0t0 AUC | −0.005797 [−0.014090, +0.002497], 0/1/4 | −0.000523 [−0.008128, +0.007082], 1/0/4 |
| d0t0 LogLoss | +0.001393 [−0.000629, +0.003415], 0/1/4 | −0.000232 [−0.002307, +0.001843], 2/0/3 |
| d0t1 AUC | −0.004651 [−0.011700, +0.002398], 1/1/3 | −0.000481 [−0.015077, +0.014114], 3/0/2 |
| d0t1 LogLoss | +0.000319 [−0.000679, +0.001318], 1/1/3 | −0.000416 [−0.002456, +0.001624], 3/0/2 |
| d1t0 AUC | −0.001088 [−0.002285, +0.000109], 0/1/4 | −0.001175 [−0.006244, +0.003893], 2/0/3 |
| d1t0 LogLoss | +0.001315 [+0.000016, +0.002613], 0/1/4 | +0.001232 [−0.006407, +0.008871], 1/0/4 |
| d1t1 AUC | −0.001506 [−0.002919, −0.000092], 0/1/4 | −0.001313 [−0.006732, +0.004106], 2/0/3 |
| d1t1 LogLoss | +0.001046 [−0.000063, +0.002155], 0/1/4 | +0.000316 [−0.007594, +0.008226], 3/0/2 |
| d2t0 AUC | +0.002004 [−0.001309, +0.005318], 3/1/1 | −0.003114 [−0.013630, +0.007402], 2/0/3 |
| d2t0 LogLoss | −0.000575 [−0.002978, +0.001829], 2/1/2 | +0.001942 [−0.003418, +0.007303], 3/0/2 |
| d2t1 AUC | +0.000096 [−0.002965, +0.003156], 3/1/1 | −0.000293 [−0.006832, +0.006246], 2/0/3 |
| d2t1 LogLoss | +0.000146 [−0.001362, +0.001655], 1/1/3 | +0.001594 [−0.002513, +0.005701], 2/0/3 |

Seed-level Macro deltas are Δ AUC / Δ LogLoss. [Fast seed pairs](tables/paired_seed.csv) · [Online seed pairs](tables/online_paired_seed.csv)

| Seed | Fast selected | Fast E10 | Fast E50 | Online selected | Online E10 | Online E50 |
| --- | --- | --- | --- | --- | --- | --- |
| 2022 | −0.002762 / +0.000525 | −0.001147 / +0.000403 | −0.010860 / +0.008200 | −0.001110 / +0.001971 | −0.001478 / +0.000421 | −0.008862 / +0.007425 |
| 2023 | −0.004682 / +0.000921 | −0.000524 / +0.000350 | −0.011688 / +0.007618 | −0.001608 / +0.000921 | −0.002567 / +0.000879 | −0.006051 / +0.005417 |
| 2024 | −0.000756 / −0.000162 | −0.001560 / +0.000082 | −0.006493 / +0.007449 | −0.000560 / +0.002200 | −0.003715 / +0.000531 | −0.000177 / +0.003130 |
| 2025 | 0 / 0 | +0.001037 / −0.000618 | −0.009404 / +0.008630 | −0.001689 / −0.002212 | −0.000530 / −0.000024 | −0.008309 / +0.006582 |
| 2026 | −0.000917 / +0.001752 | −0.000028 / +0.000546 | −0.001168 / +0.005011 | −0.000782 / +0.000817 | +0.001086 / +0.000018 | −0.000031 / +0.003570 |

| Fixed epoch | Readout | Δ Macro AUC [95% CI], W/T/L | Δ Macro LogLoss [95% CI], W/T/L |
| --- | --- | --- | --- |
| E10 | Fast | −0.000444 [−0.001703, +0.000814], 1/0/4 | +0.000153 [−0.000422, +0.000727], 1/0/4 |
| E10 | Online | −0.001441 [−0.003735, +0.000854], 1/0/4 | +0.000365 [−0.000103, +0.000832], 1/0/4 |
| E50 | Fast | −0.007923 [−0.013215, −0.002630], 0/0/5 | +0.007382 [+0.005636, +0.009128], 0/0/5 |
| E50 | Online | −0.004686 [−0.010042, +0.000670], 0/0/5 | +0.005225 [+0.002915, +0.007535], 0/0/5 |

**Late Fast deterioration, STRONG.** The Fast Macro AUC / LogLoss gap was small at E10 and widened from `−0.002520 / +0.002972` at E35 to `−0.007923 / +0.007382` at E50. Both tasks lost AUC at E50 in all five seeds (`−0.006814` click and `−0.009031` long view) and had higher LogLoss (`+0.007719` click and `+0.007044` long view). Averaging each domain’s two tasks, Fast AUC declined by `−0.012099`, `−0.002770`, and `−0.008899` for `d0`, `d1`, and `d2`. Fast Traffic and Pooled AUC also fell (`−0.002915` and `−0.002908`), each with five losses. Online at E50 gained `+0.000815` on `d1` AUC in all five seeds and `+0.000660` on Traffic AUC in four seeds, while both Macro metrics worsened in all five. The magnitude and direction of a domain effect depend on readout and training stage. [Validation by epoch](tables/validation_epochs.csv) · [Fast paired summaries](tables/paired_summary.csv) · [Online paired summaries](tables/online_paired_summary.csv)

COS lowered the shared training objective by E50 while increasing the absolute prediction discrepancy in every domain, with both patterns repeated in all five seeds. At equal consistency weight and field-mask fraction, E50 supervised loss was `0.465973` for COS vs `0.483798` for LATE, consistency loss `0.510163` vs `0.519116`, and total loss `0.721055` vs `0.743356`. The smaller objective therefore co-occurred with worse held-out Fast ranking and LogLoss. The diagnostics support a difference between training fit and validation performance. They leave the cause of that difference open. Total training losses across NAT and LATE use different weights. [Validation by epoch](tables/validation_epochs.csv)

| Epoch | COS epoch-end LR | LATE / COS total Train loss | LATE → COS mean absolute prediction discrepancy (d0, d1, d2) |
| --- | ---: | --- | --- |
| 10 | 0.000995 | 0.585669 / 0.585659 | 0.021881, 0.075425, 0.077312 → 0.021886, 0.075471, 0.077330 |
| 14 | 0.000955 | 0.756375 / 0.755918 | 0.020788, 0.071873, 0.073881 → 0.020883, 0.071782, 0.073863 |
| 25 | 0.000683 | 0.749007 / 0.744138 | 0.021883, 0.073663, 0.077411 → 0.022259, 0.074091, 0.078482 |
| 35 | 0.000355 | 0.745832 / 0.733258 | 0.022742, 0.074637, 0.079324 → 0.024390, 0.076942, 0.084889 |
| 50 | 0.000100 | 0.743356 / 0.721055 | 0.023448, 0.075638, 0.081090 → 0.027240, 0.081442, 0.093691 |

## Domain size, label prevalence, and baseline difficulty

Train and Validation share use the number of rows in each domain. Positive rates vary by task. The two right columns show selected baseline AUC / LogLoss on Validation. [Domain attributes](tables/domain_attributes.csv)

| Cell | Train rows (share) | Validation rows (share) | Positive rate Train / Validation | WD Fast | A2 Online |
| --- | --- | --- | --- | --- | --- |
| d0 click | 172,782 (8.61%) | 2,692 (1.07%) | 9.09% / 9.10% | 0.681780 / 0.288541 | 0.676172 / 0.291039 |
| d0 long view | 172,782 (8.61%) | 2,692 (1.07%) | 4.12% / 3.75% | 0.707891 / 0.151399 | 0.705049 / 0.152952 |
| d1 click | 1,743,898 (86.93%) | 246,232 (98.19%) | 37.78% / 20.97% | 0.705019 / 0.496580 | 0.699744 / 0.508422 |
| d1 long view | 1,743,898 (86.93%) | 246,232 (98.19%) | 25.61% / 11.15% | 0.732883 / 0.340170 | 0.727267 / 0.351090 |
| d2 click | 89,452 (4.46%) | 1,843 (0.73%) | 61.69% / 57.68% | 0.678392 / 0.637338 | 0.682514 / 0.637268 |
| d2 long view | 89,452 (4.46%) | 1,843 (0.73%) | 48.48% / 44.98% | 0.680478 / 0.642024 | 0.682857 / 0.638953 |

**Domain size as the main explanation, WEAK.** The smallest domain `d2` had low baseline AUC on both tasks and the highest baseline LogLoss, in a different label-prevalence regime from `d0` and `d1`. The other small domain `d0` had AUC comparable to `d2` for click, while its long-view AUC exceeded `d1` click AUC in both baselines. A2 Online also ranked `d0` click below both `d2` cells. These differences point to task, prevalence, and baseline model as competing explanations alongside domain size. The two small domains moved in opposite directions when switching from NAT to LATE at selection (`d0` Macro AUC `+0.007386`, `d2` `−0.007299`). LATE vs WD showed a selected `d0` mean gain (`+0.002783`, one win) alongside a `d1` mean decline (`−0.002483`, zero wins), and a `d2` mean decline (`−0.001034`, two wins). That pattern supports a local trade-off involving `d0` and `d1`. COS at E50 lowered Fast AUC in every domain, with larger mean declines in the two smaller domains. Together the patterns give weak evidence for a general small-domain gain / large-domain decline trade-off. The `d1` share of Validation explains why a domain-level effect there can dominate Traffic AUC while the equally weighted gate responds to `d0` and `d2`. [Domain attributes](tables/domain_attributes.csv) · [Fast paired summaries](tables/paired_summary.csv)

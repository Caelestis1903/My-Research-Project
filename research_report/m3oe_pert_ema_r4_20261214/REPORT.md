# Round 4 · KuaiRand-Pure perturbation training with independent Fast EMA

**Both arms failed the registered Validation gate.** Selected Fast Macro AUC was **0.6952991051** for field-dropout R-Drop (FRDrop) and **0.6953626143** for within-domain manifold mixup (HMIX), against the required **0.6986003222**. FRDrop missed the cell floor on `d0t1`. HMIX missed it on both `d2` tasks. Both arms reduced selected Macro LogLoss against A2 Online on all five seeds. [Gate record](tables/availability.json)

## Methods and execution

The two `m3oe-fixed1-a1` arms ran for 50 epochs on the frozen natural 80/10/10 KuaiRand-Pure split, using its Train and Validation partitions. Each arm used seeds **2022, 2023, 2024, 2025, 2026**, exactly matched the same-seed frozen WD initialization hashes, and matched all 250 same-seed WD epoch row-order hashes. Both used train/evaluation batches of 1,024/40,960, FP32 with AMP and TF32 disabled, dropout 0.30, and coupled Adam (LR 0.001, weight decay 1e−5, β = (0.9, 0.999), ε = 1e−8). The comparison reused 15 frozen trajectories from `S2_M3_WD` (WD), `A2_HG_SHADOW_EMA` (A2), and Round 1 `M3_HAPSC_NAT` (NAT).

- **FRDrop** (`M3_FRDROP_EMA`) averages the BCE-with-logits losses of two independently masked views and adds 0.50 times the symmetric Bernoulli KL, with gradients in both views. Each view drops 10% of the 33 non-domain fields in expectation, scales retained fields by 1/0.90, and uses an independent dropout stream.
- **HMIX** (`M3_HMIX_EMA`) adds 0.50 times a mixed-view BCE-with-logits loss to clean BCE. Each row pairs with a random within-domain permutation partner. A folded FP32 Beta(0.4, 0.4) coefficient mixes the embedding and both task labels. Both objectives preserve the domain embedding and routing.
- Each batch from E1 through E50 used one embedding lookup, two upper forwards, one backward pass, one Adam step and one inference-only Fast EMA update (ρ = 0.999), in that order. Each trajectory logged 100,306,600 training row exposures and 98,000 updates. The audit confirmed **zero teacher rows or forwards, zero EMA feedback, zero Test accesses and zero saved weight or checkpoint files**. [Approved design](../../research_automation/runs/m3oe-pert-hist-20261214/rounds/r006_5701e7/prompt.md) · [Training implementation](CODER_TRAINING.md) · [Code-fidelity review (PASS)](REVIEW.md) · [Receipt audit](runs/receipt_audit.json)

All ten trajectories finished on their first attempts, for 500 training epochs and 1,000 new Validation readouts. The dispatcher ran **02:05:54–04:00:16** on 2026-12-15 Asia/Shanghai, **1 h 54 min 22 s** including preflight. The first training launch was at **02:06:42**. Worker wall times were 5,021–5,071 s for FRDrop and 6,646–6,688 s for HMIX. GPU 0 ran FRDrop and GPU 1 ran HMIX, so those times reflect both objective and placement. The RTX 3090s passed arm-specific single-worker E1 calibration before sharing. Per-GPU launch admission used current memory and power below 85%, host RAM below 90%, and an 8,192 MiB session limit per card. Sampled session peaks were 4,940/4,950 MiB on GPUs 0/1, total card memory peaked at 23,404/8,186 MiB, and power peaked at 326.65/290.12 W. Host RAM peaked at 46.72%. The run logged zero OOMs, retries or runtime errors. [Runner report](RUNNER_REPORT.md) · [Trajectory costs](tables/trajectory_costs.csv) · [Dispatch telemetry](runs/dispatch.events.jsonl) · [Dispatcher implementation](CODER_OPERATIONS.md)

Online and Fast used native probability evaluation each epoch. **Selected** uses the earliest maximum Validation Macro AUC independently for each seed, arm and readout. Its LogLoss is measured at that AUC-selected epoch. E10 and E50 align both sides at the same epoch. Macro averages six domain-task cells equally. Traffic weights cells by Validation row count. Pooled AUC averages the two task AUCs computed across domains. All contrasts pair the same five seeds. Wins count higher AUC or lower LogLoss, and intervals use the paired sample SD and two-sided 95% Student t with four degrees of freedom. [Table definitions](CODER_TABLES.md) · [All Validation epochs](tables/validation_epochs.csv) · [Endpoints](tables/endpoints.csv)

## Q1 · Did the full EMA bonus and Online improvement materialize?

Both selected Online means fell below WD Online (FRDrop −0.0012892, HMIX −0.0003461). Their selected Fast − Online AUC bonuses of **+0.0023501** and **+0.0014705** exceeded the NAT mean (+0.0011737) and fell below both the expected +0.0030–+0.0035 range and WD (+0.0035024). Adding the Online deficit and the change in EMA bonus gives the selected Fast shortfall versus WD. For FRDrop, −0.0012892 plus −0.0011523 gives −0.0024416. For HMIX, −0.0003461 plus −0.0020319 gives −0.0023780. The sums use full-precision values. The objectives differ from WD and NAT, so the cross-arm differences combine objective effects and any effect of removing feedback.

The paired EMA AUC gains were larger at fixed epochs and positive on all five seeds for both arms at E10 and E50. FRDrop approached the WD bonus at E50, with both its Online and Fast AUC still below WD. HMIX improved E10 Online AUC over WD by +0.0009399 while E10 Fast remained slightly below WD. E50 Online AUC fell below WD for both arms. Fast lowered mean LogLoss at E10 and E50 for both, while selected Fast raised it for FRDrop and lowered it for HMIX. [Fast − Online by seed](tables/ema_bonus_seed.csv) · [Fast − Online paired statistics](tables/ema_bonus_summary.csv)

Each entry gives **Macro AUC / Macro LogLoss**, as five-seed means or paired deltas.

| Arm | Stage | Fast | Online | Fast − Online |
| --- | --- | ---: | ---: | ---: |
| FRDrop | Selected | 0.6952991 / 0.4250224 | 0.6929490 / 0.4245373 | +0.0023501 / +0.0004851 |
| FRDrop | E10 | 0.6863457 / 0.4284345 | 0.6825378 / 0.4307007 | +0.0038080 / −0.0022662 |
| FRDrop | E50 | 0.6923155 / 0.4251713 | 0.6863475 / 0.4277710 | +0.0059680 / −0.0025998 |
| HMIX | Selected | 0.6953626 / 0.4256977 | 0.6938921 / 0.4265950 | +0.0014705 / −0.0008974 |
| HMIX | E10 | 0.6905494 / 0.4263043 | 0.6871415 / 0.4286452 | +0.0034079 / −0.0023408 |
| HMIX | E50 | 0.6914442 / 0.4265766 | 0.6868611 / 0.4280181 | +0.0045831 / −0.0014415 |
| WD | Selected | 0.6977407 / 0.4260088 | 0.6942383 / 0.4270937 | +0.0035024 / −0.0010849 |
| WD | E10 | 0.6907755 / 0.4263693 | 0.6862016 / 0.4288003 | +0.0045739 / −0.0024310 |
| WD | E50 | 0.6943084 / 0.4274372 | 0.6882358 / 0.4299419 | +0.0060726 / −0.0025047 |
| A2 | Selected | 0.6970536 / 0.4290610 | 0.6956003 / 0.4299541 | +0.0014532 / −0.0008931 |
| A2 | E10 | 0.6885109 / 0.4299395 | 0.6861738 / 0.4304474 | +0.0023370 / −0.0005079 |
| A2 | E50 | 0.6899158 / 0.4321711 | 0.6878802 / 0.4347621 | +0.0020356 / −0.0025910 |
| NAT | Selected | 0.6977790 / 0.4233366 | 0.6966052 / 0.4236074 | +0.0011737 / −0.0002708 |
| NAT | E10 | 0.6865428 / 0.4270899 | 0.6864090 / 0.4280427 | +0.0001338 / −0.0009528 |
| NAT | E50 | 0.6963101 / 0.4234041 | 0.6938057 / 0.4249656 | +0.0025044 / −0.0015615 |

### Selected candidate versus frozen reference

Each entry is a candidate-minus-reference paired mean with strict wins in parentheses, out of five. Both readouts lost AUC on average versus all four frozen gate and comparison choices, while both improved LogLoss versus published A2 Online across all seeds. NAT Fast retained lower mean LogLoss than all four candidate readouts. [Fast seed pairs](tables/paired_seed.csv) · [Fast paired statistics](tables/paired_summary.csv) · [Online seed pairs](tables/online_paired_seed.csv) · [Online paired statistics](tables/online_paired_summary.csv)

| Candidate readout | Reference | FRDrop AUC | FRDrop LogLoss | HMIX AUC | HMIX LogLoss |
| --- | --- | ---: | ---: | ---: | ---: |
| Fast | WD Fast | −0.0024416 (1) | −0.0009865 (4) | −0.0023780 (2) | −0.0003112 (3) |
| Fast | A2 Fast | −0.0017545 (1) | −0.0040386 (5) | −0.0016909 (3) | −0.0033633 (4) |
| Fast | A2 Online | −0.0003012 (1) | −0.0049317 (5) | −0.0002377 (3) | −0.0042564 (5) |
| Fast | NAT Fast | −0.0024799 (1) | +0.0016857 (1) | −0.0024163 (1) | +0.0023610 (0) |
| Online | WD Fast | −0.0047916 (0) | −0.0014716 (4) | −0.0038485 (2) | +0.0005862 (2) |
| Online | A2 Fast | −0.0041045 (1) | −0.0045237 (5) | −0.0031614 (1) | −0.0024659 (4) |
| Online | A2 Online | −0.0026513 (1) | −0.0054168 (5) | −0.0017082 (3) | −0.0033591 (5) |
| Online | NAT Fast | −0.0048299 (1) | +0.0012007 (1) | −0.0038868 (0) | +0.0032584 (0) |
| Online | WD Online | −0.0012892 (2) | −0.0025564 (5) | −0.0003461 (3) | −0.0004987 (3) |

### Selected estimates for the primary questions

| Metric and contrast | Arm | Mean | Sample SD | 95% t interval | Wins |
| --- | --- | ---: | ---: | ---: | ---: |
| AUC, Fast − Online | FRDrop | +0.0023501 | 0.0008477 | [+0.0012975, +0.0034027] | 5 |
| AUC, Fast − Online | HMIX | +0.0014705 | 0.0017073 | [−0.0006494, +0.0035903] | 4 |
| AUC, Online − WD Online | FRDrop | −0.0012892 | 0.0037754 | [−0.0059770, +0.0033986] | 2 |
| AUC, Online − WD Online | HMIX | −0.0003461 | 0.0072364 | [−0.0093313, +0.0086390] | 3 |
| AUC, Fast − A2 Online | FRDrop | −0.0003012 | 0.0052270 | [−0.0067914, +0.0061890] | 1 |
| AUC, Fast − A2 Online | HMIX | −0.0002377 | 0.0040921 | [−0.0053188, +0.0048434] | 3 |
| LogLoss, Fast − A2 Online | FRDrop | −0.0049317 | 0.0018317 | [−0.0072061, −0.0026573] | 5 |
| LogLoss, Fast − A2 Online | HMIX | −0.0042564 | 0.0035223 | [−0.0086300, +0.0001171] | 5 |

Selected per-seed Macro deltas show why the gate and head-to-head results use all five pairs. Gate columns are AUC / LogLoss and bonus columns are AUC.

| Seed | FRDrop Fast − A2 Online | HMIX Fast − A2 Online | FRDrop Fast − Online | HMIX Fast − Online | HMIX Fast − FRDrop Fast AUC / LogLoss |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2022 | −0.0000277 / −0.0063821 | −0.0052269 / −0.0010512 | +0.0033028 | +0.0028574 | −0.0051992 / +0.0053309 |
| 2023 | −0.0013820 / −0.0027079 | +0.0011482 / −0.0041845 | +0.0030751 | −0.0009132 | +0.0025302 / −0.0014765 |
| 2024 | −0.0069474 / −0.0040716 | −0.0039049 / −0.0023444 | +0.0012560 | +0.0002348 | +0.0030425 / +0.0017272 |
| 2025 | −0.0008227 / −0.0072145 | +0.0037794 / −0.0101848 | +0.0018659 | +0.0024544 | +0.0046020 / −0.0029703 |
| 2026 | +0.0076737 / −0.0042826 | +0.0030157 / −0.0035173 | +0.0022507 | +0.0027190 | −0.0046580 / +0.0007653 |

## Q2 · Did either arm improve both d2 tasks and clear the gate?

The registered comparison requires selected Fast to beat selected A2 Online by at least +0.0030 Macro AUC with every cell delta at least −0.0010. FRDrop improved both d2 means and kept both d1 cells above the floor, while losing 0.0067725 on d0 long view. HMIX improved the four d0/d1 means and lost AUC on both d2 tasks. Against WD Fast, FRDrop gained on both d2 cells and lost AUC on d0 long view and both d1 cells. Its d2 domain mean rose +0.0053973 in 5/5 pairs and its d1 mean fell −0.0056074 in 5/5. HMIX fell below WD Fast on all six selected cell means.

| Selected Fast AUC delta | d0 click | d0 long view | d1 click | d1 long view | d2 click | d2 long view |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FRDrop − A2 Online | +0.0009933 | **−0.0067725** | −0.0004261 | +0.0001035 | +0.0006374 | +0.0036571 |
| HMIX − A2 Online | +0.0020418 | +0.0012847 | +0.0039373 | +0.0032592 | **−0.0081225** | **−0.0038268** |
| FRDrop − WD Fast | −0.0046147 | −0.0096144 | −0.0057018 | −0.0055129 | +0.0047587 | +0.0060359 |
| HMIX − WD Fast | −0.0035662 | −0.0015572 | −0.0013384 | −0.0023572 | −0.0040013 | −0.0014480 |

At E50, the frozen A2 Online AUC was 0.6878802 versus 0.6956003 at its selected epochs. FRDrop and HMIX Fast exceeded A2 Online at E50 by +0.0044352 and +0.0035639, respectively, with all six E50 cell means above the −0.0010 floor for both arms. Both also trailed WD Fast at E50. The fixed-epoch result shows better late AUC retention relative to A2 Online, while the independently selected result determines the gate. Macro LogLoss provides a separate result. Both arms lowered it in 5/5 selected Fast comparisons versus A2 Online, with HMIX recording mean LogLoss increases on both d2 cells. FRDrop lowered d2 cell LogLoss on both tasks versus WD Fast in 5/5 seeds, alongside higher d1 loss in 5/5 on both tasks. [Full cell, domain and task AUC and LogLoss](tables/paired_summary.csv)

## Q3 · Where did HMIX and FRDrop differ?

HMIX led both d1 tasks on both readouts in **5/5 pairs at every stage**, yielding higher Traffic and Pooled AUC in 5/5 across all six comparisons. Its higher E10 Macro AUC and lower E10 Macro LogLoss narrowed or reversed at selected and E50. Selected Fast Macro AUC differed by only +0.0000635 (3/5), and HMIX had higher mean Macro LogLoss by +0.0006753 (2/5 wins). FRDrop led both d2 cells on selected Fast in 4/5 pairs per task, with wide intervals, and on selected Online in 5/5 click and 4/5 long view. The E10 Online d2 long-view mean favored HMIX. All estimates below are HMIX minus FRDrop. Parentheses give strict wins out of five.

| Readout, stage | Macro AUC | Macro LogLoss | Traffic AUC | Pooled AUC |
| --- | ---: | ---: | ---: | ---: |
| Fast, selected | +0.0000635 (3) | +0.0006753 (2) | +0.0036808 (5) | +0.0034904 (5) |
| Fast, E10 | +0.0042036 (4) | −0.0021302 (4) | +0.0068675 (5) | +0.0065905 (5) |
| Fast, E50 | −0.0008713 (2) | +0.0014053 (1) | +0.0035618 (5) | +0.0033785 (5) |
| Online, selected | +0.0009431 (3) | +0.0020577 (2) | +0.0049740 (5) | +0.0046689 (5) |
| Online, E10 | +0.0046037 (4) | −0.0020555 (4) | +0.0070725 (5) | +0.0067518 (5) |
| Online, E50 | +0.0005136 (3) | +0.0002471 (2) | +0.0040204 (5) | +0.0038360 (5) |

| Readout, stage | d0 click AUC | d0 long-view AUC | d1 click AUC | d1 long-view AUC | d2 click AUC | d2 long-view AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast, selected | +0.0010485 (2) | +0.0080572 (3) | +0.0043634 (5) | +0.0031558 (5) | −0.0087599 (1) | −0.0074839 (1) |
| Fast, E10 | +0.0041023 (3) | +0.0105460 (4) | +0.0070939 (5) | +0.0067585 (5) | −0.0031937 (2) | −0.0000854 (2) |
| Fast, E50 | −0.0027014 (2) | −0.0017884 (2) | +0.0040569 (5) | +0.0033075 (5) | −0.0035854 (1) | −0.0045170 (1) |
| Online, selected | +0.0007798 (2) | +0.0058420 (3) | +0.0055701 (5) | +0.0045718 (5) | −0.0062498 (0) | −0.0048553 (1) |
| Online, E10 | +0.0045283 (2) | +0.0095341 (4) | +0.0073824 (5) | +0.0068747 (5) | −0.0015341 (3) | +0.0008369 (3) |
| Online, E50 | −0.0017583 (2) | +0.0003218 (3) | +0.0044332 (5) | +0.0037992 (5) | −0.0021776 (2) | −0.0015366 (1) |

Selected Fast sample SD and 95% t intervals were 0.0046246 [−0.0056786, +0.0058057] for Macro AUC, 0.0031902 [−0.0032859, +0.0046365] for Macro LogLoss, 0.0006670 [+0.0028525, +0.0045090] for Traffic AUC and 0.0007072 [+0.0026123, +0.0043685] for Pooled AUC. At E10, Fast Macro AUC and Macro LogLoss intervals were [+0.0000679, +0.0083393] and [−0.0042129, −0.0000474]. Both E10 Online intervals spanned zero. At selected Fast, HMIX lowered LogLoss by 0.0042681 and 0.0044730 on d1 click and long view in 5/5 pairs, and raised it by 0.0071941 and 0.0071211 on d2. Across domains, selected Fast HMIX led long-view Macro AUC (+0.0012430) while FRDrop led click (+0.0011160). At E10, HMIX led both task macros on both readouts. At E50, FRDrop led both on Fast and HMIX led both on Online. [Fast AUC and LogLoss estimates and intervals](tables/paired_summary.csv) · [Online AUC and LogLoss estimates and intervals](tables/online_paired_summary.csv)

## Domain support, diagnostics and evidence

Click is t0 and long view is t1. Both tasks have the same row support within a domain. Each rate or AUC pair is click / long view. The reference AUCs measure empirical difficulty at the selected endpoints.

| Domain (original tab) | Train rows per task | Validation rows per task (traffic) | Train positive rates | Validation positive rates | WD Fast AUC | A2 Online AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| d0 (0) | 172,782 | 2,692 (1.074%) | 9.089% / 4.121% | 9.101% / 3.752% | 0.681780 / 0.707891 | 0.676172 / 0.705049 |
| d1 (1) | 1,743,898 | 246,232 (98.192%) | 37.783% / 25.608% | 20.974% / 11.152% | 0.705019 / 0.732883 | 0.699744 / 0.727267 |
| d2 (4) | 89,452 | 1,843 (0.735%) | 61.687% / 48.481% | 57.678% / 44.981% | 0.678392 / 0.680478 | 0.682514 / 0.682857 |

The near-98% share of d1 explains why its two gains dominate Traffic AUC. A2 Online ranks d0 click below both d2 cells, and d0 long view ranks above both d2 cells under both references. The smallest domain also has the highest positive rates. Different label priors, baseline rankings, tasks and training stages accompany domain size, and FRDrop's drop on d0 long view shows divergent outcomes across the two small domains. [Domain and task support, priors and frozen metrics](tables/domain_attributes.csv)

FRDrop's observed masks averaged about 10% in both views at E1, E10 and E50. Mean absolute view disagreement from E1 to E50 changed from 0.0229 to 0.0158 on d0, 0.0425 to 0.0579 on d1 and 0.0342 to 0.0598 on d2. The auxiliary KL increased from 0.00874 to 0.01613 as the primary BCE fell from 0.54865 to 0.50509. HMIX averaged a 0.8397–0.8398 folded coefficient and about 0.294% self-pairs at E1, E10 and E50, with every original row participating each epoch. Its clean and mixed BCE fell from 0.54437/0.55570 to 0.48091/0.51615. Training totals weight different auxiliary terms. Native Validation LogLoss supplies the common loss comparison. [Epoch diagnostics](tables/validation_epochs.csv)

- **STRONG** for the registered gate failure on these five seeds and the repeatable HMIX d1, Traffic and Pooled AUC advantage over FRDrop. The d1 advantage spans both tasks, both readouts and all three stages.
- **MEDIUM** for the d2–d1 trade-off of selected FRDrop versus WD and the d2 advantage versus HMIX. The paired signs recur, with wide d2 intervals. The selected Macro LogLoss benefit versus A2 Online occurred in 5/5 pairs for each arm, with the Fast interval excluding zero for FRDrop and crossing zero for HMIX.
- **WEAK** for a selected Macro AUC winner between the new arms, for domain size as the main driver, and for a causal interpretation of EMA feedback removal. Selected Macro differences vary by seed, the d0 and d2 patterns differ, and the new objectives change the training signal along with the feedback path.

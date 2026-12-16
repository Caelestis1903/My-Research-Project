# KuaiRand-Pure M3oE Round 3

**Neither AdamW arm cleared the five-seed Validation gate.** Selected Fast macro AUC was 0.6898446044 for the clean EMA arm and 0.6912543707 for HA-PSC, against 0.6956003222 for A2 Online and 0.6977407 for WD Fast. STAR tensor magnitudes persisted through E50. HA-PSC reduced the late rise in Validation LogLoss in all five seeds, with mixed selected Fast AUC gains. [Approved experiment](../../research_automation/runs/m3oe-pert-hist-20261214/rounds/r005_bd7b8f/prompt.md) · [Gate and completion audit](tables/availability.json)

## Design and verification

The two arms, `M3_ADAMW_EMA` and `M3_ADAMW_HAPSC`, each completed 50 epochs at seeds 2022–2026 on the frozen natural KuaiRand-Pure 80/10/10 split. Both used `m3oe-fixed1-a1`, FP32 with AMP and TF32 disabled, Train and Validation batch sizes of 1,024 and 40,960, dropout 0.30, fused supervised BCE with logits, and AdamW with constant LR 0.001, betas (0.9, 0.999) and ε = 1e-8. Decay was 0.01 for tensors with at least two dimensions and 0.0 for the rest. Each batch had one backward pass, optimizer step and Fast EMA update with ρ = 0.999. [Training implementation](CODER_TRAINING.md)

EMA used the clean objective for all epochs. HA-PSC used the same objective through E2, then added natural sample-mean consistency BCE against a clean pre-update Fast EMA teacher in evaluation mode with detached targets. The perturbed student shared the clean embedding lookup and applied FieldDrop at 0.15 across 33 non-domain fields, with retained values scaled by 1/0.85 and separate deterministic mask and dropout streams. The consistency weight rose from 0.125 at E3 to 0.75 at E8 in 0.125 increments and held through E50. Both arms reused the same seed-specific natural row orders. [Training implementation](CODER_TRAINING.md)

**STRONG — exact pairing and source verification.** The distinct implementation reviewer returned PASS after the coder corrected a minor debug assertion that confused the schema label with the numeric domain embedding key. The training code already included the domain table in its mean. The reviewed and executed 45-file source SHA-256 was `93bc77938d426fac5394ad67d73a5369b07eff59b92ae445ebec053a1d50af4e`. All ten initializations matched same-seed frozen WD hashes. All 500 epoch order hashes matched the 250 frozen WD seed-by-epoch hashes. All ten E1/E2 seed-epoch pairs matched exactly across both readouts, including model hashes, Train losses, Validation metrics and cell counts. WD and A2 reused the frozen receipt with SHA-256 `bee2aed49b4f16bc46ce4fe45b85228d9ffb7a6cb5298ef975489a6d986b2046`. The five R1 NAT trajectories were also authenticated. [Code review](REVIEW.md) · [Availability and parity](tables/availability.json)

## Validation results

Selected refers to each seed and readout's highest full-precision Validation macro AUC, with earliest-epoch ties. Macro metrics average the six domain-task cells equally. WD denotes `S2_M3_WD`, A2 denotes `A2_HG_SHADOW_EMA`, and NAT denotes R1 `M3_HAPSC_NAT`. Selected macro AUC / LogLoss for WD Fast, A2 Fast, A2 Online and NAT Fast were 0.697741 / 0.426009, 0.697054 / 0.429061, 0.695600 / 0.429954 and 0.697779 / 0.423337. The endpoint export includes all stage-specific absolute values. [Validation endpoints](tables/endpoints.csv)

| Candidate readout | Arm | Selected AUC / LogLoss | E10 AUC / LogLoss | E50 AUC / LogLoss |
| --- | --- | ---: | ---: | ---: |
| Fast | EMA | 0.689845 / 0.428568 | 0.688190 / 0.427969 | 0.667410 / 0.474960 |
| Fast | HA-PSC | 0.691254 / 0.426726 | 0.689197 / 0.426948 | 0.675134 / 0.452570 |
| Online | EMA | 0.686877 / 0.431087 | 0.684423 / 0.429830 | 0.664415 / 0.475245 |
| Online | HA-PSC | 0.690050 / 0.429140 | 0.687391 / 0.428471 | 0.674799 / 0.451457 |

The tables give five-seed mean paired differences, candidate minus reference. Each entry is ΔAUC / ΔLogLoss. Higher AUC and lower LogLoss are favorable.

### Fast EMA readout

| Candidate | Reference | Selected | E10 | E50 |
| --- | --- | ---: | ---: | ---: |
| EMA | WD Fast | −0.007896 / +0.002559 | −0.002586 / +0.001600 | −0.026898 / +0.047522 |
| EMA | A2 Fast | −0.007209 / −0.000493 | −0.000321 / −0.001971 | −0.022506 / +0.042789 |
| EMA | A2 Online | −0.005756 / −0.001386 | +0.002016 / −0.002479 | −0.020470 / +0.040198 |
| EMA | NAT Fast | −0.007934 / +0.005231 | +0.001647 / +0.000879 | −0.028900 / +0.051555 |
| HA-PSC | WD Fast | −0.006486 / +0.000717 | −0.001579 / +0.000579 | −0.019174 / +0.025133 |
| HA-PSC | A2 Fast | −0.005799 / −0.002335 | +0.000686 / −0.002991 | −0.014782 / +0.020399 |
| HA-PSC | A2 Online | −0.004346 / −0.003228 | +0.003023 / −0.003499 | −0.012746 / +0.017808 |
| HA-PSC | NAT Fast | −0.006525 / +0.003389 | +0.002654 / −0.000141 | −0.021176 / +0.029166 |
| HA-PSC | EMA Fast | +0.001410 / −0.001842 | +0.001007 / −0.001020 | +0.007724 / −0.022390 |

[Fast paired summary and intervals](tables/paired_summary.csv) · [Fast seed pairs](tables/paired_seed.csv)

### Supplementary Online readout

| Candidate | Reference | Selected | E10 | E50 |
| --- | --- | ---: | ---: | ---: |
| EMA | WD Fast | −0.010864 / +0.005078 | −0.006352 / +0.003460 | −0.029894 / +0.047808 |
| EMA | A2 Fast | −0.010177 / +0.002026 | −0.004087 / −0.000110 | −0.025501 / +0.043074 |
| EMA | A2 Online | −0.008723 / +0.001133 | −0.001750 / −0.000618 | −0.023466 / +0.040483 |
| EMA | NAT Fast | −0.010902 / +0.007751 | −0.002119 / +0.002740 | −0.031895 / +0.051841 |
| HA-PSC | WD Fast | −0.007691 / +0.003132 | −0.003384 / +0.002102 | −0.019509 / +0.024020 |
| HA-PSC | A2 Fast | −0.007004 / +0.000080 | −0.001120 / −0.001468 | −0.015117 / +0.019286 |
| HA-PSC | A2 Online | −0.005551 / −0.000814 | +0.001217 / −0.001976 | −0.013081 / +0.016695 |
| HA-PSC | NAT Fast | −0.007729 / +0.005804 | +0.000848 / +0.001381 | −0.021511 / +0.028053 |
| HA-PSC | EMA Online | +0.003173 / −0.001947 | +0.002968 / −0.001358 | +0.010384 / −0.023788 |

[Online paired summary and intervals](tables/online_paired_summary.csv) · [Online seed pairs](tables/online_paired_seed.csv)

**STRONG — both arms failed the gate and fell below the coupled-Adam ceiling.** The gate required selected Fast AUC ≥ 0.6986003222 and all six mean cell deltas ≥ −0.0010 versus selected A2 Online. EMA missed the AUC threshold by 0.008756 and had six cells below the floor. HA-PSC missed by 0.007346 and had five below it. Only `d1t0` cleared the cell floor for HA-PSC at −0.000845. Relative to selected WD Fast, clean EMA lost on macro AUC and d2 macro AUC in all five seeds. HA-PSC trailed WD Fast on mean AUC in all six cells. Its selected LogLoss was lower than both A2 readouts, with five wins against each, and higher than NAT Fast in every seed. The +0.003023 AUC at E10 compares with **A2 Online at E10** (0.686174). The gate uses both readouts' selected epochs. [Gate and completion audit](tables/availability.json) · [Fast paired summary](tables/paired_summary.csv)

**WEAK — selected Fast macro AUC gain from HA-PSC.** The matched component delta was +0.0014097663 in AUC (2/5 wins, paired 95% t interval [−0.0027682475, +0.0055877801]) and −0.0018418254 in LogLoss (4/5 wins, [−0.0040604841, +0.0003768333]). AUC improved in seeds 2023 and 2024, and LogLoss rose only in seed 2026. Selected Online AUC and LogLoss improved in 4/5 and 3/5 seeds, respectively, with both intervals spanning zero. WD comparisons jointly change the optimizer, decay and supervised BCE kernel. The HA-PSC–EMA comparison holds those settings fixed and estimates the combined FieldDrop and teacher intervention. [Fast paired seed data](tables/paired_seed.csv) · [Online paired summary](tables/online_paired_summary.csv)

| Cell | Selected Fast ΔAUC vs A2 Online, EMA | Selected Fast ΔAUC vs A2 Online, HA-PSC | HA-PSC − EMA selected Fast ΔAUC (wins/5) | HA-PSC − EMA selected Fast ΔLogLoss (wins/5) |
| --- | ---: | ---: | ---: | ---: |
| d0t0 | −0.001787 | −0.004721 | −0.002934 (3) | +0.000042 (3) |
| d0t1 | −0.013026 | −0.010196 | +0.002830 (3) | −0.000259 (3) |
| d1t0 | −0.001434 | −0.000845 | +0.000590 (2) | −0.001805 (5) |
| d1t1 | −0.002685 | −0.001658 | +0.001028 (2) | −0.000428 (4) |
| d2t0 | −0.008747 | −0.005705 | +0.003042 (4) | −0.004096 (3) |
| d2t1 | −0.006855 | −0.002952 | +0.003903 (4) | −0.004504 (4) |

## Training stage and parameter diagnostics

**STRONG — both arms overfit from E10 to E50, and HA-PSC moderated the late LogLoss increase.** Mean supervised Train BCE fell from 0.492018 to 0.451735 for EMA and from 0.491486 to 0.454157 for HA-PSC. In every seed, Train BCE fell, and Validation AUC fell and LogLoss rose on both readouts. Fast AUC fell by 0.020780 and 0.014063 for EMA and HA-PSC, respectively, and LogLoss rose by 0.046991 and 0.025622. The LogLoss rise was smaller with HA-PSC in all five seed pairs on both readouts. Matched Fast LogLoss favored HA-PSC in all five seeds at E10 (Δ −0.001020, 95% interval [−0.001336, −0.000705]) and E50 (Δ −0.022390, [−0.033584, −0.011196]). At E50 the Fast AUC gain was +0.007724 (4/5, [−0.002225, +0.017673]). WD Fast and NAT Fast gained AUC over this same epoch interval. [Validation epochs](tables/validation_epochs.csv) · [Fast paired summary](tables/paired_summary.csv)

Mean HA-PSC consistency BCE fell from 0.544711 at E3 to 0.520147 at E10 and 0.501947 at E50. Total Train loss rose from 0.587856 at E3 to 0.889377 at E8 as λ increased, then fell to 0.830617 at E50. From E10 to E50, the mean absolute difference between perturbed student and clean teacher probabilities rose from 0.020943 to 0.040620 on d0, 0.065487 to 0.083225 on d1 and 0.067532 to 0.118694 on d2. All five seeds showed the rise on each domain as consistency BCE fell. The field mask fraction stayed near 0.15 and active batches averaged 2.999996 domains. The objective averages over samples and tasks, so it tracks a different quantity from per-domain probability disagreement. [Validation epochs](tables/validation_epochs.csv)

**STRONG — STAR magnitudes persisted at the tensor level.** Prior 200-step measurements with coupled Adam WD put the shared and three slot tensor means near 4 × 10⁻⁶. In both Round 3 arms, every STAR tensor mean exceeded 0.04117 throughout. The table minimum is over 250 Online end-of-epoch observations per arm. Other columns are five-seed means, with the selected column using each seed's Fast-selected epoch. The embedding statistic pools all embedding scalars, including the domain table. Functional reliance, individual STAR activity and rare-ID retention remain unmeasured by these aggregate diagnostics. [Prior measurement](../../research_automation/runs/m3oe-pert-hist-20261214/rounds/r005_bd7b8f/prompt.md) · [Validation epochs](tables/validation_epochs.csv) · [Validation endpoints](tables/endpoints.csv)

| Online mean absolute weight | Arm | Minimum | E1 mean | E2 mean | Selected mean | E10 mean | E50 mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared STAR | EMA | 0.04892 | 0.05000 | 0.05468 | 0.08223 | 0.08188 | 0.11188 |
| Shared STAR | HA-PSC | 0.04892 | 0.05000 | 0.05468 | 0.08301 | 0.07970 | 0.10732 |
| STAR slot d0 | EMA | 0.05200 | 0.05368 | 0.06000 | 0.08115 | 0.08074 | 0.11327 |
| STAR slot d0 | HA-PSC | 0.05200 | 0.05368 | 0.06000 | 0.07992 | 0.07784 | 0.10836 |
| STAR slot d1 | EMA | 0.04118 | 0.04150 | 0.04357 | 0.06790 | 0.06683 | 0.10349 |
| STAR slot d1 | HA-PSC | 0.04118 | 0.04150 | 0.04357 | 0.06850 | 0.06482 | 0.09838 |
| STAR slot d2 | EMA | 0.05054 | 0.05163 | 0.05581 | 0.07582 | 0.07494 | 0.11337 |
| STAR slot d2 | HA-PSC | 0.05054 | 0.05163 | 0.05581 | 0.07505 | 0.07223 | 0.10781 |
| All embeddings | EMA | 0.04598 | 0.04626 | 0.06379 | 0.13145 | 0.12867 | 0.21823 |
| All embeddings | HA-PSC | 0.04598 | 0.04626 | 0.06379 | 0.14024 | 0.13028 | 0.22022 |

## Domain size, difficulty and trade-offs

| Domain (original tab) | Train rows | Validation rows | WD Fast selected AUC, click / long view | A2 Online selected AUC, click / long view |
| --- | ---: | ---: | ---: | ---: |
| d0 (0) | 172,782 | 2,692 | 0.681780 / 0.707891 | 0.676172 / 0.705049 |
| d1 (1) | 1,743,898 | 246,232 | 0.705019 / 0.732883 | 0.699744 / 0.727267 |
| d2 (4) | 89,452 | 1,843 | 0.678392 / 0.680478 | 0.682514 / 0.682857 |

[Domain counts, rates and reference metrics](tables/domain_attributes.csv)

**MEDIUM — the largest matched late benefit was on d2.** Against clean EMA, HA-PSC improved both selected Fast d2 cells in 4/5 seeds each. Their paired AUC intervals span zero and their means stayed below selected WD Fast by 0.001584 and 0.000573. At E50 the d2 gains grew to +0.016321 for click and +0.010972 for long view (4/5 each), and d2 LogLoss fell by 0.041817 on average in all five pairs. Across domains the selected Fast gain was +0.000233 for click and +0.002587 for long view. Each task improved in 3/5 seeds. [Fast paired summary](tables/paired_summary.csv)

**WEAK — domain size as the main explanation or a stable small-domain gain at the expense of the large domain.** d2 is the smallest domain in both splits and has the lowest baseline mean AUC across tasks. Difficulty also varies by task and reference. For A2 Online, d0 click has lower baseline AUC than d2 click, and for WD Fast the d0 long-view baseline exceeds d2 long view by 0.027413. d0 had the largest E10-to-E50 Fast AUC drop in both arms, and d2 had the largest LogLoss rise. At E10, the matched HA-PSC Fast AUC delta on d1 was −0.001674 (0/5) as d0 and d2 improved on average. At selection, d1 gained +0.000809 (2/5), and at E50 it gained +0.004279 (5/5). At selection d0 click and long view moved in opposite directions. Baseline difficulty, differing label rates, training stage and the readout are plausible contributors alongside size. Both arms use the same domain sizes, and the observed pattern depends on task and stage. [Domain attributes](tables/domain_attributes.csv) · [Fast paired summary](tables/paired_summary.csv)

## Execution and cost

The run accepted all 10 trajectories and 500 training epochs across 11 starts. Each accepted run used 98,000 natural forwards, backward calls, AdamW steps and EMA updates on 100,306,600 natural rows. HA-PSC added 94,080 perturbed and 94,080 teacher forwards, each covering 96,294,336 rows. Mean worker elapsed time was 3,132 s for EMA and 6,029 s for HA-PSC, a 1.93× observed ratio across the two cards. Summed accepted worker elapsed time was 45,807 s, with a concurrent dispatch span of 2 h 7 min 55 s. [Runner report](RUNNER_REPORT.md) · [Trajectory costs](tables/trajectory_costs.csv)

The dispatcher admitted workers independently on two RTX 3090s with current GPU memory and power below 85%, host RAM below 90% and an 8,192 MiB per-card session budget. EMA calibrated through E1 on GPU 0 and HA-PSC through active E3 on GPU 1 before adding concurrent workers. Peak sampled session residency was 3,888 and 4,970 MiB, respectively. The sampled admission maxima were 84.33% GPU memory, 84.55% GPU power and 44.28% host RAM. Host RAM peaked at 46.83% across the session. [Runner report](RUNNER_REPORT.md) · [Dispatch events](runs/dispatch.events.jsonl)

EMA seed 2026 attempt 1 hit a CUDA OOM during E1 Validation after another process's reported residency rose from 4,564 MiB to 12.62 GiB. The preserved attempt has a failure receipt and a run manifest showing Validation and zero Test accesses. Its cost row leaves split and Test fields blank because the attempt ended before producing a completion receipt. Attempt 2 completed all 50 epochs with the original config and batch sizes after the dispatcher measured 5,415 MiB headroom for a 1,052 MiB requirement. Test access and saved weight or checkpoint counts were zero for the round. [Failure receipt](runs/M3_ADAMW_EMA/s2026/attempt1/FAILED.json) · [Initial attempt manifest](runs/M3_ADAMW_EMA/s2026/attempt1/run_manifest.json) · [Runner report](RUNNER_REPORT.md)

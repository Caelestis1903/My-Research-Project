# Round 9 Hyperparameter Search — Phase A Results

**PHASE_A_SELECTION_ONLY / VERIFICATION_INCOMPLETE (1/5 seeds)**  
**DEC-019 Stage 1, seed 2022, frozen Validation only.**

Phase A completed all 28 registered configurations: 11 KuaiRand and 17 MovieLens. The tables rank candidate configurations by selected peak six-cell equal-weight Validation Macro AUC, with selected Macro LogLoss and all six cell AUCs reported at that same checkpoint. The frozen baseline rows provide same-seed context; no baseline was retrained. All observations below use one seed (2022), so they describe Phase A selection only and remain incomplete for five-seed verification.

## Run and evidence status

The runner verified 28/28 completed trajectories, comprising 11 KuaiRand and 17 MovieLens configurations. Aggregation verified 1,400 epoch receipts, 7,000 candidate readouts, and 22/22 KuaiRand parity proofs. The run used Validation only (`test_access_count=0` for both datasets), saved zero weights, and performed no baseline retraining. The full receipts and table-generation checks are in [RUNNER_REPORT.md](RUNNER_REPORT.md) and [AGGREGATION_REPORT.md](tables/AGGREGATION_REPORT.md).

The selected checkpoint for each readout is its earliest exact maximum in six-cell equal-weight Macro AUC. Each configuration's selected readout is the readout with the highest selected Macro AUC. Tables below show that selected checkpoint's six cell AUCs, Macro LogLoss, readout, and epoch. `ΔAUC` is the selected Macro AUC difference from the same-seed frozen incumbent: R5 `M3_HAVAT_EMA` on KuaiRand and 7R `M3_HAVAT_EMA` on MovieLens. For A00, the table's `ΔAUC` uses 7R for a common MovieLens context; its native fixed-EMA reference is listed separately. Values are rounded to six decimals; table order follows full-precision selected Macro AUC. AUC cells are `d0t0, d0t1, d1t0, d1t1, d2t0, d2t1`.

## KuaiRand-Pure

**PHASE_A_SELECTION_ONLY / VERIFICATION_INCOMPLETE (1/5 seeds); seed 2022, Validation.**

The strongest searched KuaiRand configuration was `RHO_T_9998` (teacher EMA 0.9998), at 0.706140 Macro AUC, 0.000492 below frozen R5. No searched configuration exceeded that baseline. `RHO_T_9998` is the closest searched alternative; its cell gains over R5 are concentrated in d0t0 and d2t0, while four cells are lower. Its Macro LogLoss is 0.421811 versus 0.421345 for R5.

| Config | Selected readout @ epoch | Selected Macro AUC | Macro LogLoss | ΔAUC vs R5 | d0t0 | d0t1 | d1t0 | d1t1 | d2t0 | d2t1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RHO_T_9998 | ema_fast @ 43 | 0.706140 | 0.421811 | -0.000492 | 0.710066 | 0.720915 | 0.704636 | 0.731678 | 0.682811 | 0.686733 |
| ASAM_0015 | ema_fast @ 43 | 0.701818 | 0.422452 | -0.004813 | 0.695065 | 0.705810 | 0.706027 | 0.732538 | 0.681347 | 0.690124 |
| EPS_013 | ema_fast @ 49 | 0.700584 | 0.423992 | -0.006048 | 0.685946 | 0.712268 | 0.705909 | 0.733478 | 0.679935 | 0.685969 |
| SYM_HIST_010 | ema_fast @ 48 | 0.698046 | 0.423968 | -0.008586 | 0.683129 | 0.702993 | 0.705485 | 0.733016 | 0.680838 | 0.682817 |
| LAM_035 | online @ 41 | 0.697904 | 0.423380 | -0.008727 | 0.690007 | 0.707350 | 0.699254 | 0.725576 | 0.683174 | 0.682067 |
| LAM_200 | mh_logit @ 50 | 0.697661 | 0.423593 | -0.008970 | 0.678467 | 0.709923 | 0.702128 | 0.729507 | 0.681014 | 0.684930 |
| RHO_T_9980 | ema_teacher @ 46 | 0.696572 | 0.424127 | -0.010060 | 0.685701 | 0.700502 | 0.705139 | 0.732905 | 0.674786 | 0.680397 |
| ASAM_0005 | ema_fast @ 50 | 0.696059 | 0.424983 | -0.010573 | 0.695802 | 0.691709 | 0.705922 | 0.732784 | 0.671799 | 0.678338 |
| EPS_004 | ema_fast @ 50 | 0.693395 | 0.424105 | -0.013236 | 0.684577 | 0.682129 | 0.696868 | 0.722458 | 0.683623 | 0.690717 |
| EPS_007 | ema_fast @ 49 | 0.693303 | 0.425993 | -0.013329 | 0.692333 | 0.690310 | 0.688583 | 0.712747 | 0.685024 | 0.690818 |
| PGD2_010 | ema_fast @ 5 | 0.672405 | 0.432967 | -0.034227 | 0.668213 | 0.665663 | 0.676551 | 0.701995 | 0.660219 | 0.661787 |

**Frozen-reference table: PHASE_A_SELECTION_ONLY / VERIFICATION_INCOMPLETE (1/5 seeds).**

| Frozen reference | Readout @ epoch | Selected Macro AUC | Macro LogLoss | d0t0 | d0t1 | d1t0 | d1t1 | d2t0 | d2t1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R5 M3_HAVAT_EMA | ema_fast @ 42 | 0.706632 | 0.421345 | 0.704288 | 0.726265 | 0.706109 | 0.732615 | 0.680503 | 0.690012 |

Across the tested epsilon values, 0.13 performed best, followed by 0.04 and 0.07; each remained below R5. Both lambda changes (0.35 and 2.0) were lower than R5. Teacher decay 0.9998 was the closest alternative, while 0.998 was lower. Both ASAM radii, both auxiliary recipes, and PGD2 were below R5; PGD2 had the largest selected AUC decline. These are observed parameter responses in this seed, with no causal mechanism established by this comparison.

**Stage 2 Validation operating points:** include the frozen R5 default recipe (`eps_rel=0.10`, `lambda_max=1.0`, `rho_teacher=0.9995`) as the reference and test `rho_teacher=0.9998` as the nearest Phase A alternative across all five seeds. Add `eps_rel=0.13` if Stage 2 retains a second epsilon point. Phase A does not support a favorable multi-axis combination.

## MovieLens-1M

**PHASE_A_SELECTION_ONLY / VERIFICATION_INCOMPLETE (1/5 seeds); seed 2022, Validation.**

The top searched Macro AUC was `A00_HAVAT_005` at 0.759744, 0.001120 above frozen 7R. The within-profile comparison is 0.000282 below the frozen A00 fixed-EMA reference (0.760026). The A00 recipe changes the training profile as well as adding HA-VAT, so the 7R and A00 comparisons provide separate context. Among small-batch M3-HAVAT variants, `LAM_200` led at 0.759490 (+0.000866 vs 7R); `EPS_004` followed at 0.759367 (+0.000743). Selected Macro LogLoss does not always move with AUC: for example, `LAM_200` had 0.517726 versus 0.518110 for 7R, while `A00_HAVAT_005` had 0.519485.

| Config | Selected readout @ epoch | Selected Macro AUC | Macro LogLoss | ΔAUC vs 7R | d0t0 | d0t1 | d1t0 | d1t1 | d2t0 | d2t1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A00_HAVAT_005 | ema_fast @ 50 | 0.759744 | 0.519485 | +0.001120 | 0.766850 | 0.771991 | 0.756464 | 0.754657 | 0.756337 | 0.752164 |
| A00_HAVAT_010 | mh_logit @ 49 | 0.759513 | 0.520677 | +0.000889 | 0.766812 | 0.772137 | 0.758459 | 0.755763 | 0.750384 | 0.753524 |
| LAM_200 | online @ 34 | 0.759490 | 0.517726 | +0.000866 | 0.766831 | 0.772621 | 0.756379 | 0.753559 | 0.754168 | 0.753384 |
| EPS_004 | ema_fast @ 8 | 0.759367 | 0.517343 | +0.000743 | 0.764560 | 0.771190 | 0.757416 | 0.754799 | 0.755702 | 0.752534 |
| RHO_T_9980 | ema_teacher @ 9 | 0.759343 | 0.518213 | +0.000718 | 0.764635 | 0.770650 | 0.757594 | 0.754156 | 0.756238 | 0.752783 |
| WD_3E4 | mh_logit @ 32 | 0.759258 | 0.517612 | +0.000633 | 0.765672 | 0.771292 | 0.757154 | 0.755172 | 0.754870 | 0.751385 |
| LAM_035 | mh_logit @ 9 | 0.759019 | 0.517534 | +0.000394 | 0.764229 | 0.770305 | 0.757064 | 0.754500 | 0.755823 | 0.752191 |
| EPS_007 | ema_fast @ 8 | 0.758971 | 0.517753 | +0.000347 | 0.763817 | 0.770642 | 0.756820 | 0.754533 | 0.755732 | 0.752283 |
| PGD2_010 | ema_fast @ 8 | 0.758656 | 0.517890 | +0.000031 | 0.763360 | 0.770146 | 0.756198 | 0.753895 | 0.756044 | 0.752291 |
| ASAM_0005 | ema_fast @ 8 | 0.758607 | 0.518116 | -0.000017 | 0.763042 | 0.769849 | 0.756563 | 0.754336 | 0.756048 | 0.751804 |
| SYM_HIST_010 | ema_fast @ 8 | 0.758491 | 0.517909 | -0.000134 | 0.762977 | 0.770008 | 0.755949 | 0.754050 | 0.756071 | 0.751891 |
| ASAM_0015 | ema_fast @ 9 | 0.758469 | 0.518419 | -0.000156 | 0.762812 | 0.769978 | 0.756204 | 0.754233 | 0.755823 | 0.751760 |
| RHO_T_9998 | mh_logit @ 6 | 0.757855 | 0.525481 | -0.000769 | 0.761578 | 0.769192 | 0.754586 | 0.754162 | 0.756048 | 0.751568 |
| EPS_015 | ema_fast @ 6 | 0.757824 | 0.518789 | -0.000800 | 0.762420 | 0.769148 | 0.754893 | 0.753181 | 0.755603 | 0.751699 |
| EPS_025 | mh_logit @ 5 | 0.756995 | 0.523957 | -0.001629 | 0.760354 | 0.768164 | 0.753789 | 0.752853 | 0.755546 | 0.751266 |
| A00_HAVAT_015 | ema_fast @ 42 | 0.756516 | 0.521151 | -0.002108 | 0.763271 | 0.770199 | 0.754488 | 0.751323 | 0.751648 | 0.748170 |
| WD_1E3 | ema_fast @ 50 | 0.755597 | 0.520504 | -0.003027 | 0.759241 | 0.766428 | 0.752263 | 0.752504 | 0.753439 | 0.749707 |

**Frozen-reference table: PHASE_A_SELECTION_ONLY / VERIFICATION_INCOMPLETE (1/5 seeds).**

| Frozen reference | Readout @ epoch | Selected Macro AUC | Macro LogLoss | d0t0 | d0t1 | d1t0 | d1t1 | d2t0 | d2t1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7R M3_HAVAT_EMA | ema_fast @ 8 | 0.758624 | 0.518110 | 0.763437 | 0.770247 | 0.755949 | 0.753941 | 0.756108 | 0.752063 |
| A00 fixed_ema | fixed_ema @ 26 | 0.760026 | 0.526644 | 0.767181 | 0.772229 | 0.757924 | 0.754970 | 0.754451 | 0.753404 |

The epsilon response declines across the tested higher values: 0.04 and 0.07 were slightly above 7R, while 0.15 and 0.25 were below it. Lambda 2.0 and 0.35 were above 7R, with 2.0 higher in selected Macro AUC. Teacher decay 0.998 was above 7R; 0.9998 was below it. Weight decay 0.0003 was above 7R and 0.001 was lower. `PGD2_010` was nearly level with 7R; `SYM_HIST_010` and both ASAM settings were slightly below. For ASAM, the larger radius was lower than the smaller radius. The three A00 settings rank 0.05, 0.10, 0.15; only 0.05 and 0.10 exceed 7R, while all three are below the A00 fixed-EMA reference (A00 0.05: -0.000282; 0.10: -0.000513; 0.15: -0.003510 Macro AUC).

**Stage 2 Validation operating points:** retain 7R's default small-batch recipe as the reference and verify `eps_rel=0.04`, `lambda_max=2.0`, `rho_teacher=0.998`, and `weight_decay=0.0003` across five seeds. Evaluate `A00_HAVAT_005` alongside frozen A00 fixed-EMA as a separate profile comparison; include `A00_HAVAT_010` if Stage 2 is designed to resolve the A00 epsilon response. Keep A00 comparisons separate from small-batch M3-HAVAT. These points cover the leading Phase A responses without treating their one-seed ordering as established.

## E50 training dynamics (secondary)

**PHASE_A_SELECTION_ONLY / VERIFICATION_INCOMPLETE (1/5 seeds).**

E50 remains a secondary endpoint and does not determine ranking or candidate recommendations. It differs from the selected peak for several configurations: KuaiRand `RHO_T_9998` selected 0.706140 at epoch 43 and had E50 0.702159; MovieLens `EPS_004` selected 0.759367 at epoch 8 and had E50 0.752046; MovieLens `LAM_035` selected 0.759019 at epoch 9 and had E50 0.749175. MovieLens `A00_HAVAT_005` peaked at E50 (0.759744). These values describe training dynamics at seed 2022; all comparisons above use selected peak Macro AUC.

## Stage 2 scope

**PHASE_A_SELECTION_ONLY / VERIFICATION_INCOMPLETE (1/5 seeds).**

Stage 2 should run the specified operating points and frozen references on seeds 2022–2026 using Validation selection. Freeze the selected configurations only after the five-seed Validation comparison is complete. The later Test evaluation remains a separate authorized stage after that freeze. This Phase A report contains no formal candidate ruling.

## Report checks

- Confirmed 11 KuaiRand and 17 MovieLens candidate rows in `search_summary.csv`, all with completed status and the required Phase A label.
- Confirmed the selected Macro AUC, Macro LogLoss, readout/epoch, and six selected cell AUCs in both tables against `search_summary.csv`; candidate ordering uses selected Macro AUC.
- Confirmed `availability.json` and `RUNNER_REPORT.md` record 28 completed trajectories, seed 2022 only, Validation split, `test_access_count=0`, and zero saved weights.
- Confirmed no baseline was retrained and no Test artifact was read.
- Applied anti-defensive-writing guidance while retaining the seed and stage scope needed to interpret the evidence.

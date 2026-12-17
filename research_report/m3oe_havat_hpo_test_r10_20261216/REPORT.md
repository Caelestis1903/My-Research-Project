# Round 10 | Validation selection and frozen Test

KuaiRand-Pure selected the R5 default at **0.702581 Validation Macro AUC**. Its frozen Test Macro AUC and LogLoss were **0.683382 / 0.431112**. MovieLens-1M selected A00 HA-VAT with radius 0.05 at **0.759601 Validation Macro AUC** and reached **0.779091 / 0.486753** on frozen Test. The MovieLens 7R default returned **0.778101 / 0.485104** on frozen Test.

For each arm, readout and seed, selection used the earliest exact maximum of equal-weight six-cell Validation Macro AUC over 50 epochs. The dataset ranking used each fixed arm and readout pair's mean over seeds 2022–2026. Exact ties were ordered by lower mean selected Validation Macro LogLoss, then by arm and readout name. Test used the frozen epochs and model hashes. Both dataset winners used `ema_fast`.

The endpoint tables below give five-seed mean AUC / LogLoss. Traffic weights each cell by its sample count. Pooled AUC averages the two task AUCs after combining domains within each task. Paired differences are candidate minus reference, with sample SD, 95% paired t interval and directional wins (higher AUC or lower LogLoss).

## KuaiRand-Pure

The slower Teacher EMA (`rho=0.9998`) trailed R5 Fast by **0.003757 Validation Macro AUC (0/5 wins)**. Its largest Validation cell loss versus R5 was `d0t1` (−0.013882), while `d2t0` improved by +0.003223. On frozen Test the tuned arm averaged **+0.002390 Macro AUC and −0.001017 Macro LogLoss** versus R5 (4/5 wins on each, with both intervals spanning zero). The Test AUC gains came from `d0` and `d2`. Both `d1` cells were lower, and Traffic and Pooled AUC fell by 0.000580 and 0.000610. The Validation freeze retained R5.

Against published HyperGate Online on frozen Test, R5 improved mean AUC in both `d1` cells and both `d2` cells. It lost **0.008348** on `d0t0` and **0.008630** on `d0t1`, with 0/5 wins on `d0t1`. The tuned arm narrowed those losses to **0.003026** and **0.002639**. Both Fast readouts lowered Macro LogLoss against HyperGate in all five seeds, and both Macro AUC intervals against HyperGate spanned zero.

| Arm | Readout | Selected epochs 2022–2026 | Validation Macro | Test Macro | Test Traffic | Test Pooled |
| --- | --- | --- | --- | --- | --- | --- |
| KR_R5_DEFAULT | ema_fast | 42, 48, 39, 45, 46 | 0.702581 / 0.422461 | 0.683382 / 0.431112 | 0.719460 / 0.419020 | 0.724652 / 0.419020 |
| KR_RHO_T_9998 | ema_fast | 43, 41, 45, 31, 49 | 0.698824 / 0.422889 | 0.685772 / 0.430095 | 0.718879 / 0.419111 | 0.724042 / 0.419111 |

| Arm (Fast) | Split | d0t0 | d0t1 | d1t0 | d1t1 | d2t0 | d2t1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R5 default | Validation | 0.691508 / 0.285658 | 0.715762 / 0.149660 | 0.705842 / 0.493568 | 0.733294 / 0.337717 | 0.679362 / 0.634697 | 0.689716 / 0.633465 |
| R5 default | Test | 0.651166 / 0.286101 | 0.662119 / 0.180335 | 0.706394 / 0.498192 | 0.734563 / 0.340423 | 0.661375 / 0.643388 | 0.684677 / 0.638233 |
| Teacher ρ .9998 | Validation | 0.684362 / 0.287435 | 0.701881 / 0.151086 | 0.704982 / 0.493509 | 0.732232 / 0.337967 | 0.682586 / 0.632405 | 0.686900 / 0.634928 |
| Teacher ρ .9998 | Test | 0.656488 / 0.284902 | 0.668109 / 0.179533 | 0.705544 / 0.498313 | 0.734078 / 0.340540 | 0.663873 / 0.641003 | 0.686542 / 0.636281 |

### Paired selected Test comparisons

| Candidate (Fast) | Reference | Reference AUC / LL | ΔMacro AUC (SD) [95% CI] · wins | ΔMacro LL (SD) [95% CI] · wins |
| --- | --- | --- | --- | --- |
| R5 default | A00 fixed EMA | 0.676523 / 0.435947 | +0.006859 (0.008182) [-0.003300, +0.017019] · 4/5 | -0.004835 (0.002555) [-0.008007, -0.001662] · 5/5 |
| R5 default | M3oE Online | 0.671907 / 0.437172 | +0.011476 (0.008748) [+0.000614, +0.022338] · 4/5 | -0.006060 (0.004153) [-0.011217, -0.000903] · 5/5 |
| R5 default | HyperGate Online | 0.682113 / 0.440590 | +0.001270 (0.003111) [-0.002593, +0.005133] · 3/5 | -0.009478 (0.004036) [-0.014489, -0.004467] · 5/5 |
| R5 default | AutoIFS Online | 0.678597 / 0.432992 | +0.004785 (0.005317) [-0.001816, +0.011387] · 4/5 | -0.001880 (0.002826) [-0.005389, +0.001629] · 4/5 |
| R5 default | A21 fixed EMA | 0.680766 / 0.435339 | +0.002617 (0.004691) [-0.003208, +0.008441] · 3/5 | -0.004228 (0.000898) [-0.005342, -0.003113] · 5/5 |
| R5 default | A22 fixed EMA | 0.680906 / 0.438724 | +0.002477 (0.004354) [-0.002930, +0.007883] · 4/5 | -0.007613 (0.009548) [-0.019468, +0.004243] · 4/5 |
| Teacher ρ .9998 | R5 default Fast | 0.683382 / 0.431112 | +0.002390 (0.006769) [-0.006015, +0.010795] · 4/5 | -0.001017 (0.002529) [-0.004156, +0.002123] · 4/5 |
| Teacher ρ .9998 | A00 fixed EMA | 0.676523 / 0.435947 | +0.009249 (0.007594) [-0.000180, +0.018679] · 4/5 | -0.005851 (0.002192) [-0.008573, -0.003130] · 5/5 |
| Teacher ρ .9998 | M3oE Online | 0.671907 / 0.437172 | +0.013866 (0.009605) [+0.001940, +0.025792] · 5/5 | -0.007077 (0.002847) [-0.010612, -0.003542] · 5/5 |
| Teacher ρ .9998 | HyperGate Online | 0.682113 / 0.440590 | +0.003660 (0.006003) [-0.003793, +0.011113] · 4/5 | -0.010494 (0.005056) [-0.016772, -0.004216] · 5/5 |
| Teacher ρ .9998 | AutoIFS Online | 0.678597 / 0.432992 | +0.007175 (0.006682) [-0.001121, +0.015472] · 4/5 | -0.002897 (0.004788) [-0.008842, +0.003049] · 4/5 |
| Teacher ρ .9998 | A21 fixed EMA | 0.680766 / 0.435339 | +0.005007 (0.004748) [-0.000889, +0.010902] · 4/5 | -0.005244 (0.001865) [-0.007559, -0.002929] · 5/5 |
| Teacher ρ .9998 | A22 fixed EMA | 0.680906 / 0.438724 | +0.004867 (0.005615) [-0.002105, +0.011839] · 4/5 | -0.008629 (0.009090) [-0.019916, +0.002658] · 5/5 |

## MovieLens-1M

`ML_A00_HAVAT_005` used batch 40,960 and selected E48–E50. Its Fast readout improved on the 7R default by **+0.000715 Validation Macro AUC** and **+0.000990 Test Macro AUC**, both 5/5, with positive 95% intervals. Test Macro LogLoss rose by **0.001649** against 7R (0/5 wins). Test Macro AUC was **+0.000053** against historical A00, **+0.000136** against A22 and **−0.000266** against Gaussian D0, with all three intervals spanning zero. Test Macro LogLoss improved in every seed against those three references. The mean Test `d2t1` AUC fell by 0.000965 against A00 and 0.001477 against Gaussian D0.

`ML_EPS_004` Fast led the batch-1,024 configurations on Validation (0.759536 Macro AUC), 0.000064 behind the overall winner. It improved both Validation and Test Macro AUC and LogLoss in all five seeds versus 7R. Its Test gains over 7R were **+0.000676 AUC and −0.000810 LogLoss**, with AUC gains of +0.001509 on `d2t0` and +0.001729 on `d2t1`. `ML_LAM_200` Fast gained +0.000555 AUC on Validation and lost 0.001603 on Test, with Test `d2t1` down 0.004102. The combo's highest Validation readout was `mh_logit` at 0.759444, included below alongside its Fast readout.

On frozen Test, both 7R default and A00 HA-VAT Fast improved on published M3oE Online in all six mean cell AUCs and in Macro AUC and LogLoss for all five seeds. The 7R default's mean AUC was lower than historical A00, A22 and Gaussian D0 by 0.000937, 0.000854 and 0.001255 respectively. Its LogLoss was lower against all three in every seed.

| Arm | Readout | Selected epochs 2022–2026 | Validation Macro | Test Macro | Test Traffic | Test Pooled |
| --- | --- | --- | --- | --- | --- | --- |
| ML_A00_HAVAT_005 | ema_fast | 50, 49, 50, 50, 48 | 0.759601 / 0.519386 | 0.779091 / 0.486753 | 0.780343 / 0.485247 | 0.780767 / 0.485247 |
| ML_EPS_004 | ema_fast | 8, 7, 11, 8, 8 | 0.759536 / 0.517509 | 0.778777 / 0.484294 | 0.779986 / 0.482833 | 0.780328 / 0.482833 |
| ML_HAVAT_COMBO | mh_logit | 9, 9, 11, 10, 10 | 0.759444 / 0.517610 | 0.778877 / 0.484613 | 0.780106 / 0.483144 | 0.780432 / 0.483144 |
| ML_LAM_200 | ema_fast | 32, 47, 39, 29, 41 | 0.759441 / 0.518020 | 0.776499 / 0.487655 | 0.777591 / 0.486198 | 0.777807 / 0.486198 |
| ML_HAVAT_COMBO | ema_fast | 8, 7, 8, 10, 9 | 0.759353 / 0.519603 | 0.778691 / 0.487415 | 0.779867 / 0.485863 | 0.780153 / 0.485863 |
| ML_7R_DEFAULT | ema_fast | 8, 7, 18, 8, 12 | 0.758886 / 0.518369 | 0.778101 / 0.485104 | 0.779367 / 0.483587 | 0.779723 / 0.483587 |

| Arm (Fast) | Split | d0t0 | d0t1 | d1t0 | d1t1 | d2t0 | d2t1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 7R default | Validation | 0.763801 / 0.576754 | 0.770384 / 0.438277 | 0.756361 / 0.570892 | 0.754720 / 0.478736 | 0.756043 / 0.570195 | 0.752006 / 0.475358 |
| 7R default | Test | 0.772800 / 0.574339 | 0.789119 / 0.393757 | 0.781346 / 0.564331 | 0.800630 / 0.376423 | 0.755672 / 0.571973 | 0.769042 / 0.429801 |
| A00 HA-VAT ε=.05 | Validation | 0.765912 / 0.575663 | 0.771289 / 0.438704 | 0.757029 / 0.571931 | 0.755250 / 0.479935 | 0.755755 / 0.573793 | 0.752368 / 0.476292 |
| A00 HA-VAT ε=.05 | Test | 0.775037 / 0.574833 | 0.789282 / 0.396603 | 0.782457 / 0.565177 | 0.801366 / 0.379102 | 0.756400 / 0.573697 | 0.770005 / 0.431103 |
| ML_EPS_004 | Validation | 0.764947 / 0.575669 | 0.771374 / 0.437185 | 0.757237 / 0.569467 | 0.755118 / 0.478499 | 0.756129 / 0.569805 | 0.752412 / 0.474429 |
| ML_EPS_004 | Test | 0.772752 / 0.573975 | 0.789894 / 0.393001 | 0.781313 / 0.564176 | 0.800751 / 0.376184 | 0.757181 / 0.570381 | 0.770771 / 0.428046 |

### Paired selected Test comparisons

| Candidate (Fast) | Reference | Reference AUC / LL | ΔMacro AUC (SD) [95% CI] · wins | ΔMacro LL (SD) [95% CI] · wins |
| --- | --- | --- | --- | --- |
| 7R default | A00 fixed EMA | 0.779039 / 0.496140 | -0.000937 (0.000928) [-0.002089, +0.000215] · 2/5 | -0.011036 (0.001893) [-0.013386, -0.008686] · 5/5 |
| 7R default | M3oE Online | 0.775190 / 0.494891 | +0.002912 (0.000804) [+0.001914, +0.003910] · 5/5 | -0.009787 (0.004259) [-0.015075, -0.004499] · 5/5 |
| 7R default | HyperGate Online | 0.771412 / 0.498554 | +0.006690 (0.001826) [+0.004422, +0.008957] · 5/5 | -0.013450 (0.002544) [-0.016609, -0.010291] · 5/5 |
| 7R default | AutoIFS Online | 0.772425 / 0.496094 | +0.005677 (0.000600) [+0.004931, +0.006422] · 5/5 | -0.010990 (0.002075) [-0.013567, -0.008413] · 5/5 |
| 7R default | A21 fixed EMA | 0.778474 / 0.494491 | -0.000373 (0.000824) [-0.001396, +0.000650] · 1/5 | -0.009387 (0.002840) [-0.012914, -0.005860] · 5/5 |
| 7R default | A22 fixed EMA | 0.778956 / 0.489623 | -0.000854 (0.000370) [-0.001313, -0.000395] · 0/5 | -0.004519 (0.000957) [-0.005706, -0.003331] · 5/5 |
| 7R default | Gaussian D0 fixed EMA | 0.779357 / 0.495822 | -0.001255 (0.000395) [-0.001745, -0.000765] · 0/5 | -0.010718 (0.001790) [-0.012941, -0.008496] · 5/5 |
| A00 HA-VAT ε=.05 | 7R default Fast | 0.778101 / 0.485104 | +0.000990 (0.000276) [+0.000647, +0.001333] · 5/5 | +0.001649 (0.001076) [+0.000313, +0.002985] · 0/5 |
| A00 HA-VAT ε=.05 | A00 fixed EMA | 0.779039 / 0.496140 | +0.000053 (0.001094) [-0.001306, +0.001411] · 3/5 | -0.009387 (0.001518) [-0.011272, -0.007502] · 5/5 |
| A00 HA-VAT ε=.05 | M3oE Online | 0.775190 / 0.494891 | +0.003901 (0.000998) [+0.002662, +0.005140] · 5/5 | -0.008138 (0.004865) [-0.014180, -0.002097] · 5/5 |
| A00 HA-VAT ε=.05 | HyperGate Online | 0.771412 / 0.498554 | +0.007679 (0.001671) [+0.005605, +0.009754] · 5/5 | -0.011801 (0.002041) [-0.014335, -0.009267] · 5/5 |
| A00 HA-VAT ε=.05 | AutoIFS Online | 0.772425 / 0.496094 | +0.006667 (0.000843) [+0.005620, +0.007713] · 5/5 | -0.009342 (0.001779) [-0.011551, -0.007133] · 5/5 |
| A00 HA-VAT ε=.05 | A21 fixed EMA | 0.778474 / 0.494491 | +0.000617 (0.000760) [-0.000327, +0.001561] · 4/5 | -0.007738 (0.002664) [-0.011046, -0.004431] · 5/5 |
| A00 HA-VAT ε=.05 | A22 fixed EMA | 0.778956 / 0.489623 | +0.000136 (0.000453) [-0.000427, +0.000698] · 3/5 | -0.002870 (0.001063) [-0.004190, -0.001550] · 5/5 |
| A00 HA-VAT ε=.05 | Gaussian D0 fixed EMA | 0.779357 / 0.495822 | -0.000266 (0.000364) [-0.000718, +0.000187] · 1/5 | -0.009070 (0.001081) [-0.010412, -0.007728] · 5/5 |

## Paired Validation contrasts against the defaults

| Candidate (Fast) | Reference | Reference AUC / LL | ΔMacro AUC (SD) [95% CI] · wins | ΔMacro LL (SD) [95% CI] · wins |
| --- | --- | --- | --- | --- |
| Teacher ρ .9998 | R5 default Fast | 0.702581 / 0.422461 | -0.003757 (0.004904) [-0.009846, +0.002332] · 0/5 | +0.000428 (0.001376) [-0.001281, +0.002136] · 2/5 |
| A00 HA-VAT ε=.05 | 7R default Fast | 0.758886 / 0.518369 | +0.000715 (0.000335) [+0.000299, +0.001130] · 5/5 | +0.001018 (0.000799) [+0.000026, +0.002010] · 1/5 |
| ML_EPS_004 | 7R default Fast | 0.758886 / 0.518369 | +0.000650 (0.000232) [+0.000362, +0.000939] · 5/5 | -0.000860 (0.000114) [-0.001001, -0.000718] · 5/5 |
| ML_LAM_200 | 7R default Fast | 0.758886 / 0.518369 | +0.000555 (0.000647) [-0.000249, +0.001359] · 4/5 | -0.000349 (0.000993) [-0.001582, +0.000885] · 3/5 |
| ML_HAVAT_COMBO | 7R default Fast | 0.758886 / 0.518369 | +0.000467 (0.000204) [+0.000214, +0.000721] · 5/5 | +0.001234 (0.000630) [+0.000452, +0.002017] · 0/5 |

## Receipts and complete tables

The single dispatcher completed **35/35 first-attempt trajectories** (10 KuaiRand, 25 MovieLens), 1,750 epochs and 8,750 Validation readout rows. Exact Fast Validation endpoint parity held for **10/10** incumbent replays, and KuaiRand E1/E3 warmup parity held for **20/20** checks. The global Validation freeze committed at **03:35:02.440715 CST** with 175 selections and zero Test accesses. The Test claim followed at **03:35:03.155779 CST**, bound to the same freeze hash `ebfb862b0db1ab2628a4ecb58c082e375f7e8dde31165443aa0ad1189a506f89`. The verified Test arrays comprised 250,767 KuaiRand rows and 100,021 MovieLens rows. The dispatcher completed one inference pass for each of **175/175** frozen readouts (50 KuaiRand, 125 MovieLens), with 35 per-trajectory Test accesses and one source opening per dataset.

Selected states occupied 851,502,960 bytes in supervisor RAM at freeze and were released after inference. Zero weight files were saved. The run took 3 h 16 min 25 s, including Test. Peak R10 GPU residency was 7,506 MiB on GPU0 and 8,096 MiB on GPU1, and peak sampled host RAM use was 50.56%. The dispatcher exited 0 with no failures or evictions. [Runner report](RUNNER_REPORT.md) · [Validation freeze](VALIDATION_SELECTION_FROZEN.json) · [Test claim](TEST_ACCESS.json)

The endpoint tables contain metrics and state identities for all seven arms and all five readouts (`online`, `ema_fast`, `ema_teacher`, `ema_slow`, `mh_logit`). The paired tables give candidate means and SDs, reference means, and paired statistics for Macro, Traffic, Pooled, and per-cell AUC and LogLoss on both splits. The reference columns preserve the source, digest and endpoint protocol for the EXP068, EXP069 and EXP080 records. [Selected Validation](tables/validation_selected.csv) · [Frozen selected Test](tables/test_selected.csv) · [Paired summaries](tables/paired_summary.csv) · [Paired seeds](tables/paired_seed.csv)

[Validation epochs](tables/validation_epochs.csv) · [Trajectory costs](tables/trajectory_costs.csv) · [Availability and table digests](tables/availability.json)

# 04｜Metrics, Statistics and Decision Rules

## 1. Fixed protocol

| Item | Rule |
|---|---|
| Datasets | MovieLens-1M、KuaiRand-Pure |
| Model | M3oE fixed1 |
| Split | Current registered natural split; no re-splitting |
| Objective | Sample BCE |
| Seeds | 2022–2026 |
| Formal training | 50 epochs |
| Batch | Canonical batch 40960 and natural tail |
| Precision | FP32 for formal training; FP64 accumulation for Monte Carlo/statistics where specified |
| Optimizer | Exact canonical Adam source semantics |
| EMA | Existing fixed EMA, updated once per valid Adam update |
| Selection | Each arm/readout independently selects earliest maximum Validation six-cell Macro AUC |
| LogLoss | Same epoch as its own AUC selection |
| Test | Sealed; no access in this plan |

Fixed EMA rho should be read from the exact canonical config and checked against the known protocol values (MovieLens .9828205985452511, KuaiRand .995). Do not hardcode if current canonical source differs.

## 2. Metrics by research layer

### 2.1 Gradient distribution

- conditional gradient mean and relative mean gap;
- global/group/coordinate residual RMS and variance;
- projected residual energy in prediction-sensitive basis;
- covariance spectrum, effective rank and off-diagonal energy;
- projected marginal skewness, excess kurtosis, quantiles and tail probabilities;
- fit/reference distribution error and Monte Carlo uncertainty.

### 2.2 Adam response

- `Δtheta` RMS, relative RMS to EVEN, cosine;
- `Δm`, `Δv`, bias-corrected moment differences;
- Adam local derivative `D_i`;
- update-RMS matched control discrepancy;
- actual versus linearized Adam response.

### 2.3 Prediction function

- logit RMS change;
- probability RMS change;
- pairwise margin mean/RMS/quantiles;
- pair-flip rate;
- per-cell and equal-cell aggregate response;
- exact forward response versus `J Δtheta` approximation.

### 2.4 Recommendation performance

Primary:
- Validation selected fixed-EMA six-cell Macro AUC.

Same selected epoch:
- Macro LogLoss;
- six cell AUC and LogLoss.

Supporting:
- selected online metrics;
- E10/E30/E50 common-epoch curves;
- per-domain, per-task, Traffic and Pooled AUC/LogLoss;
- selected epoch distribution and seed-level trajectories.

AUC is the primary ranking metric. LogLoss is separately evaluated and cannot replace AUC.

## 3. Statistical unit and uncertainty

- Formal training comparison: paired seed, n=5.
- Report each seed's paired difference, mean, sample SD, descriptive paired 95% t interval and positive/negative/zero count.
- Monte Carlo draws quantify a conditional distribution at a fixed model state. They are not independent training seeds.
- Parameter coordinates, pairs, six cells, batches and epochs are not independent training replicates.
- For A2/A3, report uncertainty within each anchor and then summarize across the five paired seeds.
- For D temporal windows, the independent units remain training seeds; multiple lags/steps are repeated measurements within each trajectory.
- No seed exclusion based on effect direction. Technical failures retain their attempt records and are not scientific negative results.

## 4. Performance admission thresholds

| Comparison | Required selected Macro AUC gain |
|---|---:|
| New mechanism vs its registered base method | ≥ +0.002 |
| Improvement vs direct parent method | ≥ +0.001 |
| Strong method competition vs strongest matched published baseline | ≥ +0.003 |
| Each of six cell mean protection | ≥ −0.001 |

For every comparison:
- use the exact parent baseline;
- report all six cell deltas;
- check five seed paired results;
- inspect LogLoss independently;
- do not replace selected results with E50 or best single-seed results.

Strong published baselines currently registered:
- MovieLens: M3oE fixed1;
- KuaiRand: HyperGate;
- AutoIFS remains a secondary published comparison.

Use already validated, same-protocol baseline records. Re-run only when source/data/protocol identity cannot be verified.

## 5. Mechanism decision gates

### 5.1 A

A structure is supported when:
- the corresponding fitted control matches its intended input statistics on fit draws;
- on independent reference draws, it reproducibly reduces the output-response discrepancy against IID2 compared with coordinate Gaussian;
- the result is not reproduced by the random-subspace or update-RMS-only control;
- seed-level direction and uncertainty are reported.

Do not require the mechanism to improve AUC to accept a local mechanism finding. Instead distinguish:
- structure explains function response;
- function response changes margin/ranking;
- training converts it into selected AUC gain.

If A2 controls all fail, report the residual response gap as unexplained under the tested low-rank/marginal family; do not keep increasing rank or MC draws indefinitely.

### 5.2 B

B requires the complete chain:
1. task sign marginals and conditional mean remain matched;
2. measured cross-task shared-gradient covariance changes as intended;
3. Adam/prediction-sensitive response changes reproducibly;
4. training result is not explained by scalar update-RMS matched IID2;
5. selected AUC passes the registered threshold and six-cell protection.

If only (1)-(3) hold, B is a mechanism finding, not an accepted ranking algorithm.

### 5.3 C

C requires:
1. analytic Adam local sensitivity matches autograd/finite difference;
2. weights and scalar calibration are fixed before current residual sampling;
3. conditional residual mean remains compatible with zero;
4. actual update energy and function response are correctly measured;
5. aligned/inverse-aligned effect differs from scalar-only and shuffled controls;
6. selected AUC passes the registered threshold and six-cell protection.

If C only matches update RMS or changes effective LR/WD, it is not a distinct state-aware contribution.

### 5.4 D

D0 trigger requires:
- projected signed temporal statistic exceeds the conditional independent-sign null 95% interval;
- evidence is reproducible across seed trajectories within at least one dataset;
- direction/prediction response relation is present;
- norm-only autocorrelation or epoch-stage drift is insufficient.

D1 success requires:
- projected history method exceeds Instant, Shuffle, random-subspace and update-matched controls;
- selected AUC passes the registered threshold and six-cell protection;
- the result is independent of fixed EMA's common contribution.

If D0 does not pass, D1 is NOT_TRIGGERED, not a failed training method.

### 5.5 B×C

Only if B and C independently qualify:
- compare 2×2 factorial main effects and interaction;
- if combined method does not exceed the best single component or creates cell damage, keep the better single component;
- do not claim synergy from total gain relative to baseline without interaction evidence.

## 6. Multiple candidates and selection discipline

- All pre-registered arms must be reported, not only the best arm.
- B primary family: all κ levels vs IID2.
- C primary family: aligned, inverse, shuffled and scalar-only vs IID2.
- Report unadjusted paired estimates and Holm-adjusted family-wise significance as supporting inference.
- Admission thresholds and six-cell protection remain mandatory regardless of p-value.
- Mechanism-based candidate selection must use Train-only diagnostics before inspecting selected Validation AUC.
- No post hoc parameter search over κ, alpha, clipping, EMA rho, Adam betas, learning rate or weight decay.
- If no common κ or C direction works across both datasets, report the boundary rather than inventing a universal rule.

## 7. Decision vocabulary

Use these exact categories:

- `SUPPORTED_MECHANISM`
- `MECHANISM_NOT_SUPPORTED`
- `MECHANISM_UNRESOLVED`
- `ALGORITHM_IMPLEMENTED_NO_PERFORMANCE_GAIN`
- `ALGORITHM_VALIDATION_CANDIDATE`
- `STRONG_BASELINE_COMPETITIVE`
- `NOT_TRIGGERED`
- `TECHNICAL_BLOCK`

Always separate:
- empirical phenomenon;
- local causal mechanism;
- full-training algorithm effect;
- cross-dataset generalization;
- published-baseline competitiveness.

## 8. Final status

No Test access. After all required and triggered Validation stages are complete:

`VALIDATION_COMPLETE_TEST_PENDING_AUTHORIZATION`

Test may only be evaluated after explicit user authorization and a frozen Validation decision.

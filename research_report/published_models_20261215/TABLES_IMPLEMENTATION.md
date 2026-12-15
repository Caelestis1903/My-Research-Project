# CODER IMPLEMENTATION REPORT · Comparison and cost tables

`tables.py` builds metric, paired-difference, cohort coverage, and resource CSVs from exported scalar receipts. The historical input is `research_reports/2026-11-03_overnight_AB/ENDPOINTS.csv` at EXP068 commit `c8675ae2923c15b6965884b140b5b646690cd95e`, Git blob `a3d7aa3e2035f0b7ff55406e260fc59c880ba254`. It supplies M3oE, HyperGate, AutoIFS, and the frozen M3oE variants. Published model/dataset rows enter the metric and cost tables when all five formal seed files pass the population, selection, and authorization receipt checks. `cohorts.csv` records missing seeds. `seed_metrics.csv` links the source receipts, configuration, validation events, and endpoint IDs. The summary tables include sample SD and the 2023–2026 sensitivity alongside the five-seed figures.

`seed_cost.csv` gives elapsed wall time, route totals, hardware, and phase costs. Total fit cost includes the promoted 2022 fit and its extra candidate once each. Graph access records distinguish Train graph construction from row-key preprocessing. Observed builds charge cache misses. Cold and five-seed amortized costs count one build per cache key. `preexisting_cache_build_seconds` records the build times embedded in caches whose construction was outside the accepted cohort, including any reused preparations from interrupted runs. The receipts do not identify the originating attempt for those caches. Phase durations already include their graph access, so the graph tables describe those costs without adding them to wall time. Historical EXP068 provides metrics and provenance for this comparison. Its historical resource measurements are outside these cost tables.

```bash
git -C /home/xzf/Code/phase0-3_gaussian_coverage show \
  c8675ae2923c15b6965884b140b5b646690cd95e:research_reports/2026-11-03_overnight_AB/ENDPOINTS.csv \
  > /tmp/othermodels_1215/ENDPOINTS.csv
/home_new/xzf/envs/published_models_20261215/phase0-3-env/bin/python -B \
  research_report/published_models_20261215/tables.py \
  --exp068-endpoints /tmp/othermodels_1215/ENDPOINTS.csv \
  --output-dir /tmp/othermodels_1215/tables
```

Syntax and CLI checks passed. The CLI verified 220 historical endpoints and the five completed MPT-Rec MovieLens seeds. Incomplete cohorts appeared in coverage only. Scalar checks exercised earliest selection on tied validation scores, cumulative optimizer calls at the selected point, and the distinction between observed, preexisting, cold, and amortized graph builds. A completed five-seed MGOE cohort was still pending at this check, so graph cost aggregation was verified with receipt fixtures.

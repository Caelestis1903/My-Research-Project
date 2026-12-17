# R10 aggregation report

The first invocation of `build_tables.py` exited 1 in historical scalar indexing after authenticating the R10 trajectories. The EXP068 archive contains duplicate selected rows for the unregistered `('kuairand', 'validation', 'C_MIX_P01_SERIAL_V1', '', 2022)` key. The index now checks uniqueness and completeness for the approved selectors only. It requires all 90 registered EXP068 scalar endpoints and all 20 corroborating shared published Test endpoints.

A read-only replay then exposed integral counts formatted as decimals such as `2692.0` in both the EXP080 long-form CSV and EXP068 wide archive. Historical count parsing now accepts exactly integral, finite, nonnegative values. It rejects fractional, negative, and nonfinite values.

The corrected code completed the read-only authentication and pairing pass. It verified 35 success receipts, 8,750 Validation readout rows, 175 selected Validation endpoints, 175 selected Test endpoints, and the shared freeze hash `ebfb862b0db1ab2628a4ecb58c082e375f7e8dde31165443aa0ad1189a506f89`. Historical coverage was six references per split for KuaiRand and seven per split for MovieLens, each on all five seeds. It generated 51,840 paired metric rows and 10,368 summaries in memory, with exactly five seed pairs per summary. The filesystem scan found zero saved weight files.

The first aggregation attempt produced no tables. The execution receipts retain the exact pre-aggregation source hashes. This patch changes only the table builder. Original SHA-256 `89274b4a58ae2ba8e317ee309e065186604b78835e474ec9eb97dbe299d178d0`. Corrected SHA-256 `691c6e326eb8adf01cc23c594769fb79fe7cbfae3f6ed5090b22a53bf607a435`.

## Final output verification

The independent code review passed. The project Python command `-B -m experiments.m3oe_havat_hpo_test_r10_20261216.build_tables` exited 0 and wrote all seven outputs. [Aggregation code review](AGGREGATION_REVIEW.md)

| Output | Rows |
| --- | ---: |
| [Validation epochs](tables/validation_epochs.csv) | 8,750 |
| [Selected Validation](tables/validation_selected.csv) | 175 |
| [Selected Test](tables/test_selected.csv) | 175 |
| [Paired seed metrics](tables/paired_seed.csv) | 51,840 |
| [Paired summaries](tables/paired_summary.csv) | 10,368 |
| [Trajectory costs](tables/trajectory_costs.csv) | 35 |
| [Availability receipt](tables/availability.json) | — |

The on-disk audit matched all six CSV hashes to the availability receipt. It verified the shared freeze hash on all 35 Test receipts, all 175 Validation-to-Test checkpoint identities, the registered historical reference sets, and every paired summary's five seed identities, mean difference, sample SD, 95% t interval, directional wins, and ties. The final audit found zero saved weights and no output anomalies. Test access counts remained zero for Validation and one per trajectory after the freeze. The audit used existing Test receipts and historical scalar endpoints.

## Exact patch

```diff
--- a/experiments/m3oe_havat_hpo_test_r10_20261216/build_tables.py
+++ b/experiments/m3oe_havat_hpo_test_r10_20261216/build_tables.py
@@ -2,6 +2,7 @@
 
 import csv
 from collections import defaultdict
+from decimal import Decimal
 from itertools import product
 import json
 import math
@@ -179,14 +180,17 @@
     return receipt, val_rows, validation, tests, cost
 
 
-def wide_rows(rows):
+def wide_rows(rows, expected):
     out = {}
     for row in rows:
         if row["checkpoint"] != "selected" or row["split"] not in ("test", "validation"):
             continue
         key = row["dataset"], row["split"], row["arm"], row["model_kind"], int(row["seed"])
+        if key not in expected:
+            continue
         p.require(key not in out, f"Duplicate wide source endpoint: {key}")
         out[key] = row
+    p.require(out.keys() == expected, f"Missing wide source endpoints: {sorted(expected - out.keys())}")
     return out
 
 
@@ -203,6 +207,13 @@
     return out
 
 
+def parse_count(value):
+    count = Decimal(value)
+    p.require(count.is_finite() and count >= 0 and count == count.to_integral_value(),
+              f"Invalid historical count: {value}")
+    return int(count)
+
+
 def normalize_long(rows):
     p.require(set(rows) == set(NORMALIZED_CELLS), "Historical six-cell/aggregate coverage differs")
     metrics = {}
@@ -214,7 +225,8 @@
             if field:
                 metrics[field] = float(value)
         if cell in p.CELLS:
-            metrics.update({f"{cell}_n": int(row["support"]), f"{cell}_positives": int(row["positive"])})
+            metrics.update({f"{cell}_n": parse_count(row["support"]),
+                            f"{cell}_positives": parse_count(row["positive"])})
     p.require(len(identity) == 1, "Historical per-cell selected checkpoint identity disagrees")
     return metrics, rows["macro"]
 
@@ -223,8 +235,16 @@
     """Verify pinned scalar endpoint records after Test evaluation has completed."""
     references = p.plan()["historical_test_references"]
     arch, published, s5, corroborating = (p.file_ref(record) for record in references)
-    arch_rows = wide_rows(read_csv(arch))
-    published_rows = wide_rows(row for row in read_csv(published) if row["arm"] in ("HYPERGATE", "AUTOIFS"))
+    archive_keys = {
+        (dataset, split, arm, model_kind, seed)
+        for dataset, split, seed in product(p.DATASETS, ("validation", "test"), p.SEEDS)
+        for arm, model_kind, _, _ in SHARED_LABELS.values()
+    }
+    archive_keys.update((p.ML, split, "GAUSSIAN_A1", "fixed_ema", seed)
+                        for split, seed in product(("validation", "test"), p.SEEDS))
+    published_keys = {key for key in archive_keys if key[1] == "test" and key[2] in ("HYPERGATE", "AUTOIFS")}
+    arch_rows = wide_rows(read_csv(arch), archive_keys)
+    published_rows = wide_rows(read_csv(published), published_keys)
     definitions = {name: definition[3] for name, definition in SHARED_LABELS.items()}
     definitions.update(A21="fixed_ema", A22="fixed_ema")
     s5_rows = long_rows(read_csv(s5), definitions)
@@ -240,8 +260,8 @@
                 original_key = (dataset, split, original_arm, original_readout, seed)
                 original = arch_rows[original_key]
                 p.require(all(float(original[metric]) == normalized[metric] for metric in COMPARISON_METRICS)
-                          and all(int(original[f"{cell}_count"]) == normalized[f"{cell}_n"]
-                                  and int(original[f"{cell}_positive"]) == normalized[f"{cell}_positives"]
+                          and all(parse_count(original[f"{cell}_count"]) == normalized[f"{cell}_n"]
+                                  and parse_count(original[f"{cell}_positive"]) == normalized[f"{cell}_positives"]
                                   for cell in p.CELLS), f"EXP068 scalar endpoint differs from the EXP080 reuse: {key}")
                 if split == "test" and label in ("HYPERGATE", "AUTOIFS"):
                     published_row = published_rows[original_key]
@@ -267,8 +287,8 @@
             row = arch_rows[dataset, split, "GAUSSIAN_A1", "fixed_ema", seed]
             out[(dataset, split)][("GAUSSIAN_A1_G_D0", "fixed_ema", seed)] = dict(
                 **{field: float(row[field]) for field in COMPARISON_METRICS},
-                **{f"{cell}_n": int(row[f"{cell}_count"]) for cell in p.CELLS},
-                **{f"{cell}_positives": int(row[f"{cell}_positive"]) for cell in p.CELLS},
+                **{f"{cell}_n": parse_count(row[f"{cell}_count"]) for cell in p.CELLS},
+                **{f"{cell}_positives": parse_count(row[f"{cell}_positive"]) for cell in p.CELLS},
                 reference_epoch=int(row["epoch"]), reference_hash=row["model_hash"],
                 reference_data_hash="", reference_path=str(arch), reference_sha256=references[0]["sha256"],
                 reference_protocol=row["data_protocol"] + "/" + row["protocol_id"],
```

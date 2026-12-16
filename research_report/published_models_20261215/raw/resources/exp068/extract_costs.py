import csv
import hashlib
import json
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

COMMIT = "c8675ae2923c15b6965884b140b5b646690cd95e"
OVERNIGHT = "research_reports/2026-11-03_overnight_AB/"
COMPLETE = "research_reports/2026-11-03_mdmt_five_seed_completion/"
ARMS = {
    "A0": "M3oE", "HYPERGATE": "HyperGate", "AUTOIFS": "AutoIFS",
    "GAUSSIAN_A1": "M3oE Gaussian A1", "C_MIX": "M3oE C_MIX", "P01": "M3oE P01",
    "C_MIX_P01_SERIAL_V1": "M3oE C_MIX + P01",
}
METRIC_FIELDS = {
    "worker_seconds": "worker_seconds",
    "training_seconds": "training_seconds",
    "physical_worker_seconds": "physical_worker_seconds",
    "train_gpu_event_ms": "training_gpu_event_ms",
    "training_gpu_event_ms": "training_gpu_event_ms",
    "validation_seconds": "validation_seconds",
    "validation_wall_seconds": "validation_seconds",
    "validation_gpu_event_ms": "validation_gpu_event_ms",
    "peak_reserved_bytes": "peak_cuda_reserved_bytes",
    "peak_cuda_reserved_bytes": "peak_cuda_reserved_bytes",
    "peak_memory_bytes": "peak_cuda_allocated_bytes",
    "peak_cuda_allocated_bytes": "peak_cuda_allocated_bytes",
    "peak_cuda_bytes": "peak_cuda_allocated_bytes",
    "rss_peak_bytes": "peak_host_rss_bytes",
    "optimizer_steps": "batch_updates",
    "optimizer_calls": "published_optimizer_calls",
    "steps": "batch_updates",
    "original_exposures": "sample_exposures",
    "original_rows": "sample_exposures",
    "sample_exposures": "sample_exposures",
    "label_exposures": "label_exposures",
    "extra_views": "extra_view_rows",
}
MAX_FIELDS = {"peak_cuda_reserved_bytes", "peak_cuda_allocated_bytes", "peak_host_rss_bytes"}
METRICS = tuple(dict.fromkeys(METRIC_FIELDS.values()))


def read_csv(path):
    with Path(path).open(newline="") as source:
        return [(n, row) for n, row in enumerate(csv.DictReader(source), start=2)]


def git_blob(path):
    content = Path(path).read_bytes()
    return hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()


def history_key(row):
    return (row["dataset"], row["arm"], row["seed"], row["key"], row["configuration"],
            row["source_result_sha256"])


def key(row):
    return (row["dataset"], row["arm"], row["seed"])


assert git_blob("ENDPOINTS.csv") == "a3d7aa3e2035f0b7ff55406e260fc59c880ba254"
assert git_blob("COSTS.csv") == "4202c198990770d3d513d07ab9642c8efc238bd3"
assert git_blob("NEW_TRAINING_COST_SUMMARY.csv") == "c1c8437ebcaf517981d0746b0d27a3f7a9463ca2"
assert git_blob("five_seed_costs.csv") == "f9028502b4925d589a9238dbc1efba416ea487db"
parameters = json.loads(Path("parameters.json").read_text())
endpoints = defaultdict(list)
for number, row in read_csv("ENDPOINTS.csv"):
    if row["checkpoint"] == "selected" and row["split"] == "test":
        endpoints[key(row)].append((number, row))
assert len(endpoints) == 70 and sum(map(len, endpoints.values())) == 110

cost_history = {}
cost_new = {}
physical = defaultdict(list)
for line, row in read_csv("COSTS.csv"):
    if row["cost_origin"] == "historical_reuse" and row["cost_role"] in ("new_training", "historical_reference"):
        history_id = history_key(row)
        assert history_id not in cost_history
        cost_history[history_id] = (line, row)
    elif row["cost_origin"] == "new_training":
        assert row["trajectory_id"] not in cost_new
        cost_new[row["trajectory_id"]] = (line, row)
    elif row["cost_origin"] == "physical_launch_including_RAM_IPC":
        physical[key(row)].append((line, row))

control = {}
for line, row in read_csv("five_seed_costs.csv"):
    if row["cost_role"] == "historical_control_reference":
        control_id = (row["dataset"], row["seed"], row["run_hash"], row["config_hash"])
        assert control_id not in control
        control[control_id] = (line, row)

output = []
for (dataset, arm, seed), selected in sorted(endpoints.items()):
    current = selected[0][1]
    trajectory = current["trajectory_id"]
    assert all(row["trajectory_id"] == trajectory == row["independent_run_id"] for _, row in selected)
    model, used_source = ARMS[arm], OVERNIGHT + "COSTS.csv"
    count, trainable, reuse_trainable, param_source = parameters[f"{dataset}/{arm}"]
    if arm in ("A0", "GAUSSIAN_A1"):
        line, cost = control[(dataset, seed, trajectory, current["config_hash"])]
        assert cost["run_hash"] == current["key"]
        if seed in ("2022", "2024"):
            expected_trial = ("S1", "C") if arm == "A0" else ("S2", "G1" if dataset == "movielens" else "G2")
        else:
            expected_trial = ("S5", "A0" if arm == "A0" else "A1")
        assert (cost["stage"], cost["trial"]) == expected_trial
        used_source = COMPLETE + "costs.csv"
        scope = f"Original {cost['stage']}/{cost['trial']} archived cost"
    elif arm in ("P01", "C_MIX"):
        line, cost = cost_history[history_key(current)]
        scope = "Original historical worker cost reused by EXP068"
    else:
        line, cost = cost_new[trajectory]
        assert key(cost) == (dataset, arm, seed)
        scope = "EXP068 logical worker cost" + (" (search and reuse)" if arm == "AUTOIFS" else "")
    record = {
        "row_scope": "trajectory", "dataset": dataset, "arm": arm, "model": model, "seed": seed,
        "n": 1, "estimators": "|".join(sorted(row["estimator"] for _, row in selected)),
        "trajectory_id": trajectory, "config_sha256": current["config_hash"],
        "endpoint_csv_lines": "|".join(str(number) for number, _ in selected),
        "total_parameters": count, "trainable_parameters_initial": trainable,
        "trainable_parameters_reuse": reuse_trainable, "parameter_count_source": param_source,
        "cost_scope": scope, "cost_source": used_source, "cost_source_lines": str(line),
        "cost_source_commit": COMMIT,
    }
    for current_field, final_field in METRIC_FIELDS.items():
        if cost.get(current_field, "") != "":
            assert final_field not in record
            record[final_field] = cost[current_field]
    if physical_rows := physical[(dataset, arm, seed)]:
        assert arm in ("HYPERGATE", "AUTOIFS", "C_MIX_P01_SERIAL_V1")
        assert all(row["job_id"] == f"{dataset}.{arm}.s{seed}" for _, row in physical_rows)
        expected = 60 if arm == "AUTOIFS" else 50
        assert len(physical_rows) == expected
        assert {int(row["commit_index"]) for _, row in physical_rows} == set(range(1, expected + 1))
        record["physical_worker_seconds"] = sum(Decimal(row["physical_worker_seconds"]) for _, row in physical_rows)
        record["physical_cost_csv_lines"] = "|".join(str(n) for n, _ in physical_rows)
    output.append(record)

grouped = defaultdict(list)
for record in output:
    grouped[(record["dataset"], record["arm"])].append(record)
summary = {(r["dataset"],r["arm"]): (n, r) for n, r in read_csv("NEW_TRAINING_COST_SUMMARY.csv")}
for group, rows in grouped.items():
    assert {r["seed"] for r in rows} == {str(y) for y in range(2022, 2027)}
    copied = ("dataset","arm","model","estimators","total_parameters","trainable_parameters_initial",
              "trainable_parameters_reuse","parameter_count_source","cost_source","cost_source_commit")
    assert all(all(r[k] == rows[0][k] for k in copied) for r in rows)
    cohort = {k: rows[0][k] for k in copied}
    cohort.update(row_scope="five_seed_total_or_peak", n=len(rows),
                  cost_scope=" | ".join(sorted({r["cost_scope"] for r in rows})),
                  cost_source_lines="|".join(r["cost_source_lines"] for r in rows))
    for field in METRICS:
        if all(field in row for row in rows):
            values = [Decimal(row[field]) for row in rows]
            cohort[field] = max(values) if field in MAX_FIELDS else sum(values)
    if group in summary:
        line, published = summary[group]
        assert int(published["n"]) == cohort["n"]
        assert abs(Decimal(published["total_worker_seconds"]) - cohort["worker_seconds"]) < Decimal("0.00000001")
        assert int(published["batch_updates"]) == cohort["batch_updates"]
        assert int(published["label_exposures"]) == cohort["label_exposures"]
        if published["published_adam_calls"]:
            assert int(published["published_adam_calls"]) == cohort["published_optimizer_calls"]
        assert Decimal(published["peak_allocated_mib"]) * (1024 ** 2) == cohort["peak_cuda_allocated_bytes"]
        cohort["published_summary_csv_line"] = line
    output.append(cohort)

fields = (
    "row_scope","dataset","arm","model","seed","n","estimators","trajectory_id","config_sha256",
    "endpoint_csv_lines","total_parameters","trainable_parameters_initial","trainable_parameters_reuse",
    "parameter_count_source","cost_scope",*METRICS,"cost_source","cost_source_lines",
    "physical_cost_csv_lines","published_summary_csv_line","cost_source_commit",
)
output_file = Path(sys.argv[1])
with output_file.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fields)
    writer.writeheader()
    writer.writerows(output)
assert len(output) == 84
print(f"Wrote {len(endpoints)} trajectories and {len(grouped)} five-seed summaries")

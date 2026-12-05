"""Build the approved KuaiRand summaries from completed Validation trajectories."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

REPO = Path(__file__).resolve().parents[2]
REPORT = REPO / "research_report/kuairand_diagnosis_20261205"
SEEDS = tuple(range(2022, 2027))
EPOCHS = tuple(range(1, 51))
CLEAN, GD0, GD02 = "B0_REF_CLEAN", "B0_REF_GD0", "REF_GD02_ATTACHED"
B1, B2 = "B1_GD0_DETACH_EMB", "B2_GD02_DETACH_EMB"
A1, A2 = "A1_M3_HG_PROTO", "A2_HG_SHADOW_EMA"
ONLINE, FIXED = "online", "fixed_ema"
SHADOWS = ("ema_equiv", "ema_fast")
REFERENCE_ARMS = {arm: (ONLINE, FIXED) for arm in (CLEAN, GD0, GD02)}
NEW_ARMS = {B1: (ONLINE, FIXED), B2: (ONLINE, FIXED),
            A1: (ONLINE, *SHADOWS), A2: (ONLINE, *SHADOWS)}
ARMS = REFERENCE_ARMS | NEW_ARMS
COUNTS = (2692, 246232, 1843)
POSITIVES = (245, 101, 51644, 27460, 1063, 829)
COVERED = {CLEAN: 0, GD0: 172782, GD02: 262234, B1: 172782, B2: 262234,
           A1: 0, A2: 0}
EXPOSURE = 2_006_132
CURRENT_DATA_HASH = "d04c8460dea7b817ff99f30e4bb38922dece4b284b86ff46502c98ea1f33dca3"
CELLS = tuple(f"d{d}t{t}" for d in range(3) for t in range(2))
DOMAINS = tuple(f"domain{d}_macro" for d in range(3))
TASKS = tuple(f"task{t}_macro" for t in range(2))
POOLED = ("task0_pooled", "task1_pooled")
SCOPES = ("macro", *CELLS, *DOMAINS, *TASKS, *POOLED)
TRAFFIC = "sample_weighted_cell_auc"
POOLED_AUC = "pooled_task_mean_auc"
METRICS = tuple(f"{scope}_{metric}" for scope in SCOPES for metric in ("auc", "logloss")) + (
    TRAFFIC, POOLED_AUC, "sample_weighted_cell_logloss", "pooled_logloss", "worst_cell_auc"
)
MECHANISM_METRICS = ("d0t0_auc", "d0t1_auc", "domain0_macro_auc")
HASH = re.compile(r"[0-9a-f]{64}")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def near(left, right):
    return math.isclose(left, right, rel_tol=0, abs_tol=1e-12)


def metric_values(row):
    parsed = {key: float(row[key]) for key in METRICS}
    for key, value in parsed.items():
        upper = 1 if key.endswith("_auc") else math.inf
        require(math.isfinite(value) and 0 <= value <= upper, f"Invalid {key}: {value}")
    for i, cell in enumerate(CELLS):
        for name, alias, expected in (("n", "count", COUNTS[i // 2]),
                                       ("positives", "positive", POSITIVES[i])):
            key = f"{cell}_{name}"
            value = float(row[key] if key in row else row[f"{cell}_{alias}"])
            require(value == expected, f"Invalid population at {key}: {value}")
            parsed[key] = int(value)
    for metric in ("auc", "logloss"):
        cells = [parsed[f"{cell}_{metric}"] for cell in CELLS]
        for d, scope in enumerate(DOMAINS):
            require(near(parsed[f"{scope}_{metric}"], mean(cells[2*d:2*d+2])), scope)
        for t, scope in enumerate(TASKS):
            require(near(parsed[f"{scope}_{metric}"], mean(cells[t::2])), scope)
        require(near(parsed[f"macro_{metric}"], mean(cells)), f"macro {metric}")
        weighted = sum(n * mean(cells[2*d:2*d+2]) for d, n in enumerate(COUNTS)) / sum(COUNTS)
        require(near(parsed[f"sample_weighted_cell_{metric}"], weighted), f"weighted {metric}")
        pooled_key = POOLED_AUC if metric == "auc" else "pooled_logloss"
        require(near(parsed[pooled_key], mean(parsed[f"{s}_{metric}"] for s in POOLED)), pooled_key)
    return parsed


def canonical(row):
    require(row["split"] == "validation", f"Unexpected split: {row['split']}")
    require(row.get("dataset", "kuairand") == "kuairand", "Unexpected dataset")
    arm, seed, epoch = row["arm"], int(row["seed"]), int(row["epoch"])
    require(arm in ARMS and seed in SEEDS and epoch in EPOCHS and row["readout"] in ARMS[arm],
            f"Unexpected arm/seed/readout/epoch: {arm}/{seed}/{row['readout']}/{epoch}")
    for field in ("model_hash", "init_hash", "row_order_hash"):
        require(HASH.fullmatch(row[field]), f"{arm}/{seed}/E{epoch}: invalid {field}")
    parsed = {"arm": arm, "seed": seed, "readout": row["readout"], "epoch": epoch,
              "split": "validation", "dataset": "kuairand", **metric_values(row)}
    parsed.update({field: int(row[field]) for field in
                   ("updates", "optimizer_steps", "exposure_rows", "covered_rows")})
    updates = 1960 if arm in (A1, A2) else 49
    require(parsed["updates"] == updates and parsed["optimizer_steps"] == epoch * updates
            and parsed["exposure_rows"] == EXPOSURE and parsed["covered_rows"] == COVERED[arm],
            f"{arm}/{seed}/E{epoch}: inconsistent update, exposure or coverage counts")
    objective = row["train_objective"]
    if isinstance(objective, str):
        objective = json.loads(objective)
    require(isinstance(objective, dict) and "loss" in objective
            and all(isinstance(value, (int, float)) and math.isfinite(value)
                    for value in objective.values()), f"{arm}/{seed}/E{epoch}: invalid train objective")
    parsed["train_objective"] = json.dumps(objective, sort_keys=True)
    for field in ("train_seconds", "validation_seconds", "wall_seconds", "training_seconds"):
        value = float(row[field])
        require(math.isfinite(value) and value >= 0, f"{arm}/{seed}/E{epoch}: invalid {field}")
        parsed[field] = value
    return parsed | {key: value for key, value in row.items() if key not in parsed}


def peak(rows, field):
    return max(rows, key=lambda row: (row[field], -row["epoch"]))


def validated_groups(rows, arms):
    by_key = defaultdict(list)
    for row in rows:
        by_key[(row["arm"], row["readout"], row["seed"])].append(row)
    expected = {(arm, readout, seed) for arm in arms for readout in ARMS[arm] for seed in SEEDS}
    require(set(by_key) == expected, f"Missing groups: {sorted(expected - set(by_key))}. "
            f"Unexpected groups: {sorted(set(by_key) - expected)}.")
    for key, group in by_key.items():
        group.sort(key=lambda row: row["epoch"])
        require(tuple(row["epoch"] for row in group) == EPOCHS, f"Missing or duplicate epochs: {key}")
        for field in ("init_hash", "training_seconds"):
            require(len({row[field] for row in group}) == 1, f"{key}: inconsistent {field}")
    identity = ("init_hash", "row_order_hash", "updates", "exposure_rows", "covered_rows",
                "optimizer_steps", "train_objective", "train_seconds", "validation_seconds",
                "wall_seconds", "training_seconds")
    for arm in arms:
        for seed in SEEDS:
            online = by_key[arm, ONLINE, seed]
            for readout in ARMS[arm][1:]:
                group = by_key[arm, readout, seed]
                require(all(first[field] == second[field] for first, second in zip(online, group)
                            for field in identity), f"{arm}/{seed}/{readout}: inconsistent train identity")
    return by_key


def load_runs(root):
    rows, manifests = [], []
    for success in sorted(root.rglob("_SUCCESS.json")):
        receipt = read_json(success)
        arm, seed = receipt["arm"], int(receipt["seed"])
        require(arm in NEW_ARMS and seed in SEEDS, f"Unexpected run: {success}")
        path = success.with_name("validation_epochs.csv")
        csv_digest = sha256(path)
        require(receipt["complete"] and receipt["epochs"] == len(EPOCHS)
                and receipt["csv_sha256"] == csv_digest, f"Invalid completion receipt: {success}")
        job_rows = [canonical(row) for row in read_csv(path)]
        fields = ("arm", "seed", "dataset", "split", "data_hash", "source_hash", "config_hash",
                  "init_hash", "trajectory_id", "training_seconds")
        require(receipt["row_count"] == len(job_rows) and receipt["data_hash"] == CURRENT_DATA_HASH
                and receipt["test_access_count"] == 0
                and all(row[field] == receipt[field] for row in job_rows for field in fields)
                and all(int(row["test_access_count"]) == 0 for row in job_rows),
                f"Rows or data identity do not match completion receipt: {path}")
        rows.extend(job_rows)
        manifests.append({"path": str(success.relative_to(root)), "sha256": sha256(success),
                          "validation_csv_sha256": csv_digest, "receipt": receipt})
    return rows, manifests


def validate_matched_training(groups):
    for seed in SEEDS:
        for reference, detached in ((GD0, B1), (GD02, B2)):
            if (reference, ONLINE, seed) not in groups:
                continue
            archived = groups[reference, ONLINE, seed]
            current = groups[detached, ONLINE, seed]
            fields = ("init_hash", "row_order_hash", "optimizer_steps", "exposure_rows", "covered_rows")
            require(all(old[field] == new[field] for old, new in zip(archived, current) for field in fields),
                    f"Training identity differs from {reference} for {detached}/{seed}")
        require(all(first["row_order_hash"] == second["row_order_hash"]
                    for first, second in zip(groups[A1, ONLINE, seed], groups[A2, ONLINE, seed])),
                f"A1 and A2 Train ordering differs for {seed}")


def summary(values):
    avg, sd = mean(values), stdev(values)
    half_width = 2.776445 * sd / math.sqrt(len(SEEDS))
    return {"mean": avg, "sd": sd, "ci95_lo": avg - half_width, "ci95_hi": avg + half_width}


def stage_rows(groups, selected):
    seed_rows, summaries = [], []
    for arm, readout in dict.fromkeys(key[:2] for key in groups):
        for stage in ("E10", "selected", "E50"):
            bucket = []
            for seed in SEEDS:
                key = (arm, readout, seed)
                row = selected[key] if stage == "selected" else groups[key][int(stage[1:]) - 1]
                bucket.append({"arm": arm, "readout": readout, "stage": stage, "seed": seed,
                               "epoch": row["epoch"], "model_hash": row["model_hash"],
                               **{m: row[m] for m in METRICS},
                               "training_seconds": row["training_seconds"]})
            seed_rows.extend(bucket)
            epochs = [row["epoch"] for row in bucket]
            summaries.append({"arm": arm, "readout": readout, "stage": stage, "n": len(bucket),
                              "epoch_min": min(epochs), "epoch_max": max(epochs),
                              "epoch_mean": mean(epochs), "epoch_sd": stdev(epochs),
                              **{m: mean(row[m] for row in bucket) for m in METRICS},
                              "training_seconds_mean": mean(row["training_seconds"] for row in bucket)})
    return seed_rows, summaries


def comparisons(has_gd02):
    for readout in (FIXED, ONLINE):
        for label, new, ref in (("b1_vs_clean", B1, CLEAN), ("b1_vs_attached_d0", B1, GD0),
                                ("b2_vs_clean", B2, CLEAN), ("b2_vs_b1", B2, B1),
                                ("attached_d0_vs_clean", GD0, CLEAN)):
            yield f"{label}_{readout}", new, readout, ref, readout
        if has_gd02:
            yield f"b2_vs_attached_d02_{readout}", B2, readout, GD02, readout
            yield f"attached_d02_vs_clean_{readout}", GD02, readout, CLEAN, readout
    for readout in SHADOWS:
        yield f"hypergate_{readout}_vs_online", A2, readout, A2, ONLINE
    for readout in (ONLINE, *SHADOWS):
        yield f"a1_{readout}_vs_clean_fixed_ema", A1, readout, CLEAN, FIXED
        yield f"a1_{readout}_vs_a2_online", A1, readout, A2, ONLINE
    yield "protocol_gap_total", A2, ONLINE, CLEAN, ONLINE
    yield "protocol_gap_explained", A1, ONLINE, CLEAN, ONLINE
    yield "protocol_gap_residual", A2, ONLINE, A1, ONLINE


def paired_rows(selected):
    per_seed, summaries = [], []
    for label, arm, readout, ref_arm, ref_readout in comparisons(
        (GD02, ONLINE, SEEDS[0]) in selected
    ):
        key = {"comparison": label, "arm": arm, "readout": readout,
               "reference_arm": ref_arm, "reference_readout": ref_readout}
        bucket = []
        for seed in SEEDS:
            new = selected[arm, readout, seed]
            ref = selected[ref_arm, ref_readout, seed]
            bucket.append({**key, "seed": seed, "epoch": new["epoch"],
                           "reference_epoch": ref["epoch"],
                           **{m: new[m] - ref[m] for m in METRICS}})
        per_seed.extend(bucket)
        for metric in METRICS:
            deltas = [row[metric] for row in bucket]
            auc = metric.endswith("_auc")
            summaries.append({**key, "metric": metric, "n": len(deltas),
                              "arm_mean": mean(selected[arm, readout, s][metric] for s in SEEDS),
                              "reference_mean": mean(selected[ref_arm, ref_readout, s][metric] for s in SEEDS),
                              **{f"delta_{k}": v for k, v in summary(deltas).items()},
                              "positive_seed_count": sum(d > 0 for d in deltas) if auc else "",
                              "improved_seed_count": sum(d > 0 if auc else d < 0 for d in deltas)})
    by_key = {(row["comparison"], row["seed"]): row for row in per_seed}
    for seed in SEEDS:
        total, explained, residual = (by_key[f"protocol_gap_{part}", seed]
                                      for part in ("total", "explained", "residual"))
        for metric in MECHANISM_METRICS:
            require(near(total[metric], explained[metric] + residual[metric]),
                    f"Protocol gap does not decompose for {seed}/{metric}")
    return per_seed, summaries


def retention_rows(paired_summary):
    by_key = {(row["comparison"], row["metric"]): row for row in paired_summary}
    result = []
    for readout in (FIXED, ONLINE):
        for metric in MECHANISM_METRICS:
            original = by_key[f"attached_d0_vs_clean_{readout}", metric]["delta_mean"]
            detached = by_key[f"b1_vs_clean_{readout}", metric]["delta_mean"]
            result.append({"readout": readout, "metric": metric, "attached_gain_mean": original,
                           "detached_gain_mean": detached,
                           "retained_fraction": detached / original if original > 0 else ""})
    return result


def asynchrony_rows(groups):
    per_seed, summaries = [], []
    for arm, readout in dict.fromkeys(key[:2] for key in groups):
        bucket = []
        for seed in SEEDS:
            group = groups[arm, readout, seed]
            unified = peak(group, "macro_auc")
            domain_peaks = [peak(group, f"{d}_auc") for d in DOMAINS]
            cell_peaks = [peak(group, f"{c}_auc") for c in CELLS]
            u = unified["macro_auc"]
            d = mean(row[f"{name}_auc"] for row, name in zip(domain_peaks, DOMAINS))
            c = mean(row[f"{name}_auc"] for row, name in zip(cell_peaks, CELLS))
            require(d >= u - 1e-12 and c >= d - 1e-12, f"U <= D <= C failed: {arm}/{readout}/{seed}")
            row = {"arm": arm, "readout": readout, "seed": seed, "unified_epoch": unified["epoch"],
                   "unified_auc": u, "domain_oracle_auc": d, "cell_oracle_auc": c,
                   "domain_minus_unified": d - u, "cell_minus_unified": c - u,
                   "cell_minus_domain": c - d}
            for name, point in zip(DOMAINS + CELLS, domain_peaks + cell_peaks):
                row[f"{name}_peak_epoch"] = point["epoch"]
                row[f"{name}_peak_auc"] = point[f"{name}_auc"]
            bucket.append(row)
        per_seed.extend(bucket)
        output = {"arm": arm, "readout": readout, "n": len(bucket)}
        for field in bucket[0]:
            if field in ("arm", "readout", "seed"):
                continue
            for stat, value in summary([row[field] for row in bucket]).items():
                output[f"{field}_{stat}"] = value
        summaries.append(output)
    return per_seed, summaries


def cost_rows(groups, manifests, reference_costs):
    new_costs = {(m["receipt"]["arm"], int(m["receipt"]["seed"])): m["receipt"] for m in manifests}
    result = []
    for arm, readout, seed in groups:
        if readout != ONLINE:
            continue
        key = (arm, seed)
        group = groups[arm, readout, seed]
        base = {"arm": arm, "seed": seed, "origin": "run" if key in new_costs else "archive",
                "training_seconds": group[-1]["training_seconds"],
                "validation_seconds": sum(row["validation_seconds"] for row in group),
                "wall_seconds": sum(row["wall_seconds"] for row in group),
                "optimizer_steps": group[-1]["optimizer_steps"],
                "exposure_rows": sum(row["exposure_rows"] for row in group),
                "covered_rows": sum(row["covered_rows"] for row in group)}
        if key in reference_costs:
            base.update(reference_costs[key])
        else:
            receipt = new_costs[key]
            fields = ("training_seconds", "validation_seconds", "optimizer_steps", "exposure_rows", "covered_rows")
            require(all(near(base[field], receipt[field]) for field in fields),
                    f"Cost totals differ from successful receipt: {arm}/{seed}")
            base.update(wall_seconds=receipt["wall_seconds"], device=receipt["device"],
                        device_name=receipt["device_name"],
                        validation_readouts_per_epoch=len(ARMS[arm]), wall_time_scope="current trajectory")
        result.append(base)
    return result


def hypergate_identity(groups, anchor):
    require(all(row["split"] == "validation" and row["arm"] == A2 and row["readout"] == ONLINE
                for row in anchor), "Unexpected EXP068 scope")
    archive = {(int(row["seed"]), int(row["epoch"])): row for row in anchor}
    require(len(archive) == len(anchor) == len(SEEDS) * len(EPOCHS), "Incomplete EXP068 archive")
    result = []
    for seed in SEEDS:
        for row in groups[A2, ONLINE, seed]:
            key = (seed, row["epoch"])
            archived = archive[key]
            result.append({"seed": seed, "epoch": row["epoch"], "model_hash": row["model_hash"],
                           **{m: row[m] - float(archived[m]) for m in METRICS}})
    return result


def build(runs, references, output):
    receipt_path = references / "reuse_manifest.json"
    reuse = read_json(receipt_path)
    input_paths = [references / "reference_validation_epochs.csv",
                   references / "hypergate_online_anchor.csv"]
    for path in input_paths:
        require(sha256(path) == reuse["outputs"][path.name], f"Archive digest mismatch: {path}")
    rows = [canonical(row) for row in read_csv(input_paths[0])]
    for row in rows:
        require(row["arm"] in REFERENCE_ARMS, "Unexpected arm in reference CSV")
    new_rows, manifests = load_runs(runs)
    rows.extend(new_rows)
    arms = (CLEAN, GD0, B1, B2, A1, A2) + ((GD02,) if reuse["same_coverage_gd02"] else ())
    rows.sort(key=lambda r: (arms.index(r["arm"]), ARMS[r["arm"]].index(r["readout"]),
                             r["seed"], r["epoch"]))
    groups = validated_groups(rows, arms)
    validate_matched_training(groups)
    selected = {key: peak(group, "macro_auc") for key, group in groups.items()}
    for key, group in groups.items():
        for row in group:
            best_epoch = selected[key]["epoch"]
            if "best_epoch" in row and row["best_epoch"] != "":
                require(int(row["best_epoch"]) == best_epoch, f"Selected epoch differs: {key}")
            row["best_epoch"] = best_epoch
            row["selected"] = int(row["epoch"] == best_epoch)
    for item in manifests:
        receipt = item["receipt"]
        require(set(receipt["selected"]) == set(ARMS[receipt["arm"]]), "Missing selected readout in receipt")
        for readout, point in receipt["selected"].items():
            row = selected[receipt["arm"], readout, receipt["seed"]]
            require(all(point[field] == row[field] for field in ("epoch", "model_hash", "macro_auc")),
                    f"Selected state differs from completion receipt: {item['path']}/{readout}")
    stage_seed, stages = stage_rows(groups, selected)
    pair_seed, pairs = paired_rows(selected)
    async_seed, asynchrony = asynchrony_rows(groups)
    costs = {(row["arm"], row["seed"]): row for row in reuse["costs"]}
    trajectory_costs = cost_rows(groups, manifests, costs)
    a2_identity = hypergate_identity(groups, read_csv(input_paths[1]))
    output.mkdir(parents=True, exist_ok=True)
    tables = {
        "validation_epochs.csv": rows,
        "selected_summary.csv": [row for row in stages if row["stage"] == "selected"],
        "stage_seed.csv": stage_seed, "stage_summary.csv": stages,
        "paired_seed.csv": pair_seed, "paired_summary.csv": pairs,
        "gain_retention.csv": retention_rows(pairs),
        "asynchrony_seed.csv": async_seed, "asynchrony.csv": asynchrony,
        "trajectory_costs.csv": trajectory_costs, "a2_online_identity.csv": a2_identity,
    }
    for name, content in tables.items():
        write_csv(output / name, content)
    write_json(output / "run_manifest.json",
               {"split": "validation", "test_access_count": 0, "seeds": SEEDS,
                "selection": "max macro_auc, earliest exact tie", "epoch_count": len(EPOCHS),
                "reuse_manifest_sha256": sha256(receipt_path), "runs": manifests,
                "outputs": {name: sha256(output / name) for name in tables}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="Root with completed run receipts")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--references", type=Path, default=REPORT)
    args = parser.parse_args()
    build(args.runs, args.references, args.output)


if __name__ == "__main__":
    main()

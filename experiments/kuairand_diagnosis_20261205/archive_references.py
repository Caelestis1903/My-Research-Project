"""Extract the approved Validation-only reference rows from pinned archives."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
from collections import defaultdict
from pathlib import Path

from . import build_tables as tables

CLEAN_COMMIT = "ffa3de067fcda5a1293af83a465d741e069493f1"
GAUSSIAN_COMMIT = "c8675ae2923c15b6965884b140b5b646690cd95e"
HYPERGATE_COMMIT = "9e682f3e3f608c7d63c2e9306b8657b16d822541"
CLEAN_REPORT = "research_reports/2026-11-06_ema_mechanism"
GAUSSIAN_REPORT = "research_reports/2026-11-04_gaussian_domain_coverage"
HYPERGATE_REPORT = "research_reports/2026-11-03_overnight_AB"
HISTORY = Path("/home/xzf/Code/phase0-3")
CURRENT_MANIFEST = HISTORY / "artifacts/history_information_20261124/DATA_MANIFEST.json"
CLEAN_RAW = HISTORY.with_name("phase0-3_ema_mechanism_20261106") / (
    "artifacts/ema_mechanism_20261106/attempt1/runs"
)
GAUSSIAN_RAW = HISTORY.with_name("phase0-3_gaussian_coverage") / (
    "artifacts/gaussian_domain_coverage_20261104/attempt1/runs"
)
EXP068_ZST = HISTORY.with_name("phase0-3_overnight_ab") / HYPERGATE_REPORT / "VALIDATION_CURVES.csv.zst"
CLEAN, GD0, GD02 = tables.CLEAN, tables.GD0, tables.GD02
CONFIG = {"batch_size": 40960, "eval_batch_size": 40960, "epochs": 50, "lr": 0.01,
          "weight_decay": 1e-5, "betas": [0.9, 0.999], "eps": 1e-8, "rho": 0.995}


def read_git(commit, path, receipts, expected=None):
    data = subprocess.check_output(["git", "-C", str(tables.REPO), "show", f"{commit}:{path}"])
    digest = hashlib.sha256(data).hexdigest()
    if expected:
        tables.require(digest == expected, f"Archive digest mismatch: {commit}:{path}")
    receipts[path] = {"commit": commit, "sha256": digest}
    return data


def csv_rows(data):
    return csv.DictReader(io.StringIO(data.decode()))


def data_identity(data):
    bases = ("dataset", "split_id", "raw_sha256", "encoder_hash", "scaler_hash",
             "preprocessing_fit", "train_domain_counts")
    identity = {key: data[key] for key in bases}
    identity["array_hashes"] = {key: data["array_hashes"][key]
                                for key in ("train_x", "train_y", "val_x", "val_y")}
    for key in ("split_rows", "split_row_fingerprints", "split_row_id_hashes"):
        identity[key] = {split: data[key][split] for split in ("train", "validation")}
    return identity


def raw_epoch_records(arm, job_id):
    if arm == CLEAN:
        paths = sorted((CLEAN_RAW / job_id / "epochs").glob("E*.json"))
    else:
        paths = sorted((GAUSSIAN_RAW / job_id).glob("launch_*/epoch_*.json"))
    records = {}
    for path in paths:
        row = tables.read_json(path)
        epoch = row["epoch"]
        tables.require(row["job_id"] == job_id and epoch not in records, f"Raw identity: {path}")
        cost = row["cost"]
        updates = cost["real_adam_steps" if arm == CLEAN else "optimizer_steps"]
        tables.require(row["global_step"] == 49 * epoch and updates == 49, f"Raw update count: {path}")
        records[epoch] = row
    tables.require(tuple(sorted(records)) == tables.EPOCHS, f"Incomplete raw records: {job_id}")
    return records


def first_gaussian_trace(job_id, seed, domains):
    path = GAUSSIAN_RAW / job_id / "launch_1/batch_trace.jsonl"
    with path.open() as handle:
        batch = json.loads(handle.readline())
    key = f"GA31-R3|kuairand|{seed}|train|1|gaussian|1"
    expected_seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little") & ((1 << 63) - 1)
    tables.require(batch["global_step"] == batch["epoch"] == batch["batch"] == 1
                   and batch["rows"] == 40960 and tables.HASH.fullmatch(batch["original_row_hash"])
                   and [view["domain"] for view in batch["views"]] == domains
                   and all(view["key"] == key and view["seed"] == expected_seed
                           and tables.HASH.fullmatch(view["noise_hash"])
                           and tables.HASH.fullmatch(view["row_ids_hash"]) for view in batch["views"]),
                   f"EXP069 first draw identity: {path}")
    return {field: batch[field] for field in ("global_step", "rows", "original_row_hash", "views")}


def archive(output):
    receipts = {}
    clean_curves = read_git(CLEAN_COMMIT, f"{CLEAN_REPORT}/VALIDATION_CURVES.csv", receipts,
                            "d19ea38e233a12389515280b3d0dd0dd5f6c3487ca7f9e138119f233ea9171e7")
    gauss_curves = read_git(GAUSSIAN_COMMIT, f"{GAUSSIAN_REPORT}/VALIDATION_CURVES.csv", receipts,
                            "ac62eb75319b066e25af906445966c5e69dcab61272a6eaa5f934579a6772a71")
    hg_curves = read_git(HYPERGATE_COMMIT, f"{HYPERGATE_REPORT}/VALIDATION_CURVES.csv", receipts,
                         "b84e403b5eff44acf99320eddc2a1745868a8fbadef69361c1e764dc300ac2e7")
    clean_costs = read_git(CLEAN_COMMIT, f"{CLEAN_REPORT}/COSTS.csv", receipts)
    gauss_costs = read_git(GAUSSIAN_COMMIT, f"{GAUSSIAN_REPORT}/COSTS.csv", receipts)
    clean_data = json.loads(read_git(CLEAN_COMMIT, f"{CLEAN_REPORT}/DATA_MANIFEST.json", receipts))
    clean_run = json.loads(read_git(CLEAN_COMMIT, f"{CLEAN_REPORT}/RUN_MANIFEST.json", receipts))
    gauss_run = json.loads(read_git(GAUSSIAN_COMMIT, f"{GAUSSIAN_REPORT}/RUN_MANIFEST.json", receipts))

    current = tables.read_json(CURRENT_MANIFEST)["kuairand"]
    clean_data = clean_data["kuairand"]
    gauss_data = gauss_run["prepared"]["data"]
    current_identity = data_identity(current)
    for historical in (clean_data, gauss_data):
        tables.require(current_identity == data_identity(historical), "Archive Train/Validation data mismatch")
    tables.require(current["data_hash"] == tables.CURRENT_DATA_HASH, "Unexpected current data hash")

    gauss_arms = {"G-D0": GD0, "G-D02": GD02}
    clean_jobs = {j["seed"]: j for j in clean_run["jobs"]
                  if j["dataset"] == "kuairand" and j["objective"] == "clean"}
    gauss_jobs = {(gauss_arms[j["arm"]], j["seed"]): j for j in gauss_run["prepared"]["jobs"]
                  if j["dataset"] == "kuairand" and j["arm"] in gauss_arms}
    curves = defaultdict(list)
    for row in csv_rows(clean_curves):
        if row["dataset"] == "kuairand" and row["objective"] == "clean" and row["readout_id"] in ("online", "F"):
            curves[CLEAN, int(row["seed"])].append(row)
    for row in csv_rows(gauss_curves):
        if row["arm"] in gauss_arms and row["estimator"] in (tables.ONLINE, tables.FIXED):
            curves[gauss_arms[row["arm"]], int(row["seed"])].append(row)

    costs = {(CLEAN, int(row["seed"])): row for row in csv_rows(clean_costs)
             if row["dataset"] == "kuairand" and row["objective"] == "clean"}
    for row in csv_rows(gauss_costs):
        if row["arm"] in gauss_arms and row["cost_origin"] == "new_training":
            costs[gauss_arms[row["arm"]], int(row["seed"])] = row
    cost_records, trajectories, reference_rows = [], [], []
    first_traces = {}
    for arm in tables.REFERENCE_ARMS:
        for seed in tables.SEEDS:
            is_clean = arm == CLEAN
            key = (arm, seed)
            job = clean_jobs[seed] if is_clean else gauss_jobs[key]
            config = job["config"]
            tables.require(all(config[field] == value for field, value in CONFIG.items()), f"Protocol mismatch: {key}")
            if is_clean:
                tables.require(config["rho_by_physical_shadow"]["F"] == 0.995
                               and config["steps_per_epoch"] == 49 and config["parameter_count"] == 1614254,
                               f"Clean fixed EMA identity: {key}")
            else:
                tables.require(config["target_domains"] == ([0] if arm == GD0 else [0, 2])
                               and config["precision"] == "float32"
                               and config["lambda_aug"] == 0.5 and config["kappa"] == 0.1
                               and not (config["fused"] or config["foreach"] or config["amsgrad"])
                               and job["protocol"]["selection"]["split"] == "validation",
                               f"Gaussian protocol mismatch: {key}")
            job_id = job["job_id"]
            source_hash = clean_run["identity"]["source_files_hash"] if is_clean else job["source_hash"]
            trajectory_id = job["online_trajectory_id" if is_clean else "trajectory_id"]
            config_hash = clean_run["manifest_hash"] if is_clean else job["config_hash"]
            raw = raw_epoch_records(arm, job_id)
            total = costs[key]
            cost_record = {"arm": arm, "seed": seed, "training_seconds": float(total["training_seconds"]),
                           "validation_seconds": float(total["validation_seconds"]),
                           "wall_seconds": float(total["wall_seconds" if is_clean else "worker_seconds"]),
                           "exposure_rows": int(total["original_rows"]),
                           "covered_rows": int(total["extra_views"]),
                           "optimizer_steps": int(total["real_adam_steps" if is_clean else "optimizer_steps"]),
                           "validation_readouts_per_epoch": 5 if is_clean else 2,
                           "wall_time_scope": "archived trajectory including original diagnostics" if is_clean
                                              else "sum of archived committed worker time"}
            cost_records.append(cost_record)
            tables.require(cost_record["optimizer_steps"] == 2450
                           and cost_record["exposure_rows"] == tables.EXPOSURE * 50
                           and cost_record["covered_rows"] == tables.COVERED[arm] * 50,
                           f"Historical trajectory budget mismatch: {key}")
            trajectories.append({"arm": arm, "seed": seed, "job_id": job_id,
                                 "source_hash": source_hash, "config_hash": config_hash,
                                 "config_hash_scope": "experiment manifest" if is_clean else "job config",
                                 "data_hash": job["data_hash"], "trajectory_id": trajectory_id,
                                 "raw_epoch_log_root": str((CLEAN_RAW if is_clean else GAUSSIAN_RAW) / job_id)})
            if not is_clean:
                trace = first_gaussian_trace(job_id, seed, config["target_domains"])
                first_traces[arm, seed] = trace
                trajectories[-1]["target_domains"] = config["target_domains"]
                trajectories[-1]["first_batch_trace"] = trace
            for row in curves[key]:
                epoch = int(row["epoch"])
                original = raw[epoch]
                raw_readout = row["readout_id" if is_clean else "estimator"]
                readout = tables.FIXED if raw_readout == "F" else raw_readout
                model_hash = row["state_hash" if is_clean else "model_hash"]
                metric_values = tables.metric_values(row)
                original_metrics = tables.metric_values(original["validation"][raw_readout])
                tables.require(model_hash == original["model_hash"][raw_readout]
                               and all(tables.near(metric_values[k], v) for k, v in original_metrics.items()),
                               f"Raw scalar or state mismatch: {key}/{epoch}/{raw_readout}")
                if is_clean:
                    tables.require(row["init_hash"] == original["init_hash"]
                                   and row["order_hash"] == original["order_hash"]
                                   and int(row["global_step"]) == original["global_step"],
                                   f"Clean curve and receipt disagree: {key}/{epoch}")
                cost = original["cost"]
                objective = ({"loss": original["training_loss"], "real_loss": original["clean_loss"]}
                             if is_clean else original["train_objective"])
                reference_rows.append(tables.canonical({
                    "arm": arm, "seed": seed, "readout": readout, "epoch": epoch, "split": "validation",
                    **metric_values, "model_hash": model_hash, "init_hash": original["init_hash"],
                    "row_order_hash": original["order_hash"], "updates": 49,
                    "optimizer_steps": original["global_step"], "exposure_rows": cost["original_rows"],
                    "covered_rows": cost["extra_views"], "train_objective": objective,
                    "train_seconds": cost["training_seconds"], "validation_seconds": cost["validation_seconds"],
                    "wall_seconds": cost["wall_seconds" if is_clean else "worker_seconds"],
                    "training_seconds": cost_record["training_seconds"], "source_hash": source_hash,
                    "config_hash": config_hash, "data_hash": job["data_hash"], "trajectory_id": trajectory_id,
                    "origin": "archive", "source_job_id": job_id,
                }))

    groups = tables.validated_groups(reference_rows, tables.REFERENCE_ARMS)
    selected_epochs = {arm: {} for arm in tables.REFERENCE_ARMS}
    expected_epochs = {CLEAN: ((44, 33), (18, 50), (40, 50), (50, 50), (43, 47)),
                       GD0: ((21, 25), (31, 44), (41, 43), (37, 38), (37, 50))}
    for seed in tables.SEEDS:
        gd0, gd02 = first_traces[GD0, seed], first_traces[GD02, seed]
        tables.require(gd0["original_row_hash"] == gd02["original_row_hash"]
                       and gd0["views"][0] == gd02["views"][0], f"EXP069 common-d0 draw mismatch: {seed}")
        clean_rows = groups[CLEAN, tables.ONLINE, seed]
        for arm in tables.REFERENCE_ARMS:
            other = groups[arm, tables.ONLINE, seed]
            identity_fields = ("init_hash", "row_order_hash", "optimizer_steps")
            tables.require(all(x[field] == y[field] for x, y in zip(clean_rows, other)
                               for field in identity_fields), f"{arm}/{seed}: unmatched archived trajectory")
            best = []
            for readout in tables.REFERENCE_ARMS[arm]:
                group = groups[arm, readout, seed]
                chosen = tables.peak(group, "macro_auc")["epoch"]
                best.append(chosen)
                for row in group:
                    row["best_epoch"] = chosen
                    row["selected"] = int(row["epoch"] == chosen)
            selected_epochs[arm][seed] = best
            if arm in expected_epochs:
                tables.require(tuple(best) == expected_epochs[arm][seed - tables.SEEDS[0]],
                               f"{arm}/{seed}: archived selection mismatch")

    def hg_rows(data):
        rows = []
        for row in csv_rows(data):
            if row["dataset"] == "kuairand" and row["arm"] == "HYPERGATE" and row["stage"] == "train":
                rows.append({"arm": tables.A2, "seed": int(row["seed"]), "epoch": int(row["epoch"]),
                             "readout": tables.ONLINE, "split": "validation", **tables.metric_values(row)})
        return sorted(rows, key=lambda row: (row["seed"], row["epoch"]))

    anchor = hg_rows(hg_curves)
    tables.require([(row["seed"], row["epoch"]) for row in anchor]
                   == [(seed, epoch) for seed in tables.SEEDS for epoch in tables.EPOCHS],
                   "EXP068 HyperGate Validation coverage mismatch")
    compressed_sha = tables.sha256(EXP068_ZST)
    tables.require(compressed_sha == "f402dcb76cdcb54892776fb520b2747d7c4906200d50959eac3ed2a01ad2d57d",
                   "EXP068 compressed Validation archive digest mismatch")
    zstd = Path("/home_new/xzf/envs/miniconda3/bin/zstd")
    tables.require(anchor == hg_rows(subprocess.check_output([zstd, "-dc", EXP068_ZST])),
                   "EXP068 Git and compressed HyperGate Validation curves differ")
    receipts[str(EXP068_ZST)] = {"sha256": compressed_sha}
    output.mkdir(parents=True, exist_ok=True)
    tables.write_csv(output / "reference_validation_epochs.csv", reference_rows)
    tables.write_csv(output / "hypergate_online_anchor.csv", anchor)
    tables.write_json(output / "reuse_manifest.json", {
        "split": "validation", "test_access_count": 0, "same_coverage_gd02": True,
        "current_data_hash": current["data_hash"], "frozen_data_identity": current_identity,
        "reference_data_hashes": {"EXP071": clean_data["data_hash"], "EXP069": gauss_jobs[GD0, 2022]["data_hash"]},
        "reference_optimizer_and_ema": CONFIG,
        "archive_sources": receipts, "costs": cost_records, "trajectories": trajectories,
        "selected_epochs_online_fixed_ema": selected_epochs,
        "outputs": {name: tables.sha256(output / name) for name in
                    ("reference_validation_epochs.csv", "hypergate_online_anchor.csv")},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=tables.REPORT)
    archive(parser.parse_args().output)

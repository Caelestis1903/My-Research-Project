"""Authenticate all R10 endpoints and build the registered paired tables."""

import csv
from collections import defaultdict
from decimal import Decimal
from itertools import product
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev

from . import models, provenance as p, selection

OUT = p.REPORT / "tables"
T5 = 2.7764451051977987
COMPARISON_METRICS = (
    "macro_auc", "macro_logloss", "sample_weighted_cell_auc", "sample_weighted_cell_logloss",
    "pooled_task_mean_auc", "pooled_logloss",
    *(f"{cell}_{metric}" for cell in p.CELLS for metric in ("auc", "logloss")),
)
NORMALIZED_CELLS = {
    "macro": ("macro_auc", "macro_logloss"),
    "traffic": ("sample_weighted_cell_auc", "sample_weighted_cell_logloss"),
    "pooled_task_mean": ("pooled_task_mean_auc", None),
    "pooled": (None, "pooled_logloss"),
    **{cell: (f"{cell}_auc", f"{cell}_logloss") for cell in p.CELLS},
}
SHARED_LABELS = {
    "A00": ("A0", "fixed_ema", "A00", "fixed_ema"),
    "M3OE_FIXED1_ADAPTED": ("A0", "online", "M3OE_FIXED1_ADAPTED", "online"),
    "HYPERGATE": ("HYPERGATE", "", "HYPERGATE", "online"),
    "AUTOIFS": ("AUTOIFS", "", "AUTOIFS", "online"),
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    p.require(bool(rows), f"Empty verified output: {path.name}")
    fields = list(dict.fromkeys(field for row in rows for field in row))
    staged = path.with_suffix(".tmp")
    with staged.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        file.flush()
        os.fsync(file.fileno())
    staged.replace(path)


def validate_metrics(values):
    p.require(set((*p.METRICS, *p.COUNTS)) == set(values) and all(math.isfinite(v) for v in values.values())
              and all(values[f"{cell}_positives"] + values[f"{cell}_negative"] == values[f"{cell}_n"]
                      for cell in p.CELLS), "Malformed six-cell endpoint metrics")


def authenticated_cache(dataset, frozen):
    path = p.REPORT / f"test_cache_{dataset}.json"
    data = p.read_json(path)
    core = {k: v for k, v in data.items() if k != "cache_hash"}
    p.require(data["cache_hash"] == p.digest(core) and data["dataset"] == dataset and data["split"] == "test"
              and data["session"] == frozen["session"] and data["freeze_hash"] == frozen["freeze_hash"]
              and data["source_hash"] == frozen["source_hash"] and data["source_openings"] == data["test_access_count"] == 1,
              f"Frozen Test cache identity differs: {dataset}")
    source = p.read_json(p.file_ref(p.plan()["test_data_contract"]["v3_resolved_protocol"]))["datasets"][dataset]
    verification = data["verification"]
    p.require(verification["include_test"] is True and verification["preprocessing_fit"] == "train_only"
              and all(verification[key] == source[key] for key in ("raw_sha256", "encoder_hash", "scaler_hash"))
              and verification["array_hashes"] == {key: source["array_hashes"][key] for key in ("test_x", "test_y")}
              and all(verification[key] == {"test": source[key]["test"]}
                      for key in ("split_row_fingerprints", "split_row_id_hashes", "split_rows")),
              f"Test cache source pins differ: {dataset}")
    return data, p.sha_file(path)


def read_trajectory(key, item, frozen, cache, cache_sha):
    dataset, arm, seed = key
    root = Path(item["path"])
    p.require(root.resolve() == root and root.parent == p.run_root(key), f"Invalid attempt path: {root}")
    receipt = p.read_json(root / "validation_frozen.json")
    manifest = p.read_json(root / "run_manifest.json")
    success = p.read_json(root / "_SUCCESS.json")
    test = p.read_json(root / "test_selected.json")
    access = p.read_json(root / "test_access.json")
    p.require(
        receipt["complete"] is True and success["complete"] is True
        and item["receipt_sha256"] == p.sha_file(root / "validation_frozen.json") == success["validation_receipt_sha256"]
        and receipt["manifest_sha256"] == p.sha_file(root / "run_manifest.json")
        and success["test_receipt_sha256"] == p.sha_file(root / "test_selected.json")
        and all(row["key"] == list(key) and row["session"] == frozen["session"]
                for row in (receipt, manifest, success, test, access))
        and all(row["saved_weights"] == 0 for row in (receipt, manifest, success, test))
        and receipt["test_access_count"] == manifest["test_access_count"] == 0
        and success["test_access_count"] == test["test_access_count"] == access["test_access_count"] == 1
        and test["split"] == "test" and receipt["split"] == "validation" and success["selected_readouts"] == 5
        and test["validation_freeze_hash"] == access["freeze_hash"] == frozen["freeze_hash"]
        and test["endpoint_rule"] == "selected" and test["cache_hash"] == access["cache_hash"] == cache["cache_hash"]
        and test["cache_receipt_sha256"] == cache_sha and access["status"] == "TEST_INFERENCE_CLAIMED"
        and receipt["source_hash"] == manifest["source_hash"] == frozen["source_hash"]
        and receipt["init_hash"] == p.expected_init(key) and receipt["row_order_digest"] == p.expected_order(key)
        and manifest["config"] == p.config(key) and receipt["epochs"] == len(p.EPOCHS),
        f"Frozen result identity differs: {p.key_id(key)}",
    )
    expected_selected = item["selected"]
    p.require(expected_selected == receipt["selected"]
              and set(expected_selected) == set(test["selected"]) == set(p.READOUTS),
              f"Frozen readout roster differs: {p.key_id(key)}")
    p.require(p.replay_parity(key, expected_selected[p.FAST]) == receipt["incumbent_parity"],
              f"Historical selected replay parity differs: {p.key_id(key)}")

    common = dict(dataset=dataset, arm=arm, seed=seed, trajectory_id=receipt["trajectory_id"],
                  freeze_hash=frozen["freeze_hash"])
    val_rows, orders = [], []
    times = dict(train_seconds=0., validation_seconds=0., wall_seconds=0.)
    peaks = defaultdict(int)
    winners = {}
    for epoch in p.EPOCHS:
        path = root / f"epoch_{epoch:03d}.json"
        p.require(receipt["epoch_sha256"][str(epoch)] == p.sha_file(path), f"Epoch digest differs: {path}")
        row = p.read_json(path)
        train, estimates = row["train"], row["evaluations"]
        p.require(row["epoch"] == epoch and row["test_access_count"] == 0
                  and set(estimates) == set(p.READOUTS) and row["evaluation_kernel"] == models.eval_kernel(dataset, epoch)
                  and train["optimizer_steps"] == epoch * manifest["config"]["steps_per_epoch"]
                  and train["exposure_rows"] == p.TRAIN_ROWS[dataset], f"Epoch record identity differs: {path}")
        orders.append(train["row_order_hash"])
        times["train_seconds"] += train["train_seconds"]
        for field in ("validation_seconds", "wall_seconds"):
            times[field] += row[field]
        for field, value in row["resources"].items():
            peaks[field] = max(peaks[field], value)
        if dataset == p.KUAI and epoch in (1, 3):
            wd_record = p.wd_reference()["references"][p.r5.WD][str(seed)]
            p.r5.verify_fixed1_parity(
                wd_record, receipt["wd_parity"][str(epoch)],
                {name: dict(estimate, init_hash=receipt["init_hash"], row_order_hash=train["row_order_hash"])
                 for name, estimate in estimates.items()}, train, epoch,
            )
        for name, estimate in estimates.items():
            values = {k: v for k, v in estimate.items() if k != "model_hash"}
            validate_metrics(values)
            entry = dict(**common, readout=name, epoch=epoch, split="validation", test_access_count=0,
                         model_hash=estimate["model_hash"], evaluation_kernel=row["evaluation_kernel"],
                         validation_seconds=row["validation_seconds"], wall_seconds=row["wall_seconds"],
                         **values, **{k: v for k, v in train.items() if not isinstance(v, (dict, list))})
            if name not in winners or entry["macro_auc"] > winners[name]["macro_auc"]:
                winners[name] = entry
            val_rows.append(entry)

    p.require(p.digest(orders) == receipt["row_order_digest"], f"Final order digest differs: {p.key_id(key)}")
    validation, tests = [], []
    for name in p.READOUTS:
        sel, tst = expected_selected[name], test["selected"][name]
        p.require(all(sel[field] == tst[field] for field in
                      ("readout", "selected_epoch", "selected_model_hash", "component_hashes", "component_roles"))
                  and sel["component_roles"] == list(selection.STATE_ROLES[name])
                  and sel["selected_model_hash"] == selection.model_hash(sel["component_hashes"])
                  and winners[name]["epoch"] == sel["selected_epoch"]
                  and winners[name]["model_hash"] == sel["selected_model_hash"]
                  and all(winners[name][metric] == value for metric, value in sel["metrics"].items())
                  and tst["evaluation_kernel"] == winners[name]["evaluation_kernel"]
                  and tst["inference_passes"] == 1
                  and tst["evaluation_rows"] == cache["verification"]["split_rows"]["test"],
                  f"Selected checkpoint/Test inference differs: {p.key_id(key)}/{name}")
        validate_metrics(tst["metrics"])
        selected = dict(**common, readout=name, selected_epoch=sel["selected_epoch"],
                        selected_model_hash=sel["selected_model_hash"],
                        model_hash=sel["selected_model_hash"], evaluation_kernel=tst["evaluation_kernel"],
                        component_hashes=json.dumps(sel["component_hashes"]), endpoint_rule="selected")
        validation.append(dict(**selected, split="validation", test_access_count=0, **sel["metrics"]))
        tests.append(dict(**selected, split="test", test_access_count=1, cache_hash=cache["cache_hash"], **tst["metrics"]))
    cost = dict(**common, **times, **peaks, gpu_uuid=receipt["gpu_uuid"],
                test_seconds=test["test_seconds"], optimizer_steps=receipt["optimizer_steps"],
                epochs=receipt["epochs"], batch_size=manifest["config"]["batch_size"],
                test_access_count=1, saved_weights=0, root=str(root))
    return receipt, val_rows, validation, tests, cost


def wide_rows(rows, expected):
    out = {}
    for row in rows:
        if row["checkpoint"] != "selected" or row["split"] not in ("test", "validation"):
            continue
        key = row["dataset"], row["split"], row["arm"], row["model_kind"], int(row["seed"])
        if key not in expected:
            continue
        p.require(key not in out, f"Duplicate wide source endpoint: {key}")
        out[key] = row
    p.require(out.keys() == expected, f"Missing wide source endpoints: {sorted(expected - out.keys())}")
    return out


def long_rows(rows, refs):
    out = defaultdict(dict)
    for row in rows:
        if (row["checkpoint_rule"] == "selected" and row["split"] in ("test", "validation")
                and row["cell"] in NORMALIZED_CELLS and row["arm"] in refs
                and row["readout"] == refs[row["arm"]]):
            key = row["dataset"], row["split"], row["arm"], int(row["seed"])
            values = out[key]
            p.require(row["cell"] not in values, f"Duplicate long source endpoint: {key} {row['cell']}")
            values[row["cell"]] = row
    return out


def parse_count(value):
    count = Decimal(value)
    p.require(count.is_finite() and count >= 0 and count == count.to_integral_value(),
              f"Invalid historical count: {value}")
    return int(count)


def normalize_long(rows):
    p.require(set(rows) == set(NORMALIZED_CELLS), "Historical six-cell/aggregate coverage differs")
    metrics = {}
    identity = set()
    for cell, (auc, ll) in NORMALIZED_CELLS.items():
        row = rows[cell]
        identity.add((row["epoch"], row["model_hash"], row["trajectory_id"], row["data_hash"]))
        for field, value in ((auc, row["auc"]), (ll, row["logloss"])):
            if field:
                metrics[field] = float(value)
        if cell in p.CELLS:
            metrics.update({f"{cell}_n": parse_count(row["support"]),
                            f"{cell}_positives": parse_count(row["positive"])})
    p.require(len(identity) == 1, "Historical per-cell selected checkpoint identity disagrees")
    return metrics, rows["macro"]


def historical_rows():
    """Verify pinned scalar endpoint records after Test evaluation has completed."""
    references = p.plan()["historical_test_references"]
    arch, published, s5, corroborating = (p.file_ref(record) for record in references)
    archive_keys = {
        (dataset, split, arm, model_kind, seed)
        for dataset, split, seed in product(p.DATASETS, ("validation", "test"), p.SEEDS)
        for arm, model_kind, _, _ in SHARED_LABELS.values()
    }
    archive_keys.update((p.ML, split, "GAUSSIAN_A1", "fixed_ema", seed)
                        for split, seed in product(("validation", "test"), p.SEEDS))
    published_keys = {key for key in archive_keys if key[1] == "test" and key[2] in ("HYPERGATE", "AUTOIFS")}
    arch_rows = wide_rows(read_csv(arch), archive_keys)
    published_rows = wide_rows(read_csv(published), published_keys)
    definitions = {name: definition[3] for name, definition in SHARED_LABELS.items()}
    definitions.update(A21="fixed_ema", A22="fixed_ema")
    s5_rows = long_rows(read_csv(s5), definitions)
    ah_rows = long_rows(read_csv(corroborating), {key: "fixed_ema" for key in ("A00", "A21", "A22")})
    out = defaultdict(dict)

    for dataset, split, seed in product(p.DATASETS, ("validation", "test"), p.SEEDS):
        for label, readout in definitions.items():
            key = (dataset, split, label, seed)
            normalized, source = normalize_long(s5_rows[key])
            if label in SHARED_LABELS:
                original_arm, original_readout, _, _ = SHARED_LABELS[label]
                original_key = (dataset, split, original_arm, original_readout, seed)
                original = arch_rows[original_key]
                p.require(all(float(original[metric]) == normalized[metric] for metric in COMPARISON_METRICS)
                          and all(parse_count(original[f"{cell}_count"]) == normalized[f"{cell}_n"]
                                  and parse_count(original[f"{cell}_positive"]) == normalized[f"{cell}_positives"]
                                  for cell in p.CELLS), f"EXP068 scalar endpoint differs from the EXP080 reuse: {key}")
                if split == "test" and label in ("HYPERGATE", "AUTOIFS"):
                    published_row = published_rows[original_key]
                    fields = (*COMPARISON_METRICS, *(f"{cell}_{count}" for cell in p.CELLS
                                                    for count in ("count", "positive")))
                    p.require(all(published_row[field] == original[field] for field in fields)
                              and published_row["data_protocol"] == original["data_protocol"],
                              f"Historical published Test endpoint differs: {key}")
                record = references[0]
                protocol = original["data_protocol"] + "/" + original["protocol_id"]
            else:
                record = references[2]
                protocol = "EXP080/FROZEN_HISTORICAL_POPULATION" if split == "test" else "EXP080/Validation"
            if split == "validation" and label in ("A00", "A21", "A22"):
                alternative, _ = normalize_long(ah_rows[key])
                p.require(normalized == alternative, f"EXP080 A-history corroboration differs: {key}")
            out[(dataset, split)][(label, readout, seed)] = dict(
                **normalized, reference_epoch=int(source["epoch"]), reference_hash=source["model_hash"],
                reference_data_hash=source["data_hash"], reference_path=record["path"],
                reference_sha256=record["sha256"], reference_protocol=protocol,
            )
        if dataset == p.ML:
            row = arch_rows[dataset, split, "GAUSSIAN_A1", "fixed_ema", seed]
            out[(dataset, split)][("GAUSSIAN_A1_G_D0", "fixed_ema", seed)] = dict(
                **{field: float(row[field]) for field in COMPARISON_METRICS},
                **{f"{cell}_n": parse_count(row[f"{cell}_count"]) for cell in p.CELLS},
                **{f"{cell}_positives": parse_count(row[f"{cell}_positive"]) for cell in p.CELLS},
                reference_epoch=int(row["epoch"]), reference_hash=row["model_hash"],
                reference_data_hash="", reference_path=str(arch), reference_sha256=references[0]["sha256"],
                reference_protocol=row["data_protocol"] + "/" + row["protocol_id"],
            )
    return out


def paired_tables(endpoints, historical):
    index = {(row["dataset"], row["split"], row["arm"], row["readout"], row["seed"]): row for row in endpoints}
    pairs = []
    grouped = defaultdict(list)
    for row in endpoints:
        dataset, split, arm, readout, seed = (row[k] for k in ("dataset", "split", "arm", "readout", "seed"))
        incumbent_arm = p.INCUMBENTS[dataset]
        incumbents = []
        for ref_readout in dict.fromkeys((p.FAST, readout)):
            if (incumbent_arm, ref_readout) == (arm, readout):
                continue
            ref = index[dataset, split, incumbent_arm, ref_readout, seed]
            incumbents.append((incumbent_arm, ref_readout, dict(
                **{field: ref[field] for field in (*COMPARISON_METRICS, *p.COUNTS)},
                reference_epoch=ref["selected_epoch"], reference_hash=ref["selected_model_hash"],
                reference_data_hash="", reference_path=str(p.GLOBAL_FREEZE),
                reference_sha256=p.sha_file(p.GLOBAL_FREEZE), reference_protocol="R10 replay/selected",
            )))
        comparisons = incumbents + [
            (ref_arm, ref_readout, ref) for (ref_arm, ref_readout, ref_seed), ref in historical[dataset, split].items()
            if ref_seed == seed
        ]
        for ref_arm, ref_readout, ref in comparisons:
            p.require(all(row[field] == ref[field] for cell in p.CELLS
                          for field in (f"{cell}_n", f"{cell}_positives")),
                      f"Paired split cell supports differ: {dataset}/{split}/{arm}/{ref_arm}/s{seed}")
            lineage = dict(dataset=dataset, split=split, arm=arm, readout=readout,
                           reference_arm=ref_arm, reference_readout=ref_readout,
                           reference_path=ref["reference_path"], reference_sha256=ref["reference_sha256"],
                           reference_protocol=ref["reference_protocol"])
            for metric in COMPARISON_METRICS:
                candidate, reference = row[metric], ref[metric]
                delta = candidate - reference
                won = delta < 0 if metric.endswith("logloss") else delta > 0
                pair = dict(**lineage, seed=seed, metric=metric, candidate=candidate, reference=reference,
                            delta=delta, win=int(won), tie=int(delta == 0), selected_epoch=row["selected_epoch"],
                            reference_epoch=ref["reference_epoch"], selected_model_hash=row["selected_model_hash"],
                            reference_model_hash=ref["reference_hash"], reference_data_hash=ref["reference_data_hash"])
                pairs.append(pair)
                grouped[(*lineage.values(), metric)].append(pair)

    summaries = []
    groups = ("dataset", "split", "arm", "readout", "reference_arm", "reference_readout",
              "reference_path", "reference_sha256", "reference_protocol", "metric")
    for key, rows in grouped.items():
        p.require({row["seed"] for row in rows} == set(p.SEEDS) and len(rows) == 5,
                  f"Five independent seed pairs required: {key}")
        deltas = [row["delta"] for row in rows]
        avg, sd = mean(deltas), stdev(deltas)
        margin = T5 * sd / math.sqrt(5)
        summaries.append(dict(
            zip(groups, key, strict=True), n=5, candidate_mean=mean(row["candidate"] for row in rows),
            candidate_sd=stdev(row["candidate"] for row in rows),
            reference_mean=mean(row["reference"] for row in rows), mean_delta=avg, sample_sd_delta=sd,
            ci95_low=avg - margin, ci95_high=avg + margin, wins=sum(row["win"] for row in rows),
            ties=sum(row["tie"] for row in rows),
        ))
    return pairs, summaries


def build():
    p.assert_no_weights()
    freeze = selection.verified_freeze(p.GLOBAL_FREEZE, p.read_json(p.GLOBAL_FREEZE))
    claim = p.read_json(p.REPORT / "TEST_ACCESS.json")
    p.require(claim["freeze_hash"] == freeze["freeze_hash"] and claim["session"] == freeze["session"]
              and claim["status"] == "TEST_ACCESS_CLAIMED"
              and tuple(claim["authorization"]) == p.APPROVALS and claim["endpoint_rule"] == "selected"
              and claim["adaptive_changes_after_test"] is False, "Test access claim differs from Validation freeze")
    cache = {dataset: authenticated_cache(dataset, freeze) for dataset in p.DATASETS}
    epochs, validation, tests, costs = [], [], [], []
    receipts = {}
    for item in freeze["trajectories"]:
        key = tuple(item["key"])
        receipt, epoch_rows, val_rows, test_rows, trajectory_cost = read_trajectory(
            key, item, freeze, *cache[key[0]],
        )
        receipts[key] = receipt
        epochs.extend(epoch_rows)
        validation.extend(val_rows)
        tests.extend(test_rows)
        costs.append(trajectory_cost)
    p.require((len(receipts), len(epochs), len(validation), len(tests)) == (35, 8750, 175, 175)
              and sum(len(row["wd_parity"]) for row in receipts.values()) == 20
              and sum(row["incumbent_parity"] is not None for row in receipts.values()) == 10
              and selection.validation_ranking(receipts) == freeze["ranking"],
              "Result coverage, frozen Validation ranking or required replay proofs differ")
    paired, summary = paired_tables(validation + tests, historical_rows())
    OUT.mkdir(exist_ok=True)
    tables = {
        "validation_epochs.csv": epochs, "validation_selected.csv": validation, "test_selected.csv": tests,
        "paired_seed.csv": paired, "paired_summary.csv": summary, "trajectory_costs.csv": costs,
    }
    for name, rows in tables.items():
        write_csv(OUT / name, rows)
    availability = dict(
        complete=True, verified=True, seeds=list(p.SEEDS), validation_epochs=1750,
        completed_trajectories=35, validation_readout_rows=len(epochs), validation_selected_readouts=len(validation),
        test_selected_readouts=len(tests), validation_test_access_count=0, test_access_count=35,
        test_access_by_dataset={dataset: sum(cost["dataset"] == dataset for cost in costs) for dataset in p.DATASETS},
        test_cache_source_openings=dict.fromkeys(p.DATASETS, 1), saved_weights=0,
        warmup_wd_parity_proofs=20, incumbent_validation_parity_proofs=10,
        freeze_hash=freeze["freeze_hash"], validation_winners=freeze["winners"], best_tuned=freeze["best_tuned"],
        tables={name: dict(rows=len(rows), sha256=p.sha_file(OUT / name)) for name, rows in tables.items()},
    )
    p.write_json(OUT / "availability.json", availability)
    print(json.dumps(availability, indent=2))


if __name__ == "__main__":
    build()

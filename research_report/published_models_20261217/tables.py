"""Rebuild the published baseline tables from archived scalar receipts."""

import argparse
import csv
from functools import cache
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
from statistics import stdev
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))

from research_report.published_models_20261215 import tables as historical
from research_report.published_models_20261215.tables import (
    CELLS, DATASETS, GROUP_ID, IDENTITY_FIELDS, METRICS, PAIR_ID, PROTOCOL, REGIONS,
    SEEDS, SUPPORT, check_support, digest, measures, paired_summary, require, sha, summary, write_csv,
)

SOURCE = "published_models_20261217"
COMMIT = "912c88a9f94437d816093df8d75fd6384565014b"
EXPERIMENT = Path("experiments") / SOURCE
EXP068 = Path("experiments/mdmt_history_information_20261103")
HISTORY = historical.HERE.relative_to(ROOT)
MODELS = ("MMoE", "PLE", "STAR", "MultiFS")
SUBDESIGN = dict(zip(MODELS, ("MTL", "MTL", "STAR", "MULTIFS")))
ROUTES = {"mtl": ((0, None), (1, None), (2, None)), "mdr": ((None, 0), (None, 1))}
ROUTING = dict(zip(MODELS, ("mtl", "mtl", "mdr", "mdr")))
HISTORICAL_MODELS = (
    *(("EXP068", model, arm, estimator) for (arm, estimator), model in historical.REFERENCES.items()),
    *((historical.PUBLISHED_SOURCE, model, model, "online") for model in
      ("MGOE", "MMFI", "MPT-Rec", "STEM", "HiNet", "SDSP", "AREAD")),
)
HISTORY_FILES = {
    HISTORY / "final/test_seed_metrics.csv": "08b9a9cadb522a57e899ff548ddad5c50fc367064fd9a2386ab015d75150e9c9",
    HISTORY / "tables/seed_metrics.csv": "b14fcd1e7fa43846f1a5a586158a3b908b3d58b95e33c06475dc429dcdb5b805",
}
KEY = (*GROUP_ID, "seed")
MEASURE_FIELDS = tuple(f"{region}_{metric}" for region in REGIONS for metric in METRICS)
BASE_METRICS = tuple(f"{region}_{metric}" for region in (*CELLS, "macro") for metric in METRICS)
SPLIT_IDS = {"split_row_fingerprint": "split_row_fingerprints", "split_row_id_hash": "split_row_id_hashes"}
HISTORICAL_IDS = (
    "historical_source_commit", "historical_endpoint_blob", "historical_csv_line",
    "historical_csv_url", "historical_source_result", "historical_source_result_sha256",
)
PROVENANCE = (
    "endpoint_id", "selected_epoch", "configuration_sha256", "source_sha256", "state_sha256",
    "result_path", "result_sha256", "configuration_path", "authorization_receipt",
    "population_receipt", "source_receipt", "events_path", "test_receipt_sha256", *SPLIT_IDS,
    "validation_macro_auc", "validation_macro_logloss", "validation_split_row_fingerprint",
    "validation_split_row_id_hash", "history_final_row", "history_audit_row",
    "history_validation_row", "history_population_raw_sha256", *HISTORICAL_IDS,
)
FIT_PHASES = ("setup", "search", "search_validation", "final", "final_validation")
TEST_PHASES = ("restoration", "evaluation")
TIMES = ("seconds", "accelerator_seconds")
PEAKS = ("process_peak_rss_bytes", "accelerator_peak_allocated_bytes", "accelerator_peak_reserved_bytes")
COUNTS = ("rows", "labels", "updates")
DOMAINS = ("d0", "d1", "d2")
DOMAIN_PAIRS = tuple(combinations(DOMAINS, 2))
EXTENDED_EPOCHS = 75
PAPER = {
    ("movielens", "MMoE"): (75.35, 76.96, 76.58, 78.73, 73.19, 74.63, 75.90, 51.27),
    ("movielens", "PLE"): (75.42, 76.23, 75.87, 78.32, 72.73, 72.49, 75.18, 56.49),
    ("movielens", "STAR"): (75.89, 76.85, 76.87, 78.47, 73.68, 74.70, 76.08, 51.11),
    ("kuairand", "MMoE"): (62.03, 60.19, 68.81, 70.91, 64.08, 64.32, 65.05, 44.07),
    ("kuairand", "PLE"): (58.56, 53.48, 68.08, 69.39, 63.63, 63.32, 62.74, 54.05),
    ("kuairand", "STAR"): (64.12, 62.96, 64.91, 66.32, 65.73, 64.28, 64.72, 44.68),
}


def json_cell(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def read_json(path):
    try:
        return json.loads(path.read_bytes())
    except (ValueError, OSError) as error:
        raise ValueError(f"{path}: {error}") from error


def same(record, expected, context):
    for field, value in expected.items():
        actual = record.get(field)
        matches = field in record and type(actual) is type(value) and actual == value
        if matches and isinstance(value, (dict, list)):
            matches = json_cell(actual) == json_cell(value)
        require(matches, f"{context}: inconsistent {field}")


def number(value, context):
    require(type(value) in (int, float) and math.isfinite(value), f"{context}: expected a finite number")
    return value


def integer(value, context, minimum=0):
    require(type(value) is int and value >= minimum, f"{context}: expected an integer >= {minimum}")
    return value


def close(actual, expected, context, *, abs_tol=1e-14):
    require(math.isclose(number(actual, context), expected, abs_tol=abs_tol, rel_tol=0),
            f"{context}: {actual!r} differs from {expected!r}")


def sha256_id(value, context):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), f"{context}: invalid SHA-256")


@cache
def git_bytes(path):
    result = subprocess.run(["git", "show", f"{COMMIT}:{path.as_posix()}"], cwd=ROOT, capture_output=True)
    require(result.returncode == 0, f"{COMMIT}:{path}: {result.stderr.decode().strip()}")
    return result.stdout


@cache
def source_paths(model):
    paths = [
        *(EXPERIMENT / name for name in (
            "__init__.py", "runner.py", "examples/train.py", "DESIGN.md", f"{SUBDESIGN[model]}_DESIGN.md",
            f"{model}/__init__.py", f"{model}/model.py", f"{model}/config.json",
        )),
        *(Path("experiments/published_models_20261215") / name for name in ("__init__.py", "data.py", "runner.py")),
        EXP068 / "__init__.py", EXP068 / "protocol.py",
        Path("research_plans/26-11-03/experiment_queue.yaml"), Path("requirements-phase0-3.lock"),
    ]
    if model != "MultiFS":
        paths.append(EXPERIMENT / "layers.py")
    vendor = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", COMMIT, "--", (EXP068 / "vendor").as_posix()],
        cwd=ROOT, text=True,
    ).splitlines()
    paths.extend(Path(path) for path in vendor if Path(path).suffix in {".py", ".json"})
    return paths


def approved_configs(source, model, context):
    same(source, {"repository_commit": COMMIT}, context)
    recorded = {key: value for key, value in source.items() if key != "sha256"}
    same(source, {"sha256": digest(recorded)}, context)
    files = source["files"]
    paths = source_paths(model)
    require(files.keys() == {path.as_posix() for path in paths}, f"{context}: inconsistent source file list")
    for path in paths:
        require(files[path.as_posix()] == hashlib.sha256(git_bytes(path)).hexdigest(),
                f"{context}: inconsistent source hash for {path}")
    config_path = EXPERIMENT / model / "config.json"
    same(source["explicit_config"], {"sha256": files[config_path.as_posix()]}, f"{context} explicit_config")
    config = json.loads(git_bytes(config_path))
    return [config["base"] | candidate for candidate in config["candidates"]]


def frozen_population():
    path = historical.POPULATION_PATH.relative_to(ROOT)
    return json.loads(git_bytes(path))["datasets"]


def region_values(metrics):
    return {
        f"{region}_{metric}": math.fsum(metrics[f"{cell}_{metric}"] for cell in cells) / len(cells)
        for region, cells in REGIONS.items() for metric in METRICS
    }


def validate_metrics(metrics, populations, dataset, role, context):
    for field in SUPPORT:
        integer(metrics[field], f"{context} {field}", minimum=1)
    for field in BASE_METRICS:
        number(metrics[field], f"{context} {field}")
    regions = region_values(metrics)
    for field, value in regions.items():
        if field in metrics:
            close(metrics[field], value, f"{context} {field}")
    checked = measures(regions | {field: metrics[field] for field in SUPPORT}, context)
    for cell in CELLS:
        field = f"{cell}_positive_rate"
        close(metrics[field], checked[field], f"{context} {field}")
    check_support(populations, dataset, role, checked, context)
    return checked


def historical_index(path, expected, role_filter=None):
    indexed = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for line, row in enumerate(csv.DictReader(handle), 2):
            identity = tuple(row[field] for field in GROUP_ID[:4])
            if identity not in HISTORICAL_MODELS or (role_filter and row["role"] != role_filter):
                continue
            row.update(seed=int(row["seed"]), selected_epoch=int(row["selected_epoch"]))
            key = tuple(row[field] for field in KEY)
            require(key not in indexed, f"{path}:{line} {key}: duplicate endpoint")
            indexed[key] = row, line
    require(indexed.keys() == expected, f"{path}: missing {sorted(expected - indexed.keys())}, "
            f"unexpected {sorted(indexed.keys() - expected)}")
    return indexed


def split_ids(population, role):
    return {field: population[identity][role] for field, identity in SPLIT_IDS.items()}


def load_historical(identities):
    final_path, audit_path = HISTORY_FILES
    for path, expected_hash in HISTORY_FILES.items():
        require(sha(ROOT / path) == expected_hash, f"{path}: inconsistent pinned SHA-256")
    test_keys = [(*model, dataset, "test", seed) for dataset in DATASETS
                 for model in HISTORICAL_MODELS for seed in SEEDS]
    final = historical_index(ROOT / final_path, set(test_keys), role_filter="test")
    audit = historical_index(ROOT / audit_path, {
        (*key[:5], role, key[-1]) for key in test_keys for role in ("test", "validation")
    })
    populations, references, endpoint_ids = {}, [], set()
    for key in test_keys:
        source, _, _, _, dataset, _, _ = key
        row, final_line = final[key]
        test, test_line = audit[key]
        validation, validation_line = audit[(*key[:5], "validation", key[-1])]
        context = f"{audit_path}:{test_line} and {final_path}:{final_line} {key}"
        same(row, {field: test[field] for field in (
            "endpoint_id", "selected_epoch", "state_sha256", "configuration_sha256", "source_sha256",
            *SPLIT_IDS,
        )}, context)
        endpoint = row["endpoint_id"]
        require(endpoint and endpoint not in endpoint_ids, f"{context}: missing or duplicate endpoint ID")
        endpoint_ids.add(endpoint)
        same(test, {field: validation[field] for field in (
            "selected_epoch", "selection_id", "state_sha256",
        )}, context)
        test_metrics = measures(test, context)
        validation_context = f"{audit_path}:{validation_line} {key} validation"
        validation_metrics = measures(validation, validation_context)
        for field in BASE_METRICS:
            require(float(row[field]) == test_metrics[field], f"{context}: inconsistent {field}")
        for record, metric_values, role in ((test, test_metrics, "test"),
                                            (validation, validation_metrics, "validation")):
            check_support(populations, dataset, role, metric_values, context)
            require(sum(metric_values[f"d{domain}t0_count"] for domain in range(3))
                    == identities[dataset]["split_rows"][role], f"{context}: inconsistent {role} split size")
            if source == historical.PUBLISHED_SOURCE:
                same(record, split_ids(identities[dataset], role) | {
                    "raw_sha256": identities[dataset]["raw_sha256"],
                }, context)
            else:
                same(record, dict.fromkeys(SPLIT_IDS, "") | {
                    "historical_source_commit": historical.EXP068_COMMIT,
                    "historical_endpoint_blob": historical.EXP068_BLOB,
                }, context)
                require(int(record["historical_csv_line"]) >= 2, f"{context}: missing original CSV row")
        provenance = {field: row[field] for field in PROVENANCE if field in row}
        for field in historical.PUBLISHED_RECEIPTS:
            if row[field]:
                provenance[field] = os.path.normpath(final_path.parent / row[field])
        references.append(dict(zip(KEY, key)) | test_metrics | region_values(test_metrics) | provenance | {
            "validation_macro_auc": validation_metrics["macro_auc"],
            "validation_macro_logloss": validation_metrics["macro_logloss"],
            **{f"validation_{field}": validation[field] for field in SPLIT_IDS},
            "history_final_row": f"{final_path}:{final_line}",
            "history_audit_row": f"{audit_path}:{test_line}",
            "history_validation_row": f"{audit_path}:{validation_line}",
            "history_population_raw_sha256": test["raw_sha256"],
        })
    return references, populations


class EventStream:
    def __init__(self, path):
        self.path = path
        self.lines = iter(enumerate(path.read_bytes().splitlines(), 1))
        self.line = 0
        self.location = str(path)

    def take(self, event, **expected):
        item = next(self.lines, None)
        scope = " ".join(f"{key}={expected[key]}" for key in ("index", "candidate", "seed", "stage", "epoch")
                         if key in expected)
        require(item is not None, f"{self.path}: missing {event} {scope}")
        self.line, content = item
        self.location = f"{self.path}:{self.line} {event} {scope}".rstrip()
        record = json.loads(content)
        same(record, {"event": event, **expected}, self.location)
        return {key: value for key, value in record.items() if key != "event"}

    def finish(self):
        item = next(self.lines, None)
        if item is not None:
            raise ValueError(f"{self.path}:{item[0]}: unexpected event after test_complete")


def read_cost(record, context):
    cost = {
        **{key: number(record[key], f"{context} {key}") for key in TIMES},
        **{key: integer(record[key], f"{context} {key}") for key in PEAKS},
    }
    for key in TIMES:
        require(cost[key] >= 0, f"{context} {key}: negative time")
    return cost


def total_cost(records):
    return {
        **{key: math.fsum(row[key] for row in records) for key in TIMES},
        **{key: max((row[key] for row in records), default=0) for key in PEAKS},
    }


def check_cost(record, expected, context):
    actual = read_cost(record, context)
    for key in TIMES:
        close(actual[key], expected[key], f"{context} {key}", abs_tol=1e-10)
    same(actual, {key: expected[key] for key in PEAKS}, context)


def cost_columns(phases):
    return {f"{phase}_{field}": value for phase, cost in phases.items()
            for field, value in cost.items() if field in (*TIMES, *PEAKS)}


def read_epoch(events, context, stage, epoch, train_counts, routes, steps, populations, dataset):
    record = events.take("epoch", **context, stage=stage, epoch=epoch)
    here = events.location
    metrics = validate_metrics(record["validation"], populations, dataset, "validation", here)
    counts = dict.fromkeys(COUNTS, 0)
    require(len(record["training"]) == len(routes), f"{here}: inconsistent member count")
    for route, ((domain, task), member) in enumerate(zip(routes, record["training"], strict=True)):
        location = f"{here} route={route}"
        domain_rows = [count if domain in (None, d) else 0 for d, count in enumerate(train_counts)]
        rows = sum(domain_rows)
        updates = integer(member["updates"], f"{location} updates", 1)
        steps[route] += updates
        same(member, {
            "route": route, "domain_rows": domain_rows, "rows": rows,
            "labels": rows * (2 if task is None else 1), "cumulative_updates": steps[route],
        }, location)
        for field in COUNTS:
            counts[field] += integer(member[field], f"{location} {field}", 1)
    training = read_cost(record["training_cost"], f"{here} training_cost")
    validation = read_cost(record["validation_cost"], f"{here} validation_cost")
    return record, metrics["macro_auc"], counts, training, validation


def mask_rows(ticket, search, first_final, positions, train_counts, schema, config):
    (hard_line, hard_location), (search_line, search_location), (final_line, final_location) = positions
    masked_rows = []
    require(len(ticket["members"]) == 2, f"{hard_location}: expected two tasks")
    columns = schema["columns"]
    for task, (hard, soft, final) in enumerate(zip(
            ticket["members"], search["training"], first_final["training"], strict=True)):
        context = f"{hard_location} task={task}"
        coverage = final["hard_ticket_coverage"]
        masked = coverage["masked_fields"]
        totals = [rows * len(columns) for rows in train_counts]
        require(coverage["total_fields"] == totals and len(masked) == len(totals),
                f"{final_location} task={task}: inconsistent field totals")
        soft = soft["search_diagnostics"]
        close(soft["temperature"], config["final_temp"], f"{search_location} task={task} temperature")
        close(hard["threshold"], number(soft["threshold"], context), f"{context} threshold")
        slots = integer(hard["total_slots"], f"{context} total_slots", 1)
        require(integer(hard["shared_retained"], context) <= slots, f"{context}: invalid shared_retained")
        for field in ("private_positive", "domain_retained", "private_only_retained", "union_difference"):
            for domain in DOMAINS:
                require(integer(hard[field][domain], f"{context} {field}.{domain}") <= slots,
                        f"{context}: {field}.{domain} exceeds total_slots")
        for domain, count, total in zip(DOMAINS, masked, totals, strict=True):
            location = f"{final_location} task={task} {domain}"
            require(integer(count, f"{location} masked_fields") <= total,
                    f"{location}: masked_fields exceeds total_fields")
            retained = hard["domain_retained"][domain]
            if retained == 0:
                require(count == total, f"{location}: zero retained slots require masked_fields == total_fields")
            elif retained == slots:
                require(count == 0, f"{location}: all slots retained require masked_fields == 0")
        pairs = {}
        private = hard["private_only_retained"]
        shared_selected = {hard["domain_retained"][domain] - private[domain] for domain in DOMAINS}
        require(len(shared_selected) == 1 and 0 <= next(iter(shared_selected)) <= hard["shared_retained"],
                f"{context}: inconsistent retained shared slots")
        for left, right in DOMAIN_PAIRS:
            pair = f"{left}_{right}"
            overlap = integer(hard["private_overlap"][pair], f"{context} private_overlap.{pair}")
            require(overlap <= min(private[left], private[right]), f"{context}: invalid overlap {pair}")
            pairs[f"{pair}_symmetric_difference"] = private[left] + private[right] - 2 * overlap
        sha256_id(hard["hard_ticket_sha256"], f"{context} hard_ticket_sha256")
        masked_rows.append({
            "task": task, "search_temperature": soft["temperature"], "search_threshold": soft["threshold"],
            **{key: hard[key] for key in ("threshold", "total_slots", "shared_retained",
                                         "rewind_step", "search_steps", "hard_ticket_sha256")},
            **{f"{domain}_{field}": hard[field][domain] for domain in DOMAINS for field in
               ("private_positive", "domain_retained", "private_only_retained", "union_difference")},
            **{f"{pair}_private_overlap": count for pair, count in hard["private_overlap"].items()},
            **pairs, "domain_sets_identical": not any(pairs.values()),
            "all_fields_retained": sum(masked) == 0, "all_fields_discarded": sum(masked) == sum(totals),
            "masked_fields": sum(masked), "total_fields": sum(totals),
            **{f"{domain}_{field}": value
               for domain, count, total in zip(DOMAINS, masked, totals, strict=True)
               for field, value in (("masked_fields", count), ("total_fields", total), ("masked_fraction", count / total))},
            "last_search_event_line": search_line, "hard_ticket_event_line": hard_line,
            "first_final_event_line": final_line,
        })
    return masked_rows


def replay_fit(events, candidate, seed, config, routes, population, populations, dataset):
    context = {"candidate": candidate, "seed": seed}
    search_epochs = config.get("search_epochs", 0)
    start = events.take("fit_start", **context, stage="search" if search_epochs else "final")
    here = events.location
    require(digest(start["config"]) == digest(config), f"{here}: inconsistent config")
    require(len(start["members"]) == len(routes), f"{here}: inconsistent member count")
    for route, ((domain, task), member) in enumerate(zip(routes, start["members"], strict=True)):
        same(member, {"route": route, "domain": domain, "task": task, "route_seed": seed + 100_000 * route},
             f"{here} route={route}")
        total = integer(member["total_parameters"], f"{here} route={route} total_parameters", 1)
        trainable = integer(member["trainable_parameters"], f"{here} route={route} trainable_parameters", 1)
        require(trainable <= total and member["geometry"], f"{here} route={route}: invalid member identity")
    parameter_count = sum(member["total_parameters"] for member in start["members"])
    same(start, {"total_parameters": parameter_count}, here)
    phases = {phase: [] for phase in FIT_PHASES}
    phases["setup"].append(read_cost(start["cost"], f"{here} setup"))
    train_counts = population["fingerprint"]["train_domain_counts"]
    steps = [0] * len(routes)
    totals = {stage: dict.fromkeys(COUNTS, 0) for stage in ("search", "final")}

    def take_epoch(stage, epoch):
        record, auc, counts, training, validation = read_epoch(
            events, context, stage, epoch, train_counts, routes, steps, populations, dataset,
        )
        for field in COUNTS:
            totals[stage][field] += counts[field]
        phases[stage].append(training)
        phases[f"{stage}_validation"].append(validation)
        return record, auc

    masks = []
    if search_epochs:
        for epoch in range(1, search_epochs + 1):
            search, _ = take_epoch("search", epoch)
            if epoch == config["rewind_epoch"]:
                rewind_steps = steps.copy()
        search_position = (events.line, events.location)
        ticket = events.take("hard_ticket", **context)
        hard_position = (events.line, events.location)
        phases["search"].append(read_cost(ticket["cost"], f"{events.location} transition"))
        require(len(ticket["members"]) == len(routes), f"{events.location}: inconsistent ticket members")
        for hard, rewind_step, search_steps in zip(ticket["members"], rewind_steps, steps, strict=True):
            same(hard, {"rewind_step": rewind_step, "search_steps": search_steps}, events.location)

    curve = []
    best = None
    extended = False
    stop_reason = "epoch_limit"
    for epoch in range(1, EXTENDED_EPOCHS + 1):
        final, auc = take_epoch("final", epoch)
        if search_epochs and epoch == 1:
            masks = mask_rows(ticket, search, final, (hard_position, search_position, (events.line, events.location)),
                              train_counts, population["schema"], config)
        curve.append(auc)
        if best is None or auc > best_auc:
            best = events.take("validation_peak", **context, epoch=epoch, updates=steps,
                               validation=final["validation"])
            best = {key: best[key] for key in ("epoch", "validation", "state_sha256", "updates")}
            require(len(best["state_sha256"]) == len(routes), f"{events.location}: missing member hash")
            for state in best["state_sha256"]:
                sha256_id(state, f"{events.location} state_sha256")
            best_auc = auc
        if epoch >= config["min_epochs"] and epoch - best["epoch"] >= config["patience"]:
            stop_reason = "patience"
            break
        if epoch == config["max_epochs"]:
            extended = best["epoch"] == epoch
            if not extended:
                break
            events.take("extend_budget", **context, epoch=epoch, max_epochs=EXTENDED_EPOCHS)
    if extended and stop_reason == "epoch_limit":
        stop_reason = "extended_epoch_limit"

    received = events.take("fit_complete", **context)
    here = events.location
    same(received, {
        "selection": best, "members": start["members"], "last_epoch": epoch,
        "last_validation": final["validation"], "epochs_since_peak": epoch - best["epoch"],
        "extended": extended, "stop_reason": stop_reason,
    }, here)
    close(received["peak_end_gap"], best_auc - auc, f"{here} peak_end_gap")
    require(len(received["final_macro_auc_curve"]) == len(curve), f"{here}: inconsistent curve length")
    for round_number, (reported, computed) in enumerate(zip(received["final_macro_auc_curve"], curve, strict=True), 1):
        close(reported, computed, f"{here} curve epoch={round_number}")
    fit_cost = {phase: total_cost(records) for phase, records in phases.items()}
    for phase in FIT_PHASES:
        check_cost(received["cost"][phase], fit_cost[phase], f"{here} {phase}")
    run = {key: value for key, value in received.items() if key != "candidate"}
    cost_row = {
        "seed": seed, "search_epochs": search_epochs, "selected_epoch": best["epoch"],
        "last_epoch": epoch, "peak_validation_macro_auc": best_auc, "last_validation_macro_auc": auc,
        "peak_end_gap": best_auc - auc, "epochs_since_peak": epoch - best["epoch"], "extended": extended,
        "stop_reason": stop_reason, "total_parameters": parameter_count, "row_unit": "route_consumption",
        **{f"{stage}_{field}": value for stage, counts in totals.items() for field, value in counts.items()},
        **cost_columns(fit_cost),
    }
    return run, cost_row, masks


def choose_candidates(candidates):
    scores = [math.fsum(row["peak_validation_macro_auc"] for row in rows) / len(SEEDS)
              for rows in candidates]
    winner = max(range(1, len(scores) + 1), key=lambda index: scores[index - 1])
    review = [index for index, rows in enumerate(candidates, 1)
              if sum(row["selected_epoch"] == EXTENDED_EPOCHS for row in rows) >= 2]
    return scores, winner, review


def read_endpoints(events, directory, archive, group, source_sha, freeze_sha, population, winner, populations):
    model, dataset = group["model"], group["dataset"]
    protocol = {"model": model, "dataset": dataset, "protocol": PROTOCOL, "seeds": list(SEEDS)}
    config = winner["config"]
    auth_path = directory / "TEST_AUTHORIZED.json"
    auth = read_json(auth_path)
    identity = population["fingerprint"]
    same(auth, protocol | {
        "configuration_sha256": freeze_sha, "source_sha256": source_sha,
        "winner": winner["index"], "config": config,
        **{f"test_{field}": value for field, value in split_ids(identity, "test").items()},
        "selections": [dict(seed=run["seed"], **run["selection"]) for run in winner["seeds"]],
    }, auth_path)
    auth_event = events.take("test_authorized")
    require(digest(auth) == digest(auth_event), f"{events.location}: inconsistent {auth_path.name}")
    auth_sha = sha(auth_path)
    preprocessed = events.take("test_preprocessed")["cost"]
    test_preprocessing = read_cost(preprocessed, events.location)
    rows, endpoints = [], []
    costs = {stage: [] for stage in TEST_PHASES}
    result_paths = {path.name for path in directory.glob("seed_*.json")}
    require(result_paths == {f"seed_{seed}.json" for seed in SEEDS}, f"{directory}: inconsistent Test seed file set")
    for run in winner["seeds"]:
        seed = run["seed"]
        path = directory / f"seed_{seed}.json"
        endpoint = read_json(path)
        same(endpoint, {
            "model": model, "dataset": dataset, "role": "test", "seed": seed, "config": config,
            "candidate": winner["index"], "selection": run["selection"],
            "source_sha256": source_sha, "test_receipt_sha256": auth_sha,
        }, path)
        endpoint_event = events.take("test_endpoint", seed=seed)
        require(digest(endpoint) == digest(endpoint_event), f"{events.location}: inconsistent {path.name}")
        metrics = validate_metrics(endpoint["metrics"], populations, dataset, "test", str(path))
        endpoint_cost = {stage: read_cost(endpoint["cost"][stage], f"{path} {stage}")
                         for stage in TEST_PHASES}
        for stage, cost in endpoint_cost.items():
            costs[stage].append(cost)
        selection = run["selection"]
        endpoint_id = sha(path)
        rows.append(group | metrics | {
            "seed": seed, "selected_epoch": selection["epoch"], "candidate": winner["index"],
            "config": json_cell(config), "source_sha256": source_sha, "configuration_sha256": freeze_sha,
            "state_sha256": json_cell(selection["state_sha256"]), "test_receipt_sha256": auth_sha,
            "endpoint_id": endpoint_id, "result_sha256": endpoint_id,
            **split_ids(identity, "test"),
            **{f"validation_{field}": value for field, value in split_ids(identity, "validation").items()},
            **{f"validation_macro_{metric}": selection["validation"][f"macro_{metric}"] for metric in METRICS},
            "result_path": (archive / path.name).as_posix(),
            "events_path": (archive / "events.jsonl").as_posix(),
            "configuration_path": (archive / "CONFIGURATION_FROZEN.json").as_posix(),
            "authorization_receipt": (archive / auth_path.name).as_posix(),
            "population_receipt": (archive / "POPULATION.json").as_posix(),
            "source_receipt": (archive / "SOURCE.json").as_posix(),
            **cost_columns({f"test_{stage}": cost for stage, cost in endpoint_cost.items()}),
        })
        endpoints.append(endpoint)

    summary_path = directory / "TEST_SUMMARY.json"
    reported = read_json(summary_path)
    same(reported, {
        "status": "COMPLETE", "model": model, "dataset": dataset, "seeds": list(SEEDS),
        "config": config, "configuration_sha256": freeze_sha, "source_sha256": source_sha,
        "test_receipt_sha256": auth_sha, "endpoints": endpoints, "test_preprocessing": preprocessed,
    }, summary_path)
    aggregates = reported["aggregate"]
    require(aggregates.keys() == set(BASE_METRICS), f"{summary_path}: inconsistent aggregate metrics")
    for metric in BASE_METRICS:
        values = [row[metric] for row in rows]
        close(aggregates[metric]["mean"], math.fsum(values) / len(SEEDS), f"{summary_path} {metric} mean")
        close(aggregates[metric]["sample_sd"], stdev(values), f"{summary_path} {metric} sample_sd")
    cost_totals = {stage: total_cost(costs[stage]) for stage in TEST_PHASES}
    for stage in TEST_PHASES:
        check_cost(reported["cost"][stage], cost_totals[stage], f"{summary_path} {stage}")
    events.take("test_complete", config=config, aggregate=aggregates)
    events.finish()
    return rows, {"test_preprocessing": test_preprocessing,
                  **{f"test_{stage}": cost for stage, cost in cost_totals.items()}}


def read_group(raw_dir, model, dataset, identities, populations):
    archive = Path(model) / dataset
    directory = raw_dir / archive
    for rejected in ("FAILED.json", "VALIDATION_ONLY.json"):
        path = directory / rejected
        require(not path.exists(), f"{path}: group has no eligible formal Test")
    source_path = directory / "SOURCE.json"
    population_path = directory / "POPULATION.json"
    freeze_path = directory / "CONFIGURATION_FROZEN.json"
    source = read_json(source_path)
    manifest = read_json(population_path)
    frozen = read_json(freeze_path)
    freeze_sha = sha(freeze_path)
    routing = ROUTING[model]
    identity = {field: identities[dataset][field] for field in IDENTITY_FIELDS}
    configs = approved_configs(source, model, str(source_path))
    group = dict(source=SOURCE, model=model, arm=model, estimator="online", dataset=dataset, role="test")
    identity_fields = {"model": model, "dataset": dataset, "routing": routing,
                       "protocol": PROTOCOL, "seeds": list(SEEDS)}
    same(frozen, identity_fields | {"source": source}, freeze_path)
    same(manifest, {"dataset": dataset, **identity}, population_path)
    population = frozen["population"]
    same(population, {"schema": manifest["features"], "fingerprint": identity}, freeze_path)
    events = EventStream(directory / "events.jsonl")
    try:
        start = events.take("start", **identity_fields, source_sha256=source["sha256"])
        require(start["authorize_test"] is True, f"{events.location}: Test authorization flag is missing")
        require(digest(start["candidates"]) == digest(configs), f"{events.location}: inconsistent candidates")
        hardware = start["hardware"]
        device = hardware["device"]
        require(re.fullmatch(r"cuda:[0-9]+", device) and hardware["precision"] == "float32",
                f"{events.location}: expected CUDA float32")
        prepared = events.take("population", identity=population)["cost"]
        prep_cost = read_cost(prepared | prepared["preparation"], f"{events.location} preparation")

        candidate_rows, mask_by_candidate = [], []
        require(len(frozen["candidates"]) == len(configs), f"{freeze_path}: inconsistent candidate count")
        for candidate, config in enumerate(configs, 1):
            runs, rows, masks = [], [], []
            for seed in SEEDS:
                run, row, mask = replay_fit(events, candidate, seed, config, ROUTES[routing],
                                            population, populations, dataset)
                runs.append(run)
                rows.append(row)
                masks.extend({"seed": seed, **task} for task in mask)
            result = events.take("candidate_complete", index=candidate)
            context = f"{freeze_path} candidate={candidate}"
            archived = frozen["candidates"][candidate - 1]
            require(digest(result["config"]) == digest(config), f"{events.location}: inconsistent config")
            require(digest(archived["config"]) == digest(config), f"{context}: inconsistent config")
            same(archived, {"index": candidate}, context)
            require(len(archived["seeds"]) == len(runs), f"{context}: inconsistent seed count")
            for actual, recorded in zip(runs, archived["seeds"], strict=True):
                require(digest(actual) == digest(recorded),
                        f"{context} seed={actual['seed']}: differs from fit_complete")
            score = math.fsum(row["peak_validation_macro_auc"] for row in rows) / len(SEEDS)
            close(result["score"], score, f"{events.location} score")
            close(archived["score"], score, f"{context} score")
            candidate_rows.append(rows)
            mask_by_candidate.append(masks)

        scores, winner_index, review = choose_candidates(candidate_rows)
        same(frozen, {"winner": winner_index, "budget_review_candidates": review}, freeze_path)
        events.take("configuration_frozen", winner=winner_index, configuration_sha256=freeze_sha,
                    budget_review_candidates=review)
        require(not review, f"{freeze_path}: budget review required for candidates {review}")
        winner = frozen["candidates"][winner_index - 1]
        tuning_costs = {
            phase: total_cost([run["cost"][phase] for candidate in frozen["candidates"] for run in candidate["seeds"]])
            for phase in FIT_PHASES
        }
        for phase in FIT_PHASES:
            check_cost(frozen["tuning_cost"][phase], tuning_costs[phase], f"{freeze_path} tuning_cost.{phase}")
        endpoints, test_costs = read_endpoints(events, directory, archive, group, source["sha256"], freeze_sha,
                                              population, winner, populations)
    except (KeyError, TypeError, ValueError, OSError, AttributeError, OverflowError) as error:
        raise ValueError(f"{events.location}: {error}") from error

    events_path = (archive / "events.jsonl").as_posix()
    costs, masks = [], []
    for candidate, (config, rows, task_rows, score) in enumerate(
            zip(configs, candidate_rows, mask_by_candidate, scores, strict=True), 1):
        fields = {"model": model, "dataset": dataset, "candidate": candidate,
                  "winner": candidate == winner_index, "events_path": events_path}
        costs.extend(fields | row | {
            "config": json_cell(config), "candidate_score": score, "budget_review": candidate in review,
        } for row in rows)
        masks.extend(fields | row for row in task_rows)

    group_cost = {
        "model": model, "dataset": dataset, "routing": routing, "device": device,
        "device_name": hardware["device_name"], "precision": hardware["precision"],
        "winner": winner_index, "candidate_count": len(configs), "candidate_seed_count": len(costs),
        **{f"train_{domain}_rows": count for domain, count in zip(DOMAINS, identity["train_domain_counts"])},
        "train_rows": identity["split_rows"]["train"], "rss_scope": "cumulative_process_high_watermark",
        "events_path": events_path, "test_summary_path": (archive / "TEST_SUMMARY.json").as_posix(),
        "source_sha256": source["sha256"], "configuration_sha256": freeze_sha,
        **cost_columns({"preparation": prep_cost,
                        **{f"tuning_{phase}": cost for phase, cost in tuning_costs.items()}, **test_costs}),
    }
    return endpoints, costs, group_cost, masks


def paired_rows(rows, references):
    endpoints = {(row["source"], row["model"], row["dataset"], row["seed"]): row for row in (*rows, *references)}
    new = [(SOURCE, model) for model in MODELS]
    old = [(source, model) for source, model, _, _ in HISTORICAL_MODELS]
    comparisons = [(model, reference) for model in new for reference in old] + list(combinations(new, 2))
    for dataset in DATASETS:
        for model, reference in comparisons:
            for region in REGIONS:
                for metric in METRICS:
                    field = f"{region}_{metric}"
                    for seed in SEEDS:
                        row = endpoints[(*model, dataset, seed)]
                        baseline = endpoints[(*reference, dataset, seed)]
                        delta = row[field] - baseline[field]
                        wins = delta > 0 if metric == "auc" else delta < 0
                        yield {key: row[key] for key in KEY} | {
                            **{f"reference_{key}": baseline[key] for key in ("source", "model", "arm", "estimator")},
                            "region": region, "metric": metric, "value": row[field],
                            "reference_value": baseline[field], "delta": delta,
                            "outcome": "tie" if delta == 0 else "win" if wins else "loss",
                            **{key: row.get(key, "") for key in PROVENANCE},
                            **{f"reference_{key}": baseline.get(key, "") for key in PROVENANCE},
                        }


def performance_rows(rows):
    results = {}
    for record in summary(rows, five_seeds_only=True):
        fields = (*GROUP_ID, "region", "n", "seeds")
        key = tuple(record[field] for field in fields)
        result = results.setdefault(key, dict(zip(fields, key)))
        metric = record["metric"]
        result[f"{metric}_mean"] = record["mean"]
        result[f"{metric}_sample_sd"] = record["sample_sd"]
    return list(results.values())


def paper_rows(rows):
    performance = {(row["dataset"], row["model"], row["region"]): row for row in rows}
    metrics = [(cell, "auc") for cell in (*CELLS, "macro")] + [("macro", "logloss")]
    for (dataset, model), values in PAPER.items():
        for (region, metric), value in zip(metrics, values, strict=True):
            published = value / 100
            stats = performance[(dataset, model, region)]
            local = stats[f"{metric}_mean"]
            yield {
                "model": model, "dataset": dataset, "region": region, "metric": metric,
                "paper_model": "MMOE-MTL" if model == "MMoE" else "PLE-MTL" if model == "PLE" else "STAR",
                "paper_value": published, "local_mean": local, "delta": local - published,
                "n": stats["n"], "seeds": stats["seeds"],
                "local_scope": "equal_weight_six_cell_macro" if region == "macro" else region,
                "paper_scope": "reported_overall" if region == "macro" else region,
                "paper_reference": "https://arxiv.org/pdf/2404.18465v3",
            }


def export_tables(output_dir, endpoints, references, candidates, groups, masks):
    performance = performance_rows(endpoints)
    paired = list(paired_rows(endpoints, references))
    reference_sources = {(row["reference_model"], row["reference_arm"], row["reference_estimator"]):
                         row["reference_source"] for row in paired}
    pairs = [
        row | {"reference_source": reference_sources[
            (row["reference_model"], row["reference_arm"], row["reference_estimator"])]}
        for row in paired_summary(paired, five_seeds_only=True)
    ]
    pair_fields = (*GROUP_ID, "reference_source", "reference_model", "reference_arm", "reference_estimator",
                   "region", "metric")
    outputs = {
        "test_seed_metrics.csv": (endpoints, KEY, 40),
        "test_performance.csv": (performance, (*GROUP_ID, "region"), 96),
        "test_paired_seed.csv": (paired, (*pair_fields, "seed"), 11040),
        "test_paired_summary.csv": (pairs, pair_fields, 2208),
        "paper_deltas.csv": (list(paper_rows(performance)), ("model", "dataset", "region", "metric"), 48),
        "candidate_seed_cost.csv": (candidates, ("model", "dataset", "candidate", "seed"), 130),
        "group_cost.csv": (groups, ("model", "dataset"), 8),
        "multifs_masks.csv": (masks, ("model", "dataset", "candidate", "seed", "task"), 60),
    }
    for name, (rows, keys, count) in outputs.items():
        require(len(rows) == count and len({tuple(row[key] for key in keys) for row in rows}) == count,
                f"{name}: expected {count} unique rows")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".tables-", dir=output_dir.parent) as stage:
        staged = Path(stage)
        for name, (rows, keys, _) in outputs.items():
            write_csv(staged / name, rows, keys)
        output_dir.mkdir(exist_ok=True)
        for name in outputs:
            (staged / name).replace(output_dir / name)


def build_tables(raw_dir, output_dir):
    identities = frozen_population()
    references, populations = load_historical(identities)
    endpoints, candidates, groups, masks = [], [], [], []
    for model in MODELS:
        for dataset in DATASETS:
            try:
                test, cost, group, tickets = read_group(raw_dir, model, dataset, identities, populations)
            except (KeyError, TypeError, ValueError, OSError, AttributeError, OverflowError) as error:
                raise ValueError(f"{raw_dir / model / dataset}: {error}") from error
            endpoints.extend(test)
            candidates.extend(cost)
            groups.append(group)
            masks.extend(tickets)
    export_tables(output_dir, endpoints, references, candidates, groups, masks)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=HERE / "raw")
    parser.add_argument("--output-dir", type=Path, default=HERE / "final")
    args = parser.parse_args(argv)
    try:
        build_tables(args.raw_dir, args.output_dir)
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

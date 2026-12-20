"""Build scalar tables from certified inventory and supervised extension receipts."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

try:
    from . import inventory
    from .domain_worker import inspect as domain_decision
except ImportError:
    import inventory
    from domain_worker import inspect as domain_decision

SEEDS = inventory.SEEDS
CELLS = tuple(f"d{d}t{t}" for d in range(3) for t in range(2))
REGIONS = {"macro": CELLS, **{cell: (cell,) for cell in CELLS},
           **{f"domain{d}_macro": CELLS[2*d:2*d+2] for d in range(3)},
           **{f"task{t}_macro": CELLS[t::2] for t in range(2)}}
MEASURES = {f"{region}_{metric}": (region, metric)
            for region in (*REGIONS, "sample_weighted_cell", "task0_pooled", "task1_pooled")
            for metric in ("auc", "logloss")}
MEASURES.update(pooled_task_mean_auc=("pooled", "auc"), pooled_logloss=("pooled", "logloss"),
                worst_cell_auc=("worst_cell", "auc"))
GROUP = ("source", "scope", "role", "dataset", "model", "config", "readout")
HISTORICAL = (("A0", "online"), ("A0", "fixed_ema"), ("HYPERGATE", "online"),
              ("AUTOIFS", "online"), ("GAUSSIAN_A1", "fixed_ema"),
              *((arm, estimator) for arm in ("C_MIX", "P01", "C_MIX_P01_SERIAL_V1")
                for estimator in ("online", "fixed_ema")))
REFERENCES = (("A0", "online"), ("HYPERGATE", "online"), ("AUTOIFS", "online"))
T95 = 2.776445105197799
ROOT = inventory.R / "epoch_extension"
require = inventory.require
read = inventory.read


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def flatten(value, name=""):
    """Preserve array and nested native records in CSV fields."""
    fields = {}
    for key, item in value.items():
        field = f"{name}_{key}" if name else key
        if isinstance(item, dict):
            fields.update(flatten(item, field))
        else:
            fields[field] = item
    return fields


def csv_write(path, rows, first=()):
    fields = list(dict.fromkeys((*first, *sorted({key for row in rows for key in row}))))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True, allow_nan=False)
                             if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})


def normalize(metrics, domain=None, *, full=False):
    """Keep native pooled metrics and derive only algebraically identifiable marginals."""
    values = {k: float(v) for k, v in metrics.items()
              if v is not None and v != "" and (k in MEASURES or
                 k.endswith(("_auc", "_logloss", "_count", "_positive", "_negative",
                             "_positive_rate", "_positives", "_n")))}
    for field, value in values.items():
        require(math.isfinite(value), f"Nonfinite metric {field}")
        if field.endswith("_auc"):
            require(0 <= value <= 1, f"Invalid AUC {field}")
        elif field.endswith("_logloss"):
            require(value >= 0, f"Invalid LogLoss {field}")

    def accept(field, value):
        if field in values:
            require(math.isclose(values[field], value, abs_tol=1e-12, rel_tol=0),
                    f"Inconsistent metric {field}")
        else:
            values[field] = value

    cells = CELLS if domain is None else CELLS[2*domain:2*domain+2]
    for cell in cells:
        if f"{cell}_n" in values:
            accept(f"{cell}_count", values[f"{cell}_n"])
        if f"{cell}_positives" in values:
            accept(f"{cell}_positive", values[f"{cell}_positives"])
        n, p = (values.get(f"{cell}_{k}") for k in ("count", "positive"))
        if n is not None and p is not None:
            require(n > 0 and n.is_integer() and p.is_integer() and 0 <= p <= n,
                    f"Invalid support {cell}")
            accept(f"{cell}_negative", n-p)
            accept(f"{cell}_positive_rate", p/n)
        if full:
            require(all(f"{cell}_{key}" in values for key in
                        ("auc", "logloss", "count", "positive", "negative", "positive_rate")),
                    f"Missing required cell metrics {cell}")
    for region, members in REGIONS.items():
        if not set(members) <= set(cells):
            continue
        for metric in ("auc", "logloss"):
            fields = [f"{cell}_{metric}" for cell in members]
            if all(field in values for field in fields):
                accept(f"{region}_{metric}", math.fsum(values[field] for field in fields)/len(fields))
        for support in ("count", "positive", "negative"):
            fields = [f"{cell}_{support}" for cell in members]
            if all(field in values for field in fields):
                accept(f"{region}_{support}", sum(values[field] for field in fields))
        if f"{region}_count" in values and f"{region}_positive" in values:
            accept(f"{region}_positive_rate", values[f"{region}_positive"]/values[f"{region}_count"])
    if domain is None:
        for metric in ("auc", "logloss"):
            if all(f"{cell}_{metric}" in values and f"{cell}_count" in values for cell in CELLS):
                accept(f"sample_weighted_cell_{metric}",
                       math.fsum(values[f"{cell}_{metric}"] * values[f"{cell}_count"] for cell in CELLS)
                       / sum(values[f"{cell}_count"] for cell in CELLS))
        if full:
            require(all(field in values for field in ("pooled_task_mean_auc", "pooled_logloss",
                        "task0_pooled_auc", "task1_pooled_auc", "task0_pooled_logloss", "task1_pooled_logloss")),
                    "Missing native pooled metrics")
    return values


def identity(row):
    return {k: row[k] for k in (*GROUP, "key", "seed")}


def unique_index(rows, key):
    result = {}
    for row in rows:
        name = key(row)
        require(name not in result, f"Duplicate key {name}")
        result[name] = row
    return result


def groups(rows, fields):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[field] for field in fields)].append(row)
    return result


def five_seeds(rows):
    return tuple(sorted(row["seed"] for row in rows)) == SEEDS


def score_summary(rows):
    output = []
    for group, cohort in groups(rows, (*GROUP, "split", "stage")).items():
        if not five_seeds(cohort):
            continue
        for field, (region, metric) in MEASURES.items():
            if any(field not in row for row in cohort):
                continue
            values = [row[field] for row in cohort]
            record = dict(zip((*GROUP, "split", "stage"), group), region=region, metric=metric,
                          measure=field, n=5, seeds=" ".join(map(str, SEEDS)),
                          mean=mean(values), sample_sd=stdev(values))
            for support in ("count", "positive", "positive_rate"):
                name = f"{region}_{support}"
                if all(name in row for row in cohort):
                    record[f"{support}_mean"] = mean(row[name] for row in cohort)
            output.append(record)
    return output


def differences(left, right, comparison):
    """Return signed model minus reference scalar differences for a common seed."""
    require((left["dataset"], left["seed"], left["split"]) ==
            (right["dataset"], right["seed"], right["split"]), "Pair identity mismatch")
    result = []
    for field, (region, metric) in MEASURES.items():
        if field not in left or field not in right:
            continue
        result.append(dict(**identity(left), split=left["split"], stage=left["stage"],
                           comparison=comparison, reference_source=right["source"],
                           reference_model=right["model"], reference_config=right["config"],
                           reference_readout=right["readout"], reference_stage=right["stage"],
                           endpoint_id=left["endpoint_id"], reference_endpoint_id=right["endpoint_id"],
                           endpoint_source=left.get("endpoint_source"), reference_endpoint_source=right.get("endpoint_source"),
                           selected_epoch=left.get("selected_epoch"), reference_epoch=right.get("selected_epoch"),
                           region=region, metric=metric, measure=field,
                           value=left[field], reference_value=right[field],
                           delta=left[field]-right[field],
                           support=left.get(f"{region}_count"), reference_support=right.get(f"{region}_count"),
                           positive_rate=left.get(f"{region}_positive_rate"),
                           reference_positive_rate=right.get(f"{region}_positive_rate")))
    return result


def paired_summary(rows):
    output = []
    fields = (*GROUP, "split", "stage", "comparison", "reference_source", "reference_model",
              "reference_config", "reference_readout", "reference_stage", "measure", "region", "metric")
    for key, cohort in groups(rows, fields).items():
        if not five_seeds(cohort):
            continue
        deltas = [row["delta"] for row in cohort]
        average, sd = mean(deltas), stdev(deltas)
        margin = T95 * sd / math.sqrt(5)
        wins = sum(delta > 0 if key[-1] == "auc" else delta < 0 for delta in deltas)
        ties = deltas.count(0)
        output.append(dict(zip(fields, key), n=5, seeds=" ".join(map(str, SEEDS)),
                           mean_delta=average, sample_sd=sd, t95_low=average-margin,
                           t95_high=average+margin, wins=wins, ties=ties, losses=5-wins-ties))
    return output


def attempt_path(root, path, key):
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    require(path.is_relative_to((root / "runs" / key).resolve()), f"Invalid attempt path {path}")
    if path.name in ("RESULT.json", "FIT_COMPLETE.json"):
        path = path.parent
    return path


def events_from(path, *, incomplete=False):
    if not path.is_file():
        return []
    with path.open() as handle:
        lines = handle.readlines()
    events = []
    for index, line in enumerate(lines):
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            if not incomplete or index != len(lines)-1 or line.endswith("\n"):
                raise
            events.append(dict(event="truncated_event_line", line=index+1))
    require(all("test" not in event["event"].lower() for event in events),
            f"Test event in Validation attempt {path}")
    return events


def verified_receipt(root, entry, job):
    path = attempt_path(root, entry["path"], job["key"])
    name = "RESULT.json" if job["kind"] == "domain" else "FIT_COMPLETE.json"
    file = path / name
    require(sha(file) == entry["receipt_sha256"], f"Receipt SHA mismatch {file}")
    receipt = read(file)
    require(receipt["key"] == job["key"] and receipt["cap"] == entry["cap"]
            and receipt["status"].lower() == "complete", f"Completion mismatch {file}")
    for field in ("selected_epoch", "last_epoch", "stop_reason"):
        require(receipt[field] == entry[field], f"Ledger mismatch {file}: {field}")
    require(all(receipt[field] == job[field] for field in ("kind", "model", "dataset", "seed", "role", "original_cap"))
            and receipt["last_epoch"] <= receipt["cap"],
            f"Cap mismatch {file}")
    events = events_from(path / "events.jsonl")
    if "events_sha256" in receipt:
        require(sha(path / "events.jsonl") == receipt["events_sha256"], f"Events SHA mismatch {file}")
    parity_file = path / "prefix_parity.json"
    if "prefix_parity_sha256" in receipt:
        require(sha(parity_file) == receipt["prefix_parity_sha256"], f"Parity SHA mismatch {file}")
    parity = read(parity_file)
    event_name = "epoch" if job["kind"] == "domain" else "validation"
    curve = [e for e in events if e["event"] == event_name]
    inventory.consecutive(curve, receipt["last_epoch"])
    metric_key = "validation" if job["kind"] == "domain" else "metrics"
    b = receipt["selected_epoch"]
    H = receipt["last_epoch"]
    require(1 <= b <= H and curve[b-1][metric_key] == receipt["validation"]
            and curve[-1][metric_key] == receipt["last_validation"], f"Selected metrics mismatch {file}")
    if job["kind"] == "domain":
        require([{k: v for k, v in e.items() if k != "event"} for e in curve] == receipt["curve"],
                f"Domain event/receipt curve mismatch {file}")
        decision = domain_decision(curve, job["physical_domain"], receipt["cap"])
        require(decision["status"] == "covered" and (decision["b"], decision["H"], decision["r"], decision["branch"]) ==
                (b, H, receipt["returned_epoch"], receipt["stop_reason"]), f"Domain stop mismatch {file}")
        require(receipt["returned_validation"] == curve[receipt["returned_epoch"]-1][metric_key],
                f"Domain returned metrics mismatch {file}")
        require(receipt["test_access_count"] == 0 and receipt["saved_weights"] == 0,
                f"Domain scope violation {file}")
        prefix = max(curve[:job["original_cap"]],
                     key=lambda e: math.fsum(e[metric_key][f"d{job['physical_domain']}t{t}_auc"] for t in range(2)))
        require(prefix["epoch"] == receipt["prefix_selected_epoch"], f"Domain prefix mismatch {file}")
    else:
        require(receipt["schedule_horizon"] == job["original_cap"] and receipt["config"] == job["original_config"],
                f"Training config mismatch {file}")
        bad = 0
        peak = 0
        best_auc = -math.inf
        for epoch in curve:
            if epoch[metric_key]["macro_auc"] > best_auc:
                peak, best_auc, bad = epoch["epoch"], epoch[metric_key]["macro_auc"], 0
            else:
                bad += 1
            require(epoch["best_epoch"] == peak and epoch["strict_nonimprovements"] == bad,
                    f"Early-stop tracker mismatch {file}/{epoch['epoch']}")
            if epoch["epoch"] >= receipt["config"]["min_epochs"] and bad >= receipt["config"]["patience"]:
                require(epoch["epoch"] == H, f"Early-stop overshoot {file}")
        require(receipt["stop_reason"] == ("max_budget" if H == receipt["cap"] else "patience") and
                curve[b-1]["state_sha256"] == receipt["state_sha256"] and peak == b and (H == receipt["cap"] or
                (H >= receipt["config"]["min_epochs"] and bad >= receipt["config"]["patience"])),
                f"Invalid terminal selection {file}")
        prefix = max(curve[:job["original_cap"]], key=lambda e: e[metric_key]["macro_auc"])
        require(receipt["prefix_selected"]["epoch"] == prefix["epoch"] and
                receipt["prefix_selected"]["validation"] == prefix[metric_key], f"Prefix mismatch {file}")
        require(receipt["prefix_verified"] == parity["exact"], f"Parity flag mismatch {file}")
    require((b < H) or (b == H == receipt["cap"]), f"Incomplete accepted stopping history {file}")
    return path, receipt, parity, curve, prefix, events, metric_key


def epoch_rows(job, path, cap, events, *, receipt=None):
    epochs, routes, stages, journal = [], [], [], []
    reused = job["reuse"]
    base = {k: job.get(k) for k in ("key", "kind", "role", "source", "dataset", "model", "seed",
                                    "lr", "arm", "physical_domain", "original_cap")}
    base.update(cap=cap, path=str(path), reused=reused,
                cost_population="historical" if reused else "new_attempt")
    for event in events:
        kind = event["event"]
        if kind not in ("validation", "epoch"):
            # Includes native AREAD phases, build/setup and failure receipts.
            journal.append(base | dict(event=kind, epoch=event.get("epoch"), record=event))
            continue
        epoch = event["epoch"]
        meta = base | dict(epoch=epoch, segment="original_budget" if epoch <= job["original_cap"] else "extra_budget",
                           selected=bool(receipt and epoch == receipt["selected_epoch"]),
                           terminal=bool(receipt and epoch == receipt["last_epoch"]))
        metrics = event.get("metrics", event.get("validation"))
        training = event["training"] if isinstance(event["training"], list) else [event["training"]]
        evidence = {k:v for k,v in event.items() if k not in ("event", "epoch", "seed", "lr",
                    "training", "metrics", "validation")}
        epochs.append(meta | normalize(metrics, job.get("physical_domain"), full=True) |
                      flatten(evidence, "epoch") | dict(raw_training=training))
        for route in training:
            routes.append(meta | flatten(route, "train"))
            for stage in route.get("native_stages", []):
                stages.append(meta | dict(route=route.get("route")) | stage)
            if "phase" in route:
                stages.append(meta | dict(route=route.get("route"), stage=route["phase"],
                              **{k: route[k] for k in ("seconds", "accelerator_seconds",
                                "rows", "labels", "optimizer_calls") if k in route}))
                if "refresh_cost" in route:
                    stages.append(meta | dict(route=route.get("route"), stage="after_validation_refresh",
                                               **route["refresh_cost"]))
    return epochs, routes, stages, journal


def load_attempts(root, jobs):
    ledger = root / "runs" / "extension_path.json"
    entries = read(ledger) if ledger.exists() else []
    if isinstance(entries, dict):
        entries = entries["attempts"]
    output = defaultdict(list)
    accepted = {}
    by_job = defaultdict(list)
    seen_paths = set()
    for entry in entries:
        key = entry["key"]
        require(key in jobs, f"Unknown attempt job {key}")
        job = jobs[key]
        path = attempt_path(root, entry["path"], key)
        require(path not in seen_paths, f"Repeated attempt {path}")
        seen_paths.add(path)
        cap = entry["cap"]
        require(type(cap) is int and cap > job["original_cap"] and (cap-job["original_cap"]) % 50 == 0,
                f"Invalid extension cap {key}/{cap}")
        require(key not in accepted, f"Attempt after acceptance {key}")
        records = by_job[key]
        previous = records[-1] if records else None
        expected = job["original_cap"] + 50 if previous is None else previous.get("next_cap", previous["cap"])
        # Promotion records next_cap only after the prefix disposition is accepted.
        if previous is not None and "next_cap" in previous:
            require(previous["status"].lower() == "complete" and
                    previous["selected_epoch"] == previous["last_epoch"] == previous["cap"] and
                    expected == previous["cap"] + 50, f"Uncertified +50 transition {key}")
        require(cap == expected, f"Broken +50 attempt sequence {key}: {cap}, expected {expected}")
        records.append(entry)
        full = entry["status"].lower() == "complete"
        row = {k: job.get(k) for k in ("kind", "role", "source", "dataset", "model", "seed",
                                         "lr", "arm", "physical_domain", "original_cap", "reuse")}
        row.update(entry)
        if "wall_seconds" in entry:
            row["process_hours"] = entry["wall_seconds"] / 3600
        receipt = None
        if full:
            path, receipt, parity, curve, prefix, events, metric_key = verified_receipt(root, entry, job)
            row.update(prefix_verified=receipt["prefix_verified"],
                       prefix_selected_epoch=prefix["epoch"],
                       prefix_covered_epochs=parity.get("covered_epochs", parity.get("prefix_verified_epochs")),
                       original_selected_epoch=job["selected_epoch"], original_last_epoch=job["last_epoch"],
                       earliest_epoch_difference=parity.get("earliest_epoch_difference"),
                       prefix_parity_sha256=sha(path / "prefix_parity.json"),
                       b_before_H=receipt["selected_epoch"] < receipt["last_epoch"],
                       schedule_horizon=receipt.get("schedule_horizon"),
                       returned_epoch=receipt.get("returned_epoch"), parity_path=str(path / "prefix_parity.json"),
                       **flatten(receipt.get("cost", {}), "cost"))
            if "elapsed_seconds" in receipt:
                row["elapsed_seconds"] = receipt["elapsed_seconds"]
            output["prefix_parity"].append(dict(key=key, cap=cap, path=str(path), **parity))
            if entry["accepted_final"]:
                require(row["b_before_H"] and entry.get("prefix_disposition"), f"Unreviewed or boundary acceptance {key}")
                accepted[key] = dict(path=path, receipt=receipt, receipt_sha256=entry["receipt_sha256"],
                                     prefix_epoch=prefix["epoch"], prefix_metrics=prefix[metric_key],
                                     prefix_state=prefix.get("state_sha256"), parity=parity,
                                     prefix_disposition=entry["prefix_disposition"])
        else:
            require(not entry["accepted_final"], f"Incomplete attempt accepted {key}")
            events = events_from(path / "events.jsonl", incomplete=True)
        output["extension_path"].append(row)
        output["attempt_cost"].append(row | dict(cost_population="historical" if job["reuse"] else "new_attempt")
                                      | flatten(job.get("original_fit", {}).get("cost", {}), "original_cost"))
        for table, rows in zip(("validation_epochs", "epoch_routes", "native_stages", "attempt_events"),
                               epoch_rows(job, path, cap, events, receipt=receipt)):
            output[table].extend(rows)
    return output, accepted


def verify_freeze(root, manifest_path, accepted):
    file = root / "VALIDATION_SELECTION_FROZEN.json"
    if not file.exists():
        return None
    freeze = read(file)
    require(freeze["manifest_sha256"] == sha(manifest_path), "Frozen manifest SHA mismatch")
    require(freeze["status"] == "VALIDATION_SELECTION_FROZEN" and freeze["policy"] == "P"
            and freeze["test_access_count"] == 0 and set(freeze["selections"]) == set(accepted),
            "Freeze/accepted selections mismatch")
    for key, attempt in accepted.items():
        record = freeze["selections"][key]
        require(attempt_path(root, record["path"], key) == attempt["path"] and
                record["receipt_sha256"] == attempt["receipt_sha256"] and
                record["receipt"] == attempt["receipt"], f"Frozen receipt mismatch {key}")
        require(record["prefix_disposition"] == attempt["prefix_disposition"], f"Frozen prefix disposition mismatch {key}")
        disposition = record["prefix_disposition"]["disposition"]
        require(disposition == ("exact" if attempt["receipt"]["prefix_verified"] else
                                "accepted_same_protocol_nondeterminism"), f"Unresolved prefix {key}")
        attempt["prefix_disposition"] = record["prefix_disposition"]
    return freeze


def selected_validation(rows, jobs, accepted):
    selected = []
    pairs = []
    for row in rows:
        base = identity(row) | {k: row.get(k) for k in ("policy", "selection", "original_cap",
                  "stop_reason", "coverage", "evidence", "source_hash", "data_hash", "config_hash",
                  "state_hash", "trajectory_id", "freeze_sha256", "selection_sha256", "physical_domain")}
        base.update(split="validation", trigger=row["trigger"], original_epoch=row["selected_epoch"],
                    original_last_epoch=row["last_epoch"], last_epoch=row["last_epoch"],
                    returned_epoch=row.get("returned_epoch"), current_cap=row["original_cap"])
        domain = row.get("physical_domain")
        original = base | normalize(row["validation"], domain) | dict(stage="historical",
                    selected_epoch=row["selected_epoch"], endpoint_id=row["key"]+":historical",
                    endpoint_source="original")
        selected.append(original)
        if domain is not None and row.get("returned_validation"):
            selected.append(base | normalize(row["returned_validation"], domain) |
                            dict(stage="historical_returned", selected_epoch=row["returned_epoch"],
                                 endpoint_id=row["key"]+":historical_returned",
                                 endpoint_source="original"))
        attempt = accepted.get(row["key"])
        if attempt:
            receipt = attempt["receipt"]
            metadata = dict(current_cap=receipt["cap"], last_epoch=receipt["last_epoch"],
                            stop_reason=receipt["stop_reason"], returned_epoch=receipt.get("returned_epoch"),
                            b_before_H=receipt["selected_epoch"] < receipt["last_epoch"],
                            prefix_verified=receipt["prefix_verified"],
                            prefix_disposition=attempt.get("prefix_disposition"),
                            receipt_sha256=attempt["receipt_sha256"], receipt_path=str(attempt["path"]),
                            endpoint_source="historical_curve_reuse" if jobs[row["key"]]["reuse"] else "replay")
            prefix = base | metadata | normalize(attempt["prefix_metrics"], domain) | dict(
                stage="prefix", selected_epoch=attempt["prefix_epoch"], current_cap=row["original_cap"],
                last_epoch=min(receipt["last_epoch"], row["original_cap"]), returned_epoch=None,
                endpoint_id=row["key"]+":prefix", state_hash=attempt["prefix_state"])
            final = base | metadata | normalize(receipt["validation"], domain) | dict(
                stage="extended", selected_epoch=receipt["selected_epoch"], endpoint_id=row["key"]+":extended",
                state_hash=receipt.get("state_sha256", receipt.get("selected_state_sha256")))
            selected.extend((prefix, final))
            pairs.extend(differences(prefix, original, "prefix_minus_historical"))
            pairs.extend(differences(final, prefix, "extended_minus_prefix"))
            pairs.extend(differences(final, original, "extended_minus_historical"))
            if domain is not None:
                selected.append(base | metadata | normalize(receipt["returned_validation"], domain) |
                                dict(stage="extended_returned", selected_epoch=receipt["returned_epoch"],
                                     endpoint_id=row["key"]+":extended_returned",
                                     state_hash=receipt["returned_state_sha256"]))
        elif row["key"] in jobs:
            continue
        elif (row["source"] == "EXP088" and row["role"] == "primary") or domain is not None:
            # Untriggered seeds in the affected panel retain their original endpoints.
            prefix = original | dict(stage="prefix", endpoint_source="untouched")
            final = original | dict(stage="extended", endpoint_source="untouched")
            selected.extend((prefix, final))
            pairs.extend(differences(prefix, original, "prefix_minus_historical"))
            pairs.extend(differences(final, prefix, "extended_minus_prefix"))
            pairs.extend(differences(final, original, "extended_minus_historical"))
            if domain is not None:
                selected.append(base | normalize(row["returned_validation"], domain) |
                                dict(stage="extended_returned", selected_epoch=row["returned_epoch"],
                                     endpoint_id=row["key"]+":historical_returned", endpoint_source="untouched"))
        elif row["source"] == "EXP068":
            # The fixed registered reference panel is shared by both comparison stages.
            selected.append(original | dict(stage="extended", endpoint_source="untouched"))
    return selected, pairs


def registered_pairs(rows):
    """Original EXP088-vs-EXP068 registered comparators and MGOE eight-variant panel."""
    ref = unique_index([r for r in rows if r["source"] == "EXP068"],
                       lambda r: (r["config"], r["readout"], r["dataset"], r["seed"], r["stage"]))
    pairs = []
    for row in rows:
        if row["source"] != "EXP088":
            continue
        references = HISTORICAL if row["model"] == "MGOE" else REFERENCES
        for arm, estimator in references:
            baseline = ref[arm, estimator, row["dataset"], row["seed"], row["stage"]]
            comparison = "registered" if (arm, estimator) in REFERENCES else "registered_mgoe_variant"
            pairs.extend(differences(row, baseline, comparison))
    return pairs


def formal_panel(rows, split):
    primary = [row for row in rows if row["split"] == split and
               ((row["source"] == "EXP088" and row["role"] == "primary") or row["source"] == "EXP068")
               and row["stage"] in ("historical", "extended")]
    expected = {(model, dataset, seed, stage) for model in inventory.BASELINES
                for dataset in inventory.DATASETS for seed in SEEDS for stage in ("historical", "extended")}
    actual = unique_index([r for r in primary if r["source"] == "EXP088"],
                          lambda r: (r["model"], r["dataset"], r["seed"], r["stage"]))
    require(set(actual) == expected, "Incomplete formal EXP088 five-seed panel")
    expected = {(arm, readout, ds, seed, stage) for arm, readout in HISTORICAL
                for ds in inventory.DATASETS for seed in SEEDS for stage in ("historical", "extended")}
    actual = unique_index([r for r in primary if r["source"] == "EXP068"],
                          lambda r: (r["config"], r["readout"], r["dataset"], r["seed"], r["stage"]))
    require(set(actual) == expected, "Incomplete formal EXP068 five-seed panel")
    # All seven baseline models and fixed reference endpoints share the registered population.
    populations = {}
    for row in primary:
        support = tuple(row[f"{cell}_{field}"] for cell in CELLS for field in ("count", "positive", "negative"))
        key = row["dataset"], split
        require(populations.setdefault(key, support) == support, f"Formal population mismatch {row['key']}")
    return primary


def verify_test_gate(root, manifest_path, freeze):
    """Call before opening any historical or newly evaluated Test scalar."""
    require(freeze is not None and (root / "TEST_ACCESS.json").is_file(),
            "Test scalar export requires the independent frozen authorization")
    freeze_path = root / "VALIDATION_SELECTION_FROZEN.json"
    claim = read(root / "TEST_ACCESS.json")
    require(claim["status"] == "TEST_ACCESS_CLAIMED" and claim["freeze_sha256"] == sha(freeze_path)
            and claim["ram_readback_sha256"] == sha(root / "RAM_READBACK.json")
            and claim["manifest_sha256"] == freeze["manifest_sha256"] == sha(manifest_path)
            and claim["actual_selected_ram_get_hash_verified"] is True, "Test scalar authorization identity mismatch")
    readback = read(root / "RAM_READBACK.json")
    require(readback["verified"] is True and readback["session"] == freeze["session"] == claim["session"]
            and readback["freeze_sha256"] == claim["freeze_sha256"] and claim["split"] == "test",
            "RAM readback gate mismatch")
    primary = {key: item for key, item in freeze["selections"].items() if item["receipt"]["role"] == "primary"}
    require(set(primary) == set(readback["selections"]) and len(primary) == 13, "RAM readback roster mismatch")
    for key, item in primary.items():
        receipt = item["receipt"]
        require(readback["selections"][key] == dict(payload_sha256=receipt["payload_sha256"],
                state_sha256=receipt["state_sha256"], receipt_sha256=item["receipt_sha256"],
                selected_epoch=receipt["selected_epoch"], verified=True), f"RAM readback selection mismatch {key}")
    return claim


def historical_test_rows(manifest):
    """Use the original EXP088 pinned EXP068 scalar reader after authorization."""
    script = inventory.B / "research_report/published_models_20261215/tables.py"
    spec = importlib.util.spec_from_file_location("exp088_historical_tables", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    table = inventory.P / "research_reports/2026-11-03_overnight_AB/ENDPOINTS.csv"
    require(sha(table) == manifest["source_sha256"][str(table)], "EXP068 source changed after inventory")
    historic = module.read_historical(table, {})
    # The original reader validates its fixed blob and registered metrics. Join
    # the same authenticated CSV row for native traffic and pooled fields.
    with table.open(newline="") as handle:
        scalar_rows = list(csv.DictReader(handle))
    return [(r, scalar_rows[r["historical_csv_line"]-2]) for r in historic if r["role"] == "test"]


def test_result_files(directory, indexed, claim):
    """Authenticate the exact endpoint roster and retained technical failures."""
    names = {p.name: p for p in directory.glob("*.json")}
    expected = {f"{key}.json" for key in indexed}
    require(expected <= set(names), "Incomplete Test scalar receipts")
    records = {key: read(names[f"{key}.json"]) for key in indexed}
    for name, path in names.items():
        if name in expected:
            continue
        if name.endswith(".claim.json"):
            key = name.removesuffix(".claim.json")
            require(key in records and records[key]["source"] == "new_test",
                    f"Unresolved or extraneous Test endpoint claim {name}")
            continue
        match = re.fullmatch(r"(.+)\.failure_([1-9][0-9]*)\.json", name)
        require(match is not None and match[1] in records, f"Extraneous Test receipt {name}")
        failure = read(path)
        key = match[1]
        require(failure["key"] == key and failure["freeze_sha256"] == claim["freeze_sha256"]
                and failure["session"] == claim["session"] and failure["error"]
                and (failure["inference_claimed"] is False
                     or (failure["result_published"] is True and records[key]["source"] == "new_test")),
                f"Unresolved Test failure {name}")
    return records


def selected_test(root, manifest, accepted, claim):
    original = [r for r in manifest["rows"] if r["source"] == "EXP088" and r["role"] == "primary"]
    require(len(original) == 70, "Incomplete EXP088 historical primary roster")
    indexed = unique_index(original, lambda row: row["key"])
    directory = root / "test_results"
    records = test_result_files(directory, indexed, claim)
    selected, pairs, counts = [], [], Counter()
    for key, row in indexed.items():
        record_path = directory / f"{key}.json"
        record = records[key]
        require(record["key"] == key and all(record[field] == row[field] for field in
                ("model", "dataset", "seed", "lr")) and record["original_epoch"] == row["selected_epoch"],
                f"Test scalar identity mismatch {key}")
        require(record["freeze_sha256"] == claim["freeze_sha256"] and record["session"] == claim["session"]
                and record["split"] == "test", f"Unfrozen Test result {key}")
        original_path = inventory.B / "research_report/published_models_20261215/raw" / row["model"] / row["dataset"] / f"seed_{row['seed']}.json"
        require(record["historical_receipt_sha256"] == manifest["source_sha256"][str(original_path)],
                f"Historical scalar SHA mismatch {key}")
        source = record["source"]
        counts[source] += 1
        attempt = accepted.get(key)
        if attempt:
            require(source in ("new_test", "historical_reuse", "same_state_alias") and record["selected_epoch"] ==
                    attempt["receipt"]["selected_epoch"], f"Extended Test epoch mismatch {key}")
            require(record["state_sha256"] == attempt["receipt"]["state_sha256"], f"Selected Test state mismatch {key}")
            if source == "historical_reuse":
                other = records[record["reuse_of"]]
                other_inventory = indexed[record["reuse_of"]]
                require(record["metrics"] == other["original_metrics"] and
                        record["reused_receipt_sha256"] == other["historical_receipt_sha256"] and
                        record["state_sha256"] == other_inventory["selected_state_sha256"] and
                        record["selected_epoch"] == other["original_epoch"], f"Historical reuse mismatch {key}")
                if record["reuse_of"] == key:
                    require(attempt["receipt"].get("historical_reuse"), f"Unverified exact historical reuse {key}")
            if source == "same_state_alias":
                other = records[record["alias_of"]]
                require(other["source"] == "new_test" and record["metrics"] == other["metrics"] and
                        record["state_sha256"] == other["state_sha256"] and
                        record["selected_epoch"] == other["selected_epoch"], f"Same-state alias mismatch {key}")
            if source == "new_test":
                endpoint_claim = read(directory / f"{key}.claim.json")
                require(endpoint_claim["status"] == "TEST_ENDPOINT_CLAIMED" and
                        endpoint_claim["freeze_sha256"] == claim["freeze_sha256"] and
                        endpoint_claim["state_sha256"] == record["state_sha256"] and
                        endpoint_claim["selected_epoch"] == record["selected_epoch"] and
                        endpoint_claim["inference_count"] == 1, f"One-shot marker mismatch {key}")
        else:
            require(source == "untouched" and record["selected_epoch"] == record["original_epoch"],
                    f"Untouched Test epoch mismatch {key}")
        require(record["inference_count"] == int(source == "new_test") and
                (source != "untouched" or (record["metrics"] == record["original_metrics"] and
                  record["state_sha256"] == row["selected_state_sha256"])),
                f"Test inference count/reuse mismatch {key}")
        metadata = identity(row) | dict(split="test", original_epoch=row["selected_epoch"],
                      freeze_sha256=claim["freeze_sha256"], scalar_path=str(record_path),
                      scalar_sha256=sha(record_path), historical_receipt_sha256=record["historical_receipt_sha256"])
        historical = metadata | normalize(record["original_metrics"], full=True) | dict(
            stage="historical", endpoint_id=key+":test:historical", selected_epoch=record["original_epoch"],
            endpoint_source="original", inference_count=0, state_hash=row["selected_state_sha256"])
        final = metadata | normalize(record["metrics"], full=True) | dict(
            stage="extended", endpoint_id=key+":test:extended", selected_epoch=record["selected_epoch"],
            endpoint_source=source, inference_count=record["inference_count"], reuse_of=record.get("reuse_of"),
            alias_of=record.get("alias_of"),
            state_hash=attempt["receipt"]["state_sha256"] if attempt else row["selected_state_sha256"])
        selected.extend((historical, final))
        pairs.extend(differences(final, historical, "extended_minus_historical"))
    require(counts["untouched"] == 57 and counts["new_test"] + counts["historical_reuse"] + counts["same_state_alias"] == 13,
            "Formal Test endpoint accounting mismatch")
    completion = read(root / "TEST_COMPLETION.json")
    require(completion["status"] == "COMPLETE" and completion["freeze_sha256"] == claim["freeze_sha256"]
            and completion["session"] == claim["session"] and completion["logical"] == 70
            and completion["inference_count"] == counts["new_test"] == completion["new_endpoint_claims"]
            and completion["counts"] == dict(counts) and completion["saved_weights"] == 0,
            "Test completion accounting mismatch")
    histories = unique_index([r for r in manifest["rows"] if r["source"] == "EXP068"],
                             lambda r: (r["config"], r["readout"], r["dataset"], r["seed"]))
    for record, scalar in historical_test_rows(manifest):
        row = histories[record["arm"], record["estimator"], record["dataset"], record["seed"]]
        require(record["selected_epoch"] == row["selected_epoch"] and record["state_sha256"] == row["state_hash"]
                and record["source_sha256"] == row["source_hash"] and record["configuration_sha256"] == row["config_hash"]
                and record["trajectory_id"] == row["trajectory_id"], f"Historical Test state mismatch {row['key']}")
        metrics = normalize(scalar, full=True)
        base = identity(row) | metrics | dict(split="test", selected_epoch=record["selected_epoch"],
                      state_hash=record["state_sha256"], endpoint_source="historical_EXP068",
                      inference_count=0, endpoint_id=record["endpoint_id"],
                      historical_source_commit=record["historical_source_commit"],
                      historical_endpoint_blob=record["historical_endpoint_blob"],
                      historical_csv_line=record["historical_csv_line"],
                      historical_source_result_sha256=record["historical_source_result_sha256"])
        selected.extend((base | dict(stage="historical"), base | dict(stage="extended")))
    primary = formal_panel(selected, "test")
    pairs.extend(registered_pairs(primary))
    return selected, pairs, dict(counts)


def availability(manifest, jobs, accepted, rows, *, frozen, test_counts):
    cohorts = []
    for key, cohort in groups(rows, (*GROUP, "split", "stage")).items():
        seeds = sorted(row["seed"] for row in cohort)
        measured = [field for field in MEASURES if all(field in row for row in cohort)]
        cohorts.append(dict(zip((*GROUP, "split", "stage"), key), available_seeds=seeds,
                            five_seed_complete=tuple(seeds) == SEEDS, available_measures=measured,
                            absent_measures=sorted(set(MEASURES)-set(measured))))
    return dict(inventory_certified=manifest["certified"], inventory_complete=manifest["complete"],
                missing_inventory=manifest["pending"], inventory_errors=manifest["errors"],
                scope_counts=manifest["scope_counts"],
                expected_extensions=len(jobs), accepted_extensions=len(accepted),
                remaining_extensions=sorted(set(jobs)-set(accepted)),
                selected_before_last=sum(a["receipt"]["selected_epoch"] < a["receipt"]["last_epoch"]
                                         for a in accepted.values()),
                final_freeze_verified=frozen is not None,
                test_status="complete" if test_counts is not None else "sealed_from_table_builder",
                test_counts=test_counts, cohorts=cohorts)


def build(root, manifest_path, *, include_test=False, require_complete=False):
    manifest = read(manifest_path)
    require(manifest["certified"] and manifest["policy"] == "P", "Inventory not certified")
    jobs = unique_index(manifest["jobs"], lambda j: j["key"])
    require(Counter((j["kind"], j["role"]) for j in jobs.values()) ==
            {("baseline", "primary"):13, ("baseline", "screen"):3, ("domain", "domain"):8}
            and sum(j["reuse"] for j in jobs.values()) == 1, "Unexpected extension roster")
    tables, accepted = load_attempts(root, jobs)
    freeze = verify_freeze(root, manifest_path, accepted)
    if require_complete or include_test:
        require(manifest["complete"] and freeze is not None and set(accepted) == set(jobs),
                "Complete extension and independently frozen selection required")
    selected, pairs = selected_validation(manifest["rows"], jobs, accepted)
    if manifest["complete"] and set(accepted) == set(jobs):
        primary = formal_panel(selected, "validation")
        pairs.extend(registered_pairs(primary))
    tables["validation_selected"] = selected
    test_counts = None
    if include_test:
        claim = verify_test_gate(root, manifest_path, freeze)
        test, test_pairs, test_counts = selected_test(root, manifest, accepted, claim)
        tables["test_selected"] = test
        selected = selected + test
        pairs.extend(test_pairs)
    tables["selected_summary"] = score_summary(selected)
    tables["paired_seed"] = pairs
    tables["paired_summary"] = paired_summary(pairs)
    available = availability(manifest, jobs, accepted, selected, frozen=freeze, test_counts=test_counts)

    # Historical baseline attempts already have the full legal original curve in
    # the certified inventory. Keep this comparison in its own original-cap table.
    for job in jobs.values():
        if job["kind"] != "baseline":
            continue
        prior = job["original_curve"]
        historical_job = job | dict(reuse=True)
        for table, rows in zip(("historical_validation_epochs", "historical_epoch_routes",
                               "historical_native_stages", "historical_attempt_events"),
                               epoch_rows(historical_job, Path(job["attempt_path"]), job["original_cap"], prior, receipt=job)):
            tables[table].extend(rows)
    names = ("extension_path", "attempt_cost", "validation_epochs", "epoch_routes", "native_stages",
             "attempt_events", "prefix_parity", "validation_selected", "selected_summary", "paired_seed",
             "paired_summary", "historical_validation_epochs", "historical_epoch_routes",
             "historical_native_stages", "historical_attempt_events")
    if include_test:
        names += ("test_selected",)
    with TemporaryDirectory(dir=root, prefix=".tables-") as directory:
        directory = Path(directory)
        for table in names:
            csv_write(directory / f"{table}.csv", tables[table], first=("key", "source", "dataset", "model", "seed"))
        (directory / "availability.json").write_text(json.dumps(available, indent=2, sort_keys=True,
                                                                  allow_nan=False)+"\n")
        for path in directory.iterdir():
            path.replace(root / path.name)
    return available


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--include-test", action="store_true")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    root = args.report.resolve()
    manifest = args.manifest or root / "trigger_manifest.json"
    result = build(root, manifest, include_test=args.include_test, require_complete=args.require_complete)
    print(json.dumps({k:result[k] for k in ("inventory_complete", "expected_extensions",
                                           "accepted_extensions", "test_status", "test_counts")}))


if __name__ == "__main__":
    main()

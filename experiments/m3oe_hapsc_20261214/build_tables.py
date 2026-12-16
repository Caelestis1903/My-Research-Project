"""Authenticate HA-PSC trajectories and export the Validation tables."""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

from . import provenance as p

NAT, DB = ARMS = p.ARMS
WD, A2 = p.WD, p.HG
ONLINE, FAST = READOUTS = p.READOUTS
SEEDS, EPOCHS, METRICS = p.SEEDS, p.EPOCHS, p.METRICS
STAGES = {"selected": None, "E10": 10, "E50": 50}
ROSTER = tuple((arm, seed) for arm in ARMS for seed in SEEDS)
REFERENCES = ((WD, FAST), (A2, FAST), (A2, ONLINE))
CELL_AUC = tuple(f"{cell}_auc" for cell in p.CELLS)
NAMES = {NAT: "M3oE fixed1", DB: "M3oE fixed1", WD: "M3oE fixed1", A2: "HyperGate"}
IDENTITY = (
    "arm", "seed", "dataset", "split", "data_hash", "source_hash", "config_hash", "init_hash",
    "test_access_count", "reference_hash", "version", "trajectory_id",
)
RUNTIME = ("device", "device_name", "device_uuid", "pid", "cuda_visible_devices", "cuda", "torch")
DISCREPANCIES = tuple(f"mean_abs_pred_diff_d{domain}" for domain in range(3))
PRESENCE = tuple(f"batches_present_d{domain}" for domain in range(3))
DIAGNOSTICS = (
    "train_supervised_loss", "train_consistency_loss", "train_total_loss", "lambda",
    "field_mask_fraction", "present_domains_per_batch", "batches_present_by_domain", *PRESENCE,
    *DISCREPANCIES,
)
EPOCH_TOTALS = (
    "updates", "exposure_rows", "natural_rows", "perturbed_rows", "teacher_rows",
    "natural_forwards", "perturbed_forwards", "teacher_forwards", "backward_calls", "ema_updates",
    "train_seconds", "validation_seconds",
)
ATTEMPT_NAME = re.compile(r"attempt[1-9][0-9]*")
CI95 = Decimal("2.776445105")
MACRO_MARGIN = Decimal("0.0030")
CELL_FLOOR = Decimal("-0.0010")
STAT_FIELDS = (
    "candidate_mean", "reference_mean", "delta_mean", "delta_sample_sd", "delta_ci95_low",
    "delta_ci95_high", "strict_wins", "ties", "strict_losses",
)


def finite(value, low=0, high=math.inf):
    return type(value) in (int, float) and math.isfinite(value) and low <= value <= high


def check_memory(resources):
    return (
        all(type(resources[k]) is int and resources[k] > 0 for k in p.RESOURCE_FIELDS)
        and resources["peak_cuda_reserved_bytes"] >= resources["cuda_reserved_bytes"]
        and resources["peak_cuda_reserved_bytes"] >= resources["peak_cuda_allocated_bytes"]
    )


def verify_epoch_training(train, resources, epoch, expected_order):
    active = epoch > 1
    active_rows, active_steps = p.EXPOSURE * active, p.UPDATES * active
    expected = dict(
        row_order_hash=expected_order, updates=p.UPDATES, optimizer_steps=epoch * p.UPDATES,
        exposure_rows=p.EXPOSURE, natural_rows=p.EXPOSURE, covered_rows=active_rows,
        perturbed_rows=active_rows, teacher_rows=active_rows, natural_forwards=p.UPDATES,
        perturbed_forwards=active_steps, teacher_forwards=active_steps, backward_calls=p.UPDATES,
        ema_updates=p.UPDATES, batch_size=1024, last_batch_size=116, lr=0.001,
    )
    p.require(all(train[k] == value for k, value in expected.items()), f"E{epoch}: row order or training budget differs")
    p.require(all(finite(train[k]) and train[k] > 0 for k in p.COST_FIELDS)
              and check_memory(resources) and all(train[k] == resources[k] for k in p.RESOURCE_FIELDS),
              f"E{epoch}: invalid timing or memory")
    p.require(train["lambda"] == min(1.0, (epoch - 1) / 4)
              and finite(train["train_supervised_loss"]) and finite(train["train_total_loss"])
              and train["train_objective"]["loss"] == train["train_total_loss"]
              and all(train["train_objective"][k] == train[k] for k in DIAGNOSTICS),
              f"E{epoch}: invalid objective metadata")
    if not active:
        null_fields = (
            "train_consistency_loss", "field_mask_fraction", "present_domains_per_batch",
            "batches_present_by_domain", *PRESENCE, *DISCREPANCIES,
        )
        p.require(all(train[k] is None for k in null_fields)
                  and train["train_total_loss"] == train["train_supervised_loss"],
                  "E1: regularization diagnostics differ")
        return
    presence = [train[k] for k in PRESENCE]
    p.require(
        finite(train["train_consistency_loss"]) and finite(train["field_mask_fraction"], 0, 1)
        and train["batches_present_by_domain"] == presence
        and all(type(n) is int and 0 < n <= p.UPDATES for n in presence)
        and math.isclose(train["present_domains_per_batch"], sum(presence) / p.UPDATES, abs_tol=1e-6, rel_tol=0)
        and all(finite(train[k], 0, 1) for k in DISCREPANCIES)
        and math.isclose(
            train["train_total_loss"],
            train["train_supervised_loss"] + train["lambda"] * train["train_consistency_loss"],
            abs_tol=1e-6, rel_tol=1e-6,
        ),
        f"E{epoch}: invalid active regularization diagnostics",
    )


def verify_epoch1(reference, payload, rows):
    pin = Path(reference["directory"]) / "epoch_001.json"
    sha256 = reference["files_sha256"][pin.name]
    p.require(p.sha_file(pin) == sha256, "WD E1 reference hash differs")
    historical = {row["readout"]: row for row in p.read_json(pin)["rows"]}
    expected = dict(
        passed=True, reference_path=str(pin), reference_sha256=sha256, init_hash=reference["init_hash"],
        row_order_hash=historical[ONLINE]["row_order_hash"], train_loss=historical[ONLINE]["train_objective"]["loss"],
        model_hashes={name: historical[name]["model_hash"] for name in READOUTS},
        validation_scalars={name: {k: historical[name][k] for k in (*METRICS, *p.COUNTS)} for name in READOUTS},
    )
    for name, row in rows.items():
        p.require(
            all(row[k] == historical[name][k] for k in ("init_hash", "model_hash", "row_order_hash"))
            and row["train_supervised_loss"] == historical[name]["train_objective"]["loss"]
            and all(row[k] == value for k, value in expected["validation_scalars"][name].items()),
            f"E1/{name}: exact WD parity differs",
        )
    p.require(payload == expected, "E1: parity receipt differs from the frozen WD epoch")


def csv_matches(raw, row):
    if raw.keys() != row.keys():
        return False
    for key, value in row.items():
        if isinstance(value, (dict, list)) or key == "batches_present_by_domain":
            if json.loads(raw[key]) != value:
                return False
        elif raw[key] != ("" if value is None else str(value)):
            return False
    return True


def verify_validation_scalars(row):
    parsed = p.metrics.metric_values(row)
    p.require(all(row[k] == parsed[k] for k in parsed)
              and row["worst_cell_auc"] == min(row[k] for k in CELL_AUC)
              and all(row[f"{c}_negative"] == row[f"{c}_n"] - row[f"{c}_positives"] for c in p.CELLS),
              "Validation metric aggregation or cell counts differ")


def validate_attempt(path, arm, seed, document, sources):
    from .worker import VERSION, configuration

    manifest = p.read_json(path / "run_manifest.json")
    receipt = p.read_json(path / "_SUCCESS.json")
    csv_path = path / "validation_epochs.csv"
    reference = document["references"][WD][str(seed)]
    identity = {key: manifest[key] for key in IDENTITY}
    expected = dict(arm=arm, seed=seed, dataset="kuairand", split="validation", data_hash=p.DATA_HASH,
                    init_hash=reference["init_hash"], test_access_count=0, version=VERSION,
                    reference_hash=p.digest(document), source_hash=p.digest(sources))
    p.require(all(identity[k] == value for k, value in expected.items())
              and all(receipt[k] == value for k, value in identity.items())
              and identity["trajectory_id"] == p.digest({k: identity[k] for k in IDENTITY[:-1]})
              and manifest["local_sources"] == sources and manifest["attempt"] == str(path.resolve())
              and Path(manifest["data_root"]).resolve() == p.INPUT_ROOT.resolve()
              and manifest["inputs"] == p.frozen.LOCK["data"] and manifest["parameter_count"] == 1_614_254,
              "Run source, data, model initialization, or attempt identity differs")
    args = SimpleNamespace(**(manifest["config"] | {"arm": arm, "data_root": p.INPUT_ROOT}))
    p.require(manifest["config"] == configuration(args) and identity["config_hash"] == p.digest(manifest["config"]),
              "Registered training configuration differs")
    reference_path = Path(manifest["reference_manifest"])
    p.require(reference_path.is_absolute() and reference_path.resolve() == p.REFERENCE_MANIFEST.resolve()
              and p.sha_file(reference_path) == p.PINS["reference_manifest"]["sha256"],
              "Run reference path or file digest differs")
    p.require(all(receipt[k] == manifest[k] for k in RUNTIME)
              and type(receipt["pid"]) is int and receipt["pid"] > 0,
              "Completion receipt runtime differs from the manifest")
    p.require(receipt["complete"] is True and receipt["epochs"] == len(EPOCHS)
              and receipt["row_count"] == len(EPOCHS) * len(READOUTS)
              and tuple(receipt["readouts"]) == tuple(manifest["readouts"]) == READOUTS
              and set(receipt["selected"]) == set(READOUTS) and receipt["csv_sha256"] == p.sha_file(csv_path),
              "Completion receipt or Validation CSV hash differs")
    raw_rows = p.metrics.read_csv(csv_path)
    csv_rows = {(int(row["epoch"]), row["readout"]): row for row in raw_rows}
    p.require(len(raw_rows) == len(csv_rows) == receipt["row_count"]
              and set(csv_rows) == {(e, r) for e in EPOCHS for r in READOUTS},
              "Validation CSV epoch/readout keys differ")

    groups = {name: [] for name in READOUTS}
    for epoch, expected_order in zip(EPOCHS, reference["row_order_hashes"], strict=True):
        payload = p.read_json(path / f"epoch_{epoch:03d}.json")
        epoch_rows = {row["readout"]: row for row in payload["rows"]}
        p.require(len(payload["rows"]) == len(epoch_rows) == len(READOUTS) and set(epoch_rows) == set(READOUTS),
                  f"E{epoch}: epoch receipt readouts differ")
        train = payload["train"]
        verify_epoch_training(train, payload["resources"], epoch, expected_order)
        for name, row in epoch_rows.items():
            p.require(all(row[k] == value for k, value in identity.items()) and row["epoch"] == epoch
                      and p.metrics.HASH.fullmatch(row["model_hash"]) and csv_matches(csv_rows[epoch, name], row)
                      and all(row[k] == value for k, value in train.items()),
                      f"E{epoch}/{name}: epoch receipt identity, model digest, training fields or CSV differ")
            verify_validation_scalars(row)
            groups[name].append(row)
        if epoch == 1:
            verify_epoch1(reference, payload["epoch1_parity"], epoch_rows)
            p.require(receipt["epoch1_parity"] == payload["epoch1_parity"], "Completion E1 parity receipt differs")
        else:
            p.require(payload["epoch1_parity"] is None, f"E{epoch}: unexpected E1 parity field")

    for name, rows in groups.items():
        selected = p.metrics.peak(rows, "macro_auc")
        p.require(receipt["selected"][name] == {k: selected[k] for k in ("epoch", "model_hash", "macro_auc")}
                  and all(row["best_epoch"] == selected["epoch"] and row["selected"] == int(row is selected)
                          and row["training_seconds"] == receipt["training_seconds"] for row in rows),
                  f"{name}: independent full-precision selection or total training time differs")
    online = groups[ONLINE]
    p.require(all(receipt[k] == sum(row[k] for row in online) for k in EPOCH_TOTALS)
              and receipt["optimizer_steps"] == p.UPDATES * len(EPOCHS)
              and receipt["training_seconds"] == receipt["train_seconds"]
              and finite(receipt["wall_seconds"]) and receipt["wall_seconds"] > 0 and check_memory(receipt),
              "Completion budgets, timings or resources differ")
    return manifest, receipt, groups


def checked_attempt(runs, arm, seed, document, sources):
    """Return the validated completion, or None when no attempt published one."""
    paths = [
        path for path in (runs / arm / f"s{seed}").glob("attempt*/_SUCCESS.json")
        if ATTEMPT_NAME.fullmatch(path.parent.name)
    ]
    p.require(len(paths) <= 1, f"{arm}/s{seed}: found {len(paths)} completion receipts")
    if not paths:
        return None
    path = paths[0].parent
    p.require(not any((path / name).exists() for name in ("FAILED.json", "INTERRUPTED.json")),
              f"{path}: completion and failure markers coexist")
    try:
        return validate_attempt(path, arm, seed, document, sources)
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def dispatcher_events(runs):
    path = runs / "dispatch.events.jsonl"
    events = defaultdict(list)
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    event = json.loads(line)
                    key = (event.get("arm"), event.get("seed"), event.get("attempt"))
                    if key[:2] in ROSTER and isinstance(key[2], str) and ATTEMPT_NAME.fullmatch(key[2]):
                        events[key].append(event)
    return events


def attempt_record(path, arm, seed, accepted, failure, events):
    execution_log = path.with_name(f"{path.name}.execution.log")
    receipt = accepted[1] if accepted else {}
    status, detail = "incomplete", None
    for filename, marker_status in (
        ("_SUCCESS.json", "completed" if accepted else "invalid_completion"),
        ("FAILED.json", "failed"), ("INTERRUPTED.json", "interrupted"),
    ):
        marker = path / filename
        if marker.exists():
            status = marker_status
            if filename != "_SUCCESS.json":
                try:
                    detail = p.read_json(marker)
                except (OSError, ValueError) as error:
                    detail = {"marker": str(marker), "error": str(error)}
            break
    if failure:
        detail = failure
    terminal = next((event for event in reversed(events)
                     if event["event"] in ("cuda_oom", "failed", "released", "cleanup", "completed")), {})
    if status == "incomplete" and terminal.get("event") in ("failed", "cuda_oom", "released"):
        status = "interrupted" if terminal["event"] == "released" else "failed"
        detail = terminal.get("error", terminal.get("reason"))
    peaks = [event["peak_mib"] for event in events if finite(event.get("peak_mib"))]
    epoch_paths = sorted(path.glob("epoch_[0-9][0-9][0-9].json"))
    record = dict(
        arm=arm, seed=seed, attempt=path.name, path=str(path.resolve()), status=status, details=detail,
        execution_log=str(execution_log.resolve()) if execution_log.exists() else None,
        epochs_recorded=len(epoch_paths), validation_readouts_per_epoch=len(READOUTS),
        epoch1_parity_passed=receipt["epoch1_parity"]["passed"] if accepted else None,
        trajectory_id=receipt.get("trajectory_id"), full_process_peak_mib=max(peaks, default=None),
        test_access_count=receipt.get("test_access_count"),
        gpu_uuid=next((event["gpu_uuid"] for event in reversed(events) if event.get("gpu_uuid")), None),
        dispatch_outcome=terminal.get("event"), dispatch_exit_code=terminal.get("exit_code"),
    )
    if accepted:
        record["manifest_sha256"] = p.sha_file(path / "run_manifest.json")
        record["completion_sha256"] = p.sha_file(path / "_SUCCESS.json")
        record["csv_sha256"] = receipt["csv_sha256"]
    elif epoch_paths:
        try:
            parity = p.read_json(epoch_paths[0]).get("epoch1_parity")
            record["epoch1_parity_passed"] = parity.get("passed") if parity else None
        except (AttributeError, OSError, ValueError):
            pass
    return record


def attempt_cost(record, receipt):
    fields = ("training_seconds", "validation_seconds", "wall_seconds", *p.RESOURCE_FIELDS)
    costs = {key: receipt.get(key) for key in fields}
    if not receipt:
        epochs = []
        for path in sorted(Path(record["path"]).glob("epoch_[0-9][0-9][0-9].json")):
            try:
                train = p.read_json(path)["train"]
                if all(finite(train[key]) for key in (*p.COST_FIELDS, *p.RESOURCE_FIELDS)):
                    epochs.append(train)
            except (KeyError, OSError, TypeError, ValueError):
                continue
        if epochs:
            costs.update({key: max(row[key] for row in epochs) for key in p.RESOURCE_FIELDS})
            costs.update(training_seconds=sum(row["train_seconds"] for row in epochs),
                         validation_seconds=sum(row["validation_seconds"] for row in epochs),
                         wall_seconds=sum(row["wall_seconds"] for row in epochs))
    scope = "completed worker elapsed" if receipt else "sum of recorded epoch wall times"
    return dict(**record, origin="HA-PSC", model=NAMES[record["arm"]], wall_time_scope=scope, **costs)


def collect_candidates(runs, document, sources):
    groups, attempts, costs, roster = {}, [], [], []
    events = dispatcher_events(runs)
    for arm, seed in ROSTER:
        parent = runs / arm / f"s{seed}"
        paths = {path for path in parent.glob("attempt*") if path.is_dir() and ATTEMPT_NAME.fullmatch(path.name)}
        for log in parent.glob("attempt*.execution.log"):
            name = log.name.removesuffix(".execution.log")
            if ATTEMPT_NAME.fullmatch(name):
                paths.add(parent / name)
        paths.update(parent / name for a, s, name in events if (a, s) == (arm, seed))
        accepted, rejection = None, None
        try:
            accepted = checked_attempt(runs, arm, seed, document, sources)
        except ValueError as error:
            rejection = str(error)
        accepted_path = Path(accepted[0]["attempt"]) if accepted else None
        if accepted:
            for name, rows in accepted[2].items():
                groups[arm, name, seed] = [
                    dict(row, attempt=accepted_path.name, attempt_status="completed",
                         source_table=str(accepted_path / "validation_epochs.csv"))
                    for row in rows
                ]
        local = []
        for path in sorted(paths, key=lambda path: int(path.name.removeprefix("attempt"))):
            completion = accepted if path.resolve() == accepted_path else None
            error = rejection if (path / "_SUCCESS.json").exists() else None
            record = attempt_record(path, arm, seed, completion, error, events[arm, seed, path.name])
            local.append(record)
            costs.append(attempt_cost(record, completion[1] if completion else {}))
        attempts.extend(local)
        roster.append(dict(
            arm=arm, seed=seed, accepted_attempt=accepted_path.name if accepted_path else None,
            status="completed" if accepted else local[-1]["status"] if local else "missing",
            attempts=[record["attempt"] for record in local], validation_error=rejection,
        ))
        if not local:
            costs.append(dict(arm=arm, seed=seed, status="missing", origin="HA-PSC", model=NAMES[arm]))
    return groups, attempts, costs, roster


def endpoint_tables(groups, roster):
    lookup, rows = {}, []
    status = {(record["arm"], record["seed"]): record["status"] for record in roster}
    for arm in (*ARMS, WD, A2):
        for seed in SEEDS:
            for readout in READOUTS:
                curve = groups.get((arm, readout, seed))
                for stage, epoch in STAGES.items():
                    context = dict(arm=arm, readout=readout, seed=seed, stage=stage, model=NAMES[arm],
                                   dataset="kuairand", split="validation")
                    if curve is None:
                        rows.append(dict(**context, availability=status[arm, seed]))
                        continue
                    chosen = p.metrics.peak(curve, "macro_auc") if epoch is None else curve[epoch - 1]
                    selected = chosen | context | {"availability": "complete"}
                    lookup[arm, readout, seed, stage] = selected
                    rows.append(selected)
    return lookup, rows


def paired_stats(candidate_values, reference_values, lower_is_better):
    left = [Decimal(str(x)) for x in candidate_values]
    right = [Decimal(str(x)) for x in reference_values]
    deltas = [a - b for a, b in zip(left, right, strict=True)]
    delta_mean = mean(deltas)
    delta_sd = stdev(deltas)
    radius = CI95 * delta_sd / Decimal(len(deltas)).sqrt()
    wins = sum(value < 0 if lower_is_better else value > 0 for value in deltas)
    ties = deltas.count(0)
    return dict(
        candidate_mean=mean(left), reference_mean=mean(right), delta_mean=delta_mean,
        delta_sample_sd=delta_sd, delta_ci95_low=delta_mean - radius, delta_ci95_high=delta_mean + radius,
        strict_wins=wins, ties=ties, strict_losses=len(deltas) - wins - ties,
    )


def paired_tables(endpoints, readout):
    seed_rows, summaries, summary_lookup = [], [], {}
    contrasts = [(arm, ref, ref_readout) for arm in ARMS for ref, ref_readout in REFERENCES]
    contrasts.append((DB, NAT, readout))
    for arm, reference, reference_readout in contrasts:
        for stage in STAGES:
            context = dict(
                dataset="kuairand", split="validation", test_access_count=0, stage=stage,
                arm=arm, readout=readout, model=NAMES[arm], reference_arm=reference,
                reference_readout=reference_readout, reference_model=NAMES[reference],
            )
            complete = []
            for seed in SEEDS:
                candidate = endpoints.get((arm, readout, seed, stage))
                ref = endpoints.get((reference, reference_readout, seed, stage))
                both = candidate is not None and ref is not None
                if both:
                    complete.append((candidate, ref))
                seed_rows.append(dict(
                    **context, seed=seed, availability="complete" if both else "incomplete",
                    candidate_available=candidate is not None, reference_available=ref is not None,
                    candidate_attempt=candidate["attempt"] if candidate else None,
                    reference_attempt=ref["attempt"] if ref else None,
                    candidate_epoch=candidate["epoch"] if candidate else None,
                    reference_epoch=ref["epoch"] if ref else None,
                    **{f"candidate_{key}": candidate[key] if candidate else None for key in METRICS},
                    **{f"reference_{key}": ref[key] if ref else None for key in METRICS},
                    **{f"delta_{key}": Decimal(str(candidate[key])) - Decimal(str(ref[key])) if both else None
                       for key in METRICS},
                ))
            sufficient = len(complete) == len(SEEDS)
            for key in METRICS:
                values = paired_stats(
                    [a[key] for a, _ in complete], [b[key] for _, b in complete], key.endswith("logloss"),
                ) if sufficient else dict.fromkeys(STAT_FIELDS)
                summary = dict(
                    **context, metric=key, availability="complete" if sufficient else "incomplete",
                    n_expected=len(SEEDS), n_complete=len(complete), **values,
                )
                summaries.append(summary)
                summary_lookup[arm, reference, reference_readout, stage, key] = summary
    p.require(len(seed_rows) == 105 and len(summaries) == 21 * len(METRICS), "Registered pair matrix differs")
    return seed_rows, summaries, summary_lookup


def gate_results(summary, complete):
    gates = {}
    for arm in ARMS:
        macro = summary[arm, A2, ONLINE, "selected", "macro_auc"]
        status = dict(
            status="withheld", n_expected=len(SEEDS), n_complete=macro["n_complete"], candidate_readout=FAST,
            reference_arm=A2, reference_readout=ONLINE, stage="selected", min_macro_auc_delta=float(MACRO_MARGIN),
            min_each_cell_auc_delta=float(CELL_FLOOR), reference_selected_macro_auc=0.6956003222399485,
            min_candidate_macro_auc=0.6986003222399485,
        )
        if complete:
            cells = {key: summary[arm, A2, ONLINE, "selected", key]["delta_mean"] for key in CELL_AUC}
            failed = [key for key, delta in cells.items() if delta < CELL_FLOOR]
            macro_passed = macro["delta_mean"] >= MACRO_MARGIN
            status.update(
                status="pass" if macro_passed and not failed else "fail",
                macro_passed=macro_passed, cells_passed=not failed, failed_cells=failed,
                candidate_macro_auc=float(macro["candidate_mean"]), reference_macro_auc=float(macro["reference_mean"]),
                macro_auc_delta=float(macro["delta_mean"]),
                cell_auc_deltas={key: float(delta) for key, delta in cells.items()},
            )
        gates[arm] = status
    return gates


def reference_rows(document, groups, costs):
    curves, records = {}, []
    for (arm, name, seed), rows in groups.items():
        pin = document["references"][arm][str(seed)]
        path = Path(pin["directory"])
        curves[arm, name, seed] = [
            dict(row, attempt=path.name, attempt_status="frozen", source_table=str(path / "validation_epochs.csv"))
            for row in rows
        ]
    for (arm, seed), receipt in costs.items():
        pin = document["references"][arm][str(seed)]
        path = Path(pin["directory"])
        records.append(dict(
            **receipt, model=NAMES[arm], attempt=path.name, path=str(path), origin="frozen_reference", status="frozen",
            validation_readouts_per_epoch=receipt["row_count"] // receipt["epochs"],
            wall_time_scope="archived worker elapsed", archive_commit=pin["commit"],
            manifest_sha256=pin["files_sha256"]["run_manifest.json"],
            completion_sha256=pin["files_sha256"]["_SUCCESS.json"],
        ))
    return curves, records


def domain_attributes(endpoints):
    rows = []
    for domain in range(3):
        for task in range(2):
            cell = f"d{domain}t{task}"
            train_rows, validation_rows = p.TRAIN_COUNTS[domain], p.VAL_COUNTS[domain]
            train_positive, validation_positive = p.TRAIN_POSITIVES[domain][task], p.VAL_POSITIVES[domain][task]
            context = dict(
                dataset="kuairand", split="validation", cell=cell, domain=domain, original_tab=(0, 1, 4)[domain],
                task=task, task_name=("click", "long_view")[task],
                train_rows=train_rows, train_traffic_weight=train_rows / sum(p.TRAIN_COUNTS),
                train_positives=train_positive, train_negatives=train_rows - train_positive,
                train_positive_rate=train_positive / train_rows,
                validation_rows=validation_rows, validation_traffic_weight=validation_rows / sum(p.VAL_COUNTS),
                validation_positives=validation_positive, validation_negatives=validation_rows - validation_positive,
                validation_positive_rate=validation_positive / validation_rows,
            )
            for reference in (WD, A2):
                for name in READOUTS:
                    for stage in STAGES:
                        results = [endpoints[reference, name, seed, stage] for seed in SEEDS]
                        auc = [row[f"{cell}_auc"] for row in results]
                        logloss = [row[f"{cell}_logloss"] for row in results]
                        rows.append(dict(
                            **context, reference_arm=reference, reference_readout=name, stage=stage,
                            baseline_auc_mean=mean(auc), baseline_logloss_mean=mean(logloss),
                            **{f"baseline_auc_s{seed}": value for seed, value in zip(SEEDS, auc, strict=True)},
                            **{f"baseline_logloss_s{seed}": value for seed, value in zip(SEEDS, logloss, strict=True)},
                        ))
    return rows


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=path.parent, delete=False) as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, sort_keys=True, allow_nan=False) if isinstance(value, (dict, list)) else value
                for key, value in row.items()
            })
    Path(stream.name).replace(path)


def build(report=p.REPORT, output=None):
    document, frozen_groups, frozen_costs = p.preflight()
    sources = p.verify_local_sources()
    groups, cost_rows = reference_rows(document, frozen_groups, frozen_costs)
    candidates, attempts, candidate_costs, roster = collect_candidates(report / "runs", document, sources)
    groups.update(candidates)
    cost_rows.extend(candidate_costs)
    endpoint_lookup, endpoints = endpoint_tables(groups, roster)
    paired, summaries, summary_lookup = paired_tables(endpoint_lookup, FAST)
    online, online_summaries, _ = paired_tables(endpoint_lookup, ONLINE)
    missing = [item for item in roster if item["accepted_attempt"] is None]
    availability = dict(
        dataset="kuairand", split="validation", test_access_count=0,
        reference_hash=p.digest(document), source_hash=p.digest(sources),
        planned_trajectories=len(ROSTER), accepted_trajectories=len(ROSTER) - len(missing),
        references=len(frozen_costs), roster=roster, missing=missing, attempts=attempts,
        complete=not missing, gates=gate_results(summary_lookup, not missing),
    )
    output = output if output is not None else report / "tables"
    tables = {
        "validation_epochs.csv": [
            dict(row, model=NAMES[arm]) for (arm, _, _), rows in groups.items() for row in rows
        ],
        "endpoints.csv": endpoints,
        "paired_seed.csv": paired,
        "paired_summary.csv": summaries,
        "domain_attributes.csv": domain_attributes(endpoint_lookup),
        "trajectory_costs.csv": cost_rows,
        "online_paired_seed.csv": online,
        "online_paired_summary.csv": online_summaries,
    }
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in tables.items():
        write_csv(output / filename, rows)
    p.write_json(output / "availability.json", availability)
    return availability


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=p.REPORT, help="Report root containing runs")
    parser.add_argument("--output", type=Path, help="Tables directory, defaults to REPORT/tables")
    args = parser.parse_args()
    availability = build(args.report, args.output)
    print(json.dumps({
        key: availability[key] for key in ("complete", "planned_trajectories", "accepted_trajectories", "gates")
    }, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

"""Authenticate Round 4 perturbation trajectories and build the Validation tables."""

import argparse
import csv
import hashlib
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
from experiments.m3oe_hapsc_20261214 import build_tables as r1_tables
from experiments.m3oe_hapsc_20261214 import provenance as r1_provenance

FRDROP, HMIX = ARMS = p.ARMS
NAT = "M3_HAPSC_NAT"
WD, A2 = p.WD, p.HG
ONLINE, FAST = READOUTS = p.READOUTS
SEEDS, EPOCHS, METRICS = p.SEEDS, p.EPOCHS, p.METRICS
LAST_STEP = len(EPOCHS) * p.UPDATES
STAGES = {"selected": None, "E10": 10, "E50": 50}
ROSTER = tuple((arm, seed) for arm in ARMS for seed in SEEDS)
FROZEN_ARMS = (WD, A2, NAT)
FAST_REFERENCES = ((WD, FAST), (A2, FAST), (A2, ONLINE), (NAT, FAST))
ONLINE_REFERENCES = (*FAST_REFERENCES, (WD, ONLINE))
NAT_AVAILABILITY = r1_provenance.REPORT / "tables" / "availability.json"
NAT_AVAILABILITY_SHA256 = "9b42ad0c305408945ffa62064790f8f6de7e5b16d61a6d8693eccfc1a7742274"
NAT_SOURCE_HASH = "f7dc38c54c91c04b8fc3e4427bfd6f2ec0a28a85c7e82c79f3a1731dcfa1b692"
CELL_AUC = tuple(f"{cell}_auc" for cell in p.CELLS)
NAMES = {arm: "M3oE fixed1" for arm in (*ARMS, WD, NAT)} | {A2: "HyperGate"}
IDENTITY = (
    "arm", "seed", "dataset", "split", "data_hash", "source_hash", "config_hash", "init_hash",
    "test_access_count", "reference_hash", "version", "trajectory_id",
)
RUNTIME = ("device", "device_name", "device_uuid", "pid", "cuda_visible_devices", "cuda", "torch")
FIELD_DROPS = ("field_mask_fraction_v1", "field_mask_fraction_v2")
VIEW_DIFFS = tuple(f"mean_abs_view_diff_d{domain}" for domain in range(3))
MIX_ROWS = tuple(f"mix_rows_d{domain}" for domain in range(3))
TRAIN_LOSSES = ("train_primary_loss", "train_aux_loss", "train_total_loss")
FRDROP_DIAGNOSTICS = (*FIELD_DROPS, *VIEW_DIFFS)
HMIX_DIAGNOSTICS = ("mix_alpha_mean", "self_pair_fraction", *MIX_ROWS)
DIAGNOSTICS = (*TRAIN_LOSSES, *FRDROP_DIAGNOSTICS, *HMIX_DIAGNOSTICS)
EPOCH_TOTALS = (
    "updates", "exposure_rows", "embedding_rows", "natural_rows", "perturbed_rows", "teacher_rows",
    "embedding_forwards", "natural_forwards", "perturbed_forwards", "teacher_forwards", "backward_calls", "ema_updates",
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


def training_budget(arm, epochs):
    rows, steps = epochs * p.EXPOSURE, epochs * p.UPDATES
    natural = int(arm == HMIX)
    perturbed = 2 - natural
    return dict(
        updates=steps, exposure_rows=rows, embedding_rows=rows, natural_rows=natural * rows,
        perturbed_rows=perturbed * rows, teacher_rows=0, embedding_forwards=steps,
        natural_forwards=natural * steps, perturbed_forwards=perturbed * steps, teacher_forwards=0,
        backward_calls=steps, ema_updates=steps,
    )


def verify_epoch_training(train, resources, epoch, expected_order, arm):
    p.require(arm in ARMS and epoch in EPOCHS, f"Unregistered arm or epoch: {arm}/E{epoch}")
    budget = training_budget(arm, 1) | dict(
        optimizer_steps=epoch * p.UPDATES, covered_rows=p.EXPOSURE,
        batch_size=p.PROTOCOL["batch_size"], last_batch_size=116,
    )
    p.require(all(type(train[k]) is int and train[k] == value for k, value in budget.items())
              and train["row_order_hash"] == expected_order and train["lr"] == p.PROTOCOL["lr"],
              f"E{epoch}: row order, two-view training budget or learning rate differs")
    p.require(all(finite(train[k]) and train[k] > 0 for k in p.COST_FIELDS)
              and check_memory(resources) and all(train[k] == resources[k] for k in p.RESOURCE_FIELDS),
              f"E{epoch}: invalid timing or memory")
    p.require(all(finite(train[k]) for k in TRAIN_LOSSES)
              and train["train_objective"]["loss"] == train["train_total_loss"]
              and all(train["train_objective"][k] == train[k] for k in DIAGNOSTICS)
              and math.isclose(
                  train["train_total_loss"], train["train_primary_loss"] + 0.5 * train["train_aux_loss"],
                  abs_tol=1e-6, rel_tol=1e-6,
              ),
              f"E{epoch}: invalid objective metadata")
    if arm == FRDROP:
        p.require(
            all(finite(train[key], 0, 1) for key in FRDROP_DIAGNOSTICS)
            and all(train[key] is None for key in HMIX_DIAGNOSTICS),
            f"E{epoch}: invalid FRDrop masks or domain view differences",
        )
    else:
        p.require(
            finite(train["mix_alpha_mean"], 0.5, 1) and finite(train["self_pair_fraction"], 0, 1)
            and all(type(train[key]) is int and train[key] == count
                    for key, count in zip(MIX_ROWS, p.TRAIN_COUNTS, strict=True))
            and all(train[key] is None for key in FRDROP_DIAGNOSTICS),
            f"E{epoch}: invalid HMIX coefficients, self-pair fraction or domain coverage",
        )


def csv_matches(raw, row):
    if raw.keys() != row.keys():
        return False
    for key, value in row.items():
        if isinstance(value, (dict, list)):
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
              and type(manifest["test_access_count"]) is type(receipt["test_access_count"]) is int
              and identity["trajectory_id"] == p.digest({k: identity[k] for k in IDENTITY[:-1]})
              and manifest["local_sources"] == sources and manifest["attempt"] == str(path.resolve())
              and Path(manifest["data_root"]).resolve() == p.INPUT_ROOT.resolve()
              and manifest["inputs"] == p.frozen.LOCK["data"] and manifest["parameter_count"] == 1_614_254,
              "Run source, data, model initialization, or attempt identity differs")
    args = SimpleNamespace(**(manifest["config"] | {"arm": arm, "data_root": p.INPUT_ROOT}))
    p.require(manifest["config"] == configuration(args) and identity["config_hash"] == p.digest(manifest["config"]),
              "Registered training configuration differs")
    optimizer_groups = manifest["optimizer_groups"]
    p.require(
        len(optimizer_groups) == 1 and optimizer_groups[0]["weight_decay"] == p.PROTOCOL["weight_decay"]
        and optimizer_groups[0]["tensor_count"] == 134
        and optimizer_groups[0]["parameter_count"] == manifest["parameter_count"],
        "Coupled Adam group settings or parameter coverage differ",
    )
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
        verify_epoch_training(train, payload["resources"], epoch, expected_order, arm)
        for name, row in epoch_rows.items():
            p.require(all(row[k] == value for k, value in identity.items()) and row["epoch"] == epoch
                      and p.metrics.HASH.fullmatch(row["model_hash"]) and csv_matches(csv_rows[epoch, name], row)
                      and all(row[k] == value for k, value in train.items()),
                      f"E{epoch}/{name}: epoch receipt identity, model digest, training fields or CSV differ")
            verify_validation_scalars(row)
            groups[name].append(row)

    for name, rows in groups.items():
        selected = p.metrics.peak(rows, "macro_auc")
        p.require(receipt["selected"][name] == {k: selected[k] for k in ("epoch", "model_hash", "macro_auc")}
                  and all(row["best_epoch"] == selected["epoch"] and row["selected"] == int(row is selected)
                          and row["training_seconds"] == receipt["training_seconds"] for row in rows),
                  f"{name}: independent full-precision selection or total training time differs")
    online = groups[ONLINE]
    expected_totals = training_budget(arm, len(EPOCHS)) | {"optimizer_steps": LAST_STEP}
    p.require(all(receipt[k] == sum(row[k] for row in online) for k in EPOCH_TOTALS)
              and all(type(receipt[k]) is int and receipt[k] == value for k, value in expected_totals.items())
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
    require_epoch_files(path)
    try:
        return validate_attempt(path, arm, seed, document, sources)
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def require_epoch_files(path):
    p.require(
        {file.name for file in path.glob("epoch_[0-9][0-9][0-9].json")} == {f"epoch_{epoch:03d}.json" for epoch in EPOCHS},
        f"{path}: expected precisely 50 epoch JSON files",
    )


def frozen_nat(document):
    """Verify the five accepted Round 1 NAT trajectories using their original contract."""
    payload = NAT_AVAILABILITY.read_bytes()
    p.require(hashlib.sha256(payload).hexdigest() == NAT_AVAILABILITY_SHA256,
              f"Round 1 availability digest differs: {NAT_AVAILABILITY}")
    availability = json.loads(payload)
    sources = r1_provenance.verify_local_sources()
    p.require(availability["source_hash"] == p.digest(sources) == NAT_SOURCE_HASH
              and availability["reference_hash"] == p.digest(document)
              and availability["dataset"] == "kuairand" and availability["split"] == "validation"
              and availability["test_access_count"] == 0 and availability["complete"] is True,
              "Round 1 NAT source, reference, or Validation identity differs")
    roster = [row for row in availability["roster"] if row["arm"] == NAT]
    accepted = [row for row in availability["attempts"] if row["arm"] == NAT and row["status"] == "completed"]
    p.require(len(roster) == len(accepted) == len(SEEDS)
              and {row["seed"] for row in roster} == {row["seed"] for row in accepted} == set(SEEDS),
              "Round 1 NAT accepted roster differs")
    accepted_by_seed = {row["seed"]: row for row in accepted}
    runs = r1_provenance.REPORT / "runs"
    groups, costs = {}, {}
    for slot in roster:
        seed = slot["seed"]
        record = accepted_by_seed[seed]
        attempt = slot["accepted_attempt"]
        p.require(slot["status"] == "completed" and slot["validation_error"] is None
                  and attempt in slot["attempts"] and attempt == record["attempt"] and ATTEMPT_NAME.fullmatch(attempt)
                  and record["epochs_recorded"] == len(EPOCHS) and record["validation_readouts_per_epoch"] == len(READOUTS)
                  and record["epoch1_parity_passed"] is True and record["test_access_count"] == 0,
                  f"Round 1 NAT/s{seed}: accepted attempt differs")
        path = runs / NAT / f"s{seed}" / attempt
        p.require(record["path"] == str(path.resolve()), f"Round 1 NAT/s{seed}: attempt path differs")
        for filename, field in (("run_manifest.json", "manifest_sha256"), ("_SUCCESS.json", "completion_sha256"),
                                ("validation_epochs.csv", "csv_sha256")):
            p.require(p.sha_file(path / filename) == record[field], f"Round 1 NAT/s{seed}: pinned {filename} differs")
        require_epoch_files(path)
        completion = r1_tables.checked_attempt(runs, NAT, seed, document, sources)
        p.require(completion is not None, f"Round 1 NAT/s{seed}: completion absent")
        manifest, receipt, curves = completion
        p.require(manifest["attempt"] == record["path"] and receipt["trajectory_id"] == record["trajectory_id"]
                  and receipt["csv_sha256"] == record["csv_sha256"],
                  f"Round 1 NAT/s{seed}: model trajectory or Validation CSV identity differs")
        groups.update({(NAT, name, seed): rows for name, rows in curves.items()})
        costs[NAT, seed] = receipt | {
            key: record[key] for key in (
                "path", "manifest_sha256", "completion_sha256", "full_process_peak_mib", "epoch1_parity_passed",
            )
        }
    return groups, costs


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
        trajectory_id=receipt.get("trajectory_id"), full_process_peak_mib=max(peaks, default=None),
        test_access_count=receipt.get("test_access_count"),
        gpu_uuid=next((event["gpu_uuid"] for event in reversed(events) if event.get("gpu_uuid")), None),
        dispatch_outcome=terminal.get("event"), dispatch_exit_code=terminal.get("exit_code"),
    )
    if accepted:
        record["manifest_sha256"] = p.sha_file(path / "run_manifest.json")
        record["completion_sha256"] = p.sha_file(path / "_SUCCESS.json")
        record["csv_sha256"] = receipt["csv_sha256"]
    return record


def attempt_cost(record, receipt):
    fields = ("training_seconds", "validation_seconds", "wall_seconds", *p.RESOURCE_FIELDS)
    costs = {key: receipt.get(key) for key in fields}
    costs.update({
        key: receipt[key] for key in (*IDENTITY, *RUNTIME, *EPOCH_TOTALS, "optimizer_steps", "epochs", "row_count")
        if key in receipt and key not in record
    })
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
    return dict(**record, origin="R4 perturbation EMA", model=NAMES[record["arm"]], wall_time_scope=scope, **costs)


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
            costs.append(dict(arm=arm, seed=seed, status="missing", origin="R4 perturbation EMA", model=NAMES[arm],
                              dataset="kuairand", split="validation"))
    return groups, attempts, costs, roster


def exposure_locks(groups, document):
    """Summarize the WD initialization and row-order checks on accepted trajectories."""
    locks = {}
    for arm in ARMS:
        seeds = []
        for seed in SEEDS:
            reference = document["references"][WD][str(seed)]
            curve = groups.get((arm, ONLINE, seed), [])
            orders = [row["row_order_hash"] for row in curve]
            p.require(not curve or (curve[0]["init_hash"] == reference["init_hash"]
                      and orders == reference["row_order_hashes"]), f"{arm}/s{seed}: WD exposure lock differs")
            seeds.append(dict(
                seed=seed, expected_init_hash=reference["init_hash"],
                observed_init_hash=curve[0]["init_hash"] if curve else None,
                expected_row_order_digest=p.digest(reference["row_order_hashes"]),
                observed_row_order_digest=p.digest(orders) if curve else None,
                verified_epoch_locks=len(orders),
            ))
        expected = len(SEEDS) * len(EPOCHS)
        verified = sum(record["verified_epoch_locks"] for record in seeds)
        locks[arm] = dict(expected_epoch_locks=expected, verified_epoch_locks=verified, passed=verified == expected,
                          seeds=seeds)
    return locks


def endpoint_tables(groups, roster):
    lookup, rows = {}, []
    status = {(record["arm"], record["seed"]): record["status"] for record in roster}
    for arm in (*ARMS, *FROZEN_ARMS):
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
    references = FAST_REFERENCES if readout == FAST else ONLINE_REFERENCES
    contrasts = [(arm, readout, reference, reference_readout)
                 for arm in ARMS for reference, reference_readout in references]
    contrasts.append((HMIX, readout, FRDROP, readout))
    return contrast_tables(endpoints, contrasts)


def ema_bonus_tables(endpoints):
    """Use paired seed statistics for the Fast and Online readouts of each trajectory."""
    return contrast_tables(endpoints, [(arm, FAST, arm, ONLINE) for arm in (*ARMS, *FROZEN_ARMS)])


def contrast_tables(endpoints, contrasts):
    seed_rows, summaries, summary_lookup = [], [], {}
    for arm, readout, reference, reference_readout in contrasts:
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
    paths = {}
    for (arm, seed), receipt in costs.items():
        if arm == NAT:
            path = Path(receipt["path"])
            archive = {}
        else:
            pin = document["references"][arm][str(seed)]
            path = Path(pin["directory"])
            archive = dict(
                archive_commit=pin["commit"],
                manifest_sha256=pin["files_sha256"]["run_manifest.json"],
                completion_sha256=pin["files_sha256"]["_SUCCESS.json"],
            )
        paths[arm, seed] = path
        records.append(receipt | archive | dict(
            model=NAMES[arm], attempt=path.name, path=str(path), origin="frozen_reference", status="frozen",
            validation_readouts_per_epoch=receipt["row_count"] // receipt["epochs"],
            wall_time_scope="archived worker elapsed",
        ))
    for (arm, name, seed), rows in groups.items():
        path = paths[arm, seed]
        curves[arm, name, seed] = [
            dict(row, attempt=path.name, attempt_status="frozen", source_table=str(path / "validation_epochs.csv"))
            for row in rows
        ]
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
            for reference in FROZEN_ARMS:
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
    nat_groups, nat_costs = frozen_nat(document)
    frozen_groups.update(nat_groups)
    frozen_costs.update(nat_costs)
    sources = p.verify_local_sources()
    groups, cost_rows = reference_rows(document, frozen_groups, frozen_costs)
    candidates, attempts, candidate_costs, roster = collect_candidates(report / "runs", document, sources)
    locks = exposure_locks(candidates, document)
    groups.update(candidates)
    cost_rows.extend(candidate_costs)
    endpoint_lookup, endpoints = endpoint_tables(groups, roster)
    paired, summaries, summary_lookup = paired_tables(endpoint_lookup, FAST)
    online, online_summaries, _ = paired_tables(endpoint_lookup, ONLINE)
    bonus, bonus_summaries, _ = ema_bonus_tables(endpoint_lookup)
    missing = [item for item in roster if item["accepted_attempt"] is None]
    complete = not missing and all(lock["passed"] for lock in locks.values())
    availability = dict(
        dataset="kuairand", split="validation", test_access_count=0,
        reference_hash=p.digest(document), source_hash=p.digest(sources),
        nat_availability_sha256=NAT_AVAILABILITY_SHA256, nat_source_hash=NAT_SOURCE_HASH,
        planned_trajectories=len(ROSTER), accepted_trajectories=len(ROSTER) - len(missing),
        references=len(frozen_costs), roster=roster, missing=missing, attempts=attempts,
        wd_exposure_locks=locks, complete=complete, gates=gate_results(summary_lookup, complete),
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
        "ema_bonus_seed.csv": bonus,
        "ema_bonus_summary.csv": bonus_summaries,
    }
    p.require(len(endpoints) == 150 and len(tables["domain_attributes.csv"]) == 108,
              "Registered Validation endpoint or domain matrix differs")
    p.require((len(paired), len(summaries), len(online), len(online_summaries), len(bonus), len(bonus_summaries))
              == (135, 891, 165, 1089, 75, 495), "Registered contrast matrix differs")
    if complete:
        p.require(len(tables["validation_epochs.csv"]) == 2500, "Registered Validation epoch matrix differs")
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
    summary = {
        key: availability[key] for key in ("complete", "planned_trajectories", "accepted_trajectories", "gates")
    }
    summary["wd_exposure_locks"] = {
        arm: lock["verified_epoch_locks"] for arm, lock in availability["wd_exposure_locks"].items()
    }
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
    return 0 if availability["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

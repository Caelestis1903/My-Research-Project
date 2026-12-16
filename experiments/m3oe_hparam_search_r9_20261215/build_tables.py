"""Authenticate Round 9 Validation attempts and build Phase A selection tables."""

import argparse
import csv
import json
import math
from collections import defaultdict
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from . import provenance as p
from experiments.m3oe_dsmh_cross_r7_20261215 import build_tables as r7_tables
from experiments.m3oe_havat_r5_20261215 import build_tables as r5_tables
from experiments.m3oe_pert_ema_r4_20261214 import build_tables as historical

KUAI, ML = p.KUAI, p.ML
INCUMBENT = r7_tables.INCUMBENT
ONLINE, FAST, TEACHER, SLOW, MH_LOGIT = p.READOUTS
WD, A2 = historical.WD, historical.A2
ML_PRIMARY, A00, FIXED_EMA = r7_tables.ML_PRIMARY, r7_tables.A00, r7_tables.FIXED_EMA
STAGES = historical.STAGES
RUNTIME = historical.RUNTIME
STAGE = dict(stage_status=p.STAGE_STATUS, stage_label=p.STAGE_LABEL)
IDENTITY = (*historical.IDENTITY[:-1], "base_init_hash", *STAGE, "trajectory_id")
SEED, = p.SEEDS
METRICS, EPOCHS, ROSTER = p.METRICS, p.EPOCHS, p.ROSTER
ATTEMPT_NAME = historical.ATTEMPT_NAME
CLEAN_EPOCHS = 3
PARITY_FIELDS = r5_tables.PARITY_FIELDS
finite = historical.finite
DIGEST = p.metrics.HASH

NAMES = r7_tables.NAMES | p.MODEL_BY_ARM
FROZEN_REFERENCES = {
    (KUAI, INCUMBENT, FAST): ("incumbent", "R5", "0.7066317619209203"),
    (KUAI, WD, FAST): ("wd", "S2 WD", "0.6996888425702292"),
    (KUAI, A2, ONLINE): ("a2_online", "A2", "0.6951906246088685"),
    (ML, INCUMBENT, FAST): ("incumbent", "7R", "0.7586243411913817"),
    (ML, A00, FIXED_EMA): ("a00_fixed_ema", "S5 / A_HISTORY", "0.7600264673742226"),
    (ML, ML_PRIMARY, ONLINE): ("m3oe_online", "S5 / A_HISTORY", "0.7569106276920227"),
}
R8_TABLES = p.R8_REPORT / "tables"
R8_TABLE_PINS = {
    "availability.json": "4eee1133880730884955a9f0e8d1ef849c3c108b08161fe338724be1c5bb73e4",
    "endpoints.csv": "05bfd3a58a07636e86825e70e9ec1763ff5f0649b56e64d152b9fbc6d5a34d2a",
    "validation_epochs.csv": "7cef6b2631f373c6bb9f2fb81fc17fc1597d59fe1359e2a179ebbd833398f582",
    "trajectory_costs.csv": "95650b79d8bd501def460da1c69bddb976784e65b0ac732645f0947fea424fbb",
}
R8_SOURCE_HASH = "09ae267131c9a07ac3fb8dc6de46c4ebab6837b22a97bc1bc16bc5009b9d91d0"
ENDPOINT_ONLY = {(ML, A00, FIXED_EMA), (ML, ML_PRIMARY, ONLINE)}
RECIPE_FIELDS = ("profile", "method", "batch_size", "eval_batch_size", "lr", "weight_decay", "dropout",
                 "eps_rel", "lambda_max", "rho", "rho_teacher", "rho_slow", "asam_rho_max", "steps_per_epoch",
                 "expected_short_batch")

VAT_FIELDS = ("adv_grad_nonzero_frac", *r5_tables.ADV_DIFFS)
DIAGNOSTICS = (
    "train_sup_loss", "train_vat_loss", "train_clean_hist_loss", "train_total_loss", "train_asam_loss",
    "lambda", "eps_rel", "asam_rho", "asam_pert_norm", "emb_nd_norm_mean", "trunk_h_norm_mean",
    *VAT_FIELDS,
)


@lru_cache(maxsize=len(ROSTER))
def expected_initialization(dataset, arm, seed):
    """Reconstruct CPU initialization from pinned feature metadata without retaining model state."""
    import torch

    from .models import base_state_dict, baseline, build_model

    path = p.INPUT_ROOT / "train_validation_inputs" / dataset / "features.json"
    p.require(not path.is_symlink() and p.sha_file(path) == p.DATA_PINS[dataset]["features_sha256"],
              f"Feature pin differs: {path}")
    bundle = SimpleNamespace(features=SimpleNamespace(**p.read_json(path)))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = build_model(bundle, dataset, arm, seed)
    base = baseline.state_digest(base_state_dict(model))
    full = baseline.state_digest(model.state_dict())
    return base, full, sum(parameter.requires_grad for parameter in model.parameters())


def verify_manifest(manifest, path, dataset, arm, seed, document, code_hash, sources=None):
    """Authenticate a manifest before using its calibration or formal epoch receipts."""
    from .worker import configuration

    p.require(type(seed) is int and (dataset, arm, seed) in ROSTER,
              f"Unregistered trajectory: {dataset}/{arm}/s{seed}")
    reference_hash = p.digest(document)
    p.require(reference_hash == p.REFERENCE_DIGEST, "Frozen Round 8 reference digest differs")
    base, full, tensors = expected_initialization(dataset, arm, seed)
    p.require(base == full == p.base_init_hash(dataset, seed),
              f"{dataset}/{arm}/s{seed}: reconstructed state differs from frozen base initialization")
    if dataset == KUAI:
        p.require(base == document["references"][WD][str(seed)]["init_hash"],
                  f"{dataset}/{arm}/s{seed}: reconstructed state differs from frozen WD")
    identity = {key: manifest[key] for key in IDENTITY}
    expected = dict(
        dataset=dataset, arm=arm, seed=seed, split="validation", data_hash=p.DATA_HASH[dataset],
        source_hash=code_hash, base_init_hash=base, init_hash=full, test_access_count=0,
        reference_hash=reference_hash, version=p.VERSION, **STAGE,
    )
    expected_inputs = p.DATA_PINS[dataset]
    p.require(all(identity[key] == value for key, value in expected.items())
              and type(identity["seed"]) is type(identity["test_access_count"]) is int
              and identity["trajectory_id"] == p.digest({key: identity[key] for key in IDENTITY[:-1]})
              and p.digest(manifest["local_sources"]) == code_hash
              and (sources is None or manifest["local_sources"] == sources)
              and manifest["attempt"] == str(path.resolve())
              and Path(manifest["data_root"]).resolve() == p.INPUT_ROOT.resolve()
              and manifest["inputs"] == expected_inputs
              and type(manifest["parameter_count"]) is int
              and manifest["parameter_count"] == p.PARAM_COUNTS[dataset][arm]
              and manifest["shadow_init_hashes"] == dict.fromkeys((FAST, TEACHER, SLOW), full),
              "Run source, data, model or shadow initialization, parameter count, or attempt identity differs")
    config = manifest["config"]
    expected_config = configuration(SimpleNamespace(dataset=dataset, arm=arm))
    p.require(identity["config_hash"] == p.digest(config) == p.digest(expected_config),
              "Registered training configuration differs")
    expected_group = dict(weight_decay=expected_config["weight_decay"], tensor_count=tensors,
                          parameter_count=manifest["parameter_count"])
    p.require(manifest["optimizer_groups"] == [expected_group], "Coupled Adam group settings or parameter coverage differ")
    reference_path = Path(manifest["reference_manifest"])
    p.require(reference_path.is_absolute() and reference_path.resolve() == p.REFERENCE_MANIFEST.resolve()
              and p.sha_file(reference_path) == r7_tables.p.PINS["reference_manifest"]["sha256"],
              "Run reference path or file digest differs")
    p.require(type(manifest["pid"]) is int and manifest["pid"] > 0 and tuple(manifest["readouts"]) == p.READOUTS
              and finite(manifest["attempt_started"], low=1)
              and all(isinstance(manifest[key], str) and manifest[key] for key in RUNTIME if key != "pid")
              and manifest["device"] == "cuda:0"
              and manifest["device_uuid"].removeprefix("GPU-") == manifest["cuda_visible_devices"].removeprefix("GPU-"),
              "Run runtime identity or readouts differ")
    return identity


def epoch_budget(dataset, epoch, config):
    active = epoch > CLEAN_EPOCHS
    student_passes = 1 + int(active and config["method"] == "asam")
    probe_passes = int(active) * (1 + int(config["method"] == "pgd2"))
    exposure, updates = p.EXPOSURE[dataset], config["steps_per_epoch"]
    validation_size = sum(p.VAL_COUNTS[dataset])
    batches = math.ceil(validation_size / config["eval_batch_size"])
    passes = dict(
        embedding=student_passes, natural=student_passes, perturbed=student_passes * int(active),
        probe=probe_passes, teacher=int(active),
    )
    forwards = {
        f"{path}_{unit}": calls * size
        for path, calls in passes.items() for unit, size in (("rows", exposure), ("forwards", updates))
    }
    return dict(
        **forwards, updates=updates, backward_calls=student_passes * updates,
        ema_updates=updates, ema_fast_updates=updates, ema_teacher_updates=updates, ema_slow_updates=updates,
        optimizer_steps=epoch * updates, exposure_rows=exposure, covered_rows=exposure if active else 0,
        probe_backward_calls=probe_passes * updates, batch_size=config["batch_size"],
        last_batch_size=config["expected_short_batch"], validation_rows=4 * validation_size,
        validation_forwards=4 * batches, validation_batches=batches,
    )


def verify_epoch_payload(payload, epoch, expected_order, manifest, parity_reference=None):
    """Check all five readouts, exact exposure, schedules, diagnostics, resources and WD parity."""
    dataset = manifest["dataset"]
    p.require(type(epoch) is int and epoch in EPOCHS, f"Unregistered epoch: {epoch}")
    rows, train, resources = payload["rows"], payload["train"], payload["resources"]
    config = manifest["config"]
    active = epoch > CLEAN_EPOCHS
    p.require(all(payload[key] == train[key] == value for key, value in STAGE.items())
              and tuple(row["readout"] for row in rows) == p.READOUTS,
              f"E{epoch}: Phase A labels or epoch readouts differ")
    budget = epoch_budget(dataset, epoch, config)
    p.require(all(type(train[key]) is int and train[key] == value for key, value in budget.items())
              and train["row_order_hash"] == expected_order and train["lr"] == config["lr"],
              f"E{epoch}: epoch budgets, order or learning rate differ")
    p.require(all(finite(train[key]) and train[key] > 0 for key in p.COST_FIELDS)
              and historical.check_memory(resources) and all(train[key] == resources[key] for key in p.RESOURCE_FIELDS),
              f"E{epoch}: invalid timing or memory")

    ramp = min(1., max(0., (epoch - 3) / 6.))
    weight = config["lambda_max"] * ramp
    radius = config["eps_rel"] if active else None
    rho = config["asam_rho_max"] * ramp if active and config["method"] == "asam" else None
    p.require(finite(train["lambda"]) and train["lambda"] == weight
              and (train["eps_rel"] is None if radius is None
                   else finite(train["eps_rel"]) and train["eps_rel"] == radius)
              and (train["asam_rho"] is None if rho is None
                   else finite(train["asam_rho"]) and train["asam_rho"] == rho)
              and all(finite(train[key]) for key in ("train_sup_loss", "train_total_loss",
                                                     "emb_nd_norm_mean", "trunk_h_norm_mean")),
              f"E{epoch}: invalid schedule, supervised losses or norms")
    asam_fields = ("train_asam_loss", "asam_pert_norm")
    p.require(all(finite(train[key]) if rho is not None else train[key] is None for key in asam_fields),
              f"E{epoch}: invalid ASAM loss or ascent norm")
    clean_hist = train["train_clean_hist_loss"]
    p.require(finite(clean_hist) if active and config["method"] == "sym_hist" else clean_hist is None,
              f"E{epoch}: invalid clean historical loss")
    if active:
        p.require(finite(train["train_vat_loss"]) and all(finite(train[key], high=1) for key in VAT_FIELDS)
                  and math.isclose(train["train_total_loss"],
                                   train["train_sup_loss"] + weight * (train["train_vat_loss"] + .5 * (clean_hist or 0)),
                                   abs_tol=1e-6, rel_tol=1e-6),
                  f"E{epoch}: invalid active VAT losses or diagnostics")
    else:
        p.require(all(train[key] is None for key in ("train_vat_loss", *VAT_FIELDS))
                  and train["train_total_loss"] == train["train_sup_loss"],
                  f"E{epoch}: clean-phase VAT diagnostics differ")
    p.require(train["train_objective"] == {"loss": train["train_total_loss"], **{key: train[key] for key in DIAGNOSTICS}},
              f"E{epoch}: training objective metadata differs")

    by_readout = {row["readout"]: row for row in rows}
    for name, row in by_readout.items():
        p.require(type(row["epoch"]) is int and row["epoch"] == epoch
                  and all(row[key] == manifest[key] for key in IDENTITY)
                  and type(row["seed"]) is type(row["test_access_count"]) is int
                  and DIGEST.fullmatch(row["model_hash"])
                  and all(row[key] == value for key, value in train.items()),
                  f"E{epoch}/{name}: epoch identity, model digest or mirrored training fields differ")
        r7_tables.verify_validation_scalars(row, dataset)
    p.require(by_readout[MH_LOGIT]["model_hash"] ==
              p.digest([by_readout[FAST]["model_hash"], by_readout[SLOW]["model_hash"]]),
              f"E{epoch}: combined shadow model identity differs")
    for parity_epoch, field in PARITY_FIELDS.items():
        if dataset == KUAI and epoch == parity_epoch:
            p.require(parity_reference is not None, f"E{epoch}: WD parity reference is missing")
            p.verify_fixed1_parity(parity_reference, payload[field], by_readout, train, epoch)
        else:
            p.require(payload[field] is None, f"E{epoch}: unexpected {field} proof")
    return by_readout


def validate_attempt(path, dataset, arm, seed, document, sources):
    from .worker import TOTAL_FIELDS

    manifest = p.read_json(path / "run_manifest.json")
    receipt = p.read_json(path / "_SUCCESS.json")
    started = p.read_json(path / "STARTED.json")
    csv_path = path / "validation_epochs.csv"
    identity = verify_manifest(manifest, path, dataset, arm, seed, document, p.digest(sources), sources)
    p.require(all(started[key] == manifest[key] for key in ("dataset", "arm", "seed", *RUNTIME, *STAGE))
              and finite(started["started"], low=1) and started["started"] <= manifest["attempt_started"],
              "Startup process or trajectory identity differs from the manifest")
    p.require(manifest["stop_after_epoch"] is None, "A calibration-only attempt has a formal completion marker")
    p.require(all(receipt[key] == value for key, value in identity.items())
              and type(receipt["seed"]) is type(receipt["test_access_count"]) is int
              and all(receipt[key] == manifest[key] for key in RUNTIME),
              "Completion receipt trajectory or runtime differs from the manifest")
    p.require(receipt["complete"] is True and type(receipt["epochs"]) is int and receipt["epochs"] == len(EPOCHS)
              and type(receipt["row_count"]) is int and receipt["row_count"] == len(EPOCHS) * len(p.READOUTS)
              and tuple(receipt["readouts"]) == p.READOUTS
              and receipt["selected"].keys() == set(p.READOUTS) and receipt["csv_sha256"] == p.sha_file(csv_path),
              "Completion receipt or Validation CSV hash differs")
    raw_rows = p.metrics.read_csv(csv_path)
    csv_rows = {(int(row["epoch"]), row["readout"]): row for row in raw_rows}
    p.require(len(raw_rows) == len(csv_rows) == receipt["row_count"]
              and csv_rows.keys() == {(epoch, name) for epoch in EPOCHS for name in p.READOUTS},
              "Validation CSV epoch/readout keys differ")

    wd_record = document["references"][WD][str(seed)] if dataset == KUAI else None
    orders = p.expected_orders(document, dataset, arm, seed)
    groups = {name: [] for name in p.READOUTS}
    proofs = dict.fromkeys(PARITY_FIELDS.values())
    for epoch, order in zip(EPOCHS, orders, strict=True):
        payload = p.read_json(path / f"epoch_{epoch:03d}.json")
        rows = verify_epoch_payload(payload, epoch, order, manifest, wd_record)
        for name, row in rows.items():
            p.require(historical.csv_matches(csv_rows[epoch, name], row), f"E{epoch}/{name}: Validation CSV differs")
            groups[name].append(row)
        if epoch in PARITY_FIELDS:
            field = PARITY_FIELDS[epoch]
            proofs[field] = payload[field]
    p.require(all(receipt[key] == value for key, value in proofs.items()), "Completion parity evidence differs")
    for name, rows in groups.items():
        selected = p.metrics.peak(rows, "macro_auc")
        p.require(receipt["selected"][name] == {key: selected[key] for key in ("epoch", "model_hash", "macro_auc")}
                  and all(type(row["best_epoch"]) is type(row["selected"]) is int
                          and row["best_epoch"] == selected["epoch"] and row["selected"] == int(row is selected)
                          and row["training_seconds"] == receipt["training_seconds"] for row in rows),
                  f"{name}: independent earliest exact selection or total training time differs")
    online = groups[ONLINE]
    p.require(all(receipt[key] == sum(row[key] for row in online) for key in TOTAL_FIELDS)
              and type(receipt["optimizer_steps"]) is int
              and receipt["optimizer_steps"] == len(EPOCHS) * manifest["config"]["steps_per_epoch"]
              and receipt["training_seconds"] == receipt["train_seconds"]
              and finite(receipt["wall_seconds"]) and receipt["wall_seconds"] > 0 and historical.check_memory(receipt)
              and all(receipt[key] >= max(row[key] for row in online)
                      for key in ("peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes", "rss_peak_bytes")),
              "Completion budgets, timings or resources differ")
    return manifest, receipt, groups


def checked_attempt(runs, dataset, arm, seed, document, sources):
    """Return the sole authenticated completion, or None if no attempt finished."""
    p.require(type(seed) is int and (dataset, arm, seed) in ROSTER,
              f"Unregistered trajectory: {dataset}/{arm}/s{seed}")
    parent = runs / dataset / arm / f"s{seed}"
    paths = [path.parent for path in parent.glob("attempt*/_SUCCESS.json")
             if ATTEMPT_NAME.fullmatch(path.parent.name)]
    p.require(len(paths) <= 1, f"{dataset}/{arm}/s{seed}: found {len(paths)} completion receipts")
    if not paths:
        return None
    path = paths[0]
    p.require(not any((path / marker).exists() for marker in ("FAILED.json", "INTERRUPTED.json", "CALIBRATED.json")),
              f"{path}: conflicting completion markers")
    historical.require_epoch_files(path)
    try:
        return validate_attempt(path, dataset, arm, seed, document, sources)
    except (ArithmeticError, AttributeError, KeyError, OSError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def dispatcher_events(runs):
    events = defaultdict(list)
    path = runs / "dispatch.events.jsonl"
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    event = json.loads(line)
                    for record in event.get("jobs", [event]):
                        key = tuple(record.get(field) for field in ("dataset", "arm", "seed", "attempt"))
                        if key[:3] in ROSTER and isinstance(key[3], str) and ATTEMPT_NAME.fullmatch(key[3]):
                            events[key].append(record | {"event": event["event"]})
    return events


def attempt_cost(record, accepted):
    from .worker import TOTAL_FIELDS

    path = Path(record["path"])
    manifest, receipt = accepted[:2] if accepted else ({}, {})
    fields = ("training_seconds", "wall_seconds", *p.RESOURCE_FIELDS, *IDENTITY, *RUNTIME, *TOTAL_FIELDS,
              "optimizer_steps", "epochs", "row_count")
    costs = {key: receipt.get(key) for key in fields if key not in record}
    if not accepted:
        manifest_path = path / "run_manifest.json"
        if manifest_path.is_file():
            try:
                saved = p.read_json(manifest_path)
                if isinstance(saved, dict):
                    manifest = saved
            except (OSError, ValueError):
                pass
        costs.update({key: manifest[key] for key in (*IDENTITY, *RUNTIME)
                      if key in manifest and key not in record})
        epochs = []
        for file in sorted(path.glob("epoch_[0-9][0-9][0-9].json")):
            try:
                train = p.read_json(file)["train"]
                if all(finite(train[key]) for key in (*p.COST_FIELDS, *p.RESOURCE_FIELDS, *TOTAL_FIELDS)):
                    epochs.append(train)
            except (KeyError, OSError, TypeError, ValueError):
                continue
        if epochs:
            costs.update({key: max(row[key] for row in epochs) for key in p.RESOURCE_FIELDS})
            costs.update({key: sum(row[key] for row in epochs) for key in TOTAL_FIELDS})
            costs.update(optimizer_steps=epochs[-1].get("optimizer_steps"), epochs=len(epochs),
                         training_seconds=costs["train_seconds"], wall_seconds=sum(row["wall_seconds"] for row in epochs))
    config = manifest.get("config", {})
    if not isinstance(config, dict):
        config = {}
    return dict(
        record, origin="R9", model=NAMES[record["arm"]], parameter_count=manifest.get("parameter_count"),
        batch_size=config.get("batch_size"), eval_batch_size=config.get("eval_batch_size"),
        wall_time_scope="completed worker elapsed" if accepted else "sum of recorded epoch wall times",
        cost_evidence="authenticated completion" if accepted else "diagnostic attempt receipts", **costs,
    )


def collect_candidates(runs, document, sources):
    groups, attempts, costs, roster, locks = {}, [], [], [], []
    events = dispatcher_events(runs)
    for dataset, arm, seed in ROSTER:
        parent = runs / dataset / arm / f"s{seed}"
        paths = {path for path in parent.glob("attempt*") if path.is_dir() and ATTEMPT_NAME.fullmatch(path.name)}
        for log in parent.glob("attempt*.execution.log"):
            name = log.name.removesuffix(".execution.log")
            if ATTEMPT_NAME.fullmatch(name):
                paths.add(parent / name)
        paths.update(parent / name for d, a, s, name in events if (d, a, s) == (dataset, arm, seed))
        accepted, rejection = None, None
        try:
            accepted = checked_attempt(runs, dataset, arm, seed, document, sources)
        except ValueError as error:
            rejection = str(error)
        accepted_path = Path(accepted[0]["attempt"]) if accepted else None
        if accepted:
            for name, rows in accepted[2].items():
                groups[dataset, arm, name, seed] = [
                    dict(row, attempt=accepted_path.name, attempt_status="completed", epoch_coverage="full curve", origin="R9",
                         source_table=str(accepted_path / "validation_epochs.csv"),
                         source_table_sha256=accepted[1]["csv_sha256"])
                    for row in rows
                ]
        local = []
        for path in sorted(paths, key=lambda item: int(item.name.removeprefix("attempt"))):
            completion = accepted if path.resolve() == accepted_path else None
            error = rejection if (path / "_SUCCESS.json").exists() else None
            events_for_attempt = events[dataset, arm, seed, path.name]
            record = r5_tables.attempt_record(path, arm, seed, completion, error, events_for_attempt)
            record.update(dataset=dataset, split="validation", validation_readouts_per_epoch=len(p.READOUTS), **STAGE)
            if completion and dataset == KUAI:
                record.update({f"{field}_passed": completion[1][field]["passed"] for field in PARITY_FIELDS.values()})
            probe = path / "CALIBRATED.json"
            if record["status"] == "incomplete" and probe.is_file():
                record.update(status="calibrated", calibration_sha256=p.sha_file(probe))
            local.append(record)
            costs.append(attempt_cost(record, completion))
        attempts.extend(local)
        roster.append(dict(
            dataset=dataset, arm=arm, seed=seed, accepted_attempt=accepted_path.name if accepted_path else None,
            status="completed" if accepted else local[-1]["status"] if local else "missing",
            attempts=[record["attempt"] for record in local], validation_error=rejection, **STAGE,
        ))
        if not local:
            costs.append(dict(dataset=dataset, arm=arm, seed=seed, status="missing", origin="R9",
                              model=NAMES[arm], split="validation", **STAGE))
        orders = p.expected_orders(document, dataset, arm, seed)
        curve = groups.get((dataset, arm, ONLINE, seed), ())
        locks.append(dict(
            dataset=dataset, arm=arm, seed=seed, **STAGE,
            expected_row_order_digest=p.digest(orders), verified_epoch_locks=len(curve),
            observed_row_order_digest=p.digest([row["row_order_hash"] for row in curve]) if accepted else None,
            frozen_base_init_hash=p.base_init_hash(dataset, seed),
            observed_base_init_hash=accepted[0]["base_init_hash"] if accepted else None,
            observed_full_init_hash=accepted[0]["init_hash"] if accepted else None,
            expected_parity_epochs=list(PARITY_FIELDS) if dataset == KUAI else [],
            verified_parity_epochs=[epoch for epoch, field in PARITY_FIELDS.items() if accepted and accepted[1][field]],
        ))
    return groups, attempts, costs, roster, locks


def frozen_table_rows(filename):
    path = R8_TABLES / filename
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = row["dataset"], row["arm"], row.get("readout")
            registered = key in FROZEN_REFERENCES if "readout" in row else any(
                (ref[0], ref[1]) == key[:2] for ref in FROZEN_REFERENCES
            )
            if row["seed"] != str(SEED) or not registered:
                continue
            p.require(row["split"] == "validation" and row["test_access_count"] in ("", "0"),
                      f"{path}: frozen reference split or exposure differs for {key}")
            parsed = {field: value or None for field, value in row.items() if field != "swa_snapshot_count"}
            for field in (*METRICS, *DIAGNOSTICS):
                if parsed.get(field) is not None:
                    parsed[field] = Decimal(parsed[field])
            int_fields = ("seed", "test_access_count")
            if "readout" in row:
                int_fields += ("epoch", "best_epoch", "selected", *p.COUNTS)
            for field in int_fields:
                if parsed.get(field) is not None:
                    parsed[field] = int(parsed[field])
            yield parsed | STAGE | dict(r8_cache_table=str(path), r8_cache_sha256=R8_TABLE_PINS[filename])


def verify_frozen_endpoint(row, dataset):
    p.require(row["epoch"] in EPOCHS and DIGEST.fullmatch(row["model_hash"])
              and DIGEST.fullmatch(row["trajectory_id"]) and DIGEST.fullmatch(row["source_table_sha256"]),
              "Frozen Validation epoch, state, trajectory or source identity differs")
    r7_tables.verify_validation_scalars(
        {field: float(row[field]) for field in METRICS} | {field: row[field] for field in p.COUNTS}, dataset
    )


def history_online_endpoints(s5, pins):
    """Recover E10/E50 for S5 M3oE Online by authenticating the selected A00 Online row."""
    s5_path = p.ML_S5_ENDPOINTS
    s5_key = ML, ML_PRIMARY, ONLINE, SEED, "selected"
    s5_cells = r7_tables.allowed_ml_groups(s5_path, False)[s5_key]
    published = r7_tables.frozen_ml_endpoint(s5_key, s5_cells, s5_path, pins[str(s5_path)])
    keys = ("trajectory_id", "epoch", "model_hash", *METRICS, *p.COUNTS)
    p.require(all(s5[key] == published[key] for key in (
        *keys, "source_table", "source_table_sha256", "source_ref", "source_file_sha256", "config_hash",
    )), "Pinned R8 and S5 M3oE Online selected endpoints differ")
    path = p.ML_HISTORY_ENDPOINTS
    groups = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = row["dataset"], row["arm"], row["readout"], row["seed"], row["split"]
            if key != (ML, A00, ONLINE, str(SEED), "validation") or row["checkpoint_rule"] not in STAGES:
                continue
            stage, cell = row["checkpoint_rule"], row["cell"]
            p.require(cell not in groups[stage], f"{path}: duplicate A00 Online {stage}/{cell}")
            groups[stage][cell] = row
    p.require(groups.keys() == STAGES.keys()
              and all(cells.keys() == r7_tables.SCOPE_TO_METRICS.keys() for cells in groups.values()),
              f"{path}: A00 Online endpoint or metric scope missing")
    history = {
        stage: r7_tables.frozen_ml_endpoint((ML, A00, ONLINE, SEED, stage), rows, path, pins[str(path)])
        for stage, rows in groups.items()
    }
    selected = history["selected"]
    p.require(all(published[key] == selected[key] for key in keys)
              and all(row["trajectory_id"] == selected["trajectory_id"] for row in history.values()),
              "A_HISTORY A00 Online and S5 M3oE Online do not identify the same trajectory")
    s5_identity = dict(
        corroborating_source_table=s5["source_table"], corroborating_source_table_sha256=s5["source_table_sha256"],
        corroborating_source_ref=s5["source_ref"], corroborating_config_hash=s5["config_hash"],
        corroborating_source_file_sha256=s5["source_file_sha256"], corroborating_source_arm=ML_PRIMARY,
        corroborating_selected_epoch=s5["epoch"], corroborating_selected_model_hash=s5["model_hash"],
    )
    out = {
        stage: row | STAGE | dict(s5_identity, arm=ML_PRIMARY, historical_source_arm=A00,
                                  origin=FROZEN_REFERENCES[ML, ML_PRIMARY, ONLINE][1])
        for stage, row in history.items() if stage != "selected"
    }
    out["selected"] = s5 | dict(
        corroborating_source_table=selected["source_table"],
        corroborating_source_table_sha256=selected["source_table_sha256"],
        corroborating_source_ref=selected["source_ref"], corroborating_config_hash=selected["config_hash"],
        corroborating_source_file_sha256=selected["source_file_sha256"], corroborating_source_arm=A00,
        corroborating_selected_epoch=selected["epoch"], corroborating_selected_model_hash=selected["model_hash"],
    )
    return out


def frozen_inputs(document, kr_groups, kr_costs):
    access = {KUAI: document["test_access_count"], ML: document[ML]["test_access_count"]}
    p.require(all(type(count) is int and count == 0 for count in access.values()),
              "Frozen reference document has an unexpected exposure count")
    for filename, expected in R8_TABLE_PINS.items():
        path = R8_TABLES / filename
        p.require(path.resolve() == path and p.sha_file(path) == expected, f"Frozen R8 table digest differs: {path}")
    archive = p.read_json(R8_TABLES / "availability.json")
    pins = p.verify_ml_receipts()
    frozen_sources = {
        KUAI: dict(wd_a2_reference_hash=p.WD_A2_REFERENCE_DIGEST,
                   r5_availability_sha256=p.R5_AVAILABILITY_SHA256, r5_source_hash=p.R5_SOURCE_DIGEST),
        ML: dict(published_tables=pins, r7_availability_sha256=p.R7_AVAILABILITY_SHA256,
                 r7_source_hash=p.R7_SOURCE_DIGEST),
    }
    p.require(archive["complete"] is True and archive["split"] == "validation"
              and archive["test_access_count_by_dataset"] == access and archive["test_access_count"] == 0
              and archive["reference_hash"] == p.digest(document) == p.REFERENCE_DIGEST
              and archive["source_hash"] == R8_SOURCE_HASH and archive["frozen_sources"] == frozen_sources,
              "Frozen R8 availability and underlying provenance differ")

    endpoints = {}
    source_pins = {}
    for row in frozen_table_rows("endpoints.csv"):
        if row["availability"] != "complete":
            continue
        key = row["dataset"], row["arm"], row["readout"]
        stage = row["stage"]
        p.require(stage in STAGES and (key, stage) not in endpoints, f"Unexpected or duplicate frozen endpoint: {key}/{stage}")
        verify_frozen_endpoint(row, key[0])
        p.require(stage == "selected" or row["epoch"] == STAGES[stage], f"Wrong epoch for frozen {key}/{stage}")
        path = Path(row["source_table"])
        sha = row["source_table_sha256"]
        if path not in source_pins:
            p.require(path.resolve() == path, f"Frozen source path differs: {path}")
            source_pins[path] = p.sha_file(path)
        p.require(source_pins[path] == sha, f"Frozen source digest differs: {path}")
        endpoints[key, stage] = row | dict(origin=FROZEN_REFERENCES[key][1])

    online_key = (ML, ML_PRIMARY, ONLINE)
    p.require(endpoints[online_key, "selected"]["source_table"] == str(p.ML_S5_ENDPOINTS)
              and (online_key, "E10") not in endpoints and (online_key, "E50") not in endpoints,
              "Frozen S5 M3oE Online endpoint coverage differs")
    for stage, row in history_online_endpoints(endpoints[online_key, "selected"], pins).items():
        endpoints[online_key, stage] = row
    p.require(endpoints.keys() == {(key, stage) for key in FROZEN_REFERENCES for stage in STAGES},
              "Frozen seed-2022 endpoint roster differs")
    for key, (_, _, selected_auc) in FROZEN_REFERENCES.items():
        selected = endpoints[key, "selected"]
        p.require(selected["macro_auc"] == Decimal(selected_auc)
                  and all(endpoints[key, stage]["trajectory_id"] == selected["trajectory_id"] for stage in STAGES),
                  f"Selected frozen AUC or trajectory identity differs for {key}")

    curves = defaultdict(list)
    for row in frozen_table_rows("validation_epochs.csv"):
        key = row["dataset"], row["arm"], row["readout"]
        if key not in ENDPOINT_ONLY:
            curves[key].append(row | dict(origin=FROZEN_REFERENCES[key][1]))
    p.require(curves.keys() == FROZEN_REFERENCES.keys() - ENDPOINT_ONLY, "Frozen full-curve roster differs")
    comparable = ("epoch", "model_hash", "trajectory_id", "source_table", "source_table_sha256", *METRICS, *p.COUNTS)
    for (dataset, arm, name), curve in curves.items():
        key = dataset, arm, name
        curve.sort(key=lambda row: row["epoch"])
        p.require(tuple(row["epoch"] for row in curve) == EPOCHS, f"Frozen epoch coverage differs for {key}")
        for row in curve:
            verify_frozen_endpoint(row, dataset)
        for stage, epoch in STAGES.items():
            row = p.metrics.peak(curve, "macro_auc") if epoch is None else curve[epoch - 1]
            p.require(all(row[field] == endpoints[key, stage][field] for field in comparable),
                      f"Frozen R8 curve and endpoint differ for {key}/{stage}")
        if dataset == KUAI and arm in (WD, A2):
            historical_rows = kr_groups[arm, name, SEED]
            for cached, original in zip(curve, historical_rows, strict=True):
                p.require(all(cached[field] == original[field] for field in ("epoch", "trajectory_id", "model_hash"))
                          and all(cached[field] == Decimal(str(original[field])) for field in METRICS),
                          f"Pinned KuaiRand archive and R8 cache differ for {key}/E{cached['epoch']}")
            p.require(kr_costs[arm, SEED]["csv_sha256"] == curve[0]["source_table_sha256"],
                      f"Pinned KuaiRand archive and R8 curve digest differ for {key}")

    costs_by_arm = {}
    refs_by_arm = {(dataset, arm): (dataset, arm, name) for dataset, arm, name in FROZEN_REFERENCES}
    for row in frozen_table_rows("trajectory_costs.csv"):
        arm_key = row["dataset"], row["arm"]
        key = refs_by_arm[arm_key]
        selected = endpoints[key, "selected"]
        p.require(arm_key not in costs_by_arm, f"Duplicate frozen cost receipt for {arm_key}")
        if key in ENDPOINT_ONLY:
            p.require(row["status"] == "unavailable"
                      and row["source_table_sha256"] == selected["source_table_sha256"],
                      f"Frozen endpoint cost source differs for {arm_key}")
        else:
            p.require(row["status"] == "frozen" and row["trajectory_id"] == selected["trajectory_id"]
                      and row["csv_sha256"] == selected["source_table_sha256"],
                      f"Frozen worker cost receipt differs for {arm_key}")
        costs_by_arm[arm_key] = row
    p.require(costs_by_arm.keys() == refs_by_arm.keys(), "Frozen cost roster differs")

    snapshots = r7_tables.ml_epoch_rows({
        (*key, SEED, stage): row for (key, stage), row in endpoints.items() if key in ENDPOINT_ONLY
    })
    frozen_rows = [row for curve in curves.values() for row in curve] + snapshots
    inventory = dict(
        test_access_count_by_dataset=access, frozen_sources=frozen_sources, **STAGE,
        frozen_r8_source_hash=R8_SOURCE_HASH,
        frozen_r8_table_sha256={str(R8_TABLES / filename): sha for filename, sha in R8_TABLE_PINS.items()},
        frozen_trajectories={dataset: sum(key[0] == dataset for key in FROZEN_REFERENCES) for dataset in p.DATASETS},
        frozen_stage_availability={
            dataset: {arm: {name: list(STAGES)} for ds, arm, name in FROZEN_REFERENCES if ds == dataset}
            for dataset in p.DATASETS
        },
        frozen_epoch_readout_rows=len(frozen_rows),
    )
    return endpoints, frozen_rows, list(costs_by_arm.values()), inventory


def verify_frozen_inputs(document, kr_groups, kr_costs):
    """Authenticate the frozen Validation inputs and return their receipt inventory."""
    return frozen_inputs(document, kr_groups, kr_costs)[-1]


def endpoint_tables(groups, roster, frozen):
    endpoints = dict(frozen)
    for record in roster:
        dataset, arm, seed = (record[field] for field in ("dataset", "arm", "seed"))
        config = p.arm_config(dataset, arm)
        recipe = {field: config[field] for field in RECIPE_FIELDS if field != "eps_rel"}
        recipe["recipe_eps_rel"] = config["eps_rel"]
        for name in p.READOUTS:
            key = dataset, arm, name
            curve = groups.get((*key, seed))
            for stage, epoch in STAGES.items():
                context = dict(dataset=dataset, arm=arm, readout=name, seed=seed, stage=stage, model=NAMES[arm],
                               split="validation", origin="R9", **recipe, **STAGE)
                if curve is None:
                    endpoints[key, stage] = context | dict(availability=record["status"])
                    continue
                chosen = p.metrics.peak(curve, "macro_auc") if epoch is None else curve[epoch - 1]
                endpoints[key, stage] = chosen | context | dict(availability="complete")
    return endpoints


def staged_fields(prefix, endpoints, key, fields):
    return {
        f"{prefix}{stage.lower()}_{field}": endpoints[key, stage].get(field)
        for stage in STAGES for field in fields
    }


def stage_deltas(prefix, endpoints, candidate, reference):
    fields = ("macro_auc", "macro_logloss", *historical.CELL_AUC)
    out = {}
    for stage in STAGES:
        for field in fields:
            lhs = endpoints[candidate, stage].get(field)
            rhs = endpoints[reference, stage].get(field)
            out[f"{prefix}_{stage.lower()}_{field}"] = (
                Decimal(str(lhs)) - Decimal(str(rhs)) if lhs is not None and rhs is not None else None
            )
    return out


def search_summary(endpoints, roster):
    """Rank all available operating points using the registered Phase A tie rules."""
    scalar_fields = ("epoch", "model_hash", *METRICS, *DIAGNOSTICS)
    provenance_fields = ("trajectory_id", "source_table", "source_table_sha256", "corroborating_source_table",
                         "corroborating_source_table_sha256", "origin", "model")
    summaries = []
    for dataset in p.DATASETS:
        keys = [key for key in FROZEN_REFERENCES if key[0] == dataset]
        candidates = [record["arm"] for record in roster if record["dataset"] == dataset]
        for arm in candidates:
            options = [(dataset, arm, name) for name in p.READOUTS]
            available = [key for key in options if endpoints[key, "selected"]["availability"] == "complete"]
            winner = min(available, key=lambda key: (
                -Decimal(str(endpoints[key, "selected"]["macro_auc"])),
                endpoints[key, "selected"]["epoch"], p.READOUTS.index(key[2]),
            )) if available else options[0]
            keys.append(winner)
        rows = []
        for key in keys:
            _, arm, readout = key
            selected = endpoints[key, "selected"]
            complete = selected["availability"] == "complete"
            row = dict(dataset=dataset, arm=arm, seed=SEED, split="validation", rank=None, **STAGE,
                       entry_type="frozen_reference" if key in FROZEN_REFERENCES else "candidate",
                       selected_readout=readout if complete else None, availability=selected["availability"])
            row.update({field: selected.get(field) for field in (*provenance_fields, *p.COUNTS)})
            row.update(staged_fields("", endpoints, key, scalar_fields))
            if key not in FROZEN_REFERENCES:
                recipe = p.arm_config(dataset, arm)
                row.update({field: recipe[field] for field in RECIPE_FIELDS})
                fast = dataset, arm, FAST
                matched = (ML, A00, FIXED_EMA) if recipe["profile"] == "a00" else (dataset, INCUMBENT, FAST)
                row.update(fast_readout=FAST, matched_fast_reference_arm=matched[1],
                           matched_fast_reference_readout=matched[2],
                           matched_fast_reference_trajectory_id=endpoints[matched, "selected"]["trajectory_id"],
                           matched_fast_reference_origin=endpoints[matched, "selected"]["origin"])
                row.update(staged_fields("fast_", endpoints, fast, scalar_fields))
                row.update(stage_deltas("best_delta_vs_own_fast", endpoints, key, fast))
                row.update(stage_deltas("matched_fast_delta", endpoints, fast, matched))
                for ref, (label, _, _) in FROZEN_REFERENCES.items():
                    if ref[0] == dataset:
                        row.update(stage_deltas(f"best_delta_vs_{label}", endpoints, key, ref))
                        if ref[2] == FAST or ref == matched:
                            row.update(stage_deltas(f"fast_delta_vs_{label}", endpoints, fast, ref))
            rows.append(row)
        rows.sort(key=lambda row: (
            row["selected_macro_auc"] is None,
            -Decimal(str(row["selected_macro_auc"])) if row["selected_macro_auc"] is not None else Decimal(0),
            Decimal(str(row["selected_macro_logloss"])) if row["selected_macro_logloss"] is not None else Decimal(0),
            row["arm"],
        ))
        for rank, row in enumerate(rows, 1):
            if row["selected_macro_auc"] is not None:
                row["rank"] = rank
        summaries.extend(rows)
    return summaries


def build(report=p.REPORT, output=None):
    document, kr_groups, kr_costs = p.preflight()
    sources = p.verify_local_sources()
    frozen, frozen_rows, frozen_costs, inventory = frozen_inputs(document, kr_groups, kr_costs)
    groups, attempts, costs, roster, locks = collect_candidates(report / "runs", document, sources)
    endpoints = endpoint_tables(groups, roster, frozen)
    ranking = search_summary(endpoints, roster)
    missing = [record for record in roster if record["accepted_attempt"] is None]
    expected_epochs = len(ROSTER) * len(EPOCHS)
    verified_epochs = sum(row["verified_epoch_locks"] for row in locks)
    expected_readouts = expected_epochs * len(p.READOUTS)
    candidate_rows = [dict(row, model=NAMES[arm]) for (_, arm, _, _), rows in groups.items() for row in rows]
    expected_parity = sum(len(row["expected_parity_epochs"]) for row in locks)
    verified_parity = sum(len(row["verified_parity_epochs"]) for row in locks)
    p.require(len(ranking) == len(ROSTER) + len(FROZEN_REFERENCES), "Phase A ranking roster differs")
    availability = dict(
        datasets=list(p.DATASETS), split="validation", seeds=list(p.SEEDS), test_access_count=0, **inventory,
        reference_hash=p.digest(document), source_hash=p.digest(sources),
        planned_trajectories=len(ROSTER), accepted_trajectories=len(ROSTER) - len(missing),
        planned_by_dataset={dataset: sum(row["dataset"] == dataset for row in roster) for dataset in p.DATASETS},
        accepted_by_dataset={
            dataset: sum(row["dataset"] == dataset and row["status"] == "completed" for row in roster)
            for dataset in p.DATASETS
        },
        expected_candidate_epoch_receipts=expected_epochs, candidate_epoch_receipts=verified_epochs,
        expected_candidate_readout_rows=expected_readouts, candidate_readout_rows=len(candidate_rows),
        expected_kr_parity_proofs=expected_parity, verified_kr_parity_proofs=verified_parity,
        candidate_readouts=list(p.READOUTS), search_summary_rows=len(ranking),
        roster=roster, missing=missing, attempts=attempts, exposure_locks=locks,
        population_attributes={
            dataset: [row | STAGE for row in rows]
            for dataset, rows in r7_tables.population_attributes().items()
        },
        complete=(not missing and verified_epochs == expected_epochs and len(candidate_rows) == expected_readouts
                  and verified_parity == expected_parity),
    )
    tables = {
        "search_summary.csv": ranking,
        "endpoints.csv": list(endpoints.values()),
        "validation_epochs.csv": candidate_rows + frozen_rows,
        "trajectory_costs.csv": costs + frozen_costs,
    }
    output = output if output is not None else report / "tables"
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in tables.items():
        historical.write_csv(output / filename, rows)
    p.write_json(output / "availability.json", availability)
    return availability


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=p.REPORT, help="Report root containing runs")
    parser.add_argument("--output", type=Path, help="Tables directory, defaults to REPORT/tables")
    args = parser.parse_args()
    availability = build(args.report, args.output)
    summary = {key: availability[key] for key in (
        "complete", *STAGE, "planned_trajectories", "accepted_trajectories", "accepted_by_dataset",
        "candidate_epoch_receipts", "candidate_readout_rows", "verified_kr_parity_proofs", "search_summary_rows",
    )}
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
    return 0 if availability["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

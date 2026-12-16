"""Authenticate Round 8 attempts and build the paired dual-dataset Validation tables."""

import argparse
import json
import math
from collections import defaultdict
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from . import provenance as p
from experiments.m3oe_dsmh_cross_r7_20261215 import build_tables as r7_tables
from experiments.m3oe_havat_r5_20261215 import build_tables as r5_tables
from experiments.m3oe_havat_r6_20261215 import build_tables as r6_tables
from experiments.m3oe_pert_ema_r4_20261214 import build_tables as historical

KUAI, ML = p.KUAI, p.ML
CUR, ASAM = p.ARMS
INCUMBENT = r7_tables.INCUMBENT
ONLINE, FAST, TEACHER, SLOW, MH_LOGIT, SWA = p.READOUTS
WD, A2 = historical.WD, historical.A2
ML_PRIMARY = r7_tables.ML_PRIMARY
STAGES = historical.STAGES
RUNTIME = historical.RUNTIME
IDENTITY = (*historical.IDENTITY[:-1], "base_init_hash", "trajectory_id")
SEEDS, METRICS, EPOCHS, ROSTER = p.SEEDS, p.METRICS, p.EPOCHS, p.ROSTER
ATTEMPT_NAME = historical.ATTEMPT_NAME
CLEAN_EPOCHS = 3
MACRO_MARGIN = Decimal("0.0100")
CELL_FLOOR = Decimal("-0.0100")
PUBLISHED_GATE = {KUAI: Decimal("0.6956003222"), ML: Decimal("0.7566651238")}
PARITY_FIELDS = r5_tables.PARITY_FIELDS
finite = historical.finite
DIGEST = p.metrics.HASH

NAMES = r7_tables.NAMES | {arm: r7_tables.NAMES[INCUMBENT] for arm in p.ARMS}
REGISTERED_REFERENCES = r7_tables.REGISTERED_REFERENCES | {
    ML: (*r7_tables.REGISTERED_REFERENCES[ML], (INCUMBENT, FAST)),
}
FROZEN_READOUTS = {
    dataset: {arm: tuple(name for ref, name in pairs if ref == arm) for arm, _ in pairs}
    for dataset, pairs in REGISTERED_REFERENCES.items()
}

VAT_FIELDS = ("adv_grad_nonzero_frac", *r5_tables.ADV_DIFFS)
DIAGNOSTICS = (
    "train_sup_loss", "train_vat_loss", "train_total_loss", "train_asam_loss",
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
        reference_hash=p.digest(document), version=p.VERSION,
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
              and manifest["shadow_init_hashes"] == dict.fromkeys((FAST, TEACHER, SLOW, SWA), full),
              "Run source, data, model or shadow initialization, parameter count, or attempt identity differs")
    config = manifest["config"]
    expected_config = configuration(SimpleNamespace(dataset=dataset, arm=arm))
    p.require(identity["config_hash"] == p.digest(config) == p.digest(expected_config),
              "Registered training configuration differs")
    expected_group = dict(weight_decay=p.WEIGHT_DECAY[dataset], tensor_count=tensors,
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
    student_passes = 1 + int(active and config["arm"] == ASAM)
    exposure, updates = p.EXPOSURE[dataset], p.UPDATES[dataset]
    validation_size = sum(p.VAL_COUNTS[dataset])
    batches = math.ceil(validation_size / config["eval_batch_size"])
    passes = dict(
        embedding=student_passes, natural=student_passes, perturbed=student_passes * int(active),
        probe=int(active), teacher=int(active),
    )
    forwards = {
        f"{path}_{unit}": calls * size
        for path, calls in passes.items() for unit, size in (("rows", exposure), ("forwards", updates))
    }
    return dict(
        **forwards, updates=updates, backward_calls=student_passes * updates,
        ema_updates=updates, ema_fast_updates=updates, ema_teacher_updates=updates, ema_slow_updates=updates,
        optimizer_steps=epoch * updates, exposure_rows=exposure, covered_rows=exposure if active else 0,
        probe_backward_calls=updates if active else 0, batch_size=config["batch_size"],
        last_batch_size=p.TAIL[dataset], validation_rows=5 * validation_size, validation_forwards=5 * batches,
        validation_batches=batches, swa_snapshot_count=min(epoch, 5),
    )


def verify_epoch_payload(payload, epoch, expected_order, manifest, parity_reference=None):
    """Check all six readouts, exact exposure, schedules, diagnostics, resources and WD parity."""
    dataset, arm = manifest["dataset"], manifest["arm"]
    p.require(type(epoch) is int and epoch in EPOCHS, f"Unregistered epoch: {epoch}")
    rows, train, resources = payload["rows"], payload["train"], payload["resources"]
    config = manifest["config"]
    active = epoch > CLEAN_EPOCHS
    p.require(tuple(row["readout"] for row in rows) == p.READOUTS, f"E{epoch}: epoch readouts differ")
    budget = epoch_budget(dataset, epoch, config)
    p.require(all(type(train[key]) is int and train[key] == value for key, value in budget.items())
              and train["row_order_hash"] == expected_order and train["lr"] == config["lr"],
              f"E{epoch}: epoch budgets, order or learning rate differ")
    p.require(all(finite(train[key]) and train[key] > 0 for key in p.COST_FIELDS)
              and historical.check_memory(resources) and all(train[key] == resources[key] for key in p.RESOURCE_FIELDS),
              f"E{epoch}: invalid timing or memory")

    weight = min(1., max(0., (epoch - 3) / (3. if arm == CUR else 6.)))
    radius = None
    if active:
        radius = .02 + .14 * min(1., max(0., (epoch - 4) / 8.)) if arm == CUR else .10
    rho = .05 * weight if active and arm == ASAM else None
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
    if active:
        p.require(finite(train["train_vat_loss"]) and all(finite(train[key], high=1) for key in VAT_FIELDS)
                  and math.isclose(train["train_total_loss"],
                                   train["train_sup_loss"] + train["lambda"] * train["train_vat_loss"],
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
    if epoch == 1:
        p.require(by_readout[SWA]["model_hash"] == by_readout[FAST]["model_hash"],
                  "E1 rolling SWA state differs from its sole Fast snapshot")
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
    p.require(all(started[key] == manifest[key] for key in ("dataset", "arm", "seed", *RUNTIME))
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
    orders = (wd_record["row_order_hashes"] if wd_record is not None
              else document[ML]["row_order_hashes"][str(seed)])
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
              and type(receipt["optimizer_steps"]) is int and receipt["optimizer_steps"] == len(EPOCHS) * p.UPDATES[dataset]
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
        record, origin="R8", model=NAMES[record["arm"]], parameter_count=manifest.get("parameter_count"),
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
                    dict(row, attempt=accepted_path.name, attempt_status="completed", epoch_coverage="full curve",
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
            record.update(dataset=dataset, split="validation", validation_readouts_per_epoch=len(p.READOUTS))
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
            attempts=[record["attempt"] for record in local], validation_error=rejection,
        ))
        if not local:
            costs.append(dict(dataset=dataset, arm=arm, seed=seed, status="missing", origin="R8",
                              model=NAMES[arm], split="validation"))
        wd_record = document["references"][WD][str(seed)] if dataset == KUAI else None
        orders = (wd_record["row_order_hashes"] if wd_record is not None
                  else document[ML]["row_order_hashes"][str(seed)])
        curve = groups.get((dataset, arm, ONLINE, seed), ())
        locks.append(dict(
            dataset=dataset, arm=arm, seed=seed,
            expected_row_order_digest=p.digest(orders), verified_epoch_locks=len(curve),
            observed_row_order_digest=p.digest([row["row_order_hash"] for row in curve]) if accepted else None,
            frozen_base_init_hash=p.base_init_hash(dataset, seed),
            observed_base_init_hash=accepted[0]["base_init_hash"] if accepted else None,
            observed_full_init_hash=accepted[0]["init_hash"] if accepted else None,
            expected_parity_epochs=list(PARITY_FIELDS) if dataset == KUAI else [],
            verified_parity_epochs=[epoch for epoch, field in PARITY_FIELDS.items() if accepted and accepted[1][field]],
        ))
    return groups, attempts, costs, roster, locks


def endpoint_tables(groups, roster, ml_frozen):
    lookup = {}
    status = {(record["dataset"], record["arm"], record["seed"]): record["status"] for record in roster}
    for dataset in p.DATASETS:
        readouts = FROZEN_READOUTS[dataset] | dict.fromkeys(p.ARMS_BY_DATASET[dataset], p.READOUTS)
        for arm, names in readouts.items():
            for name in names:
                for seed in SEEDS:
                    curve = groups.get((dataset, arm, name, seed))
                    for stage, epoch in STAGES.items():
                        key = (dataset, arm, name, seed, stage)
                        if key in ml_frozen:
                            lookup[key] = ml_frozen[key]
                            continue
                        context = dict(dataset=dataset, arm=arm, readout=name, seed=seed,
                                       stage=stage, model=NAMES[arm], split="validation")
                        if curve is None:
                            lookup[key] = dict(**context, availability=status.get((dataset, arm, seed), "unavailable"))
                            continue
                        chosen = p.metrics.peak(curve, "macro_auc") if epoch is None else curve[epoch - 1]
                        lookup[key] = chosen | context | {"availability": "complete"}
    return lookup


def contrasts():
    registered = []
    for dataset in p.DATASETS:
        for arm in p.ARMS_BY_DATASET[dataset]:
            for readout in p.READOUTS:
                registered.extend((dataset, arm, readout, ref, name) for ref, name in REGISTERED_REFERENCES[dataset])
                if arm == ASAM:
                    registered.append((dataset, arm, readout, CUR, readout))
            registered.extend((dataset, arm, readout, arm, FAST) for readout in (SLOW, MH_LOGIT, SWA))
    return registered


def contrast_tables(endpoints):
    seed_rows, summaries, summary_lookup = [], [], {}
    for dataset, arm, readout, reference, reference_readout in contrasts():
        for stage in STAGES:
            context = dict(dataset=dataset, split="validation", stage=stage, arm=arm, readout=readout, model=NAMES[arm],
                           reference_arm=reference, reference_readout=reference_readout, reference_model=NAMES[reference])
            pairs, available_pairs = [], []
            for seed in SEEDS:
                candidate = endpoints[dataset, arm, readout, seed, stage]
                ref = endpoints[dataset, reference, reference_readout, seed, stage]
                c_status, r_status = candidate["availability"], ref["availability"]
                both = c_status == r_status == "complete"
                if both:
                    pairs.append((candidate, ref))
                availability = "complete" if both else "unavailable" if "unavailable" in (c_status, r_status) else "incomplete"
                available_pairs.append(availability)
                seed_rows.append(dict(
                    context, seed=seed, availability=availability, candidate_status=c_status, reference_status=r_status,
                    candidate_available=c_status == "complete", reference_available=r_status == "complete",
                    **{f"{side}_{key}": row.get(key) for side, row in (("candidate", candidate), ("reference", ref))
                       for key in ("attempt", "epoch", "trajectory_id", "model_hash", "source_table",
                                   "source_table_sha256", *METRICS, *p.COUNTS)},
                    **{f"delta_{key}": Decimal(str(candidate[key])) - Decimal(str(ref[key]))
                       if both and key in candidate and key in ref else None for key in METRICS},
                ))
            for key in METRICS:
                metric_pairs = [(a[key], b[key]) for a, b in pairs if key in a and key in b]
                sufficient = len(metric_pairs) == len(SEEDS)
                if sufficient:
                    candidate_values, reference_values = zip(*metric_pairs, strict=True)
                    values = historical.paired_stats(candidate_values, reference_values, key.endswith("logloss"))
                else:
                    values = dict.fromkeys(historical.STAT_FIELDS)
                availability = ("complete" if sufficient else "unavailable"
                                if "unavailable" in available_pairs or len(metric_pairs) < len(pairs) else "incomplete")
                summary = dict(context, metric=key, availability=availability, n_expected=len(SEEDS),
                               n_complete=len(metric_pairs), **values)
                summaries.append(summary)
                summary_lookup[dataset, arm, readout, reference, reference_readout, stage, key] = summary
    return seed_rows, summaries, summary_lookup


def gate_results(endpoints, summaries):
    individual = {}
    primary = {KUAI: A2, ML: ML_PRIMARY}
    for dataset, reference in primary.items():
        published = PUBLISHED_GATE[dataset]
        target = published + MACRO_MARGIN
        baseline = mean(Decimal(str(endpoints[dataset, reference, ONLINE, seed, "selected"]["macro_auc"]))
                        for seed in SEEDS)
        p.require(baseline.quantize(published) == published,
                  f"{dataset}: frozen primary Macro AUC does not reproduce the published reference")
        by_arm = {}
        for arm in p.ARMS:
            by_readout = {}
            for readout in p.READOUTS:
                key = (dataset, arm, readout, reference, ONLINE, "selected")
                macro = summaries.get((*key, "macro_auc"))
                status = dict(
                    status="unavailable" if macro is None else "withheld", stage="selected",
                    candidate_readout=readout, reference_arm=reference, reference_readout=ONLINE,
                    n_expected=len(SEEDS), n_complete=macro["n_complete"] if macro else 0,
                    min_macro_auc_delta=float(MACRO_MARGIN), min_each_cell_auc_delta=float(CELL_FLOOR),
                    reference_macro_auc=float(published), paired_reference_macro_auc_exact=str(baseline),
                    min_candidate_macro_auc=float(target), min_candidate_macro_auc_exact=str(target),
                )
                if macro and macro["availability"] == "complete":
                    cells = {field: summaries[*key, field]["delta_mean"] for field in historical.CELL_AUC}
                    p.require(all(value is not None for value in cells.values()), "Gate lacks matched cell AUC")
                    failed = [field for field, delta in cells.items() if delta < CELL_FLOOR]
                    published_delta = macro["candidate_mean"] - published
                    macro_passed = published_delta >= MACRO_MARGIN
                    status.update(
                        status="pass" if macro_passed and not failed else "fail",
                        macro_passed=macro_passed, cells_passed=not failed, failed_cells=failed,
                        candidate_macro_auc=float(macro["candidate_mean"]),
                        candidate_macro_auc_exact=str(macro["candidate_mean"]),
                        macro_auc_delta=float(published_delta),
                        cell_auc_deltas={field: float(delta) for field, delta in cells.items()},
                        macro_auc_delta_exact=str(published_delta),
                        paired_macro_auc_delta_exact=str(macro["delta_mean"]),
                        cell_auc_deltas_exact={field: str(delta) for field, delta in cells.items()},
                    )
                by_readout[readout] = status
            by_arm[arm] = by_readout
        individual[dataset] = by_arm
    dual = {}
    for arm in p.ARMS:
        dual[arm] = {}
        for readout in p.READOUTS:
            statuses = {dataset: individual[dataset][arm][readout]["status"] for dataset in p.DATASETS}
            known = set(statuses.values())
            if "fail" in known:
                status = "fail"
            elif "unavailable" in known:
                status = "unavailable"
            elif "withheld" in known:
                status = "withheld"
            else:
                status = "pass" if known == {"pass"} else "fail"
            dual[arm][readout] = dict(status=status, datasets=statuses)
    return dict(by_dataset=individual, dual_dataset=dual)


def frozen_kr(document, frozen_groups, frozen_costs):
    kr_document = r7_tables.frozen_kr_document(document)
    p.require(set(frozen_groups) == {(arm, name, seed) for arm in (WD, A2) for name in (ONLINE, FAST) for seed in SEEDS}
              and set(frozen_costs) == {(arm, seed) for arm in (WD, A2) for seed in SEEDS},
              "Frozen KuaiRand WD/A2 trajectory roster differs")
    curves, costs = historical.reference_rows(kr_document, frozen_groups, frozen_costs)
    r5_curves, r5_costs = r6_tables.frozen_r5(kr_document)
    costs = [*costs, *r5_costs.values()]
    csv_hashes = {(receipt["arm"], receipt["seed"]): receipt["csv_sha256"] for receipt in costs}
    group_rows = {
        (KUAI, arm, readout, seed): [
            dict(row, dataset=KUAI, epoch_coverage="full curve", source_table_sha256=csv_hashes[arm, seed])
            for row in rows
        ]
        for (arm, readout, seed), rows in (curves | r5_curves).items()
        if (arm, readout) in REGISTERED_REFERENCES[KUAI]
    }
    return group_rows, [dict(row, dataset=KUAI, split="validation") for row in costs]


def frozen_r7_ml(document):
    """Check each archived 7R attempt and expose the Fast curve with the shared initialization."""
    availability = p.verify_r7_incumbent()
    sources = p.verify_r7_sources()
    attempts = {
        record["seed"]: record for record in availability["attempts"]
        if (record["dataset"], record["arm"], record["status"]) == (ML, INCUMBENT, "completed")
    }
    p.require(attempts.keys() == set(SEEDS), "Round 7 MovieLens incumbent archive roster differs")
    groups, costs = {}, []
    for seed in SEEDS:
        completion = r7_tables.checked_attempt(p.R7_REPORT / "runs", ML, INCUMBENT, seed, document, sources)
        p.require(completion is not None, f"Round 7 MovieLens incumbent completion absent for s{seed}")
        manifest, receipt, curves = completion
        record = attempts[seed]
        p.require(manifest["attempt"] == record["path"]
                  and receipt["trajectory_id"] == record["trajectory_id"]
                  and receipt["csv_sha256"] == record["csv_sha256"]
                  and manifest["base_init_hash"] == manifest["init_hash"] == p.base_init_hash(ML, seed),
                  f"Round 7 MovieLens incumbent receipt or R8 base initialization differs for s{seed}")
        path = Path(manifest["attempt"]) / "validation_epochs.csv"
        groups[ML, INCUMBENT, FAST, seed] = [
            dict(row, attempt=record["attempt"], attempt_status="frozen", epoch_coverage="full curve",
                 source_table=str(path), source_table_sha256=record["csv_sha256"])
            for row in curves[FAST]
        ]
        costs.append(r7_tables.attempt_cost(record, completion) | dict(
            status="frozen", available_readouts=[FAST], wall_time_scope="archived worker elapsed",
        ))
    return groups, costs


def frozen_inputs(document, kr_groups, kr_costs):
    access = {KUAI: document["test_access_count"], ML: document[ML]["test_access_count"]}
    p.require(all(type(count) is int and count == 0 for count in access.values()),
              "Frozen reference document has an unexpected exposure count")
    kr_curves, kr_costs = frozen_kr(document, kr_groups, kr_costs)
    r7_curves, r7_costs = frozen_r7_ml(document)
    ml_endpoints = r7_tables.frozen_ml()
    ml_costs = [
        dict(dataset=dataset, arm=arm, seed=seed, split="validation", status="unavailable",
             origin="frozen endpoint", model=NAMES[arm], source_table=row["source_table"],
             source_table_sha256=row["source_table_sha256"], cost_evidence="historical endpoint only")
        for (dataset, arm, _, seed, stage), row in ml_endpoints.items() if stage == "selected"
    ]
    groups, costs = kr_curves | r7_curves, kr_costs + r7_costs + ml_costs
    provenance = {
        KUAI: dict(wd_a2_reference_hash=p.WD_A2_REFERENCE_DIGEST,
                   r5_availability_sha256=p.R5_AVAILABILITY_SHA256, r5_source_hash=p.R5_SOURCE_DIGEST),
        ML: dict(published_tables=r7_tables.p.verify_ml_receipts(),
                 r7_availability_sha256=p.R7_AVAILABILITY_SHA256, r7_source_hash=p.R7_SOURCE_DIGEST),
    }
    inventory = dict(
        test_access_count_by_dataset=access, frozen_sources=provenance,
        frozen_trajectories={dataset: sum(row["dataset"] == dataset for row in costs) for dataset in p.DATASETS},
        frozen_curve_readout_rows={dataset: sum(len(rows) for key, rows in groups.items() if key[0] == dataset)
                                   for dataset in p.DATASETS},
        movie_lens_published_endpoint_rows=len(ml_endpoints),
        movie_lens_r7_base_init_hashes={str(seed): p.base_init_hash(ML, seed) for seed in SEEDS},
    )
    return groups, costs, ml_endpoints, inventory


def verify_frozen_inputs(document, kr_groups, kr_costs):
    """Authenticate only the registered frozen reference inputs and return a receipt inventory."""
    return frozen_inputs(document, kr_groups, kr_costs)[-1]


def build(report=p.REPORT, output=None):
    document, kr_groups, kr_costs = p.preflight()
    sources = p.verify_local_sources()
    groups, costs, ml_endpoints, inventory = frozen_inputs(document, kr_groups, kr_costs)
    candidates, attempts, candidate_costs, roster, locks = collect_candidates(report / "runs", document, sources)
    groups.update(candidates)
    endpoints = endpoint_tables(groups, roster, ml_endpoints)
    paired, summaries, lookup = contrast_tables(endpoints)
    missing = [item for item in roster if item["accepted_attempt"] is None]
    expected_locks = len(ROSTER) * len(EPOCHS)
    verified_locks = sum(lock["verified_epoch_locks"] for lock in locks)
    candidate_readout_rows = sum(map(len, candidates.values()))
    expected_readout_rows = expected_locks * len(p.READOUTS)
    snapshots = r7_tables.ml_epoch_rows(ml_endpoints)
    availability = dict(
        datasets=list(p.DATASETS), split="validation", test_access_count=0,
        **inventory,
        reference_hash=p.digest(document), source_hash=p.digest(sources),
        planned_trajectories=len(ROSTER), accepted_trajectories=len(ROSTER) - len(missing),
        planned_by_dataset={dataset: sum(row["dataset"] == dataset for row in roster) for dataset in p.DATASETS},
        accepted_by_dataset={
            dataset: sum(row["dataset"] == dataset and row["status"] == "completed" for row in roster)
            for dataset in p.DATASETS
        },
        candidate_readouts=list(p.READOUTS), frozen_readouts_by_dataset=FROZEN_READOUTS,
        expected_candidate_epoch_receipts=expected_locks, candidate_epoch_receipts=verified_locks,
        expected_candidate_readout_rows=expected_readout_rows, candidate_readout_rows=candidate_readout_rows,
        frozen_stage_availability={
            dataset: {
                arm: {name: [stage for stage in STAGES if all(
                    endpoints[dataset, arm, name, seed, stage]["availability"] == "complete" for seed in SEEDS
                )] for name in names}
                for arm, names in FROZEN_READOUTS[dataset].items()
            } for dataset in p.DATASETS
        },
        roster=roster, missing=missing, attempts=attempts, exposure_locks=locks,
        population_attributes=r7_tables.population_attributes(),
        complete=not missing and verified_locks == expected_locks and candidate_readout_rows == expected_readout_rows,
        gates=gate_results(endpoints, lookup),
    )
    tables = {
        "validation_epochs.csv": [
            dict(row, model=NAMES[arm]) for (_, arm, _, _), rows in groups.items() for row in rows
        ] + snapshots,
        "endpoints.csv": list(endpoints.values()),
        "paired_seed.csv": paired,
        "paired_summary.csv": summaries,
        "trajectory_costs.csv": costs + candidate_costs,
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
    summary = {key: availability[key] for key in ("complete", "planned_trajectories", "accepted_trajectories",
                                                   "accepted_by_dataset", "candidate_epoch_receipts",
                                                   "candidate_readout_rows", "gates")}
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
    return 0 if availability["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Authenticate Round 5 trajectories and build the registered Validation tables."""

import argparse
import json
import math
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

from . import provenance as p
from experiments.m3oe_pert_ema_r4_20261214 import build_tables as historical

FIXED1, RESLIVE = ARMS = p.ARMS
ONLINE, FAST, EMA_TEACHER = READOUTS = p.READOUTS
FROZEN_READOUTS = p.FROZEN_READOUTS
SEEDS, EPOCHS, METRICS = p.SEEDS, p.EPOCHS, p.METRICS
WD, A2, NAT = FROZEN_ARMS = historical.FROZEN_ARMS
REFERENCES = historical.FAST_REFERENCES
STAGES = historical.STAGES
ROSTER = tuple((arm, seed) for arm in ARMS for seed in SEEDS)
NAMES = {arm: historical.NAMES[arm] for arm in FROZEN_ARMS} | {
    FIXED1: "M3oE fixed1",
    RESLIVE: p.MODEL_BY_ARM[RESLIVE],
}
CLEAN_EPOCHS = 3
PARAMETER_COUNTS = {FIXED1: 1_614_254, RESLIVE: 1_182_730}
PARAMETER_TENSORS = {FIXED1: 134, RESLIVE: 133}
PARITY_FIELDS = {1: "epoch1_parity", 3: "epoch3_parity"}
IDENTITY, RUNTIME = historical.IDENTITY, historical.RUNTIME
ATTEMPT_NAME = historical.ATTEMPT_NAME
finite = historical.finite
verify_validation_scalars = historical.verify_validation_scalars

SUP_LOSSES = ("train_sup_loss", "train_total_loss")
ADV_DIFFS = tuple(f"mean_abs_adv_diff_d{domain}" for domain in range(3))
VAT_FIELDS = ("train_vat_loss", "adv_grad_nonzero_frac", *ADV_DIFFS)
RMS_FIELDS = ("rms_embeds", "rms_shared_proj") + tuple(
    f"rms_{group}_d{domain}"
    for group in ("domain_gamma", "domain_gamma_matrix", "domain_experts", "domain_expert_matrix")
    for domain in range(3)
)
GATE_FIELDS = tuple(
    tuple(f"gate_{group}_d{domain}" for group in ("shared_sum", "domain_w", "task_w"))
    for domain in range(3)
)
DIAGNOSTICS = (*SUP_LOSSES, "lambda", "emb_nd_norm_mean", *VAT_FIELDS, *RMS_FIELDS)


def training_budget(epochs, active_epochs):
    rows, steps = epochs * p.EXPOSURE, epochs * p.UPDATES
    active_rows, active_steps = active_epochs * p.EXPOSURE, active_epochs * p.UPDATES
    return dict(
        updates=steps, exposure_rows=rows, backward_calls=steps,
        ema_updates=steps, ema_fast_updates=steps, ema_teacher_updates=steps,
        embedding_rows=rows, natural_rows=rows, probe_rows=active_rows,
        perturbed_rows=active_rows, teacher_rows=active_rows,
        embedding_forwards=steps, natural_forwards=steps, probe_forwards=active_steps,
        perturbed_forwards=active_steps, teacher_forwards=active_steps,
    )


EPOCH_TOTALS = (*training_budget(1, 0), "train_seconds", "validation_seconds")


def verify_epoch_training(train, resources, epoch, expected_order, arm):
    p.require(arm in ARMS and type(epoch) is int and epoch in EPOCHS,
              f"Unregistered arm or epoch: {arm}/E{epoch}")
    active = epoch > CLEAN_EPOCHS
    budget = training_budget(1, int(active)) | dict(
        optimizer_steps=epoch * p.UPDATES, covered_rows=0 if arm == FIXED1 and not active else p.EXPOSURE,
        batch_size=p.PROTOCOL["batch_size"], last_batch_size=116,
    )
    p.require(all(type(train[key]) is int and train[key] == value for key, value in budget.items())
              and train["row_order_hash"] == expected_order and train["lr"] == p.PROTOCOL["lr"],
              f"E{epoch}: paired row order, training budget, or learning rate differs")
    p.require(all(finite(train[key]) and train[key] > 0 for key in p.COST_FIELDS)
              and historical.check_memory(resources)
              and all(train[key] == resources[key] for key in p.RESOURCE_FIELDS),
              f"E{epoch}: invalid timing or memory")
    weight = min(1.0, max(0.0, (epoch - CLEAN_EPOCHS) / 6.0))
    objective = train["train_objective"]
    p.require(finite(train["lambda"]) and train["lambda"] == weight
              and all(finite(train[key]) for key in (*SUP_LOSSES, "emb_nd_norm_mean"))
              and objective == {"loss": train["train_total_loss"], **{key: train[key] for key in DIAGNOSTICS}},
              f"E{epoch}: invalid objective metadata")
    if active:
        p.require(finite(train["train_vat_loss"])
                  and all(finite(train[key], high=1) for key in ("adv_grad_nonzero_frac", *ADV_DIFFS))
                  and math.isclose(train["train_total_loss"], train["train_sup_loss"] + weight * train["train_vat_loss"],
                                   abs_tol=1e-6, rel_tol=1e-6),
                  f"E{epoch}: invalid active HA-VAT diagnostics")
    else:
        p.require(all(train[key] is None for key in VAT_FIELDS) and train["train_total_loss"] == train["train_sup_loss"],
                  f"E{epoch}: clean-phase HA-VAT diagnostics differ")
    p.require(all(finite(train[key]) if arm == RESLIVE else train[key] is None for key in RMS_FIELDS),
              f"E{epoch}: invalid {arm} parameter RMS diagnostics")


def verify_gate_masses(row, arm):
    for fields in GATE_FIELDS:
        values = [row[key] for key in fields]
        if arm == RESLIVE:
            p.require(all(finite(value, high=1) for value in values)
                      and math.isclose(sum(values), 1.0, abs_tol=1e-6, rel_tol=0),
                      f"E{row['epoch']}/{row['readout']}: invalid ResLive gate mass")
        else:
            p.require(all(value is None for value in values),
                      f"E{row['epoch']}/{row['readout']}: unexpected fixed1 gate mass")


def verify_manifest(manifest, path, arm, seed, document, code_hash, sources=None):
    """Authenticate the run manifest before reading calibration or completed epochs."""
    from .worker import configuration

    p.require(arm in ARMS and type(seed) is int and seed in SEEDS, f"Unregistered trajectory: {arm}/s{seed}")
    reference = document["references"][WD][str(seed)]
    expected_init = reference["init_hash"] if arm == FIXED1 else p.reslive_init_hash(seed)
    identity = {key: manifest[key] for key in IDENTITY}
    expected = dict(
        arm=arm, seed=seed, dataset="kuairand", split="validation", data_hash=p.DATA_HASH, source_hash=code_hash,
        init_hash=expected_init, test_access_count=0, version=p.VERSION, reference_hash=p.digest(document),
    )
    p.require(all(identity[key] == value for key, value in expected.items())
              and type(identity["seed"]) is type(identity["test_access_count"]) is int
              and identity["trajectory_id"] == p.digest({key: identity[key] for key in IDENTITY[:-1]})
              and p.digest(manifest["local_sources"]) == code_hash
              and (sources is None or manifest["local_sources"] == sources)
              and manifest["attempt"] == str(path.resolve()) and Path(manifest["data_root"]).resolve() == p.INPUT_ROOT.resolve()
              and manifest["inputs"] == p.frozen.LOCK["data"]
              and manifest["parameter_count"] == PARAMETER_COUNTS[arm]
              and manifest["shadow_init_hashes"] == {FAST: expected_init, EMA_TEACHER: expected_init},
              "Run source, data, model or shadow initialization, parameter count, or attempt identity differs")
    config = manifest["config"]
    args = SimpleNamespace(**(config | dict(arm=arm, seed=seed, model=p.MODEL_BY_ARM[arm], data_root=p.INPUT_ROOT)))
    p.require(config == configuration(args) and identity["config_hash"] == p.digest(config),
              "Registered training configuration differs")
    optimizer_group = dict(weight_decay=p.PROTOCOL["weight_decay"], tensor_count=PARAMETER_TENSORS[arm],
                           parameter_count=PARAMETER_COUNTS[arm])
    p.require(manifest["optimizer_groups"] == [optimizer_group],
              "Coupled Adam group settings or parameter coverage differ")
    reference_path = Path(manifest["reference_manifest"])
    p.require(reference_path.is_absolute() and reference_path.resolve() == p.REFERENCE_MANIFEST.resolve()
              and p.sha_file(reference_path) == p.PINS["reference_manifest"]["sha256"],
              "Run reference path or file digest differs")
    p.require(type(manifest["pid"]) is int and manifest["pid"] > 0 and tuple(manifest["readouts"]) == READOUTS,
              "Run runtime identity or readouts differ")
    return identity


def verify_epoch_payload(payload, epoch, expected_order, manifest, parity_reference=None):
    """Validate the epoch and its three readouts with or without a final CSV."""
    arm = manifest["arm"]
    rows = payload["rows"]
    p.require(tuple(row["readout"] for row in rows) == READOUTS, f"E{epoch}: epoch receipt readouts differ")
    train = payload["train"]
    verify_epoch_training(train, payload["resources"], epoch, expected_order, arm)
    by_readout = {row["readout"]: row for row in rows}
    for name, row in by_readout.items():
        p.require(type(row["epoch"]) is int and row["epoch"] == epoch
                  and all(row[key] == manifest[key] for key in IDENTITY)
                  and type(row["seed"]) is type(row["test_access_count"]) is int
                  and p.metrics.HASH.fullmatch(row["model_hash"])
                  and all(row[key] == value for key, value in train.items()),
                  f"E{epoch}/{name}: epoch receipt identity, model digest, or training fields differ")
        verify_validation_scalars(row)
        verify_gate_masses(row, arm)
    for parity_epoch, field in PARITY_FIELDS.items():
        if arm == FIXED1 and epoch == parity_epoch:
            p.require(parity_reference is not None, f"E{epoch}: fixed1 WD parity reference is missing")
            p.verify_fixed1_parity(parity_reference, payload[field], by_readout, train, epoch)
        else:
            p.require(payload[field] is None, f"E{epoch}: unexpected {field} proof")
    return by_readout


def validate_attempt(path, arm, seed, document, sources):
    manifest = p.read_json(path / "run_manifest.json")
    receipt = p.read_json(path / "_SUCCESS.json")
    csv_path = path / "validation_epochs.csv"
    reference = document["references"][WD][str(seed)]
    identity = verify_manifest(manifest, path, arm, seed, document, p.digest(sources), sources)
    p.require(all(receipt[key] == value for key, value in identity.items())
              and type(receipt["seed"]) is type(receipt["test_access_count"]) is int
              and all(receipt[key] == manifest[key] for key in RUNTIME),
              "Completion receipt trajectory or runtime differs from the manifest")
    p.require(receipt["complete"] is True and receipt["epochs"] == len(EPOCHS)
              and receipt["row_count"] == len(EPOCHS) * len(READOUTS) and tuple(receipt["readouts"]) == READOUTS
              and set(receipt["selected"]) == set(READOUTS) and receipt["csv_sha256"] == p.sha_file(csv_path),
              "Completion receipt or Validation CSV hash differs")
    raw_rows = p.metrics.read_csv(csv_path)
    csv_rows = {(int(row["epoch"]), row["readout"]): row for row in raw_rows}
    p.require(len(raw_rows) == len(csv_rows) == receipt["row_count"]
              and set(csv_rows) == {(epoch, name) for epoch in EPOCHS for name in READOUTS},
              "Validation CSV epoch/readout keys differ")

    groups = {name: [] for name in READOUTS}
    proofs = dict.fromkeys(PARITY_FIELDS.values())
    for epoch, order in zip(EPOCHS, reference["row_order_hashes"], strict=True):
        payload = p.read_json(path / f"epoch_{epoch:03d}.json")
        rows = verify_epoch_payload(payload, epoch, order, manifest, reference)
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
                  and all(row["best_epoch"] == selected["epoch"] and row["selected"] == int(row is selected)
                          and row["training_seconds"] == receipt["training_seconds"] for row in rows),
                  f"{name}: independent full-precision selection or total training time differs")
    online = groups[ONLINE]
    expected_totals = training_budget(len(EPOCHS), len(EPOCHS) - CLEAN_EPOCHS) | {"optimizer_steps": len(EPOCHS) * p.UPDATES}
    p.require(all(receipt[key] == sum(row[key] for row in online) for key in EPOCH_TOTALS)
              and all(type(receipt[key]) is int and receipt[key] == value for key, value in expected_totals.items())
              and receipt["training_seconds"] == receipt["train_seconds"]
              and finite(receipt["wall_seconds"]) and receipt["wall_seconds"] > 0 and historical.check_memory(receipt)
              and all(receipt[key] >= max(row[key] for row in online)
                      for key in ("peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes", "rss_peak_bytes")),
              "Completion budgets, timings, or resources differ")
    return manifest, receipt, groups


def checked_attempt(runs, arm, seed, document, sources):
    """Return the single authenticated completion, or None if no attempt finished."""
    paths = [
        path for path in (runs / arm / f"s{seed}").glob("attempt*/_SUCCESS.json")
        if ATTEMPT_NAME.fullmatch(path.parent.name)
    ]
    p.require(len(paths) <= 1, f"{arm}/s{seed}: found {len(paths)} completion receipts")
    if not paths:
        return None
    path = paths[0].parent
    p.require(not any((path / marker).exists() for marker in ("FAILED.json", "INTERRUPTED.json")),
              f"{path}: completion and failure markers coexist")
    historical.require_epoch_files(path)
    try:
        return validate_attempt(path, arm, seed, document, sources)
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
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
                        key = (record.get("arm"), record.get("seed"), record.get("attempt"))
                        if key[:2] in ROSTER and isinstance(key[2], str) and ATTEMPT_NAME.fullmatch(key[2]):
                            events[key].append(record | {"event": event["event"]})
    return events


def attempt_record(path, arm, seed, accepted, rejection, events):
    log = path.with_name(f"{path.name}.execution.log")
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
    terminal = next((event for event in reversed(events)
                     if event["event"] in ("cuda_oom", "failed", "released", "cleanup", "completed")), {})
    if status == "incomplete" and terminal.get("event") in ("failed", "cuda_oom", "released", "cleanup"):
        status = "interrupted" if terminal["event"] in ("released", "cleanup") else "failed"
    if rejection:
        detail = rejection
    elif detail is None and status in ("failed", "interrupted"):
        detail = terminal.get("error", terminal.get("reason"))

    peaks = [event["peak_mib"] for event in events if finite(event.get("peak_mib"))]
    sampled = [event["sampled_peak_mib"] for event in events if finite(event.get("sampled_peak_mib"))]
    growth = [event["allocator_growth_mib"] for event in events if finite(event.get("allocator_growth_mib"))]
    record = dict(
        arm=arm, seed=seed, attempt=path.name, path=str(path.resolve()), status=status, details=detail,
        execution_log=str(log.resolve()) if log.exists() else None,
        epochs_recorded=sum(1 for _ in path.glob("epoch_[0-9][0-9][0-9].json")),
        validation_readouts_per_epoch=len(READOUTS), trajectory_id=receipt.get("trajectory_id"),
        full_process_peak_mib=max(peaks, default=None), test_access_count=receipt.get("test_access_count"),
        sampled_peak_mib=max(sampled, default=None), allocator_growth_mib=max(growth, default=None),
        oom_required_mib=terminal.get("required_mib"), launch_mib=terminal.get("launch_mib"),
        launch_headroom_mib=terminal.get("launch_headroom_mib"),
        gpu_uuid=next((event["gpu_uuid"] for event in reversed(events) if event.get("gpu_uuid")),
                      receipt.get("device_uuid")),
        dispatch_outcome=terminal.get("event"), dispatch_exit_code=terminal.get("exit_code"),
        epoch1_parity_passed=True if receipt.get("epoch1_parity") else None,
        epoch3_parity_passed=True if receipt.get("epoch3_parity") else None,
    )
    if accepted:
        record.update(manifest_sha256=p.sha_file(path / "run_manifest.json"),
                      completion_sha256=p.sha_file(path / "_SUCCESS.json"), csv_sha256=receipt["csv_sha256"])
    return record


def attempt_cost(record, accepted):
    path = Path(record["path"])
    manifest, receipt = accepted[:2] if accepted else ({}, {})
    fields = (
        "training_seconds", "wall_seconds", *p.RESOURCE_FIELDS, *IDENTITY, *RUNTIME, *EPOCH_TOTALS,
        "optimizer_steps", "epochs", "row_count",
    )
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
                if all(finite(train[key]) for key in (*p.COST_FIELDS, *p.RESOURCE_FIELDS, *EPOCH_TOTALS)):
                    epochs.append(train)
            except (KeyError, OSError, TypeError, ValueError):
                continue
        if epochs:
            costs.update({key: max(row[key] for row in epochs) for key in p.RESOURCE_FIELDS})
            costs.update({key: sum(row[key] for row in epochs) for key in EPOCH_TOTALS})
            costs.update(optimizer_steps=epochs[-1].get("optimizer_steps"), epochs=len(epochs),
                         training_seconds=costs["train_seconds"], wall_seconds=sum(row["wall_seconds"] for row in epochs))
    config = manifest.get("config", {})
    batch_size, eval_batch_size = config.get("batch_size"), config.get("eval_batch_size")
    if batch_size is None and record["execution_log"]:
        try:
            with Path(record["execution_log"]).open(encoding="utf-8") as stream:
                command = json.loads(stream.readline())["cmd"]
            batch_size = int(command[command.index("--batch-size") + 1])
            eval_batch_size = int(command[command.index("--eval-batch-size") + 1])
        except (IndexError, KeyError, OSError, TypeError, ValueError):
            pass
    return dict(
        **record, origin="R5 HA-VAT", model=NAMES[record["arm"]], parameter_count=manifest.get("parameter_count"),
        batch_size=batch_size, eval_batch_size=eval_batch_size,
        wall_time_scope="completed worker elapsed" if accepted else "sum of recorded epoch wall times", **costs,
    )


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
        for path in sorted(paths, key=lambda item: int(item.name.removeprefix("attempt"))):
            completion = accepted if path.resolve() == accepted_path else None
            error = rejection if (path / "_SUCCESS.json").exists() else None
            record = attempt_record(path, arm, seed, completion, error, events[arm, seed, path.name])
            local.append(record)
            costs.append(attempt_cost(record, completion))
        attempts.extend(local)
        roster.append(dict(
            arm=arm, seed=seed, accepted_attempt=accepted_path.name if accepted_path else None,
            status="completed" if accepted else local[-1]["status"] if local else "missing",
            attempts=[record["attempt"] for record in local], validation_error=rejection,
        ))
        if not local:
            costs.append(dict(arm=arm, seed=seed, status="missing", origin="R5 HA-VAT", model=NAMES[arm],
                              dataset="kuairand", split="validation"))
    return groups, attempts, costs, roster


def exposure_locks(groups, document):
    """Summarize authenticated seed initialization and the paired WD row orders."""
    locks = {}
    for arm in ARMS:
        seeds = []
        for seed in SEEDS:
            reference = document["references"][WD][str(seed)]
            curve = groups.get((arm, ONLINE, seed), [])
            expected_init = reference["init_hash"] if arm == FIXED1 else p.reslive_init_hash(seed)
            orders = [row["row_order_hash"] for row in curve]
            p.require(not curve or (curve[0]["init_hash"] == expected_init and orders == reference["row_order_hashes"]),
                      f"{arm}/s{seed}: initialization or WD exposure lock differs")
            seeds.append(dict(
                seed=seed, expected_init_hash=expected_init, observed_init_hash=curve[0]["init_hash"] if curve else None,
                expected_row_order_digest=p.digest(reference["row_order_hashes"]),
                observed_row_order_digest=p.digest(orders) if curve else None, verified_epoch_locks=len(orders),
            ))
        expected = len(SEEDS) * len(EPOCHS)
        verified = sum(record["verified_epoch_locks"] for record in seeds)
        locks[arm] = dict(
            init_reference=WD if arm == FIXED1 else p.MODEL_BY_ARM[arm],
            expected_epoch_locks=expected, verified_epoch_locks=verified, passed=verified == expected, seeds=seeds,
        )
    return locks


def endpoint_tables(groups, roster):
    lookup, rows = {}, []
    status = {(record["arm"], record["seed"]): record["status"] for record in roster}
    for arm in (*ARMS, *FROZEN_ARMS):
        for seed in SEEDS:
            for readout in READOUTS if arm in ARMS else FROZEN_READOUTS:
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
                    **{f"delta_{key}": Decimal(str(candidate[key])) - Decimal(str(ref[key]))
                       if both else None for key in METRICS},
                ))
            sufficient = len(complete) == len(SEEDS)
            for key in METRICS:
                values = historical.paired_stats(
                    [a[key] for a, _ in complete], [b[key] for _, b in complete], key.endswith("logloss"),
                ) if sufficient else dict.fromkeys(historical.STAT_FIELDS)
                summary = dict(
                    **context, metric=key, availability="complete" if sufficient else "incomplete",
                    n_expected=len(SEEDS), n_complete=len(complete), **values,
                )
                summaries.append(summary)
                summary_lookup[arm, reference, reference_readout, stage, key] = summary
    return seed_rows, summaries, summary_lookup


def paired_tables(endpoints, readout):
    contrasts = [(arm, readout, reference, reference_readout)
                 for arm in ARMS for reference, reference_readout in REFERENCES]
    contrasts.append((RESLIVE, readout, FIXED1, readout))
    return contrast_tables(endpoints, contrasts)


def gate_results(summaries, complete):
    """Apply the registered Fast gate to Round 5 using the historical exact thresholds."""
    gates = {}
    for arm in ARMS:
        macro = summaries[arm, A2, ONLINE, "selected", "macro_auc"]
        status = dict(
            status="withheld", n_expected=len(SEEDS), n_complete=macro["n_complete"], candidate_readout=FAST,
            reference_arm=A2, reference_readout=ONLINE, stage="selected", min_macro_auc_delta=float(historical.MACRO_MARGIN),
            min_each_cell_auc_delta=float(historical.CELL_FLOOR), reference_selected_macro_auc=0.6956003222399485,
            min_candidate_macro_auc=0.6986003222399485,
        )
        if complete:
            cells = {key: summaries[arm, A2, ONLINE, "selected", key]["delta_mean"] for key in historical.CELL_AUC}
            failed = [key for key, delta in cells.items() if delta < historical.CELL_FLOOR]
            macro_passed = macro["delta_mean"] >= historical.MACRO_MARGIN
            status.update(
                status="pass" if macro_passed and not failed else "fail",
                macro_passed=macro_passed, cells_passed=not failed, failed_cells=failed,
                candidate_macro_auc=float(macro["candidate_mean"]), reference_macro_auc=float(macro["reference_mean"]),
                macro_auc_delta=float(macro["delta_mean"]), cell_auc_deltas={key: float(delta) for key, delta in cells.items()},
            )
        gates[arm] = status
    return gates


def build(report=p.REPORT, output=None):
    document, frozen_groups, frozen_costs = p.preflight()
    nat_groups, nat_costs = historical.frozen_nat(document)
    frozen_groups.update(nat_groups)
    frozen_costs.update(nat_costs)
    sources = p.verify_local_sources()
    groups, cost_rows = historical.reference_rows(document, frozen_groups, frozen_costs)
    candidates, attempts, candidate_costs, roster = collect_candidates(report / "runs", document, sources)
    locks = exposure_locks(candidates, document)
    groups.update(candidates)
    cost_rows.extend(candidate_costs)
    lookup, endpoints = endpoint_tables(groups, roster)
    paired, summaries, summary_lookup = paired_tables(lookup, FAST)
    online, online_summaries, _ = paired_tables(lookup, ONLINE)
    teacher, teacher_summaries, _ = paired_tables(lookup, EMA_TEACHER)
    bonus, bonus_summaries, _ = contrast_tables(lookup, [(arm, FAST, arm, ONLINE) for arm in (*ARMS, *FROZEN_ARMS)])
    teacher_bonus, teacher_bonus_summaries, _ = contrast_tables(lookup, [(arm, EMA_TEACHER, arm, ONLINE) for arm in ARMS])
    missing = [item for item in roster if item["accepted_attempt"] is None]
    complete = not missing and all(lock["passed"] for lock in locks.values())
    availability = dict(
        dataset="kuairand", split="validation", test_access_count=0,
        reference_hash=p.digest(document), source_hash=p.digest(sources),
        nat_availability_sha256=historical.NAT_AVAILABILITY_SHA256, nat_source_hash=historical.NAT_SOURCE_HASH,
        planned_trajectories=len(ROSTER), accepted_trajectories=len(ROSTER) - len(missing),
        references=len(frozen_costs), candidate_readouts=list(READOUTS), frozen_readouts=list(FROZEN_READOUTS),
        roster=roster, missing=missing, attempts=attempts, wd_exposure_locks=locks, complete=complete,
        gates=gate_results(summary_lookup, complete),
    )
    tables = {
        "validation_epochs.csv": [
            dict(row, model=NAMES[arm]) for (arm, _, _), rows in groups.items() for row in rows
        ],
        "endpoints.csv": endpoints,
        "paired_seed.csv": paired,
        "paired_summary.csv": summaries,
        "online_paired_seed.csv": online,
        "online_paired_summary.csv": online_summaries,
        "teacher_paired_seed.csv": teacher,
        "teacher_paired_summary.csv": teacher_summaries,
        "ema_bonus_seed.csv": bonus,
        "ema_bonus_summary.csv": bonus_summaries,
        "teacher_bonus_seed.csv": teacher_bonus,
        "teacher_bonus_summary.csv": teacher_bonus_summaries,
        "domain_attributes.csv": historical.domain_attributes(lookup),
        "trajectory_costs.csv": cost_rows,
    }
    expected_counts = {
        "endpoints.csv": 180,
        "paired_seed.csv": 135, "paired_summary.csv": 891,
        "online_paired_seed.csv": 135, "online_paired_summary.csv": 891,
        "teacher_paired_seed.csv": 135, "teacher_paired_summary.csv": 891,
        "ema_bonus_seed.csv": 75, "ema_bonus_summary.csv": 495,
        "teacher_bonus_seed.csv": 30, "teacher_bonus_summary.csv": 198,
        "domain_attributes.csv": 108,
        "validation_epochs.csv": 1_500 + availability["accepted_trajectories"] * 150,
    }
    for name, expected in expected_counts.items():
        observed = len(tables[name])
        p.require(observed == expected, f"{name}: expected {expected} rows, found {observed}")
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

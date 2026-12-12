"""Audit recorded Scheme 2 trajectories and replay the registered gates offline."""

import argparse
import csv
from dataclasses import dataclass, replace
from functools import cache
import hashlib
import inspect
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
from statistics import mean
import tempfile

from . import baseline_reuse
from .config import (
    BASELINES, BATCH_SIZE, CONTROL, DATA_HASHES, DATA_MANIFEST, EPOCHS,
    HOLDOUT, METRIC_PROTOCOL, NO_ROUTER, OFFICIAL, PRIMARY, REPORT_ROOT, SEEDS,
    SELECTION_VIEW, SUITE_ROOT, resolve_config,
)
from .data_whitelist import load_dataset
from .paired_stats import compare, panel_mean
from .row_order import epoch_permutation, epoch_row_order_hash
from .selection import select_online
from .worker import _hash_json, _source_hashes
from scheme_2.member_schedule import ASSIGNMENT_HASH

_TOURNAMENT_ROOT = SUITE_ROOT / "tournament"
_PRODUCER_ROOT = Path("/home_new/xzf/scheme1_20261212/experiments/mdmt_architecture_tournament")
_ATTEMPT = re.compile(r"attempt([1-9][0-9]*)")
_CELLS = tuple(f"d{d}t{t}" for d in range(3) for t in range(2))
_VIEWS = ("online", "ema")
_BOUNDS = {"auc": 1.0, "logloss": 100.0}
_METRICS = (
    *(f"{scope}_{metric}" for scope in (
        "macro", "traffic", "d0", "d1", "d2", "t0", "t1", "task0_pooled", "task1_pooled", *_CELLS,
    ) for metric in _BOUNDS),
    "pooled_task_mean_auc", "pooled_logloss",
)
_ENDPOINTS = ("selected", "e10", "e50")
_DATA_KEYS = (
    "data_hash", "fit_row_id_hash", "eval_row_id_hash", "valid_cells", "supports",
)
_PAIR_KEYS = (
    "dataset", "split_protocol", "seed", "epochs", "batch_size", *_DATA_KEYS,
    "metric_protocol", "selection_view", "test_access_count",
)
_CONFIG_ID_EXCLUSIONS = {"stage", "output", "device", "attempt_reason"}
_RECORD_ERRORS = (OSError, ValueError, KeyError, TypeError, ArithmeticError, csv.Error)
_TIMING_PHASES = ("train_seconds", "eval_seconds", "metric_seconds")


@dataclass(frozen=True)
class Run:
    identity: dict
    epochs: tuple
    path: Path
    selected_epoch: int
    reused_stage1: bool = False
    artifact_hashes: dict | None = None
    import_source: Path | None = None

    def endpoint(self, endpoint):
        epoch = {"selected": self.selected_epoch, "e10": 10, "e50": 50}[endpoint]
        return {key: self.epochs[epoch - 1][key] for key in ("epoch", *_VIEWS)}


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _read(path):
    _require(path.resolve() == path, f"Noncanonical evidence path {path}")
    return path.read_bytes()


def _json(path):
    return json.loads(_read(path))


def _matrix_rows(stage):
    arms = (PRIMARY, CONTROL, *BASELINES) if stage == 1 else (PRIMARY, CONTROL, NO_ROUTER)
    return [
        {
            "dataset": dataset, "arm": arm, "seed": seed, "stage": stage,
            "split_protocol": HOLDOUT if stage == 1 and dataset == "kuairand" else OFFICIAL,
            "import_shared": arm in BASELINES,
            "reuse_stage1": stage == 2 and dataset == "movielens" and arm in (PRIMARY, CONTROL),
        }
        for dataset in DATA_HASHES for arm in arms for seed in SEEDS
    ]


def load_matrix():
    matrix = _json(_TOURNAMENT_ROOT / "run_matrix.json")
    expected = {f"stage{stage}": _matrix_rows(stage) for stage in (1, 2)}
    _require(matrix == expected, "Run matrix differs from the registered five-seed scope")
    return matrix


@cache
def _bundle(dataset, protocol):
    return load_dataset(DATA_MANIFEST, dataset, protocol)


@cache
def _order_hashes(dataset, protocol, seed):
    fit = _bundle(dataset, protocol).fit
    ids = fit.row_ids[fit.indices]
    return tuple(
        epoch_row_order_hash(ids[epoch_permutation(len(ids), seed, epoch)])
        for epoch in range(1, EPOCHS + 1)
    )


@cache
def _producer_sources():
    common = _PRODUCER_ROOT / "common"
    files = (
        "__init__.py", "atomic_io.py", "config.py", "data_whitelist.py", "ema.py", "metrics.py",
        "model_api.py", "row_order.py", "seed_streams.py", "selection.py", "worker.py",
        "baseline_worker.py", "examples/train.py",
    )
    hashes = {f"common/{name}": hashlib.sha256(_read(common / name)).hexdigest() for name in files}
    lock_path = common / "baseline_lock.json"
    payload = _read(lock_path)
    _require(payload == _read(SUITE_ROOT / "common/baseline_lock.json"), "Baseline source locks differ")
    lock = json.loads(payload)
    recstudio = lock["recstudio"]
    dependencies = {
        **{_PRODUCER_ROOT.parents[1] / name: sha for name, sha in lock["historical_source_files"].items()},
        **{Path(recstudio["root"]) / name: sha for name, sha in recstudio["files"].items()},
    }
    for path, digest in dependencies.items():
        _require(hashlib.sha256(_read(path)).hexdigest() == digest, f"Historical source differs at {path}")
        hashes[str(path)] = digest
    hashes[str(lock_path)] = hashlib.sha256(payload).hexdigest()
    return hashes


@cache
def _current_sources():
    return _source_hashes({"family": "scheme_2"}, None)


def _audit_manifest(path, row, manifest):
    imported = row["arm"] in BASELINES
    inputs = {key: manifest[key] for key in inspect.signature(resolve_config).parameters if key in manifest}
    if imported:
        inputs["output"] = str(SUITE_ROOT / path.relative_to(_PRODUCER_ROOT))
    cfg = resolve_config(**inputs)
    cfg["output"] = str(path)
    expected = {key: row[key] for key in ("dataset", "arm", "split_protocol", "seed")}
    expected["output"] = str(path)
    _require(all(cfg[key] == value for key, value in expected.items()), "Run and matrix identities differ")
    normalized = json.loads(json.dumps(cfg))
    _require(all(manifest[key] == value for key, value in normalized.items()), "Resolved config differs")
    _require(manifest["metric_protocol"] == METRIC_PROTOCOL
             and manifest["selection_view"] == SELECTION_VIEW, "Unexpected metric or selection protocol")

    bundle = _bundle(cfg["dataset"], cfg["split_protocol"])
    identity = {
        "data_hash": bundle.data_hash, "fit_row_id_hash": bundle.fit.row_id_hash,
        "eval_row_id_hash": bundle.evaluation.row_id_hash, "valid_cells": list(bundle.evaluation.supports),
        "supports": {"fit": bundle.fit.supports, "evaluation": bundle.evaluation.supports},
        "fit_rows": len(bundle.fit.indices), "eval_rows": len(bundle.evaluation.indices),
        "test_access_count": 0,
    }
    _require(all(manifest[key] == value for key, value in identity.items()), "Frozen data identity differs")
    _require(manifest["provenance_lock"] == bundle.file_hashes and manifest["feature_schema"] == bundle.dataset_spec,
             "Frozen input lock or feature schema differs")
    sources = _producer_sources() if imported else _current_sources()
    _require(manifest["source_hashes"] == sources and manifest["source_id"] == _hash_json(sources),
             "Runtime source hashes differ")
    config_id = _hash_json({key: value for key, value in cfg.items() if key not in _CONFIG_ID_EXCLUSIONS})
    initial_state = manifest["initial_state_hash"]
    _require(re.fullmatch(r"[a-f0-9]{64}", initial_state) is not None, "Invalid initial state hash")
    trajectory = _hash_json({
        **identity, "source_id": manifest["source_id"], "config_id": config_id,
        "initial_state_hash": initial_state,
    })
    _require(manifest["config_id"] == config_id and manifest["trajectory_id"] == trajectory,
             "Config or physical trajectory digest differs")
    if not imported:
        _audit_scheme_manifest(manifest)
    return cfg


def _finite(value, upper=math.inf):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= upper


def _audit_metrics(values, supports):
    _require(values.keys() == set(_METRICS), "Metric columns differ")
    excluded = {f"{cell}_{metric}" for cell in set(_CELLS) - supports.keys() for metric in _BOUNDS}
    for name, value in values.items():
        _require(value is None if name in excluded else _finite(value, _BOUNDS[name.rsplit("_", 1)[1]]),
                 f"Invalid metric {name}")
    task_weights = {t: sum(support["rows"] for cell, support in supports.items() if cell.endswith(f"t{t}"))
                    for t in range(2)}
    for metric in _BOUNDS:
        cells = {cell: values[f"{cell}_{metric}"] for cell in supports}
        task_pool = [values[f"task{t}_pooled_{metric}"] for t in range(2)]
        expected = {
            f"macro_{metric}": mean(cells.values()),
            f"traffic_{metric}": sum(supports[cell]["rows"] * value for cell, value in cells.items())
            / sum(task_weights.values()),
            **{f"d{d}_{metric}": mean(v for cell, v in cells.items() if cell.startswith(f"d{d}")) for d in range(3)},
            **{f"t{t}_{metric}": mean(v for cell, v in cells.items() if cell.endswith(f"t{t}")) for t in range(2)},
        }
        if metric == "auc":
            expected["pooled_task_mean_auc"] = mean(task_pool)
        else:
            expected["pooled_logloss"] = sum(w * v for w, v in zip(task_weights.values(), task_pool)) / sum(task_weights.values())
        for name, target in expected.items():
            _require(math.isclose(values[name], target, rel_tol=0, abs_tol=1e-12),
                     f"Metric aggregation differs at {name}")


def _audit_scheme_manifest(manifest):
    dense = {
        "kuairand": {PRIMARY: 550069, CONTROL: 556742, NO_ROUTER: 530514},
        "movielens": {PRIMARY: 297205, CONTROL: 300854, NO_ROUTER: 290962},
    }
    vocab = 32 * sum(manifest["feature_schema"]["vocab_sizes"].values())
    _require(manifest["parameter_counts"] == {
        "dense": dense[manifest["dataset"]][manifest["arm"]], "vocabulary": vocab,
    }, "Scheme 2 parameter counts differ")
    _require(manifest["member_count"] == 3 and manifest["joint_period"] == 4
             and manifest["assignment_hash"] == ASSIGNMENT_HASH,
             "Scheme 2 assignment schedule differs")
    _require(manifest["rng"]["dropout_generator"] == "local_device"
             and manifest["rng"]["dropout_seed"] == manifest["dropout_seed"]
             and manifest["rng"]["init_seed"] == manifest["init_seed"],
             "Scheme 2 RNG audit differs")
    groups = {group["name"]: group for group in manifest["optimizer_groups"]}
    _require(set(groups) == {"embedding_full", "dense_weights", "no_decay"} and
             all(group["weight_decay"] == (0 if key == "no_decay" else manifest["weight_decay"])
                 for key, group in groups.items()), "Scheme 2 optimizer audit differs")


def _audit_scheme_training(record, arm, counts):
    epoch = record["epoch"]
    updates = counts["updates"]
    before = (epoch - 1) * updates
    joint_steps = (before + updates) // 4 - before // 4 if arm != CONTROL else 0
    ordinary_steps = updates - joint_steps
    ordinary_rows = ordinary_steps * BATCH_SIZE
    if arm == CONTROL or (before + updates) % 4 != 0:
        ordinary_rows += counts["tail_rows"] - BATCH_SIZE
    diagnostics = record["diagnostics"]
    sums = diagnostics["sums"]
    _require(sums["ordinary_steps"] == ordinary_steps and sums["joint_steps"] == joint_steps,
             f"Epoch {epoch} assignment phase counts differ")
    assigned = [sums[f"assigned_rows_{k}"] for k in range(3)]
    if arm == CONTROL:
        _require(not any(assigned) and sums["ordinary_rows"] == 0,
                 f"Epoch {epoch} wide has member assignments")
    else:
        _require(sums["ordinary_rows"] == ordinary_rows and sum(assigned) == ordinary_rows
                 and all(type(value) is int and value > 0 for value in assigned),
                 f"Epoch {epoch} member coverage or assignment counts differ")
        for k, value in enumerate(assigned):
            _require(math.isclose(diagnostics[f"assignment_fraction_{k}"], value / ordinary_rows,
                                  rel_tol=0, abs_tol=1e-12),
                     f"Epoch {epoch} member assignment fraction differs")
    train = record["train"]
    objectives = train["objectives"]
    inactive = {
        CONTROL: ("member_bce", "representation_bce", "router_bce", "semantic_ce"),
        NO_ROUTER: ("router_bce", "semantic_ce"),
    }.get(arm, ())
    _require(all(objectives[key] == 0 for key in inactive)
             and train["objective_reduction"] == "eligible_label_mean"
             and all(_finite(train[f"grad_norm_private_{k}_pre_mean"])
                     for k in range(1 if arm == CONTROL else 3)),
             f"Epoch {epoch} Scheme 2 training objective or trigger norms differ")
    views = diagnostics["validation"]
    _require(views.keys() == set(_VIEWS), f"Epoch {epoch} diagnostic views differ")
    for view in _VIEWS:
        diag = views[view]
        if arm == CONTROL:
            _require(diag == {}, f"Epoch {epoch} wide has ensemble validation diagnostics")
            continue
        # Member metrics are complete ranking readouts, including null for each excluded metric.
        for k in range(3):
            members = {metric: diag[f"member_{k}_{metric}"] for metric in _METRICS}
            _audit_metrics(members, counts["eval_supports"])
        for cell in set(_CELLS) - counts["eval_supports"].keys():
            _require(diag[f"{cell}_member_cosine"] is None,
                     f"Epoch {epoch} validation diagnostics contain excluded cosine")


def _diagnostic_scalars(diagnostics):
    scalars = {k: v for k, v in diagnostics.items() if k not in ("sums", "validation")}
    scalars.update({f"sum_{k}": v for k, v in diagnostics.get("sums", {}).items()})
    for view, values in diagnostics.get("validation", {}).items():
        scalars.update({f"validation_{view}_{k}": v for k, v in values.items()})
    return scalars


def _validation_matches(csv_payload, records):
    expected_columns = {"epoch", "epoch_row_order_hash"} | {
        f"{view}_{metric}" for view in _VIEWS for metric in _METRICS
    }
    reader = csv.DictReader(io.StringIO(csv_payload.decode("utf-8"), newline=""))
    _require(reader.fieldnames and len(reader.fieldnames) == len(expected_columns)
             and set(reader.fieldnames) == expected_columns, "Validation CSV columns differ")
    for row, record in zip(reader, records, strict=True):
        _require(None not in row and None not in row.values()
                 and row["epoch"] == str(record["epoch"])
                 and row["epoch_row_order_hash"] == record["epoch_row_order_hash"],
                 "Validation CSV epoch identity differs")
        for view in _VIEWS:
            for metric, value in record[view].items():
                scalar = row[f"{view}_{metric}"]
                _require(scalar == "" if value is None else float(scalar) == value,
                         f"Validation CSV differs at epoch {record['epoch']} {view} {metric}")


def _audit_epochs(payloads, manifest):
    orders = _order_hashes(manifest["dataset"], manifest["split_protocol"], manifest["seed"])
    fit_rows = manifest["fit_rows"]
    fit_labels = sum(support["rows"] for support in manifest["supports"]["fit"].values())
    updates = (fit_rows + BATCH_SIZE - 1) // BATCH_SIZE
    counts = {
        "rows": fit_rows, "valid_labels": fit_labels, "tail_rows": fit_rows % BATCH_SIZE or BATCH_SIZE,
        "updates": updates, "forwards": updates, "backwards": updates, "ema_updates": updates,
    }
    objective_keys = {
        "scheme_2": {"loss", "ordinary_bce", "member_bce", "representation_bce", "router_bce", "semantic_ce"},
        "m3_wd": {"loss", "predictive"},
        "hypergate_wd": {"loss", "predictive", "domain_aux", "task_aux"},
    }[manifest["family"]]
    records = []
    for epoch, order in enumerate(orders, 1):
        record = json.loads(payloads[f"epoch_{epoch:03d}.json"])
        _require(record["epoch"] == epoch and record["epoch_row_order_hash"] == order,
                 f"Epoch {epoch} row identity differs")
        for view in _VIEWS:
            _audit_metrics(record[view], manifest["supports"]["evaluation"])
        train = record["train"]
        _require(all(train[key] == value for key, value in counts.items()), f"Epoch {epoch} training counts differ")
        clipped = train["clipped_updates"]
        _require(type(clipped) is int and 0 <= clipped <= updates and train["clip_fraction"] == clipped / updates,
                 f"Epoch {epoch} clipping counts differ")
        _require(train["objectives"].keys() == objective_keys
                 and all(_finite(value) for value in train["objectives"].values()),
                 f"Epoch {epoch} has an invalid training objective")
        _require(all(_finite(train[key]) for key in ("grad_norm_pre_mean", "grad_norm_post_mean")),
                 f"Epoch {epoch} has an invalid gradient norm")
        timing = record["timing"]
        _require(isinstance(timing, dict) and timing.keys() >= {"eval_rows", "wall_seconds", *_TIMING_PHASES}
                 and timing["eval_rows"] == 2 * manifest["eval_rows"]
                 and all(_finite(value) for value in timing.values())
                 and all(_finite(value) for value in record["memory"].values()),
                 f"Epoch {epoch} has invalid runtime scalars")
        if manifest["family"] == "scheme_2":
            _audit_scheme_training(record, manifest["arm"],
                                   dict(counts, eval_supports=manifest["supports"]["evaluation"]))
        else:
            _require(record["diagnostics"] == {} and not record["unexpected_collapse"],
                     f"Epoch {epoch} baseline diagnostics differ")
        records.append(record)
    return tuple(records)


def _diagnostics_matches(csv_payload, records):
    def expected_rows():
        for record in records:
            epoch = str(record["epoch"])
            diagnostics = record["diagnostics"]
            for key, value in _diagnostic_scalars(diagnostics).items():
                yield epoch, key, "" if value is None else str(value), "", ""
            for alert in record["alerts"]:
                yield epoch, "", "", alert["code"], str(alert["expected"])

    # The worker sorts JSON object keys on disk. CSV keeps the insertion order.
    reader = csv.reader(io.StringIO(csv_payload.decode("utf-8"), newline=""))
    _require(next(reader, None) == ["epoch", "scalar", "value", "alert", "expected"],
             "Diagnostic CSV columns differ")
    _require(sorted(map(tuple, reader)) == sorted(expected_rows()), "Diagnostic CSV differs from epoch records")


def _row_parent(row, root=None):
    root = SUITE_ROOT if root is None else root
    owner = "common" if row["import_shared"] else "scheme_2"
    return root / owner / "runs" / row["split_protocol"] / row["dataset"] / row["arm"] / f"s{row['seed']}"


def _attempts(parent):
    _require(parent.resolve() == parent, f"Noncanonical attempt parent {parent}")
    attempts = []
    if parent.is_dir():
        for path in parent.iterdir():
            match = _ATTEMPT.fullmatch(path.name)
            if match:
                attempts.append((int(match[1]), path))
    for _, path in sorted(attempts, reverse=True):
        _require(path.resolve() == path and path.is_dir(), f"Invalid attempt path {path}")
        yield path


def _latest_formal(row, root):
    parent = _row_parent(row, root)
    for path in _attempts(parent):
        manifest_path = path / "run_manifest.json"
        if not manifest_path.exists() and all(
            entry.name in ("stage0_bench", "stage0_smoke") for entry in path.iterdir()
        ):
            continue
        stage = _json(manifest_path)["stage"]
        _require(stage in (1, 2), f"{path}: invalid physical attempt stage")
        if stage == row["stage"]:
            return path
    raise ValueError(f"{parent}: no formal attempt supplies Stage {row['stage']}")


def _audit_attempt(path, row):
    root = _PRODUCER_ROOT if row["import_shared"] else SUITE_ROOT
    _require(row in _matrix_rows(row["stage"]) and path.parent == _row_parent(row, root)
             and _ATTEMPT.fullmatch(path.name), f"Unregistered attempt path {path}")
    epoch_names = [f"epoch_{epoch:03d}.json" for epoch in range(1, EPOCHS + 1)]
    names = ("_SUCCESS.json", "run_manifest.json", "validation_epochs.csv",
             "diagnostic_scalars.csv", *epoch_names)
    try:
        payloads = {name: _read(path / name) for name in names}
        hashes = {name: hashlib.sha256(value).hexdigest() for name, value in payloads.items()}
        receipt = json.loads(payloads["_SUCCESS.json"])
        manifest = json.loads(payloads["run_manifest.json"])
        _require(manifest["stage"] == row["stage"], "Physical attempt stage does not match its matrix row")
        _audit_manifest(path, row, manifest)
        _require(all(receipt[key] == manifest[key] for key in (
            "epochs", "source_id", "config_id", "trajectory_id", "test_access_count",
        )), "Success and manifest identities differ")
        _require(receipt["validation_epochs_csv_sha256"] == hashes["validation_epochs.csv"],
                 "Success receipt validation digest differs")
        if not row["import_shared"]:
            _require(receipt["diagnostic_scalars_csv_sha256"] == hashes["diagnostic_scalars.csv"]
                     and receipt["epoch_json_sha256"] == {name: hashes[name] for name in epoch_names},
                     "Success receipt epoch or diagnostic digest differs")
        records = _audit_epochs(payloads, manifest)
        _validation_matches(payloads["validation_epochs.csv"], records)
        _diagnostics_matches(payloads["diagnostic_scalars.csv"], records)
        run = Run(manifest, records, path, select_online(records), artifact_hashes=hashes)
        _require(receipt["selected_epoch"] == run.selected_epoch
                 and all(receipt[endpoint] == run.endpoint(endpoint) for endpoint in _ENDPOINTS),
                 "Success receipt endpoints differ from exact online replay")
        return run, payloads
    except _RECORD_ERRORS as error:
        raise ValueError(f"{path}: {error}") from error


def _copy_baseline(run, row, payloads):
    local = _row_parent(row) / run.path.name
    _require(local.resolve() == local, f"Noncanonical local baseline path {local}")
    receipt = {
        "source_path": str(run.path), "artifact_hashes": run.artifact_hashes,
        "trajectory_id": run.identity["trajectory_id"],
    }
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(dir=local.parent, prefix=".baseline-import-"))
        try:
            for name, content in payloads.items():
                (temporary / name).write_bytes(content)
            _write_json(temporary / "_IMPORT.json", receipt)
            try:
                temporary.rename(local)
            except OSError:
                if not local.is_dir():
                    raise
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    _require(_json(local / "_IMPORT.json") == receipt, f"Baseline import receipt differs at {local}")
    _require(all(_read(local / name) == content for name, content in payloads.items()),
             f"Local baseline copy differs at {local}")
    return replace(run, path=local, import_source=run.path)


def audit_row(row):
    """Audit a registered physical record, copying a validated shared baseline if required."""
    _require(row in _matrix_rows(row["stage"]) and not row["reuse_stage1"], "Unregistered physical matrix row")
    root = _PRODUCER_ROOT if row["import_shared"] else SUITE_ROOT
    try:
        run, payloads = _audit_attempt(_latest_formal(row, root), row)
        return _copy_baseline(run, row, payloads) if row["import_shared"] else run
    except _RECORD_ERRORS as error:
        raise ValueError(str(error)) from error


def _carry(run, row):
    _require(row["reuse_stage1"] and run.identity["stage"] == 1 and row["stage"] == 2,
             "Unregistered Stage 1 carry-forward")
    inputs = {key: run.identity[key] for key in inspect.signature(resolve_config).parameters
              if key in run.identity}
    cfg = resolve_config(**dict(inputs, stage=2))
    config_id = _hash_json({key: value for key, value in cfg.items() if key not in _CONFIG_ID_EXCLUSIONS})
    _require(all(cfg[key] == row[key] for key in ("dataset", "arm", "split_protocol", "seed"))
             and config_id == run.identity["config_id"], "Stage 2 configuration changes the trajectory")
    return replace(run, reused_stage1=True)


def _panels(rows, first=None):
    panels, issues = {}, []
    for row in rows:
        try:
            if row["reuse_stage1"]:
                previous = (first or {}).get((row["dataset"], row["arm"]), {}).get(row["seed"])
                _require(previous is not None, "Stage 1 trajectory is unavailable")
                run = _carry(previous, row)
            else:
                run = audit_row(row)
        except ValueError as error:
            issues.append({**row, "reason": "FORMAL_RECORD_UNAVAILABLE", "details": str(error)})
            continue
        panels.setdefault((row["dataset"], row["arm"]), {})[row["seed"]] = run
    return panels, issues


def _pairable(left, right):
    _require(left.keys() == right.keys() == set(SEEDS), "Incomplete five-seed panel")
    for seed in SEEDS:
        a, b = left[seed], right[seed]
        _require(all(a.identity[key] == b.identity[key] for key in _PAIR_KEYS),
                 f"Seed {seed} pairing identity differs")
        _require(len(a.epochs) == len(b.epochs) == EPOCHS and all(
            x["epoch_row_order_hash"] == y["epoch_row_order_hash"] for x, y in zip(a.epochs, b.epochs, strict=True)
        ), f"Seed {seed} fitting order differs")
        if a.identity["arm"] in (PRIMARY, CONTROL, NO_ROUTER) and b.identity["arm"] in (PRIMARY, CONTROL, NO_ROUTER):
            _require(all(a.identity[key] == b.identity[key] for key in ("source_id", "init_seed", "dropout_seed")),
                     f"Seed {seed} scheme source or RNG seeds differ")


def _values(panel, endpoint="selected", view="online", metric="macro_auc"):
    return {seed: run.endpoint(endpoint)[view][metric] for seed, run in panel.items()}


def _best_anchor(panels, dataset, candidates):
    eligible = [arm for arm in candidates if panels.get((dataset, arm), {}).keys() == set(SEEDS)]
    return min(eligible, default=None, key=lambda arm: (-panel_mean(_values(panels[dataset, arm])), arm))


def _comparison(stage, dataset, purpose, panels, anchor, *, member=None):
    primary = panels.get((dataset, PRIMARY), {})
    reference = primary if member is not None else panels.get((dataset, anchor), {})
    result = {"dataset": dataset, "comparison": purpose, "left_arm": PRIMARY, "right_arm": anchor}
    if anchor is None:
        return dict(result, status="INCOMPLETE", reason="REFERENCE_UNAVAILABLE"), []
    try:
        _pairable(primary, reference)
    except ValueError as error:
        return dict(result, status="INCOMPLETE", reason="INVALID_PAIRING", details=str(error)), []
    cells = primary[SEEDS[0]].identity["valid_cells"]
    support = primary[SEEDS[0]].identity["supports"]["evaluation"]
    base = dict(result, stage=stage, split_protocol=primary[SEEDS[0]].identity["split_protocol"],
                valid_cell_count=len(cells))
    rows = []
    for endpoint in _ENDPOINTS:
        for view in _VIEWS:
            for metric in _METRICS:
                if metric.rsplit("_", 1)[0] in set(_CELLS) - set(cells):
                    continue
                rows.append({
                    **base, "endpoint": endpoint, "view": view, "metric": metric,
                    "traffic_definition": f"{len(cells)}-cell natural support weighting" if metric.startswith("traffic_") else "",
                    **compare(
                        _values(primary, endpoint, view, metric),
                        (_values(reference, endpoint, view, metric) if member is None else
                         _member_values(primary, member, endpoint, view, metric)),
                    ),
                })
    selected = {row["metric"]: row["mean_delta"] for row in rows if row["endpoint"] == "selected" and row["view"] == "online"}
    return dict(result, status="COMPLETE", cells=cells, evaluation_supports=support,
                selected_online_mean_deltas=selected), rows


def _member_values(panel, member, endpoint="selected", view="online", metric="macro_auc"):
    return {
        seed: run.epochs[run.endpoint(endpoint)["epoch"] - 1]["diagnostics"]["validation"][view][
            f"member_{member}_{metric}"
        ]
        for seed, run in panel.items()
    }


def _best_member(panel):
    if panel.keys() == set(SEEDS):
        return min(range(3), key=lambda k: (-panel_mean(_member_values(panel, k)), k))
    return None


def _stage1_checks(control, baseline, gates):
    controls = control.get("selected_online_mean_deltas")
    baselines = baseline.get("selected_online_mean_deltas")
    return {
        "matched_control_macro": None if controls is None else
        controls["macro_auc"] >= gates["both_datasets_mean_delta_vs_matched_control_min"],
        "matched_control_cells": None if controls is None else all(
            controls[f"{cell}_auc"] > gates["valid_cell_mean_delta_strict_min"] for cell in control["cells"]
        ),
        "same_protocol_baseline_macro": None if baselines is None else
        baselines["macro_auc"] >= gates["mean_delta_vs_strong_baseline_min"],
    }


def _stage2_checks(control, baseline, published, gates):
    controls = control.get("selected_online_mean_deltas")
    baselines = baseline.get("selected_online_mean_deltas")
    published_values = published.get("selected_online_mean_deltas")
    return {
        "matched_control_macro": None if controls is None else
        (not gates["require_positive_vs_capacity_control"] or controls["macro_auc"] > 0),
        "same_protocol_baseline_macro": None if baselines is None else
        (not gates["require_positive_vs_same_protocol_baseline"] or baselines["macro_auc"] > 0),
        "published_macro": None if published_values is None else
        published_values["macro_auc"] >= gates["macro_auc_delta_vs_published_min"],
        "published_cells": None if published_values is None else all(
            published_values[f"{cell}_auc"] >= gates["valid_cell_mean_delta_min"] for cell in published["cells"]
        ),
    }


def _archive_panels(routing):
    ids = sorted({arm for name in ("stage2_same_protocol", "stage2_published")
                  for arm in routing["baseline_ids"][name]["kuairand"]})
    panels, archive_status = {}, {}
    for arm in ids:
        loaded = baseline_reuse.load_locked(arm)
        if not loaded["available"]:
            archive_status[arm] = loaded
            continue
        archive_status[arm] = {key: value for key, value in loaded.items() if key not in ("records", "provenance")}
        records, provenance = loaded["records"], loaded["provenance"]
        panels["kuairand", arm] = {
            seed: Run(provenance[seed], tuple(records[seed]), Path(provenance[seed]["archive_root"]),
                      select_online(records[seed]))
            for seed in SEEDS
        }
    return panels, archive_status


def _timing_totals(run):
    epochs = [record["timing"] for record in run.epochs]
    return {
        "fit_rows": run.identity["fit_rows"],
        "eval_rows": run.identity["eval_rows"],
        "train_seconds": sum(timing["train_seconds"] for timing in epochs),
        "validation_seconds": sum(timing["eval_seconds"] + timing["metric_seconds"] for timing in epochs),
        "overhead_seconds": sum(
            max(0.0, timing["wall_seconds"] - sum(timing[key] for key in _TIMING_PHASES))
            for timing in epochs
        ),
    }


def _summarize_runs(panels):
    # Include archive record provenance and the identical trajectory ID of every carry-forward.
    return [
        {
            **{key: identity[key] for key in (
                *_PAIR_KEYS, "arm", "source_id", "config_id", "trajectory_id", "initial_state_hash",
            )},
            **{key: identity[key] for key in (
                "stage", "archive_files", "legacy_config", "legacy_runtime", "legacy_rng", "legacy_selection",
            ) if key in identity},
            "path": str(run.path), "selected_epoch": run.selected_epoch,
            "reused_stage1": run.reused_stage1,
            "carry_forward_from_stage": 1 if run.reused_stage1 else None,
            "import_source": str(run.import_source) if run.import_source else None,
            "artifact_hashes": run.artifact_hashes,
            "endpoints": {endpoint: run.endpoint(endpoint) for endpoint in _ENDPOINTS},
            **({"timing": _timing_totals(run)}
               if identity.get("stage") == 1 and identity["arm"] in (PRIMARY, CONTROL) else {}),
        }
        for panel in panels.values() for run in panel.values() for identity in (run.identity,)
    ]


def _alerts(stage, panels):
    return [
        {
            "stage": stage, "dataset": dataset, "arm": arm, "seed": seed,
            "split_protocol": run.identity["split_protocol"], "trajectory_id": run.identity["trajectory_id"],
            "reused_stage1": run.reused_stage1, "scope": "trajectory", "epoch": epoch["epoch"],
            "code": alert["code"], "expected": alert["expected"],
            "unexpected_collapse": epoch["unexpected_collapse"],
        }
        for (dataset, arm), panel in panels.items() for seed, run in panel.items()
        for epoch in run.epochs for alert in epoch.get("alerts", ())
    ]


def _valid_diagnostic(key, value):
    if key.endswith("_member_cosine"):
        return type(value) in (int, float) and -1 - 1e-12 <= value <= 1 + 1e-12
    if key.endswith("_router_entropy"):
        # FP32 softmax weights can sum just above one when read in float64.
        return _finite(value, 1 + 1e-7)
    if key.startswith("validation_") and "_router_weight_" in key:
        return _finite(value, 1)
    return _finite(value)


def _aggregate_diagnostics(stage, panels, thresholds):
    aggregate, alerts, collapse_checks = [], [], []
    for (dataset, arm), panel in panels.items():
        if arm not in (PRIMARY, CONTROL, NO_ROUTER) or panel.keys() != set(SEEDS):
            continue
        cells = panel[SEEDS[0]].identity["valid_cells"]
        summary = {"dataset": dataset, "arm": arm, "epochs": [], "collapse_checks": []}
        aggregate.append(summary)
        for epoch in range(EPOCHS):
            records = {seed: panel[seed].epochs[epoch] for seed in SEEDS}
            sources = {
                seed: {
                    **_diagnostic_scalars(record["diagnostics"]),
                    **{f"train_{key}": value for key, value in record["train"].items() if key != "objectives"},
                    **{f"train_{key}": value for key, value in record["train"]["objectives"].items()},
                }
                for seed, record in records.items()
            }
            keys = set().union(*(source.keys() for source in sources.values()))
            for view in _VIEWS:
                keys.update(f"validation_{view}_{cell}_member_cosine" for cell in _CELLS)
                keys.update(f"validation_{view}_member_{k}_{metric}" for k in range(3) for metric in _METRICS)
                keys.update(f"validation_{view}_router_{suffix}" for suffix in (
                    "entropy", *(f"weight_{k}" for k in range(3)),
                ))
            for k in range(3):
                keys.update((f"private_shared_norm_ratio_{k}", f"assignment_fraction_{k}",
                             f"train_grad_norm_private_{k}_pre_mean"))
            row = {"epoch": epoch + 1}
            summary["epochs"].append(row)
            for key in sorted(keys):
                values = {seed: source.get(key) for seed, source in sources.items()}
                if key.endswith("_reason"):
                    continue
                row[key] = float(panel_mean(values)) if all(
                    _valid_diagnostic(key, value) for value in values.values()
                ) else None

        def flag(epoch, code, *, expected=False, collapse=False, detail=None):
            alerts.append({
                "stage": stage, "dataset": dataset, "arm": arm, "scope": "five_seed_mean",
                "epoch": epoch, "code": code, "expected": expected,
                "unexpected_collapse": collapse and not expected, "details": detail,
            })

        def check(key, predicate, consecutive, *, start=1, expected=False):
            applicable = summary["epochs"][start - 1:]
            missing = [row["epoch"] for row in applicable if row[key] is None]
            entry = {"metric": key, "missing_epochs": missing, "expected": expected}
            summary["collapse_checks"].append(entry)
            if missing:
                entry["status"] = "INCOMPLETE"
                # Preserve the validation hook's reason on the aggregate diagnostic.
                reasons = set()
                for epoch in missing:
                    for run in panel.values():
                        scalar = _diagnostic_scalars(run.epochs[epoch - 1]["diagnostics"])
                        value = scalar.get(key)
                        if not _valid_diagnostic(key, value):
                            reason = scalar.get(f"{key}_reason")
                            reasons.add("zero_centered_logit_norm" if (
                                value is None and reason == "zero_centered_logit_norm"
                            ) else "missing_or_invalid_scalar")
                entry["reasons"] = sorted(reasons)
                flag(missing[0], key, detail=f"INCOMPLETE epochs {missing}: {entry['reasons']}")
                if not expected:
                    collapse_checks.append(None)
                return
            streak = 0
            collapsed = False
            for row in applicable:
                streak = streak + 1 if predicate(row[key]) else 0
                if streak == consecutive:
                    flag(row["epoch"], key, expected=expected, collapse=True)
                    collapsed = True
            entry["status"] = "COLLAPSE" if collapsed else "OK"
            if not expected:
                collapse_checks.append(not collapsed)

        if arm != CONTROL:
            for cell in cells:
                check(f"validation_online_{cell}_member_cosine",
                      lambda value: value > thresholds["cosine_max"], thresholds["cosine_consecutive_epochs"])
            check("validation_online_router_entropy", lambda value: value > thresholds["entropy_max"],
                  thresholds["router_consecutive_epochs"], expected=arm == NO_ROUTER)
            for k in range(3):
                if arm == PRIMARY:
                    check(f"validation_online_router_weight_{k}", lambda value: value < thresholds["weight_min"],
                          thresholds["router_consecutive_epochs"])
                check(f"private_shared_norm_ratio_{k}", lambda value: value < thresholds["private_ratio_min"], 1,
                      start=thresholds["private_ratio_first_epoch"])
                if summary["epochs"][9][f"validation_online_member_{k}_macro_auc"] < thresholds["member_e10_min"]:
                    flag(10, f"member_{k}_e10_auc")
                for row in summary["epochs"]:
                    value = row[f"assignment_fraction_{k}"]
                    if abs(value - 1 / 3) > thresholds["assignment_deviation_max"]:
                        flag(row["epoch"], f"assignment_fraction_{k}")
                        break
        for row in summary["epochs"]:
            if row["train_clip_fraction"] > thresholds["clip_fraction_max"]:
                flag(row["epoch"], "clip_fraction")
                break
    no_collapse = False if False in collapse_checks else (None if None in collapse_checks else True)
    return aggregate, alerts, no_collapse


def _receipt(stage, routing, panels, issues):
    summary = {
        "stage": stage, "scheme": "scheme_2", "seeds": routing["seeds"],
        "test_access_count": 0, "issues": issues, "datasets": {},
        "runs": _summarize_runs(panels),
    }
    comparisons, checked = [], []
    for dataset in routing["datasets"]:
        dataset_summary = {"comparisons": {}}

        def record(purpose, arm, *, member=None):
            receipt, rows = _comparison(stage, dataset, purpose, panels, arm, member=member)
            comparisons.extend(rows)
            dataset_summary["comparisons"][purpose] = receipt
            return receipt

        control = record("matched_control", routing["paired_control"][PRIMARY])
        member = _best_member(panels.get((dataset, PRIMARY), {}))
        record("strongest_member", None if member is None else f"member_{member}", member=member)
        same = record("same_protocol_baseline", _best_anchor(
            panels, dataset, routing["baseline_ids"][f"stage{stage}_same_protocol"][dataset],
        ))
        if stage == 1:
            checks = _stage1_checks(control, same, routing["stage1_gates"])
        else:
            published = record("published_baseline", _best_anchor(
                panels, dataset, routing["baseline_ids"]["stage2_published"][dataset],
            ))
            if not routing["baseline_ids"]["stage2_published"][dataset]:
                published["reason"] = "NO_VERIFIED_COMPATIBLE_PUBLISHED_PANEL"
            ablation = record("no_router", NO_ROUTER)
            if ablation["status"] == "INCOMPLETE":
                issues.append({"dataset": dataset, "reason": "INVALID_ABLATION_PAIRING", "details": ablation})
            checks = _stage2_checks(control, same, published, routing["stage2_gates"])
        dataset_summary["checks"] = checks
        summary["datasets"][dataset] = dataset_summary
        checked.extend(checks.values())

    aggregate, aggregate_alerts, no_collapse = _aggregate_diagnostics(stage, panels, routing["diagnostic_thresholds"])
    summary["aggregate_diagnostics"] = aggregate
    if stage == 1 and no_collapse is None:
        summary["diagnostic_status"] = "INCOMPLETE"
    alerts = [*_alerts(stage, panels), *aggregate_alerts]
    if stage == 1:
        control_means = [
            entry["comparisons"]["matched_control"].get("selected_online_mean_deltas", {}).get("macro_auc")
            for entry in summary["datasets"].values()
        ]
        gates = routing["stage1_gates"]
        checks = {
            "at_least_one_dataset_macro": None if None in control_means else
            max(control_means) >= gates["at_least_one_dataset_mean_delta_min"],
            "no_unexpected_collapse": no_collapse if gates["require_no_module_collapse"] else True,
        }
        summary["checks"] = checks
        checked.extend(checks.values())
        complete = not issues and None not in checked
        summary["status"] = ("ADVANCE" if all(checked) else "STOPPED") if complete else "INCOMPLETE"
        summary["execution_status"] = "COMPLETE" if complete else "INCOMPLETE"
    else:
        # A comparison with no eligible external reference leaves qualification pending.
        invalid_pair = any(
            result.get("reason") == "INVALID_PAIRING"
            for entry in summary["datasets"].values() for result in entry["comparisons"].values()
        )
        summary["execution_status"] = "INCOMPLETE" if issues or invalid_pair else "COMPLETE"
        complete = summary["execution_status"] == "COMPLETE" and None not in checked
        summary["qualification"] = ("PASS" if all(checked) else "FAIL") if complete else "INCOMPLETE"
        summary["status"] = {"PASS": "SOTA_QUALIFIED", "FAIL": "CONFIRMED", "INCOMPLETE": "INCOMPLETE"}[
            summary["qualification"]
        ]
    return summary, comparisons, alerts


def _preflight_record(dataset, arm, mode):
    protocol = HOLDOUT if dataset == "kuairand" else OFFICIAL
    row = {"dataset": dataset, "arm": arm, "stage": 0, "seed": SEEDS[0],
           "split_protocol": protocol, "import_shared": False}
    path_name = "stage0_bench" if mode == "benchmark" else "stage0_smoke"
    for attempt in _attempts(_row_parent(row)):
        path = attempt / path_name
        if not path.exists():
            continue
        manifest = _json(path / "run_manifest.json")
        if not manifest["device"].startswith("cuda:"):
            continue
        _audit_manifest(path, row, manifest)
        _require(manifest["stage"] == 0, "Preflight must use a Stage 0 manifest")
        record = _json(path / "preflight.json")
        steps = 200 if mode == "benchmark" else 1
        joint = steps // 4 if arm != CONTROL else 0
        expected = {
            "mode": mode, "steps": steps, "rows": steps * BATCH_SIZE,
            "ordinary_steps": steps - joint, "joint_steps": joint,
            "validation_rows": 2 * (manifest["eval_rows"] if mode == "benchmark" else BATCH_SIZE),
            "test_access_count": 0,
            **{key: manifest[key] for key in ("dataset", "arm", "seed", "split_protocol", "device")},
        }
        _require(all(record[key] == value for key, value in expected.items()),
                 "Preflight budget or identity differs")
        fields = (
            "train_seconds", "train_rows_per_second", "validation_seconds",
            "validation_rows_per_second", "peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes",
            "nvml_process_bytes", "wall_seconds",
        )
        _require(all(_finite(record[name]) and record[name] > 0 for name in fields)
                 and _finite(record["metric_seconds"]), "Preflight timing or memory measurement is absent")
        for label, rows in (("train", "rows"), ("validation", "validation_rows")):
            _require(math.isclose(record[f"{label}_rows_per_second"], record[rows] / record[f"{label}_seconds"],
                                  rel_tol=1e-12), "Preflight throughput differs")
        record.update(path=str(path), source_id=manifest["source_id"], config_id=manifest["config_id"])
        if mode == "benchmark":
            record["estimated_50_epoch_seconds"] = EPOCHS * (
                manifest["fit_rows"] / record["train_rows_per_second"] + record["validation_seconds"]
                + record["metric_seconds"]
            )
        return record
    raise ValueError(f"No CUDA {mode} receipt for {dataset} {arm}")


def preflight(matrix, routing):
    """Audit Stage 0 records and the shared-baseline contract before formal dispatch."""
    issues, records = [], []
    for dataset in routing["datasets"]:
        for arm, mode in ((PRIMARY, "smoke"), (CONTROL, "smoke"),
                          (NO_ROUTER, "smoke"), (PRIMARY, "benchmark")):
            try:
                records.append(_preflight_record(dataset, arm, mode))
            except _RECORD_ERRORS as error:
                issues.append({"dataset": dataset, "arm": arm, "mode": mode, "details": str(error)})
    try:
        source_id = _hash_json(_producer_sources())
    except _RECORD_ERRORS as error:
        issues.append({"reason": "SHARED_BASELINE_INTERFACE_UNAVAILABLE", "details": str(error)})
        source_id = None
    counts = {
        "stage1_scheme_2": sum(not row["import_shared"] for row in matrix["stage1"]),
        "stage1_shared_baseline": sum(row["import_shared"] for row in matrix["stage1"]),
        "stage2_scheme_2": len(matrix["stage2"]),
        "stage2_new_scheme_2": sum(not row["reuse_stage1"] for row in matrix["stage2"]),
    }
    estimates = {
        record["dataset"]: {
            "seconds_per_primary_proxy_trajectory": record["estimated_50_epoch_seconds"],
            "stage1_gpu_seconds": len(SEEDS) * 2 * record["estimated_50_epoch_seconds"],
            "stage2_new_gpu_seconds": sum(
                row["dataset"] == record["dataset"] and not row["reuse_stage1"] for row in matrix["stage2"]
            ) * record["estimated_50_epoch_seconds"],
        }
        for record in records if record["mode"] == "benchmark"
    }
    return {
        "stage": 0, "scheme": "scheme_2", "status": "BLOCKED_PREFLIGHT" if issues else "READY",
        "execution_status": "INCOMPLETE" if issues else "COMPLETE",
        "test_access_count": 0, "records": records, "issues": issues, "run_counts": counts,
        "shared_baseline_producer": str(_PRODUCER_ROOT / "common/runs"),
        "shared_baseline_producer_source_id": source_id,
        "queue_estimate": {
            "by_dataset": estimates,
            "stage1_gpu_seconds": sum(value["stage1_gpu_seconds"] for value in estimates.values()),
            "stage2_new_gpu_seconds": sum(value["stage2_new_gpu_seconds"] for value in estimates.values()),
        } if len(estimates) == len(routing["datasets"]) else None,
    }


def replay(stage, matrix, routing):
    """Return the routed receipt, paired rows and alerts for already written records."""
    first, issues = _panels(matrix["stage1"])
    stage1, comparisons, alerts = _receipt(1, routing, first, issues)
    if stage == 1:
        return stage1, comparisons, alerts
    if stage1["status"] != "ADVANCE":
        return {
            "stage": 2, "scheme": "scheme_2", "status": "INCOMPLETE", "execution_status": "INCOMPLETE",
            "qualification": "INCOMPLETE", "stage1_status": stage1["status"],
            "issues": [{"reason": "STAGE1_ADVANCE_REQUIRED", "details": stage1["issues"]}],
        }, comparisons, alerts

    second, issues = _panels(matrix["stage2"], first)
    for arm in BASELINES:
        second["movielens", arm] = {
            seed: replace(run, reused_stage1=True) for seed, run in first["movielens", arm].items()
        }
    archives, archive_status = _archive_panels(routing)
    stage2, rows, flags = _receipt(2, routing, {**second, **archives}, issues)
    stage2.update(
        stage1_status=stage1["status"],
        archive_status=archive_status,
        contextual_publication={
            "dataset": "movielens", "arm": "M3oE Online", "macro_auc": 0.756665,
            "decision_eligible": False,
        },
    )
    return stage2, [*comparisons, *rows], [*alerts, *flags]


def _write(path, emit):
    # Reports have their own declared root and fixed names outside the worker's run paths.
    _require(path.resolve() == path, f"Noncanonical report path {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                     prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            emit(stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _write_json(path, record):
    _write(path, lambda stream: json.dump(record, stream, indent=2, sort_keys=True, allow_nan=False))


_PAIR_COLUMNS = (
    "stage", "dataset", "split_protocol", "comparison", "left_arm", "right_arm", "valid_cell_count",
    "endpoint", "view", "metric", "traffic_definition", "left_mean", "right_mean", "mean_delta",
    "sample_sd", "ci95_low", "ci95_high", "wins",
    *(f"{name}_{seed}" for name in ("left", "right", "delta", "leave_one_out") for seed in SEEDS),
)
_ALERT_COLUMNS = (
    "stage", "dataset", "arm", "seed", "split_protocol", "trajectory_id", "reused_stage1",
    "scope", "epoch", "code", "expected", "unexpected_collapse", "details",
)


def _csv_pairs(rows):
    for row in rows:
        flat = {key: value for key, value in row.items() if not isinstance(value, dict)}
        for column, source in (
            ("left", "left_by_seed"), ("right", "right_by_seed"), ("delta", "deltas"), ("leave_one_out", "leave_one_out"),
        ):
            flat.update({f"{column}_{seed}": value for seed, value in row[source].items()})
        yield flat


def _write_csv(path, columns, rows):
    def emit(stream):
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    _write(path, emit)


def _load_routing():
    routing = _json(_TOURNAMENT_ROOT / "tournament_routing.json")
    _require(routing["seeds"] == list(SEEDS) and routing["datasets"] == list(DATA_HASHES)
             and routing["data_hashes"] == DATA_HASHES and routing["test_access_count_required"] == 0
             and routing["arms"] == {"primary": PRIMARY, "matched_control": CONTROL, "core_ablation": NO_ROUTER}
             and routing["paired_control"] == {PRIMARY: CONTROL}
             and routing["baseline_ids"]["stage1_same_protocol"] == {dataset: list(BASELINES) for dataset in DATA_HASHES},
             "Routing input identities differ from the registered scope")
    return routing


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", type=int, choices=(0, 1, 2), required=True)
    args = parser.parse_args(argv)

    try:
        matrix, routing = load_matrix(), _load_routing()
        if args.stage == 0:
            receipt = preflight(matrix, routing)
            _write_json(REPORT_ROOT / "stage_0_preflight.json", receipt)
        else:
            receipt, pairs, alerts = replay(args.stage, matrix, routing)
            name = {1: "stage_1_screening_summary.json", 2: "stage_2_confirmation_summary.json"}[args.stage]
            _write_csv(REPORT_ROOT / "paired_comparison.csv", _PAIR_COLUMNS, _csv_pairs(pairs))
            _write_csv(REPORT_ROOT / "diagnostic_alerts.csv", _ALERT_COLUMNS, alerts)
            if receipt["status"] == "STOPPED" or (args.stage == 2 and receipt["execution_status"] == "COMPLETE"):
                _write_csv(_TOURNAMENT_ROOT / "final_comparison.csv", _PAIR_COLUMNS, _csv_pairs(pairs))
                _write_json(REPORT_ROOT / "final_decision.json", receipt)
            _write_json(REPORT_ROOT / name, receipt)
    except _RECORD_ERRORS as error:
        parser.exit(1, f"Tournament replay failed: {error}\n")
    print(json.dumps({key: receipt[key] for key in (
        "stage", "status", "execution_status", "qualification",
    ) if key in receipt}, sort_keys=True))
    return int(receipt["execution_status"] != "COMPLETE")


if __name__ == "__main__":
    raise SystemExit(main())

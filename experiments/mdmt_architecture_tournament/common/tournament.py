"""Audit recorded Scheme 3 trajectories and replay the registered gates offline."""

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
from statistics import mean
import subprocess
import sys
import tempfile
from types import ModuleType

import numpy as np

from . import baseline_reuse
from .config import (
    BASELINES, BATCH_SIZE, CALIBRATION_BATCH, CONTROL, DATA_HASHES, DATA_MANIFEST, EPOCHS,
    HOLDOUT, METRIC_PROTOCOL, NO_BRIDGE, OFFICIAL, PAIR_K, PRIMARY, REPORT_ROOT, SEEDS,
    SELECTION_VIEW, SUITE_ROOT, resolve_config,
)
from .data_whitelist import load_dataset
from .paired_stats import compare, panel_mean
from .row_order import epoch_permutation, epoch_row_order_hash
from .selection import select_online
from .worker import _hash_json, _source_hashes

_TOURNAMENT_ROOT = SUITE_ROOT / "tournament"
_PRODUCER_ROOT = Path("/home_new/xzf/scheme1_20261212/experiments/mdmt_architecture_tournament")
_PRODUCER_COMMIT = "b0b766b686d85a167865068a7ed051439113cab5"
_IMPORT_ROOT = Path("/home_new/xzf/scheme2_20261212/experiments/mdmt_architecture_tournament")
_IMPORT_COMMIT = "f16c200bd29e6ef953a90f8b685e6606bce32b4d"
_ATTEMPT = re.compile(r"attempt([1-9][0-9]*)")
_CELLS = tuple(f"d{d}t{t}" for d in range(3) for t in range(2))
_ARMS = (PRIMARY, CONTROL, NO_BRIDGE)
_VIEWS = ("online", "ema")
_BOUNDS = {"auc": 1.0, "logloss": 100.0}
_METRICS = (
    *(f"{scope}_{metric}" for scope in (
        "macro", "traffic", "d0", "d1", "d2", "t0", "t1", "task0_pooled", "task1_pooled", *_CELLS,
    ) for metric in _BOUNDS),
    "pooled_task_mean_auc", "pooled_logloss",
)
_ENDPOINTS = ("selected", "e10", "e50")
_RAW_METRICS = tuple(f"raw_{scope}_auc" for scope in ("macro", "traffic", *_CELLS))
_CALIBRATION_EFFECTS = tuple(f"calibrated_minus_{key}" for key in _RAW_METRICS)
_DATA_KEYS = (
    "data_hash", "fit_row_id_hash", "eval_row_id_hash", "valid_cells", "supports",
)
_PAIR_KEYS = (
    "dataset", "split_protocol", "seed", "epochs", "batch_size", *_DATA_KEYS,
    "metric_protocol", "selection_view", "test_access_count",
)
_CONFIG_ID_EXCLUSIONS = {"stage", "output", "device", "attempt_reason"}
_RECORD_ERRORS = (OSError, ValueError, KeyError, TypeError, ArithmeticError, csv.Error,
                  subprocess.SubprocessError)
_TIMING_PHASES = ("train_seconds", "eval_seconds", "metric_seconds")
SESSION_MIB = 8192
MIB = 1024**2
_COUNT_SUFFIXES = ("anchors_y0", "anchors_y1", "fallback_steps", "sampled_y0", "sampled_y1",
                   "unique_y0", "unique_y1", "pairs", "pair_grad_entries")
_CELL_SUFFIXES = (*_COUNT_SUFFIXES, "coverage_y0", "coverage_y1", "margin_mean",
                  "pair_grad_norm_mean", "pair_grad_finite_fraction")
_TRAIN_DIAGNOSTICS = (
    "calibration_rows", "calibration_labels", "sampled_rows", "max_added_rows_per_step",
    "shared_grad_norm_mean", "calibration_backbone_grad_norm", "calibration_backbone_probe_count",
    "slope_min", "slope_max", "calibration_logit_change_mean", "bridge_d0", "bridge_d1", "bridge_d2",
)


@dataclass(frozen=True)
class Run:
    identity: dict
    epochs: tuple
    path: Path
    selected_epoch: int
    reused_stage1: bool = False
    artifact_hashes: dict | None = None
    import_source: Path | None = None
    import_binding_sha256: str | None = None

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
    arms = (PRIMARY, CONTROL, *BASELINES) if stage == 1 else (PRIMARY, CONTROL, NO_BRIDGE)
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


def _git(root, *args):
    return subprocess.check_output(["git", "-C", str(root.parents[1]), *args], timeout=10)


def _tracked(root, commit, path):
    name = path.relative_to(root.parents[1]).as_posix()
    payload = _git(root, "show", f"{commit}:{name}")
    _require(_read(path) == payload, f"Working file differs from {commit} at {path}")
    return payload


@cache
def _producer_sources():
    common = _PRODUCER_ROOT / "common"
    files = (
        "__init__.py", "atomic_io.py", "config.py", "data_whitelist.py", "ema.py", "metrics.py",
        "model_api.py", "row_order.py", "seed_streams.py", "selection.py", "worker.py",
        "baseline_worker.py", "examples/train.py",
    )
    hashes = {f"common/{name}": hashlib.sha256(
        _tracked(_PRODUCER_ROOT, _PRODUCER_COMMIT, common / name)
    ).hexdigest() for name in files}
    lock_path = common / "baseline_lock.json"
    payload = _tracked(_PRODUCER_ROOT, _PRODUCER_COMMIT, lock_path)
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
def _producer_resolver():
    # Run the producer's configuration in its own package namespace.
    modules = {}
    for name in ("seed_streams", "config"):
        path = _PRODUCER_ROOT / "common" / f"{name}.py"
        module = ModuleType(f"_scheme3_baseline_producer.{name}")
        module.__file__ = str(path)
        module.__package__ = "_scheme3_baseline_producer"
        exec(compile(_tracked(_PRODUCER_ROOT, _PRODUCER_COMMIT, path), str(path), "exec"), module.__dict__)
        modules[name] = module
    sys.modules[modules["seed_streams"].__name__] = modules["seed_streams"]
    return modules["config"].resolve_config


@cache
def _current_sources():
    return _source_hashes({"family": "scheme_3"}, None)


def _audit_manifest(path, row, manifest):
    imported = row["arm"] in BASELINES
    resolver = _producer_resolver() if imported else resolve_config
    inputs = {key: manifest[key] for key in inspect.signature(resolver).parameters if key in manifest}
    cfg = resolver(**inputs)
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
        _audit_scheme_manifest(manifest, bundle)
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


def _audit_scheme_manifest(manifest, bundle):
    dense = {"kuairand": 454914, "movielens": 341655}[manifest["dataset"]]
    vocab = 16 * sum(manifest["feature_schema"]["vocab_sizes"].values())
    _require(manifest["parameter_counts"] == {
        "dense": dense, "vocabulary": vocab, "total": dense + vocab,
    }, "Scheme 3 parameter counts differ")
    supports = bundle.fit.supports
    mass = [supports[f"d{d}t0"]["rows"] / len(bundle.fit.indices) for d in range(3)]
    counts = {cell: [value["rows"] - value["positives"], value["positives"]]
              for cell, value in supports.items()}
    _require(manifest["scheme_3_fit"] == {"domain_mass": mass, "class_counts": counts},
             "Scheme 3 fitting masses or class counts differ")
    scales = [(np.float32(1) if manifest["arm"] == NO_BRIDGE else np.float32(3) * np.float32(q)).item() for q in mass]
    _require(manifest["bridge_scales"] == scales, "Scheme 3 effective bridge scales differ")
    _require(manifest["rng"]["dropout_generator"] == "local_device"
             and manifest["rng"]["dropout_seed"] == manifest["dropout_seed"]
             and manifest["rng"]["init_seed"] == manifest["init_seed"],
             "Scheme 3 RNG audit differs")
    names = ("embedding_full", "shared_dense", "ranking_towers", "calibration_no_decay", "bias_norm_no_decay")
    groups = manifest["optimizer_groups"]
    _require([group["name"] for group in groups] == list(names) and all(
        group["weight_decay"] == (0 if name.endswith("_no_decay") else manifest["weight_decay"])
        for name, group in zip(names, groups, strict=True)
    ), "Scheme 3 optimizer groups or decay differ")
    age_weights = 16 if manifest["dataset"] == "movielens" else 0
    _require(sum(group["parameters"] for group in groups) == dense + vocab
             and groups[0]["parameters"] == vocab + age_weights and groups[3]["parameters"] == 11 * len(counts),
             "Scheme 3 optimizer group parameter counts differ")


def _valid_diagnostic(key, value):
    if key.endswith("_margin_mean") or "calibrated_minus_raw_" in key:
        return type(value) in (int, float) and math.isfinite(value)
    if key.endswith(("_coverage_y0", "_coverage_y1", "_pair_grad_finite_fraction", "_auc")):
        return _finite(value, 1)
    return _finite(value)


def _audit_raw(values, supports):
    _require(values.keys() == set(_RAW_METRICS), "Raw diagnostic columns differ")
    for cell in _CELLS:
        score = values[f"raw_{cell}_auc"]
        _require(_finite(score, 1) if cell in supports else score is None, f"Invalid raw AUC for {cell}")
    macro = mean(values[f"raw_{cell}_auc"] for cell in supports)
    traffic = sum(values[f"raw_{cell}_auc"] * support["rows"] for cell, support in supports.items())
    traffic /= sum(support["rows"] for support in supports.values())
    _require(all(math.isclose(values[name], expected, rel_tol=0, abs_tol=1e-12) for name, expected in (
        ("raw_macro_auc", macro), ("raw_traffic_auc", traffic),
    )), "Raw AUC aggregation differs")


def _audit_scheme_training(record, manifest, *, bounded=False):
    train = record["train"]
    epoch = record.get("epoch", 1)
    stats = record["diagnostics"]["training"]
    fit = manifest["scheme_3_fit"]["class_counts"]
    updates, tail = train["updates"], train["tail_rows"]
    rows = (updates - 1) * CALIBRATION_BATCH + min(tail, CALIBRATION_BATCH)
    _require(all(train[key] == updates for key in (
        "ranking_forwards", "calibration_forwards", "objective_step_count",
    )) and train["objective_reduction"] == "optimizer_step_mean_with_calibration_eligible_label_mean",
             f"Epoch {epoch} objective reduction or forward counts differ")
    _require(stats.keys() == {*_TRAIN_DIAGNOSTICS, *(f"{cell}_{suffix}" for cell in _CELLS
                                                    for suffix in _CELL_SUFFIXES)},
             f"Epoch {epoch} Scheme 3 training diagnostics differ")
    for name, value in stats.items():
        masked = any(name.startswith(f"{cell}_") for cell in set(_CELLS) - fit.keys())
        _require(value is None if masked else _valid_diagnostic(name, value),
                 f"Epoch {epoch} has invalid {name}")
    expected_labels = (2 * rows,) if manifest["dataset"] == "kuairand" else range(rows, 2 * rows + 1)
    _require(stats["calibration_rows"] == rows and stats["calibration_labels"] in expected_labels
             and stats["calibration_labels"] == train["objective_calibration_label_count"],
             f"Epoch {epoch} calibration denominators differ")
    _require(stats["calibration_backbone_probe_count"] == 1 and stats["slope_min"] <= stats["slope_max"]
             and [stats[f"bridge_d{d}"] for d in range(3)] == manifest["bridge_scales"],
             f"Epoch {epoch} calibration probe, bridge scales or slope range differs")
    sampled_rows = anchors = 0
    for cell, class_counts in fit.items():
        cell_stats = {suffix: stats[f"{cell}_{suffix}"] for suffix in _CELL_SUFFIXES}
        _require(all(int(cell_stats[key]) == cell_stats[key] for key in _COUNT_SUFFIXES),
                 f"Epoch {epoch} {cell} has noninteger counts")
        cell_anchors = cell_stats["anchors_y0"] + cell_stats["anchors_y1"]
        cell_added = cell_stats["sampled_y0"] + cell_stats["sampled_y1"]
        fallback = cell_stats["fallback_steps"]
        for label, support in enumerate(class_counts):
            occurrence = cell_stats[f"sampled_y{label}"]
            unique = cell_stats[f"unique_y{label}"]
            _require((bounded or cell_stats[f"anchors_y{label}"] == support)
                     and occurrence % PAIR_K == 0 and PAIR_K * fallback <= occurrence <= PAIR_K * updates
                     and unique <= min(occurrence, support) and (unique > 0) == (occurrence > 0)
                     and math.isclose(cell_stats[f"coverage_y{label}"], unique / support, rel_tol=0, abs_tol=1e-12),
                     f"Epoch {epoch} {cell} y{label} sampling or coverage differs")
        _require(fallback <= updates
                 and cell_stats["pairs"] == PAIR_K * cell_anchors + PAIR_K**2 * fallback
                 and cell_stats["pair_grad_entries"] == cell_anchors + cell_added
                 and cell_stats["pair_grad_finite_fraction"] == 1,
                 f"Epoch {epoch} {cell} pair denominators or finite gradient counts differ")
        anchors += cell_anchors
        sampled_rows += cell_added
    peak = stats["max_added_rows_per_step"]
    _require(anchors == train["valid_labels"] and sampled_rows == stats["sampled_rows"]
             and int(peak) == peak and peak % PAIR_K == 0
             and peak <= min(sampled_rows, 2 * PAIR_K * len(fit)) and sampled_rows <= peak * updates,
             f"Epoch {epoch} natural and added row accounting differs")


def _diagnostic_scalars(diagnostics, prefix=""):
    scalars = {}
    for key, value in diagnostics.items():
        name = prefix + key
        if isinstance(value, dict):
            scalars.update(_diagnostic_scalars(value, "sum_" if name == "sums" else name + "_"))
        else:
            scalars[name] = value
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
        "scheme_3": {"loss", "rank_loss", "calibration_bce"},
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
        if manifest["family"] == "scheme_3":
            _audit_scheme_training(record, manifest)
            for view in _VIEWS:
                _audit_raw(record["diagnostics"]["validation"][view], manifest["supports"]["evaluation"])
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
    owner = "common" if row["import_shared"] else "scheme_3"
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


@cache
def _import_bindings():
    relative = (_IMPORT_ROOT / "common/runs").relative_to(_IMPORT_ROOT.parents[1]).as_posix()
    files = _git(_IMPORT_ROOT, "ls-tree", "-r", "--full-tree", "--name-only", "-z",
                 _IMPORT_COMMIT, "--", relative)
    return tuple(_IMPORT_ROOT.parents[1] / name for name in files.decode().split("\0")
                 if name.endswith("/_IMPORT.json"))


def _audit_baseline(row):
    parent = _row_parent(row, _IMPORT_ROOT)
    bindings = [path for path in _import_bindings() if path.parent.parent == parent]
    _require(len(bindings) == 1, f"{parent}: expected one audited import at {_IMPORT_COMMIT}")
    binding_path, = bindings
    payload = _tracked(_IMPORT_ROOT, _IMPORT_COMMIT, binding_path)
    binding = json.loads(payload)
    producer_path = Path(binding["source_path"])
    run, payloads = _audit_attempt(producer_path, row)
    _require(run.artifact_hashes == binding["artifact_hashes"] and
             run.identity["trajectory_id"] == binding["trajectory_id"],
             f"Producer identity differs from {binding_path}")
    pinned_path = binding_path.parent
    _require(all(_read(pinned_path / name) == content for name, content in payloads.items()),
             f"Pinned baseline bytes differ from producer at {pinned_path}")
    return replace(run, path=pinned_path, import_source=producer_path,
                   import_binding_sha256=hashlib.sha256(payload).hexdigest())


def audit_row(row):
    """Audit a physical Scheme 3 record or its registered shared baseline."""
    _require(row in _matrix_rows(row["stage"]) and not row["reuse_stage1"], "Unregistered physical matrix row")
    try:
        if row["import_shared"]:
            return _audit_baseline(row)
        run, _ = _audit_attempt(_latest_formal(row, SUITE_ROOT), row)
        return run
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


def _stage1_advance():
    path = REPORT_ROOT / "stage_1_screening_summary.json"
    _require(path.is_file(), "Stage 2 requires the recorded Stage 1 ADVANCE receipt")
    receipt = _json(path)
    identity = tuple(receipt.get(key) for key in ("status", "execution_status", "scheme", "stage"))
    _require(identity == ("ADVANCE", "COMPLETE", "scheme_3", 1),
             "Stage 2 requires the Scheme 3 Stage 1 ADVANCE receipt")
    return path, receipt


def _match_stage1_runs(recorded, current):
    fields = ("path", "trajectory_id", "artifact_hashes")
    indexed = {entry["path"]: entry for entry in recorded["runs"]}
    for entry in current["runs"]:
        prior = indexed.get(entry["path"], {})
        _require(all(entry[key] == prior.get(key) for key in fields),
                 f"Carry-forward differs from the Stage 1 ADVANCE receipt at {entry['path']}")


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
        if a.identity["arm"] in (PRIMARY, CONTROL, NO_BRIDGE) and b.identity["arm"] in (PRIMARY, CONTROL, NO_BRIDGE):
            _require(all(a.identity[key] == b.identity[key] for key in ("source_id", "init_seed", "dropout_seed")),
                     f"Seed {seed} scheme source or RNG seeds differ")


def _rank_readouts(record, view):
    raw = record.get("diagnostics", {}).get("validation", {}).get(view, {})
    return {
        **raw,
        **{f"calibrated_minus_{key}": None if value is None else record[view][key.removeprefix("raw_")] - value
           for key, value in raw.items()},
    }


def _values(panel, endpoint="selected", view="online", metric="macro_auc"):
    values = {}
    for seed, run in panel.items():
        entry = run.endpoint(endpoint)
        source = entry[view] if metric in _METRICS else _rank_readouts(run.epochs[entry["epoch"] - 1], view)
        values[seed] = source[metric]
    return values


def _best_anchor(panels, dataset, candidates):
    eligible = [arm for arm in candidates if panels.get((dataset, arm), {}).keys() == set(SEEDS)]
    return min(eligible, default=None, key=lambda arm: (-panel_mean(_values(panels[dataset, arm])), arm))


def _comparison(stage, dataset, purpose, panels, anchor):
    primary = panels.get((dataset, PRIMARY), {})
    reference = panels.get((dataset, anchor), {})
    result = {"dataset": dataset, "comparison": purpose, "left_arm": PRIMARY, "right_arm": anchor}
    if anchor is None:
        return dict(result, status="INCOMPLETE", reason="REFERENCE_UNAVAILABLE"), []
    try:
        _pairable(primary, reference)
    except ValueError as error:
        return dict(result, status="INCOMPLETE", reason="INVALID_PAIRING", details=str(error)), []
    identity = primary[SEEDS[0]].identity
    cells = identity["valid_cells"]
    support = identity["supports"]["evaluation"]
    base = dict(result, stage=stage, split_protocol=identity["split_protocol"], valid_cell_count=len(cells))
    paired_metrics = _METRICS if anchor not in _ARMS else (*_METRICS, *_RAW_METRICS, *_CALIBRATION_EFFECTS)
    rows = []
    for endpoint in _ENDPOINTS:
        for view in _VIEWS:
            for metric in paired_metrics:
                official_metric = metric.removeprefix("calibrated_minus_").removeprefix("raw_")
                scope = official_metric.rsplit("_", 1)[0]
                if scope in set(_CELLS) - set(cells):
                    continue
                rows.append({
                    **base, "endpoint": endpoint, "view": view, "metric": metric,
                    "traffic_definition": f"{len(cells)}-cell natural support weighting" if scope == "traffic" else "",
                    "fit_cell_rows": identity["supports"]["fit"][scope]["rows"] if scope in cells else None,
                    "evaluation_cell_rows": support[scope]["rows"] if scope in cells else None,
                    **compare(_values(primary, endpoint, view, metric), _values(reference, endpoint, view, metric)),
                })
    selected = {row["metric"]: row["mean_delta"] for row in rows if row["endpoint"] == "selected" and row["view"] == "online"}
    return dict(result, status="COMPLETE", cells=cells, evaluation_supports=support,
                selected_online_mean_deltas=selected), rows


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
        (not gates["require_positive_vs_matched_control"] or controls["macro_auc"] > 0),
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
            **({"import_source": str(run.import_source), "producer_commit": _PRODUCER_COMMIT,
                "pinned_audit_path": str(run.path), "pinned_audit_commit": _IMPORT_COMMIT,
                "import_binding_sha256": run.import_binding_sha256} if run.import_source else {}),
            "artifact_hashes": run.artifact_hashes,
            "endpoints": {
                endpoint: {
                    **run.endpoint(endpoint),
                    **({"raw_auc_diagnostics": {
                        view: _rank_readouts(run.epochs[run.endpoint(endpoint)["epoch"] - 1], view)
                        for view in _VIEWS
                    }} if identity["arm"] in _ARMS else {}),
                } for endpoint in _ENDPOINTS
            },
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


def _aggregate_diagnostics(stage, panels, thresholds):
    aggregate, alerts, collapse_checks = [], [], []
    for (dataset, arm), panel in panels.items():
        if arm not in _ARMS or panel.keys() != set(SEEDS):
            continue
        cells = panel[SEEDS[0]].identity["valid_cells"]
        summary = {"dataset": dataset, "arm": arm, "epochs": [], "collapse_checks": []}
        aggregate.append(summary)
        training = {*_TRAIN_DIAGNOSTICS, *(f"{cell}_{suffix}" for cell in _CELLS for suffix in _CELL_SUFFIXES)}
        required = {f"training_{key}" for key in training}
        required.update(f"validation_{view}_{key}" for view in _VIEWS
                        for key in (*_RAW_METRICS, *_CALIBRATION_EFFECTS))
        for epoch in range(EPOCHS):
            sources = {}
            for seed in SEEDS:
                record = panel[seed].epochs[epoch]
                sources[seed] = {
                    **_diagnostic_scalars(record["diagnostics"]),
                    **{f"validation_{view}_{key}": value
                       for view in _VIEWS for key, value in _rank_readouts(record, view).items()},
                    **{f"train_{key}": value for key, value in record["train"].items() if key != "objectives"},
                    **{f"train_{key}": value for key, value in record["train"]["objectives"].items()},
                }
            keys = required.union(*(entry.keys() for entry in sources.values()))
            row = {"epoch": epoch + 1}
            summary["epochs"].append(row)
            for key in sorted(keys):
                values = {seed: entry.get(key) for seed, entry in sources.items()}
                row[key] = float(panel_mean(values)) if all(
                    _valid_diagnostic(key, value) for value in values.values()
                ) else None

        def flag(epoch, code, *, collapse=False, details=None):
            alerts.append({
                "stage": stage, "dataset": dataset, "arm": arm, "scope": "five_seed_mean",
                "epoch": epoch, "code": code, "expected": False,
                "unexpected_collapse": collapse, "details": details,
            })

        def check(metric, predicate, consecutive=1, *, start=1):
            key = f"training_{metric}"
            applicable = summary["epochs"][start - 1:]
            missing = [row["epoch"] for row in applicable if row[key] is None]
            entry = {"metric": key, "missing_epochs": missing}
            summary["collapse_checks"].append(entry)
            if missing:
                entry["status"] = "INCOMPLETE"
                flag(missing[0], key, details=f"INCOMPLETE epochs {missing}: missing or invalid scalar")
                collapse_checks.append(None)
                return
            streak = 0
            collapsed = False
            for row in applicable:
                streak = streak + 1 if predicate(row[key]) else 0
                if streak == consecutive:
                    flag(row["epoch"], key, collapse=True)
                    collapsed = True
            entry["status"] = "COLLAPSE" if collapsed else "OK"
            collapse_checks.append(not collapsed)

        for cell in cells:
            for label in range(2):
                check(f"{cell}_sampled_y{label}", lambda value: value == 0)
                check(f"{cell}_coverage_y{label}", lambda value: value < thresholds["coverage_min"])
            check(f"{cell}_pair_grad_norm_mean", lambda value: value < thresholds["pair_grad_norm_min"],
                  thresholds["pair_grad_consecutive_epochs"])
            check(f"{cell}_margin_mean", lambda value: abs(value) < thresholds["absolute_margin_min"],
                  start=thresholds["margin_start_epoch"])
        check("shared_grad_norm_mean", lambda value: value < thresholds["shared_grad_norm_min"])
        check("slope_min", lambda value: value < thresholds["slope_min"])
        check("calibration_backbone_grad_norm",
              (lambda value: value <= 0) if arm == CONTROL else (lambda value: value != 0))

    return aggregate, alerts, None if None in collapse_checks else all(collapse_checks)


def _smallest_kr_cells(protocol):
    fit = _bundle("kuairand", protocol).fit.supports
    cells = sorted(fit, key=lambda cell: (fit[cell]["rows"], 3 * int(cell[3]) + int(cell[1])))
    return {cell: fit[cell]["rows"] for cell in cells[:2]}


def _receipt(stage, routing, panels, issues):
    summary = {
        "stage": stage, "scheme": "scheme_3", "seeds": routing["seeds"],
        "test_access_count": 0, "issues": issues, "datasets": {},
        "runs": _summarize_runs(panels),
    }
    comparisons, checked = [], []
    for dataset in routing["datasets"]:
        dataset_summary = {"comparisons": {}}
        if dataset == "kuairand":
            protocol = HOLDOUT if stage == 1 else OFFICIAL
            smallest = _smallest_kr_cells(protocol)
            dataset_summary["smallest_kr_fitting_cells"] = [
                {"cell": cell, "fit_rows": rows} for cell, rows in smallest.items()
            ]

        def record(purpose, arm):
            receipt, rows = _comparison(stage, dataset, purpose, panels, arm)
            comparisons.extend(rows)
            dataset_summary["comparisons"][purpose] = receipt
            return receipt

        control = record("matched_control", routing["paired_control"][PRIMARY])
        same = record("same_protocol_baseline", _best_anchor(
            panels, dataset, routing["baseline_ids"][f"stage{stage}_same_protocol"][dataset],
        ))
        if dataset == "kuairand":
            deltas = same.get("selected_online_mean_deltas", {})
            for cell in dataset_summary["smallest_kr_fitting_cells"]:
                cell["selected_online_primary_minus_same_protocol_auc"] = deltas.get(f"{cell['cell']}_auc")
        if stage == 1:
            checks = _stage1_checks(control, same, routing["stage1_gates"])
        else:
            published = record("published_baseline", _best_anchor(
                panels, dataset, routing["baseline_ids"]["stage2_published"][dataset],
            ))
            if not routing["baseline_ids"]["stage2_published"][dataset]:
                published["reason"] = "NO_VERIFIED_COMPATIBLE_PUBLISHED_PANEL"
            ablation = record("no_shared_gradient_bridge", NO_BRIDGE)
            if ablation["status"] == "INCOMPLETE":
                issues.append({"dataset": dataset, "reason": "INVALID_ABLATION_PAIRING", "details": ablation})
            checks = _stage2_checks(control, same, published, routing["stage2_gates"])
        dataset_summary["checks"] = checks
        summary["datasets"][dataset] = dataset_summary
        checked.extend(checks.values())

    aggregate, aggregate_alerts, no_collapse = _aggregate_diagnostics(stage, panels, routing["diagnostic_thresholds"])
    summary["aggregate_diagnostics"] = aggregate
    summary["diagnostic_status"] = "INCOMPLETE" if no_collapse is None else ("PASS" if no_collapse else "COLLAPSE")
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
        summary["stage2_execution_status"] = "NOT_LAUNCHED"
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


def full_peak_mib(memory):
    # Account for allocator growth between NVML samples.
    extra = max(0, memory["peak_cuda_reserved_bytes"] - memory["current_cuda_reserved_bytes"])
    return math.ceil((memory["nvml_process_bytes"] + extra) / MIB)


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
        _require(manifest["stage"] == 0 and manifest["smoke"] == (mode == "smoke"),
                 "Preflight manifest mode differs")
        record = _json(path / "preflight.json")
        steps = 200 if mode == "benchmark" else 1
        expected = {
            "mode": mode, "steps": steps, "rows": steps * BATCH_SIZE,
            "validation_rows": 2 * (manifest["eval_rows"] if mode == "benchmark" else BATCH_SIZE),
            "test_access_count": 0,
            **{key: manifest[key] for key in ("dataset", "arm", "seed", "split_protocol", "device")},
        }
        _require(all(record[key] == value for key, value in expected.items()),
                 "Preflight budget or identity differs")
        train = record["train"]
        _require(train["rows"] == record["rows"] and train["tail_rows"] == BATCH_SIZE
                 and all(train[key] == steps for key in ("updates", "forwards", "backwards", "ema_updates"))
                 and train["objectives"].keys() == {"loss", "rank_loss", "calibration_bce"}
                 and all(_finite(value) for value in train["objectives"].values()),
                 "Preflight optimization budget or objective differs")
        _audit_scheme_training(record, manifest, bounded=True)
        if mode == "benchmark":
            supports = manifest["supports"]["evaluation"]
            for view in _VIEWS:
                _audit_metrics(record[view], supports)
                _audit_raw(record["diagnostics"]["validation"][view], supports)
        positive = (
            "train_seconds", "train_rows_per_second", "validation_seconds",
            "validation_rows_per_second", "peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes",
            "nvml_process_bytes", "wall_seconds", "first_update_startup_seconds",
        )
        nonnegative = ("metric_seconds", "setup_seconds", "logging_seconds", "warmup_seconds",
                       "current_cuda_reserved_bytes")
        _require(all(_finite(record[name]) and record[name] > 0 for name in positive)
                 and all(_finite(record[name]) for name in nonnegative),
                 "Preflight timing or memory measurement is absent")
        for label, rows in (("train", "rows"), ("validation", "validation_rows")):
            _require(math.isclose(record[f"{label}_rows_per_second"], record[rows] / record[f"{label}_seconds"],
                                  rel_tol=1e-12), "Preflight throughput differs")
        record.update(path=str(path), source_id=manifest["source_id"], config_id=manifest["config_id"],
                      full_process_peak_mib=full_peak_mib(record))
        if mode == "benchmark":
            record["estimated_50_epoch_seconds"] = EPOCHS * (
                manifest["fit_rows"] / record["train_rows_per_second"] + record["validation_seconds"]
                + record["metric_seconds"]
            ) + record["setup_seconds"] + record["logging_seconds"]
        return record
    raise ValueError(f"No CUDA {mode} receipt for {dataset} {arm}")


def _cpu_preflight_source_id():
    files = [SUITE_ROOT / name for name in (
        "common/baseline_lock.json", "scheme_3/config.yaml",
        "tournament/run_matrix.json", "tournament/tournament_routing.json",
    )]
    for package in ("common", "scheme_3"):
        root = SUITE_ROOT / package
        files.extend(root.glob("*.py"))
        files.extend((root / "examples").glob("*.py"))
        files.extend((root / "tests").rglob("*.py"))
    return _hash_json({str(path.relative_to(SUITE_ROOT)): _evidence_sha256(path) for path in files})


def _evidence_sha256(path):
    return hashlib.sha256(_read(path)).hexdigest()


def _audit_cpu_preflight(current_dispatch):
    if current_dispatch is None:
        # An unfinished attempt supersedes any earlier pass.
        attempts = (REPORT_ROOT / "dispatch").glob("stage0-*")
        directory = max(attempts, key=lambda path: path.stat().st_mtime_ns, default=None)
        _require(directory is not None, "Stage 0 dispatch is missing")
        receipt = _json(directory / "dispatch.json")
    else:
        directory, receipt = current_dispatch
    _require(isinstance(receipt, dict) and receipt.get("stage") == 0 and receipt.get("status") == "COMPLETE",
             f"Stage 0 dispatch is incomplete. See {directory}")
    cpu = receipt.get("cpu_pytest", {})
    _require(isinstance(cpu, dict) and cpu.get("status") == "PASS",
             f"Stage 0 CPU suite has no passing result. See {directory}")
    _require(cpu.get("source_id") == _cpu_preflight_source_id(),
             f"Stage 0 CPU suite source differs from the current code and tests. See {directory}")
    log = directory / "cpu-pytest.log"
    _require(cpu.get("log_sha256") == _evidence_sha256(log), f"Stage 0 CPU log differs. See {log}")
    return {**cpu, "dispatch": str(directory / "dispatch.json"), "log": str(log)}


def preflight(matrix, routing, *, current_dispatch=None):
    """Audit Stage 0 records and the shared-baseline contract before formal dispatch."""
    issues, records = [], []
    for dataset in routing["datasets"]:
        for arm, mode in ((PRIMARY, "smoke"), (CONTROL, "smoke"),
                          (NO_BRIDGE, "smoke"), (PRIMARY, "benchmark")):
            try:
                record = _preflight_record(dataset, arm, mode)
                records.append(record)
                _require(record["full_process_peak_mib"] <= SESSION_MIB,
                         f"{record['path']} measured above the {SESSION_MIB} MiB session cap")
            except _RECORD_ERRORS as error:
                issues.append({"dataset": dataset, "arm": arm, "mode": mode, "details": str(error)})
    baselines = []
    for row in matrix["stage1"]:
        if row["import_shared"]:
            try:
                run = audit_row(row)
                baselines.append({
                    **row, "trajectory_id": run.identity["trajectory_id"], "source_id": run.identity["source_id"],
                    "pinned_audit_path": str(run.path), "pinned_audit_commit": _IMPORT_COMMIT,
                    "producer_path": str(run.import_source), "producer_commit": _PRODUCER_COMMIT,
                    "import_binding_sha256": run.import_binding_sha256, "artifact_hashes": run.artifact_hashes,
                })
            except ValueError as error:
                issues.append({**row, "reason": "SHARED_BASELINE_UNAVAILABLE", "details": str(error)})
    counts = {
        "stage1_scheme_3": sum(not row["import_shared"] for row in matrix["stage1"]),
        "stage1_shared_baseline": sum(row["import_shared"] for row in matrix["stage1"]),
        "stage2_scheme_3": len(matrix["stage2"]),
        "stage2_new_scheme_3": sum(not row["reuse_stage1"] for row in matrix["stage2"]),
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
    stage1_seconds = sum(value["stage1_gpu_seconds"] for value in estimates.values())
    cpu = None
    try:
        cpu = _audit_cpu_preflight(current_dispatch)
    except _RECORD_ERRORS as error:
        issues.append({"mode": "cpu", "details": str(error)})
    return {
        "stage": 0, "scheme": "scheme_3", "status": "BLOCKED_PREFLIGHT" if issues else "READY",
        "execution_status": "INCOMPLETE" if issues else "COMPLETE",
        "test_access_count": 0, "cpu_pytest": cpu, "records": records, "issues": issues, "run_counts": counts,
        "shared_baselines": baselines,
        "queue_estimate": {
            "by_dataset": estimates,
            "stage1_gpu_seconds": stage1_seconds,
            "balanced_two_gpu_wall_seconds": stage1_seconds / 2,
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
            "stage": 2, "scheme": "scheme_3", "status": "INCOMPLETE", "execution_status": "INCOMPLETE",
            "qualification": "INCOMPLETE", "stage1_status": stage1["status"],
            "issues": [{"reason": "STAGE1_ADVANCE_REQUIRED", "details": stage1["issues"]}],
        }, comparisons, alerts

    stage1_path, registered = _stage1_advance()
    _match_stage1_runs(registered, stage1)
    second, issues = _panels(matrix["stage2"], first)
    for arm in BASELINES:
        second["movielens", arm] = {
            seed: replace(run, reused_stage1=True) for seed, run in first["movielens", arm].items()
        }
    archives, archive_status = _archive_panels(routing)
    stage2, rows, flags = _receipt(2, routing, {**second, **archives}, issues)
    stage2.update(
        stage1_status=stage1["status"],
        stage1_receipt=str(stage1_path),
        stage1_receipt_sha256=hashlib.sha256(_read(stage1_path)).hexdigest(),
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
    "endpoint", "view", "metric", "traffic_definition", "fit_cell_rows", "evaluation_cell_rows",
    "left_mean", "right_mean", "mean_delta",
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
             and routing["arms"] == {"primary": PRIMARY, "matched_control": CONTROL, "core_ablation": NO_BRIDGE}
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

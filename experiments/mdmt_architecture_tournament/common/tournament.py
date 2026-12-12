"""Audit recorded Scheme 1 trajectories and replay the registered gates offline."""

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
import tempfile

from . import baseline_reuse
from .config import (
    BASELINES, BATCH_SIZE, CONTROL, DATA_HASHES, DATA_MANIFEST, EPOCHS, FAMILIES,
    HOLDOUT, METRIC_PROTOCOL, NO_CONDITION, OFFICIAL, PRIMARY, REPORT_ROOT, SEEDS,
    SELECTION_VIEW, SUITE_ROOT, resolve_config,
)
from .data_whitelist import load_dataset
from .paired_stats import compare, panel_mean
from .row_order import epoch_permutation, epoch_row_order_hash
from .selection import select_online
from .worker import _diagnostics, _hash_json, _source_hashes

_TOURNAMENT_ROOT = SUITE_ROOT / "tournament"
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


@dataclass(frozen=True)
class Run:
    identity: dict
    epochs: tuple
    path: Path
    selected_epoch: int
    reused_stage1: bool = False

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
    arms = (PRIMARY, CONTROL, *BASELINES) if stage == 1 else (PRIMARY, CONTROL, NO_CONDITION)
    return [
        {
            "dataset": dataset, "arm": arm, "seed": seed, "stage": stage,
            "split_protocol": HOLDOUT if stage == 1 and dataset == "kuairand" else OFFICIAL,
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
def _current_sources(family):
    if family == "scheme_1":
        return _source_hashes({"family": family}, None)
    from . import baseline_worker

    return _source_hashes({"family": family}, baseline_worker)


def _audit_manifest(path, row, manifest):
    cfg = resolve_config(**{key: manifest[key] for key in inspect.signature(resolve_config).parameters})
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
    sources = _current_sources(cfg["family"])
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


def _audit_epochs(path, manifest):
    epoch_files = [f"epoch_{epoch:03d}.json" for epoch in range(1, EPOCHS + 1)]
    _require({item.name for item in path.glob("epoch_*.json")} == set(epoch_files),
             f"Expected the exact {EPOCHS}-file epoch set")
    orders = _order_hashes(manifest["dataset"], manifest["split_protocol"], manifest["seed"])
    fit_rows = manifest["fit_rows"]
    fit_labels = sum(support["rows"] for support in manifest["supports"]["fit"].values())
    updates = (fit_rows + BATCH_SIZE - 1) // BATCH_SIZE
    counts = {
        "rows": fit_rows, "valid_labels": fit_labels, "tail_rows": fit_rows % BATCH_SIZE or BATCH_SIZE,
        "updates": updates, "forwards": updates, "backwards": updates, "ema_updates": updates,
    }
    objective_keys = {
        "scheme_1": {"loss", "main", "aux"},
        "m3_wd": {"loss", "predictive"},
        "hypergate_wd": {"loss", "predictive", "domain_aux", "task_aux"},
    }[manifest["family"]]
    records, streak = [], {}
    for epoch, (name, order) in enumerate(zip(epoch_files, orders, strict=True), 1):
        record = _json(path / name)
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
        timing, memory = record["timing"], record["memory"]
        _require(isinstance(timing, dict) and isinstance(memory, dict)
                 and timing.keys() >= {"eval_rows", "train_seconds", "eval_seconds", "metric_seconds", "wall_seconds"}
                 and timing["eval_rows"] == 2 * manifest["eval_rows"]
                 and all(_finite(value) for value in timing.values())
                 and memory.keys() >= {"peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes",
                                       "current_cuda_reserved_bytes", "nvml_process_bytes"}
                 and all(type(value) is int and value > 0 for value in memory.values()),
                 f"Epoch {epoch} has invalid runtime scalars")
        sums = record["diagnostics"].get("sums", {})
        _require(bool(sums) == (manifest["family"] == "scheme_1") and all(_finite(v) for v in sums.values()),
                 f"Epoch {epoch} diagnostic sums differ")
        if sums:
            _require(sums["stream_rows"] == fit_rows and sums["gate_entropy_count"] == fit_labels,
                     f"Epoch {epoch} diagnostic denominators differ")
        diagnostics, alerts, collapse = _diagnostics(sums, epoch, manifest["arm"], train["clip_fraction"], streak)
        _require(record["diagnostics"] == diagnostics and record["alerts"] == alerts
                 and record["unexpected_collapse"] is collapse,
                 f"Epoch {epoch} diagnostics differ from replay")
        records.append(record)
    return tuple(records)


def _diagnostics_matches(csv_payload, records):
    def expected_rows():
        for record in records:
            epoch = str(record["epoch"])
            diagnostics = record["diagnostics"]
            for name, value in diagnostics.items():
                if name != "sums":
                    yield epoch, name, str(value), "", ""
            for name, value in diagnostics.get("sums", {}).items():
                yield epoch, f"sum_{name}", str(value), "", ""
            for alert in record["alerts"]:
                yield epoch, "", "", alert["code"], str(alert["expected"])

    # The worker sorts JSON object keys on disk. CSV keeps the insertion order.
    reader = csv.reader(io.StringIO(csv_payload.decode("utf-8"), newline=""))
    _require(next(reader, None) == ["epoch", "scalar", "value", "alert", "expected"],
             "Diagnostic CSV columns differ")
    _require(sorted(map(tuple, reader)) == sorted(expected_rows()), "Diagnostic CSV differs from epoch records")


def _row_parent(row):
    owner = "common" if row["arm"] in BASELINES else "scheme_1"
    return SUITE_ROOT / owner / "runs" / row["split_protocol"] / row["dataset"] / row["arm"] / f"s{row['seed']}"


def audit_attempt(path, row):
    path = Path(path)
    _require(row in _matrix_rows(row["stage"]) and path.parent == _row_parent(row)
             and _ATTEMPT.fullmatch(path.name), f"Unregistered attempt path {path}")
    try:
        receipt = _json(path / "_SUCCESS.json")
        manifest = _json(path / "run_manifest.json")
        stage = manifest["stage"]
        reused = bool(row["reuse_stage1"] and stage == 1)
        _require(stage == row["stage"] or reused, "Physical attempt stage does not match its matrix row")
        _audit_manifest(path, row, manifest)
        _require(all(receipt[key] == manifest[key] for key in (
            "epochs", "source_id", "config_id", "trajectory_id", "test_access_count",
        )), "Success and manifest identities differ")
        payload = _read(path / "validation_epochs.csv")
        _require(receipt["validation_epochs_csv_sha256"] == hashlib.sha256(payload).hexdigest(),
                 "Success receipt validation digest differs")
        records = _audit_epochs(path, manifest)
        _validation_matches(payload, records)
        _diagnostics_matches(_read(path / "diagnostic_scalars.csv"), records)
        run = Run(manifest, records, path, select_online(records), reused)
        _require(receipt["selected_epoch"] == run.selected_epoch
                 and all(receipt[endpoint] == run.endpoint(endpoint) for endpoint in _ENDPOINTS),
                 "Success receipt endpoints differ from exact online replay")
        return run
    except _RECORD_ERRORS as error:
        raise ValueError(f"{path}: {error}") from error


def audit_row(row):
    """Audit the latest registered physical attempt that can supply this row."""
    _require(row in _matrix_rows(row["stage"]), "Unregistered matrix row")
    parent = _row_parent(row)
    try:
        _require(parent.resolve() == parent, f"Noncanonical attempt parent {parent}")
        attempts = []
        if parent.is_dir():
            for path in parent.iterdir():
                match = _ATTEMPT.fullmatch(path.name)
                if match:
                    attempts.append((int(match[1]), path))
        for _, path in sorted(attempts, reverse=True):
            _require(path.resolve() == path and path.is_dir(), f"Invalid attempt path {path}")
            manifest_path = path / "run_manifest.json"
            if not manifest_path.exists():
                if all(entry.name in ("stage0_bench", "stage0_smoke") for entry in path.iterdir()):
                    continue
                raise ValueError(f"{path}: attempt has no run manifest")
            stage = _json(manifest_path)["stage"]
            _require(stage in (1, 2), f"{path}: invalid physical attempt stage")
            if stage == row["stage"] or (row["reuse_stage1"] and stage == 1):
                return audit_attempt(path, row)
    except _RECORD_ERRORS as error:
        raise ValueError(str(error)) from error
    raise ValueError(f"{parent}: no formal attempt supplies Stage {row['stage']}")


def _panels(rows):
    panels, issues = {}, []
    for row in rows:
        try:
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
        if a.identity["arm"] in (PRIMARY, CONTROL, NO_CONDITION) and b.identity["arm"] in (PRIMARY, CONTROL, NO_CONDITION):
            _require(all(a.identity[key] == b.identity[key] for key in ("source_id", "initial_state_hash")),
                     f"Seed {seed} scheme source or initialization differs")


def _values(panel, endpoint="selected", view="online", metric="macro_auc"):
    return {seed: run.endpoint(endpoint)[view][metric] for seed, run in panel.items()}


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
            "endpoints": {endpoint: run.endpoint(endpoint) for endpoint in _ENDPOINTS},
        }
        for panel in panels.values() for run in panel.values() for identity in (run.identity,)
    ]


def _alerts(stage, panels):
    return [
        {
            "stage": stage, "dataset": dataset, "arm": arm, "seed": seed,
            "split_protocol": run.identity["split_protocol"], "trajectory_id": run.identity["trajectory_id"],
            "reused_stage1": run.reused_stage1, "epoch": epoch["epoch"],
            "code": alert["code"], "expected": alert["expected"],
            "unexpected_collapse": epoch["unexpected_collapse"],
        }
        for (dataset, arm), panel in panels.items() for seed, run in panel.items()
        for epoch in run.epochs for alert in epoch.get("alerts", ())
    ]


def _receipt(stage, routing, panels, issues):
    summary = {
        "stage": stage, "scheme": "scheme_1", "seeds": routing["seeds"],
        "test_access_count": 0, "issues": issues, "datasets": {},
        "runs": _summarize_runs(panels),
    }
    comparisons, checked = [], []
    for dataset in routing["datasets"]:
        dataset_summary = {"comparisons": {}}

        def record(purpose, arm):
            receipt, rows = _comparison(stage, dataset, purpose, panels, arm)
            comparisons.extend(rows)
            dataset_summary["comparisons"][purpose] = receipt
            return receipt

        control = record("matched_control", routing["paired_control"][PRIMARY])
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
            ablation = record("no_condition_stream", NO_CONDITION)
            if ablation["status"] == "INCOMPLETE" and not issues:
                issues.append({"dataset": dataset, "reason": "INVALID_ABLATION_PAIRING", "details": ablation})
            checks = _stage2_checks(control, same, published, routing["stage2_gates"])
        dataset_summary["checks"] = checks
        summary["datasets"][dataset] = dataset_summary
        checked.extend(checks.values())

    alerts = _alerts(stage, panels)
    if stage == 1:
        control_means = [
            entry["comparisons"]["matched_control"].get("selected_online_mean_deltas", {}).get("macro_auc")
            for entry in summary["datasets"].values()
        ]
        gates = routing["stage1_gates"]
        checks = {
            "at_least_one_dataset_macro": None if None in control_means else
            max(control_means) >= gates["at_least_one_dataset_mean_delta_min"],
            "no_unexpected_collapse": not gates["require_no_module_collapse"] or not any(
                flag["unexpected_collapse"] and not flag["expected"] and flag["code"] != "FREQUENT_CLIP"
                for flag in alerts
            ),
        }
        summary["checks"] = checks
        checked.extend(checks.values())
        complete = not issues and None not in checked
        summary["status"] = ("ADVANCE" if all(checked) else "STOP") if complete else "INCOMPLETE"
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


def replay(stage, matrix, routing):
    """Return the routed receipt, paired rows and alerts for already written records."""
    first, issues = _panels(matrix["stage1"])
    stage1, comparisons, alerts = _receipt(1, routing, first, issues)
    if stage == 1:
        return stage1, comparisons, alerts
    if stage1["status"] != "ADVANCE":
        return {
            "stage": 2, "scheme": "scheme_1", "status": "INCOMPLETE", "execution_status": "INCOMPLETE",
            "qualification": "INCOMPLETE", "stage1_status": stage1["status"],
            "issues": [{"reason": "STAGE1_ADVANCE_REQUIRED", "details": stage1["issues"]}],
        }, comparisons, alerts

    second, issues = _panels(matrix["stage2"])
    for arm in BASELINES:
        second["movielens", arm] = {
            seed: replace(run, reused_stage1=True) for seed, run in first["movielens", arm].items()
        }
    for (dataset, arm), panel in second.items():
        for seed, run in panel.items():
            if run.reused_stage1 and run.identity["trajectory_id"] != first[dataset, arm][seed].identity["trajectory_id"]:
                issues.append({
                    "dataset": dataset, "arm": arm, "seed": seed, "reason": "CARRY_FORWARD_IDENTITY_MISMATCH",
                })
    archives, archive_status = _archive_panels(routing)
    stage2, rows, flags = _receipt(2, routing, {**second, **archives}, issues)
    stage2.update(stage1_status=stage1["status"], archive_status=archive_status)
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
    "epoch", "code", "expected", "unexpected_collapse",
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
             and routing["data_hashes"] == DATA_HASHES and routing["test_access_count_required"] == 0,
             "Routing input identities differ from the registered scope")
    return routing


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", type=int, choices=(1, 2), required=True)
    args = parser.parse_args(argv)

    try:
        receipt, pairs, alerts = replay(args.stage, load_matrix(), _load_routing())
        name = {1: "stage_1_screening_summary.json", 2: "stage_2_confirmation_summary.json"}[args.stage]
        _write_csv(REPORT_ROOT / "paired_comparison.csv", _PAIR_COLUMNS, _csv_pairs(pairs))
        _write_csv(REPORT_ROOT / "diagnostic_alerts.csv", _ALERT_COLUMNS, alerts)
        if receipt["status"] == "STOP" or (
            args.stage == 2 and receipt["stage1_status"] == "ADVANCE"
        ):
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

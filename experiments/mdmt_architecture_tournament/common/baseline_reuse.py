"""Validate and normalize the three locked official KuaiRand archives."""

import csv
import hashlib
import io
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from statistics import mean

from .config import (
    BATCH_SIZE, DATA_MANIFEST, EMA_RHO, EPOCHS, FILE_HASHES, METRIC_PROTOCOL,
    OFFICIAL, SEEDS, SELECTION_VIEW,
)
from .data_whitelist import load_dataset
from .row_order import epoch_permutation, epoch_row_order_hash
from .selection import select_online

_LOCK_PATH = Path(__file__).with_name("baseline_lock.json")
_FILES = ("run_manifest.json", "validation_epochs.csv", "_SUCCESS.json")
_CELLS = tuple(f"d{d}t{t}" for d in range(3) for t in range(2))
_EPOCHS = range(1, EPOCHS + 1)
_RECIPES = {
    "S2_M3_WD": (1e-5, 40960, ("online", "ema_fast")),
    "A2_HG_SHADOW_EMA": (0.0, 512, ("online", "ema_equiv", "ema_fast")),
    "S2_HG_WD1E5_MS": (1e-5, 512, ("online", "ema_fast", "ms_param", "ms_logit")),
}
_DISPLAY_FAST_MEANS = {"S2_M3_WD": 0.697741, "S2_HG_WD1E5_MS": 0.697946}


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _read_pinned(path, expected):
    _require(path.resolve() == path, f"Archive path differs from its lock: {path}")
    payload = path.read_bytes()
    _require(hashlib.sha256(payload).hexdigest() == expected, f"SHA-256 mismatch: {path}")
    return payload


@lru_cache(maxsize=1)
def _official_bundle():
    return load_dataset(DATA_MANIFEST, "kuairand", OFFICIAL)


@lru_cache(maxsize=len(SEEDS))
def _expected_order_hashes(seed):
    fit = _official_bundle().fit
    ids = fit.row_ids[fit.indices]
    return {
        epoch: epoch_row_order_hash(ids[epoch_permutation(len(ids), seed, epoch)])
        for epoch in _EPOCHS
    }


def _identity(manifest, receipt, pin, arm, seed, bundle):
    identity = {
        "arm": arm, "seed": seed, "dataset": "kuairand", "split": "validation",
        "data_hash": bundle.data_hash, "source_hash": pin["source_id"], "test_access_count": 0,
        "config_hash": manifest["config_hash"], "init_hash": manifest["init_hash"],
    }
    if arm == "S2_HG_WD1E5_MS":
        source = manifest["provenance"]
        identity["run_closure_sha256"] = source["run_closure_sha256"]
        source_files = source["runtime_sources"]
    else:
        source_files = manifest["local_sources"]
    _require(_digest(source_files) == identity["source_hash"], "Historical source closure differs")
    identity["trajectory_id"] = _digest(identity)
    for key, expected in identity.items():
        _require(manifest[key] == receipt[key] == expected, f"Archive identity mismatch at {key}")
    return identity


def _validate_protocol(manifest, receipt, identity, csv_sha, bundle):
    arm = identity["arm"]
    config = manifest["config"]
    weight_decay, evaluation_batch, views = _RECIPES[arm]
    rows_per_epoch = len(bundle.fit.indices)
    steps = math.ceil(rows_per_epoch / BATCH_SIZE)
    config_expected = {
        "batch_size": BATCH_SIZE, "eval_batch_size": evaluation_batch, "epochs": EPOCHS,
        "lr": 1e-3, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": weight_decay,
        "dropout": 0.3, "expected_updates": steps * EPOCHS, "adam_backend": {},
        "precision": "float32", "amp": False, "tf32": False,
    }
    for key, expected in config_expected.items():
        _require(config[key] == expected, f"Unexpected archive configuration at {key}")

    config_identity = config
    if arm == "A2_HG_SHADOW_EMA":
        config_identity = dict(config, hypergate=manifest["hypergate"])
        rho = config["rho"]["ema_fast"]
    elif arm == "S2_HG_WD1E5_MS":
        rho = config["rho_fast"]
    else:
        rho = config["rho"]
    _require(rho == EMA_RHO and _digest(config_identity) == identity["config_hash"],
             "Historical config digest or Fast EMA decay differs")

    historical_inputs = manifest["inputs"]
    data_root = manifest.get("data_root") if arm == "A2_HG_SHADOW_EMA" else manifest["data_root"]
    _require(data_root in (None, str(DATA_MANIFEST.parent))
             and historical_inputs["data_hash"] == bundle.data_hash
             and historical_inputs["features"] == bundle.dataset_spec,
             "Archived dataset path, fingerprint, or schema differs")
    legacy_names = ("train_x", "train_y", "train_row_ids", "val_x", "val_y", "val_row_ids")
    expected_files = dict(zip(legacy_names, FILE_HASHES["kuairand"][1:]))
    _require(historical_inputs["exp069_cache_sha256"] == expected_files,
             "Archived dataset files differ")
    _require(historical_inputs["split_row_id_hashes"] == {
        "train": bundle.fit.row_id_hash, "validation": bundle.evaluation.row_id_hash,
    } and historical_inputs["split_rows"] == {
        "train": rows_per_epoch, "validation": len(bundle.evaluation.indices),
    }, "Archived fitting or evaluation rows differ")

    _require(receipt["complete"] is True and receipt["epochs"] == EPOCHS
             and receipt["row_count"] == EPOCHS * len(views)
             and receipt["optimizer_steps"] == EPOCHS * steps
             and receipt["exposure_rows"] == EPOCHS * rows_per_epoch
             and receipt["csv_sha256"] == csv_sha,
             "Archive completion receipt does not bind the full run")
    for record in (manifest, receipt):
        if "readouts" in record:
            _require(set(record["readouts"]) == set(views), "Historical readout declarations differ")
    return views, rows_per_epoch, steps


def _metrics(row, supports):
    # Map the published names to the common metric schema, retaining exact parsed values.
    mapping = {
        f"{scope}_{metric}": f"{legacy}_{metric}"
        for scope, legacy in (
            ("macro", "macro"), ("traffic", "sample_weighted_cell"),
            *((f"d{d}", f"domain{d}_macro") for d in range(3)),
            *((f"t{t}", f"task{t}_macro") for t in range(2)),
            *((f"task{t}_pooled", f"task{t}_pooled") for t in range(2)),
            *((cell, cell) for cell in _CELLS),
        )
        for metric in ("auc", "logloss")
    }
    mapping.update(pooled_task_mean_auc="pooled_task_mean_auc", pooled_logloss="pooled_logloss")
    values = {key: float(row[legacy]) for key, legacy in mapping.items()}
    for key, value in values.items():
        upper = 1.0 if key.endswith("_auc") else 100.0
        _require(math.isfinite(value) and 0 <= value <= upper, f"Invalid archived metric {key}")
    for cell in _CELLS:
        n, positive = supports[cell]["rows"], supports[cell]["positives"]
        _require(0 < positive < n and int(row[f"{cell}_n"]) == n
                 and int(row[f"{cell}_positives"]) == positive
                 and int(row[f"{cell}_negative"]) == n - positive,
                 f"Archived supports differ at {cell}")

    counts = [supports[cell]["rows"] for cell in _CELLS]
    for metric in ("auc", "logloss"):
        cells = [values[f"{cell}_{metric}"] for cell in _CELLS]
        pooled_key = "pooled_task_mean_auc" if metric == "auc" else "pooled_logloss"
        expected = {
            f"macro_{metric}": mean(cells),
            f"traffic_{metric}": sum(n * v for n, v in zip(counts, cells)) / sum(counts),
            pooled_key: mean(values[f"task{t}_pooled_{metric}"] for t in range(2)),
            **{f"d{d}_{metric}": mean(cells[2*d:2*d+2]) for d in range(3)},
            **{f"t{t}_{metric}": mean(cells[t::2]) for t in range(2)},
        }
        for key, target in expected.items():
            _require(math.isclose(values[key], target, rel_tol=0, abs_tol=1e-12),
                     f"Archived aggregation differs at {key}")
    return values


def _read_seed(pin, arm, seed, bundle):
    directory = Path(pin["root"]) / "runs" / arm / f"s{seed}" / "attempt1"
    digests = pin["runs"][str(seed)]
    _require(digests.keys() == set(_FILES), f"{directory}: incomplete file pins")
    payloads = {name: _read_pinned(directory / name, digests[name]) for name in _FILES}
    manifest = json.loads(payloads["run_manifest.json"])
    receipt = json.loads(payloads["_SUCCESS.json"])
    identity = _identity(manifest, receipt, pin, arm, seed, bundle)
    views, rows_per_epoch, steps = _validate_protocol(
        manifest, receipt, identity, digests["validation_epochs.csv"], bundle,
    )
    reader = csv.DictReader(io.StringIO(payloads["validation_epochs.csv"].decode(), newline=""))
    columns = reader.fieldnames
    _require(columns is not None and len(columns) == len(set(columns))
             and {key for key in columns if re.fullmatch(r"d\d+t\d+_auc", key)}
             == {f"{cell}_auc" for cell in _CELLS}, "Unexpected archive CSV cell columns")
    order_hashes = _expected_order_hashes(seed)
    grouped = {view: {} for view in views}
    for row in reader:
        epoch, view = int(row["epoch"]), row["readout"]
        _require(None not in row and None not in row.values()
                 and view in grouped and epoch in _EPOCHS and epoch not in grouped[view],
                 "Duplicate or invalid archived CSV row")
        for key, expected in identity.items():
            _require(row[key] == str(expected), f"Epoch {epoch} {view}: identity differs at {key}")
        _require(row["row_order_hash"] == order_hashes[epoch]
                 and int(row["exposure_rows"]) == rows_per_epoch
                 and int(row["optimizer_steps"]) == epoch * steps
                 and all(int(row[key]) == steps for key in ("updates", "backward_calls", "ema_updates")),
                 f"Epoch {epoch} {view}: fitting order or update counts differ")
        grouped[view][epoch] = (row, _metrics(row, bundle.evaluation.supports))
    for view, history in grouped.items():
        _require(history.keys() == set(_EPOCHS), f"Incomplete {view} coverage")
        selected = select_online({"epoch": e, "online": history[e][1]} for e in _EPOCHS)
        selected_row, values = history[selected]
        expected = dict(epoch=selected, macro_auc=values["macro_auc"], model_hash=selected_row["model_hash"])
        _require(receipt["selected"][view] == expected and all(
            int(row["best_epoch"]) == selected and int(row["selected"]) == int(e == selected)
            for e, (row, _) in history.items()
        ), f"{view} selected epoch differs from exact replay")
    records = [
        {"epoch": e, "epoch_row_order_hash": order_hashes[e],
         "online": grouped["online"][e][1], "ema": grouped["ema_fast"][e][1]}
        for e in _EPOCHS
    ]
    provenance = {
        "dataset": "kuairand", "split_protocol": OFFICIAL, "arm": arm, "seed": seed,
        "epochs": EPOCHS, "batch_size": BATCH_SIZE, "data_hash": bundle.data_hash,
        "fit_row_id_hash": bundle.fit.row_id_hash, "eval_row_id_hash": bundle.evaluation.row_id_hash,
        "valid_cells": list(_CELLS), "supports": {
            "fit": bundle.fit.supports, "evaluation": bundle.evaluation.supports,
        },
        "source_id": identity["source_hash"], "config_id": identity["config_hash"],
        "trajectory_id": identity["trajectory_id"], "initial_state_hash": identity["init_hash"],
        "metric_protocol": METRIC_PROTOCOL, "selection_view": SELECTION_VIEW, "test_access_count": 0,
        "archive_root": str(directory), "archive_files": digests,
        "legacy_config": manifest["config"], "legacy_runtime": {
            key: manifest[key] for key in ("device", "device_name", "torch", "cuda")
        },
        "legacy_rng": "Torch initialization and dropout seeded directly by run seed. PCG64 row order verified.",
        "legacy_selection": receipt["selected"],
    }
    return records, provenance


def load_locked(baseline_id):
    """Return a complete five-seed archive or a structured unavailable result."""
    result = {"baseline_id": baseline_id, "available": False}
    if baseline_id not in _RECIPES:
        return dict(result, reason="UNKNOWN_BASELINE", details="Identifier is outside the archive list.")
    seed = None
    try:
        lock = json.loads(_LOCK_PATH.read_text())
        _require(lock["schema_version"] == 1 and lock["archives"].keys() == _RECIPES.keys(),
                 "Archive lock schema differs")
        pin = lock["archives"][baseline_id]
        _require(pin["runs"].keys() == {str(seed) for seed in SEEDS}, "Locked seed set differs")
        bundle = _official_bundle()
        records, provenance = {}, {}
        for seed in SEEDS:
            records[seed], provenance[seed] = _read_seed(pin, baseline_id, seed, bundle)
        _require(len({p["trajectory_id"] for p in provenance.values()}) == len(SEEDS),
                 "Archived trajectories are duplicated")
        fast = mean(p["legacy_selection"]["ema_fast"]["macro_auc"] for p in provenance.values())
        displayed = _DISPLAY_FAST_MEANS.get(baseline_id)
        return dict(result, available=True, records=records, provenance=provenance,
                    legacy_fast_peak_mean=fast, supplied_fast_mean_matches=(
                        None if displayed is None else round(fast, 6) == displayed
                    ))
    except FileNotFoundError as error:
        reason, details = "ARCHIVE_FILE_MISSING", str(error)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        reason, details = "ARCHIVE_VALIDATION_FAILED", str(error)
    return dict(result, reason=reason, seed=seed, details=details)

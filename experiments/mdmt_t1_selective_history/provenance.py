"""Frozen source/profile identities, Train/Validation input allowlist and lease guard."""
from __future__ import annotations

import csv
import hashlib
import importlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from functools import cache
from pathlib import Path

from . import HERE, WORKTREE, PRIVATE, CONTROL, DEPENDENCY, HISTORICAL
from experiments.va_hat_20261220 import provenance as va

STUDY_ID = "mdmt_4track_20261221"
TRACK_ID = "T1"
PROTOCOL_VERSION = "v1.0-20261221"
MAIN_SHA = "804739550a309f84c825854ece26a265cfe4e613"
DESIGN_SHA256 = "20e32ef2531a52327a511930a6e3ec739b24fc609b8b5a3fd529f3cea61c0eda"
PREFLIGHT_SHA = "a20686c4aee86f79f3bad9f1195f0a2ad90ed1e57e576245c8460713fded246e"
PYTHON = va.PYTHON
ROOT, OUTPUT = WORKTREE, PRIVATE / "output"
DESIGN, FREEZE = PRIVATE / "DESIGN.md", PRIVATE / "FREEZE.json"
REFERENCE_MANIFEST = CONTROL / "reference_manifest.json"
PREFLIGHT = OUTPUT / "preflight_stage1.json"
REPORT = WORKTREE / "research_report/26-12-20"
PROFILES = ("ML_A00", "KR_R5")
SEEDS, EPOCHS, FAST = va.SEEDS, tuple(va.EPOCHS), va.FAST
ARMS = ("P", "G", "D", "B", "GB", "L", "T")
DEPENDENT = {"G": "P", "D": "P", "L": "P", "T": "P", "GB": "B"}
DATA_HASH, DATA_PINS = va.DATA_HASH, va.DATA_PINS
require, sha_file, digest = va.require, va.sha_file, va.digest
EXP094_VALIDATION_TABLES = ("validation_selected.csv", "validation_epochs.csv", "roster.csv",
                            "trajectory_costs.csv", "train_dose.csv.gz")


def read_json(path):
    return json.loads(Path(path).read_bytes())


def canonical_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def canonical_hash(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def atomic_json(path, value, *, replace=False):
    """Durably publish a complete JSON document, exclusive by default."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical_bytes(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(tmp, path)
        else:
            os.link(tmp, path)
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


@cache
def _profiles():
    return read_json(HERE / "configs/profiles.json")


def config(profile, arm, h, seed, signal="bce", source_config_hash=None):
    require(profile in PROFILES and arm in ARMS and seed in SEEDS and h in (.25, 1.), "Unregistered training configuration")
    require(signal == "bce" or (signal == "rank" and arm in ("B", "GB")), "Unregistered signal")
    require((arm in DEPENDENT) == bool(source_config_hash), "Source configuration required only for dependent arms")
    if source_config_hash is not None:
        require(isinstance(source_config_hash, str) and len(source_config_hash) == 64, "Malformed source identity")
    recipe = _profiles()[profile]
    value = va.config((profile, recipe["native_arm"], seed))
    for key, expected in recipe.items():
        if key != "native_arm":
            require(value[key] == expected, f"Native profile pin differs: {profile}/{key}")
    value.update(arm=arm, h=float(h), signal=signal, source_config_hash=source_config_hash)
    # JSON-normalize tuples to preserve equality across receipt round trips.
    value = json.loads(canonical_bytes(value))
    value["config_hash"] = canonical_hash(value)
    return value


def native_key(cfg):
    return cfg["profile"], _profiles()[cfg["profile"]]["native_arm"], cfg["seed"]


def check_config(cfg):
    require(cfg == config(cfg["profile"], cfg["arm"], cfg["h"], cfg["seed"], cfg["signal"],
                          cfg.get("source_config_hash")), "Configuration differs from approved profile")


@cache
def preflight():
    require(sha_file(PREFLIGHT) == PREFLIGHT_SHA, "Stage 1 preflight changed")
    return read_json(PREFLIGHT)


@cache
def verify_historical():
    """Validate actual frozen VA and historical dependency sources using Stage 1 pins."""
    pins = preflight()["verified_sources"]
    paths = {
        PRIVATE / "START.md": pins["start_sha256"],
        CONTROL / "PROTOCOL.md": pins["protocol_sha256"],
        REFERENCE_MANIFEST: pins["reference_manifest_sha256"],
        REPORT / "VALIDATION_SELECTION_FROZEN.json": pins["exp094_freeze_file_sha256"],
        DESIGN: DESIGN_SHA256,
        WORKTREE / "requirements-phase0-3.lock": preflight()["runtime"]["lock_sha256"],
        PREFLIGHT: PREFLIGHT_SHA,
    }
    for name in EXP094_VALIDATION_TABLES:
        paths[REPORT / "tables" / name] = pins["exp094_table_sha256"][name]
    for path, expected in paths.items():
        require(sha_file(path) == expected, f"Pinned source differs: {path}")
    frozen = read_json(REPORT / "VALIDATION_SELECTION_FROZEN.json")
    require(frozen["freeze_hash"] == pins["exp094_embedded_freeze_hash"]
            and digest({k: v for k, v in frozen.items() if k != "freeze_hash"}) == frozen["freeze_hash"]
            and digest(frozen["sources"]) == frozen["source_hash"], "EXP094 freeze identity differs")
    old_root = Path("/home_new/xzf/va_hat_20261220")
    for name, expected in frozen["sources"].items():
        path = Path(name)
        if path.is_relative_to(old_root):
            path = WORKTREE / path.relative_to(old_root)
        require(any(path.is_relative_to(root) for root in (WORKTREE, HISTORICAL, DEPENDENCY)),
                f"Unapproved historical source origin: {path}")
        require(sha_file(path) == expected, f"EXP094 frozen source differs: {path}")
        paths[path] = expected
    va.r7.verify_import_origins()
    for name, expected in preflight()["imports"]["module_origins"].items():
        imported = importlib.import_module(name)
        actual = Path(imported.__file__).resolve()
        require(actual == Path(expected) and actual in paths,
                f"Preflight import origin differs: {name}: {actual}")
    return {str(path): sha for path, sha in paths.items()}


def verify_sources():
    paths = dict(verify_historical())
    # Bind the complete implementation, including checks, static profiles and
    # delivery entrypoints, while keeping mutable rosters outside the package.
    for path in sorted(HERE.rglob("*")):
        if path.is_file() and path.suffix in (".py", ".json") and "__pycache__" not in path.parts:
            require(path.resolve().is_relative_to(HERE), f"Unexpected implementation source: {path}")
            paths[str(path)] = sha_file(path)
    return paths


def verify_environment(*, device=False):
    import torch
    runtime = preflight()["runtime"]
    for name, expected in preflight()["env"].items():
        if name != "CUDA_VISIBLE_DEVICES":
            require(os.environ.get(name) == expected, f"START environment differs: {name}")
    require(Path(sys.executable).resolve() == PYTHON.resolve(), "Pinned interpreter required")
    result = dict(python=platform.python_version(), interpreter=str(Path(sys.executable).resolve()),
                  torch=torch.__version__, cuda=torch.version.cuda, lock_sha256=runtime["lock_sha256"])
    for key, value in result.items():
        require(runtime[key] == value, f"Pinned runtime differs: {key}")
    if device:
        lease = require_lease()
        driver = subprocess.check_output(
            ["nvidia-smi", "-i", str(lease["assigned_gpu_index"]), "--query-gpu=driver_version",
             "--format=csv,noheader"], text=True, timeout=10).strip()
        result.update(cudnn=torch.backends.cudnn.version(), gpu_uuid=lease["gpu_uuid"], driver=driver)
        require(result["cudnn"] == runtime["cudnn"], "cuDNN version changed")
    return result


def load_inputs(dataset):
    require(dataset in (va.KUAI, va.ML), "Only primary Train/Validation inputs are permitted")
    verify_historical()
    return va.load_inputs(dataset)


@cache
def reference_epochs():
    """Read only Fast Validation rows for the pinned A2 anchors."""
    verify_historical()
    rows = {}
    with (REPORT / "tables/validation_epochs.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            profile = row["profile"]
            if profile in PROFILES and row["arm_variant"] == _profiles()[profile]["native_arm"] and row["readout"] == FAST:
                key = profile, int(row["seed"]), int(row["epoch"])
                require(key not in rows and row["split"] == "validation" and row["test_access_count"] == "0",
                        f"Historical A2 identity differs: {key}")
                rows[key] = row
    require(len(rows) == 500, "Historical A2 epoch coverage differs")
    return rows


def reference_epoch(cfg, epoch):
    return reference_epochs()[cfg["profile"], cfg["seed"], epoch]


def assert_order(cfg, epoch, order_hash):
    expected = reference_epoch(cfg, epoch)["row_order_hash"]
    require(order_hash == expected, f"E{epoch} order differs: {order_hash} != {expected}")


def stop_marker():
    names = ("USER_STOPPED", "PAUSE_TRAINING", "STOP_AFTER_CURRENT_REPORT")
    dirs = (WORKTREE, WORKTREE / "artifacts", HERE, PRIVATE, PRIVATE / "state")
    return next((str(directory / name) for directory in dirs for name in names if (directory / name).exists()), None)


def assert_running(*, training=True):
    marker = stop_marker()
    require(marker is None, f"Stop requested: {marker}")
    if training:
        require(not FREEZE.exists(), "Validation already frozen")


def _start_ticks(pid):
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def require_lease(profile=None):
    """Verify environment, live broker parent and registered child identity before CUDA."""
    require(os.environ.get("MDMT_STUDY_ID") == STUDY_ID and os.environ.get("MDMT_TRACK_ID") == TRACK_ID,
            "CUDA must be launched via gpu_broker.py run --track T1")
    lease_id = os.environ.get("MDMT_GPU_LEASE_ID")
    assigned = os.environ.get("MDMT_ASSIGNED_GPU_INDEX")
    require(bool(lease_id) and assigned in ("0", "1") and os.environ.get("CUDA_VISIBLE_DEVICES") == assigned,
            "Missing or inconsistent GPU lease environment")
    # The broker writes the child PID immediately after Popen. Allow that
    # registration to settle before checking live process identities.
    for _ in range(20):
        document = read_json(CONTROL / "gpu_broker_state.json")
        lease = document["leases"].get(lease_id)
        if lease is not None and lease.get("child_pid") is not None:
            break
        time.sleep(.1)
    require(lease is not None and lease.get("lease_id") == lease_id and lease.get("track") == TRACK_ID
            and lease.get("gpu_idx") == int(assigned) and lease.get("child_pid") == os.getpid()
            and lease.get("child_start_ticks") == _start_ticks(os.getpid())
            and lease.get("broker_pid") == os.getppid()
            and lease.get("broker_start_ticks") == _start_ticks(os.getppid())
            and str(lease.get("gpu_uuid", "")).startswith("GPU-"),
            "Active broker child identity differs")
    require(profile is None or lease["profile"] == profile, f"Lease profile differs: {profile}")
    return dict(lease, assigned_gpu_index=int(assigned))

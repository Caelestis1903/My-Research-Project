"""Authenticate Track 3's locked sources, inputs and live GPU lease."""
import csv
from functools import cache
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
ROOT = WORK.parents[1]
TRACK = ROOT / "tracks/track3"
CONTROL = ROOT / "control"
PYTHON = Path("/home_new/xzf/envs/va_hat_20261220/phase0-3-env/bin/python")
LOCKED_SHA = "804739550a309f84c825854ece26a265cfe4e613"
STUDY = "mdmt_4track_20261221"
TRACK_ID = "T3"
PROTOCOL = "v1.0-20261221"
PROFILES = ("ML_A00", "KR_R5")
ARMS = ("HIST", "RANDOM", "SELF", "CURRENT", "SHUFFLE")
VARIANTS = ("A0.5", "B0.5", "A0.25", "B0.25")
SEEDS = (2022, 2023, 2024, 2025, 2026)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


REF_PATH = CONTROL / "reference_manifest.json"
require(sha(REF_PATH) == "43adc957699506716b9102678efc1360d804cfd537c3868a0e5978d868455e64",
        "Reference manifest SHA differs")
REFERENCE = read_json(REF_PATH)
DEPS = REFERENCE["read_only_dependencies"]
REPORT = WORK / "research_report/26-12-20"

# Reuse the exact Stage 1 import bootstrap without changing any historical file.
import experiments.va_hat_20261220 as va

va.__path__ = [str(WORK / "experiments/va_hat_20261220")]
scheme, historical = DEPS["scheme1_root"], DEPS["historical_phase03_root"]
sys.path[:] = [scheme, historical] + [path for path in sys.path if path not in (scheme, historical)]
from experiments.va_hat_20261220 import provenance as p, models as V
import torch


def native_key(profile, seed):
    require(profile in PROFILES and seed in SEEDS, "Unregistered seed or profile")
    return profile, "A2_LAM_UP" if profile == "ML_A00" else "A2_BASE", seed


def config(profile, seed):
    return p.config(native_key(profile, seed))


@cache
def reference_freeze():
    path = REPORT / "VALIDATION_SELECTION_FROZEN.json"
    require(sha(path) == DEPS["exp094_freeze_sha256"], "EXP094 freeze SHA differs")
    document = read_json(path)
    require(document["freeze_hash"] == p.digest({k: v for k, v in document.items() if k != "freeze_hash"})
            and p.digest(document["sources"]) == document["source_hash"]
            and document["test_access_count"] == 0 and document["saved_weights"] == 0
            and document["split"] == "validation", "EXP094 freeze identity differs")
    return document


@cache
def reference_table(name):
    require(name in ("validation_epochs.csv", "validation_selected.csv", "roster.csv"),
            "Unregistered reference table")
    manifest_path = REPORT / "tables/TABLE_MANIFEST.json"
    require(sha(manifest_path) == DEPS["exp094_table_manifest_sha256"], "EXP094 table manifest differs")
    pin = next(row for row in read_json(manifest_path)["tables"] if row["filename"] == name)
    path = manifest_path.parent / name
    require(sha(path) == pin["sha256"], "EXP094 table SHA differs")
    return path


@cache
def reference_rows(profile, seed):
    key = native_key(profile, seed)
    with reference_table("validation_epochs.csv").open(newline="") as stream:
        rows = {int(row["epoch"]): row for row in csv.DictReader(stream)
                if (row["profile"], row["arm_variant"], int(row["seed"])) == key
                and row["readout"] == p.FAST}
    require(set(rows) == set(p.EPOCHS), "EXP094 epoch coverage differs")
    recipe = config(profile, seed)
    for row in rows.values():
        require(row["split"] == "validation" and row["test_access_count"] == "0"
                and row["freeze_hash"] == reference_freeze()["freeze_hash"]
                and row["data_hash"] == p.DATA_HASH[recipe["dataset"]]
                and row["init_hash"] == p.expected_init(key)
                and row["config_hash"] == p.digest(recipe), "EXP094 reference row identity differs")
    require(p.digest([rows[e]["row_order_hash"] for e in p.EPOCHS]) == p.expected_order(key),
            "EXP094 row order digest differs")
    return rows


def verify_sources():
    require(Path(sys.executable).resolve() == PYTHON.resolve(), "Wrong pinned interpreter")
    require(torch.__version__ == REFERENCE["python_runtime"]["torch"]
            and torch.version.cuda == REFERENCE["python_runtime"]["cuda"]
            and sha(WORK / "requirements-phase0-3.lock") == REFERENCE["python_runtime"]["lock_sha256"],
            "Runtime pin differs")
    require(subprocess.check_output(["git", "-C", str(WORK), "rev-parse", "HEAD"], text=True).strip()
            == LOCKED_SHA, "Locked HEAD differs")
    require(sha(TRACK / "DESIGN.md") == "6b2f3cd059225fa3763fffb140d6453e5ff1cc78842c746950396611af51bb15",
            "Approved Track 3 design SHA differs")
    p.verify_sources()
    reference = reference_freeze()["sources"]
    reference_by_relative = {}
    for filename, digest in reference.items():
        for root in (WORK, Path(scheme), Path(historical), Path("/home_new/xzf/va_hat_20261220")):
            path = Path(filename)
            if path.is_relative_to(root):
                reference_by_relative[str(path.relative_to(root))] = digest
                break
    sources = {}
    for name, module in tuple(sys.modules.items()):
        filename = getattr(module, "__file__", None)
        if not name.startswith("experiments.") or filename is None:
            continue
        origin = Path(filename).resolve()
        if name.startswith("experiments.mdmt_t3_cross_cell_transfer"):
            require(origin.is_relative_to(HERE), f"Unexpected T3 import {origin}")
            continue
        root = next((root for root in (WORK, Path(scheme), Path(historical)) if origin.is_relative_to(root)), None)
        require(root is not None, f"Unexpected dependency origin {origin}")
        relative = str(origin.relative_to(root))
        locked = subprocess.check_output(
            ["git", "-C", str(WORK), "show", f"{LOCKED_SHA}:{relative}"])
        require(origin.read_bytes() == locked, f"Dependency differs from locked blob {origin}")
        digest = sha(origin)
        if relative in reference_by_relative:
            require(digest == reference_by_relative[relative], f"EXP094 source pin differs {origin}")
        sources[relative] = digest
    for path in sorted(HERE.glob("*.py")):
        sources[str(path.relative_to(WORK))] = sha(path)
    sources.update(package_sources())
    return sources


def package_sources():
    return {**{str(path.relative_to(WORK)): sha(path) for path in sorted(HERE.glob("*.py"))},
            "DESIGN.md": sha(TRACK / "DESIGN.md"), "reference_manifest.json": sha(REF_PATH)}


def source_hash():
    return p.digest(package_sources())


def require_formal_roster(profile, arm, seed, variant):
    # Parse the same bytes whose digest the roster authenticates.
    roster_bytes = (TRACK / "state/FORMAL_ROSTER.json").read_bytes()
    roster = json.loads(roster_bytes)
    parity_bytes = (TRACK / "output/parity_check.json").read_bytes()
    parity = json.loads(parity_bytes)
    parity_sha = hashlib.sha256(parity_bytes).hexdigest()
    package_hash = source_hash()
    keys = {(a, b, c) for a in PROFILES for b in ARMS for c in SEEDS}
    registered = [tuple(key) for key in roster["keys"]]
    require(roster["study_id"] == STUDY and roster["track_id"] == TRACK_ID
            and roster["gate_passed"] is True and roster["variant"] == variant
            and roster["source_hash"] == package_hash
            and roster["parity_sha256"] == parity_sha
            and set(registered) == keys and len(registered) == len(keys)
            and (profile, arm, seed) in keys
            and roster["permitted_profiles"] == ["ML_A00"],
            "Formal trajectory not admitted by frozen screening gate")
    require(parity["study_id"] == STUDY and parity["track_id"] == TRACK_ID
            and parity["stage"] == "2A" and parity["source_hash"] == package_hash
            and parity["parity_passed"] is True and parity["kr_runtime_feasible"] is True
            and parity["formal_launch_authorized"] is True
            and parity["permitted_profiles"] == ["ML_A00"]
            and parity["action_gate_variant"] == variant,
            "Screening receipt lacks positive Stage 2A authorization")
    profiles = parity["profiles"]
    require(set(profiles) == set(PROFILES) and all(
        result["complete"] is True and result["parity_passed"] is True
        and set(result["variants"]) == set(VARIANTS)
        and all(type(row["action_gate"]) is bool for row in result["variants"].values())
        for result in profiles.values()), "Incomplete or invalid per-profile screening gates")
    first_rule = next((rule for rule in VARIANTS if all(
        profiles[name]["variants"][rule]["action_gate"] for name in PROFILES)), None)
    require(first_rule is not None and variant == first_rule,
            "Formal rule differs from first eligible dual-profile screening rule")
    if profile == "KR_R5":
        # Preserve the Stage 2A source and roster identities for a later,
        # separately authorized Stage 2B launch.
        path = TRACK / "state/STAGE2B_ADMISSION.json"
        require(path.is_file(), "KR formal trajectory not admitted in Stage 2A")
        admission = read_json(path)
        require(admission["stage"] == "2B" and admission["study_id"] == STUDY
                and admission["track_id"] == TRACK_ID and admission["formal_launch_authorized"] is True
                and admission["permitted_profiles"] == ["KR_R5"]
                and admission["source_hash"] == package_hash and admission["variant"] == variant
                and admission["parity_sha256"] == parity_sha
                and admission["roster_sha256"] == hashlib.sha256(roster_bytes).hexdigest(),
                "KR formal trajectory not admitted by bound Stage 2B authorization")


def stop_requested():
    return next((str(directory / marker)
                 for directory in (TRACK, TRACK / "state", WORK, WORK / "artifacts",
                                   Path(historical), Path(historical) / "artifacts")
                 for marker in ("USER_STOPPED", "PAUSE_TRAINING", "STOP_AFTER_CURRENT_REPORT")
                 if (directory / marker).exists()), None)


def start_ticks(pid):
    try:
        return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def require_lease(profile=None):
    """Require an actual broker-owned child, before any CUDA initialization."""
    env = os.environ
    lease_id = env.get("MDMT_GPU_LEASE_ID")
    require(env.get("MDMT_STUDY_ID") == STUDY and env.get("MDMT_TRACK_ID") == TRACK_ID and lease_id,
            "GPU execution requires a T3 broker lease")
    # Broker writes child_pid just after spawning. Wait for that atomic registration.
    for _ in range(100):
        lease = read_json(CONTROL / "gpu_broker_state.json").get("leases", {}).get(lease_id)
        require(lease and lease["track"] == TRACK_ID, "Lease missing or belongs to another track")
        if lease["child_pid"] is not None:
            break
        time.sleep(.05)
    index = str(lease["gpu_idx"])
    require(lease["child_pid"] == os.getpid()
            and lease["child_start_ticks"] == start_ticks(os.getpid())
            and lease["broker_pid"] == os.getppid()
            and lease["broker_start_ticks"] == start_ticks(os.getppid())
            and env.get("CUDA_VISIBLE_DEVICES") == env.get("MDMT_ASSIGNED_GPU_INDEX") == index
            and (profile is None or lease["profile"] == profile), "Invalid lease owner, child or device")
    require_lease_estimate(lease)
    return lease


def require_lease_estimate(lease):
    # Stage 2A estimates are floors. The supervisor may authorize a larger
    # reservation after observed exceedance, within the broker admission cap.
    minimum = {"ML_A00": 4096, "KR_R5": 2560, "EVAL": 4096}.get(lease["profile"])
    estimate = lease["est_mib"]
    require(minimum is not None and type(estimate) in (int, float)
            and math.isfinite(estimate) and minimum <= estimate <= 9216,
            "Broker estimate outside approved profile range")


def device_for_lease(profile=None):
    lease = require_lease(profile)
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expected one assigned CUDA device")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    visible_uuid = "GPU-" + str(torch.cuda.get_device_properties(device).uuid).removeprefix("GPU-")
    require(visible_uuid == lease["gpu_uuid"], "CUDA physical device differs from lease")
    return device, lease


def assert_runtime_environment():
    expected = [str(WORK), scheme, historical]
    require(os.environ.get("PYTHONPATH", "").split(os.pathsep) == expected,
            "Use START.md PYTHONPATH")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        require(os.environ.get(name) == "1", f"Use START.md {name}")
    require(os.environ.get("PYTHONDONTWRITEBYTECODE") == "1", "Use START.md PYTHONDONTWRITEBYTECODE")
    for name, path in (("TMPDIR", "tmp"), ("TORCH_HOME", "cache/torch"),
                       ("XDG_CACHE_HOME", "cache/xdg"), ("MPLCONFIGDIR", "cache/mpl")):
        require(os.environ.get(name) == str(TRACK / path), f"Use START.md {name}")

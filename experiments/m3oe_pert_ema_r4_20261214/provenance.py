"""Authenticate Round 4 perturbation EMA sources and frozen KuaiRand references."""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REPORT = REPO / "research_report" / HERE.name
DEPENDENCY_ROOT = Path("/home_new/xzf/scheme1_decoupled_anchor_20261209")
PYTHON = Path("/home_new/xzf/envs/miniconda3/envs/phase0-3-env/bin/python")
INSTANCE = REPO / "research_automation/runs/m3oe-pert-hist-20261214"
ROUND = INSTANCE / "rounds/r006_5701e7"
PROMPT = ROUND / "prompt.md"
PROMPT_SHA256 = "1a4aa958f5da5df6f0ecc6edc0ef3d92d19e481ec4bcae552e0f754356b46a18"
VERSION = "m3oe-pert-ema-r4-20261214"
PLAN_ROOT = INSTANCE / "rounds/r002_d1f2d5/artifacts"
PLAN_FILES = {
    PLAN_ROOT / "R1_HAPSC_PLAN.md": "0e0c4d3d4d89f09a56ef85cdee1702c6b3e34453e9568d44d0559913c9876027",
    PLAN_ROOT / "r1_hapsc_plan.json": "acf8eb109dae50eca18ffdf5ce69979481b20d10d579bc178b8f69dd4a2a8f3d",
}

PATH_PREFIX = (str(DEPENDENCY_ROOT), str(REPO))


def prioritize_dependency():
    sys.path[:] = [*PATH_PREFIX, *(entry for entry in sys.path if entry not in PATH_PREFIX)]


prioritize_dependency()

from experiments.scheme1_decoupled_anchor_20261209 import provenance as scheme1

ARMS = ("M3_FRDROP_EMA", "M3_HMIX_EMA")
WD, HG = scheme1.WD, scheme1.HG
ONLINE, FAST, READOUTS = scheme1.ONLINE, scheme1.FAST, scheme1.READOUTS
MODEL, SEEDS, EPOCHS = scheme1.MODEL, scheme1.SEEDS, scheme1.EPOCHS
INPUT_ROOT, DATA_HASH = scheme1.INPUT_ROOT, scheme1.DATA_HASH
UPDATES, EXPOSURE = scheme1.UPDATES, scheme1.EXPOSURE
CELLS, COUNTS, METRICS = scheme1.CELLS, scheme1.COUNTS, scheme1.METRICS
TRAIN_COUNTS, VAL_COUNTS = scheme1.TRAIN_COUNTS, scheme1.VAL_COUNTS
TRAIN_POSITIVES, VAL_POSITIVES = scheme1.TRAIN_POSITIVES, scheme1.VAL_POSITIVES
PROTOCOL, IDENTITY, RUN_IDENTITY = scheme1.PROTOCOL, scheme1.IDENTITY, scheme1.RUN_IDENTITY
RESOURCE_FIELDS, COST_FIELDS = scheme1.RESOURCE_FIELDS, scheme1.COST_FIELDS
frozen, metrics = scheme1.frozen, scheme1.metrics
require, read_json = scheme1.require, scheme1.read_json
sha_file, digest, write_json = scheme1.sha_file, scheme1.digest, scheme1.write_json
historical_run = scheme1.historical_run


def _read_plan():
    require(sha_file(PROMPT) == PROMPT_SHA256, f"Approved Round 4 prompt digest differs: {PROMPT}")
    for path, expected in PLAN_FILES.items():
        require(sha_file(path) == expected, f"Historical provenance pin differs: {path}")
    return read_json(PLAN_ROOT / "r1_hapsc_plan.json")


PLAN = _read_plan()
PINS = PLAN["provenance"]
REFERENCE_MANIFEST = Path(PINS["reference_manifest"]["path"])
LOCAL_SOURCES = ("provenance.py", "models.py", "worker.py", "examples/train.py",
                 "dispatch.py", "check_training.py", "build_tables.py")
HISTORICAL_PACKAGES = (
    "kuairand_diagnosis_20261205", "kuairand_step2_20261207",
    "scheme1_decoupled_anchor_20261209", "direction_a_phase1_20261208",
    "mdmt_history_information_20261103",
)


def verify_import_origins():
    require(sys.path[:2] == list(PATH_PREFIX), "Historical dependency must precede project root on sys.path")
    require(scheme1.REPO == DEPENDENCY_ROOT and frozen.REPO == DEPENDENCY_ROOT,
            "Scheme 1 and EXP085 Git provenance must use the dependency checkout")
    historical = tuple(f"experiments.{name}." for name in HISTORICAL_PACKAGES)
    current = f"experiments.{HERE.name}."
    for name, module in tuple(sys.modules.items()):
        if not (origin := getattr(module, "__file__", None)):
            continue
        if name.startswith(historical):
            require(Path(origin).resolve().is_relative_to(DEPENDENCY_ROOT),
                    f"Unexpected historical import origin: {name} from {origin}")
        if name.startswith(current):
            require(Path(origin).resolve().is_relative_to(HERE),
                    f"Unexpected Round 4 import origin: {name} from {origin}")


verify_import_origins()


def _verify_dependency_sources():
    verify_import_origins()
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=DEPENDENCY_ROOT, text=True,
    ).strip()
    require(revision == PINS["dependency_source_commit"] and scheme1.SOURCE_REV == PINS["scheme1_source_lock_commit"],
            "Historical source revision differs from the approved plan")
    pinned = PINS["dependency_files_sha256"]
    require(scheme1.git_blob_hashes(revision, pinned) == pinned, "Dependency Git blobs differ from the approved plan")
    for name, expected in pinned.items():
        require(sha_file(DEPENDENCY_ROOT / name) == expected, f"Historical source digest differs: {name}")
    return scheme1.verify_local_sources() | pinned


def verify_local_sources():
    sources = _verify_dependency_sources()
    _read_plan()
    for path in (*(HERE / name for name in LOCAL_SOURCES), PROMPT, *PLAN_FILES):
        sources[str(path.relative_to(REPO))] = sha_file(path)
    return sources


def _input_pins():
    expected = PINS["data"]
    actual = scheme1.input_metadata()
    require(all(actual[key] == expected[key] for key in actual),
            "Frozen Train/Validation manifest, feature or array pins differ")


def load_inputs(data_root=INPUT_ROOT):
    _input_pins()
    return scheme1.load_inputs(data_root)


def _reference_document(receipt_path):
    path = Path(receipt_path)
    expected = PINS["reference_manifest"]
    canonical = DEPENDENCY_ROOT / REFERENCE_MANIFEST.relative_to(REPO)
    require(path.is_absolute() and path.resolve() == canonical.resolve(),
            f"Expected the frozen Scheme 1 reference receipt: {REFERENCE_MANIFEST}")
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == expected["sha256"], f"Frozen receipt SHA-256 differs: {path}")
    document = json.loads(payload)
    require(digest(document) == expected["canonical_sha256"], f"Frozen receipt canonical digest differs: {path}")
    return document


def verify_reference_receipt(receipt_path, seed):
    """Validate the immutable receipt and all archive files for one seed."""
    require(seed in SEEDS, f"Unregistered candidate seed: {seed}")
    verify_import_origins()
    document = _reference_document(receipt_path)
    _input_pins()
    result = scheme1.verify_reference_receipt(receipt_path, seed)
    require(result["reference_hash"] == digest(document), "Frozen reference receipt changed during verification")
    return result


def _verify_archive_pins(document, groups):
    for arm, pin in PINS["archives"].items():
        for seed in SEEDS:
            expected = pin["seed_receipts"][str(seed)]
            record = document["references"][arm][str(seed)]
            require(record["commit"] == pin["archive_commit"] and record["readouts"] == pin["readouts"]
                    and all(record[key] == expected[key] for key in ("directory", "init_hash", "config_hash")),
                    f"Approved historical receipt identity differs: {arm}/s{seed}")
            for name, key in (("run_manifest.json", "run_manifest_sha256"),
                              ("_SUCCESS.json", "success_receipt_sha256"),
                              ("validation_epochs.csv", "validation_epochs_sha256")):
                require(record["files_sha256"][name] == expected[key], f"Approved archive digest differs: {arm}/s{seed}/{name}")
    for seed in SEEDS:
        pin = PINS["epoch_1_reference"][str(seed)]
        wd = document["references"][WD][str(seed)]
        expected_path = Path(wd["directory"]) / "epoch_001.json"
        require(expected_path == Path(pin["path"]) and wd["files_sha256"]["epoch_001.json"] == pin["sha256"]
                and wd["init_hash"] == pin["init_hash"], f"Approved Epoch 1 pin differs: s{seed}")
        for name in READOUTS:
            row = groups[WD, name, seed][0]
            require(row["model_hash"] == pin[f"{name}_model_hash"] and row["row_order_hash"] == pin["row_order_hash"]
                    and row["train_objective"]["loss"] == pin["train_loss"], f"Approved historical Epoch 1 values differ: s{seed}/{name}")


def _verify_step2_mirror(groups):
    for name, pin in PINS["step2_table_mirror"].items():
        path = DEPENDENCY_ROOT / Path(pin["path"]).relative_to(REPO)
        require(sha_file(path) == pin["sha256"], f"Frozen Step 2 mirror digest differs: {path}")
        selected = name == "selected_seed.csv"
        expected_rows = {
            (arm, seed, readout, row["epoch"]): row
            for arm in (WD, HG) for seed in SEEDS for readout in READOUTS
            for row in ([metrics.peak(groups[arm, readout, seed], "macro_auc")]
                        if selected else groups[arm, readout, seed])
        }
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["arm"] not in (WD, HG) or row["readout"] not in READOUTS:
                    continue
                key = row["arm"], int(row["seed"]), row["readout"], int(row["epoch"])
                expected = expected_rows.pop(key, None)
                require(expected is not None, f"Unexpected reference row in Step 2 mirror: {name}/{key}")
                identity = ("model_hash", "trajectory_id") if selected else (
                    "model_hash", "trajectory_id", "row_order_hash", "init_hash", "config_hash", "source_hash",
                    "dataset", "split", "data_hash", "test_access_count", "selected", "best_epoch", *COUNTS,
                )
                require(all(row[field] == str(expected[field]) for field in identity)
                        and all(float(row[field]) == expected[field] for field in METRICS),
                        f"Reference values differ from Step 2 mirror: {name}/{key}")
                if selected:
                    require(row["stage"] == "selected", f"Reference stage differs in Step 2 mirror: {key}")
        require(not expected_rows, f"Reference rows missing in Step 2 mirror: {name}/{tuple(expected_rows)}")


def preflight():
    """Verify historical sources, Train/Validation inputs and frozen WD/A2 trajectories."""
    _read_plan()
    _verify_dependency_sources()
    document = _reference_document(REFERENCE_MANIFEST)
    _input_pins()
    regenerated, groups, costs = scheme1.preflight()
    require(regenerated == document, "Frozen Scheme 1 receipt differs from the freshly verified references")
    _verify_archive_pins(document, groups)
    _verify_step2_mirror(groups)
    return document, groups, costs


if __name__ == "__main__":
    document, groups, costs = preflight()
    print(json.dumps({
        "reference_hash": digest(document),
        "archive_files": sum(len(record["files_sha256"]) for archive in document["references"].values()
                             for record in archive.values()),
        "trajectories": len(costs), "validation_curves": len(groups),
        "test_access_count": document["test_access_count"],
    }, sort_keys=True))

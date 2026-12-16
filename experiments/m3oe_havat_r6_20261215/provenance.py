"""Authenticate Round 6 sources, frozen KuaiRand inputs and clean-path parity."""

import json
import sys
from pathlib import Path

from experiments.m3oe_havat_r5_20261215 import provenance as r5

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REPORT = REPO / "research_report" / HERE.name
INSTANCE = r5.INSTANCE
ROUND = INSTANCE / "rounds/r008_17acbd"
PROMPT = ROUND / "prompt.md"
PROMPT_SHA256 = "4834eaac3da138c6581ce106aee6aa15f97190ee440a71646b2b013af9e1d10f"
DESIGN = REPORT / "DESIGN.md"
DESIGN_SHA256 = "a567a8c0ac8160dede704564586477d094a559b3d4a99f87ec41d96f47acc4f0"
VERSION = "m3oe-havat-r6-20261215"

FIELD, FSD = ARMS = ("M3_HAVAT_FIELD", "M3_HAVAT_FSD")
MODEL, SEEDS, EPOCHS = r5.MODEL, r5.SEEDS, r5.EPOCHS
MODEL_BY_ARM = dict.fromkeys(ARMS, MODEL)
WD, HG = r5.WD, r5.HG
ONLINE, FAST, FROZEN_READOUTS = r5.ONLINE, r5.FAST, r5.FROZEN_READOUTS
TEACHER, TEACHER_RHO, READOUTS = r5.TEACHER, r5.TEACHER_RHO, r5.READOUTS
INPUT_ROOT, DATA_HASH = r5.INPUT_ROOT, r5.DATA_HASH
UPDATES, EXPOSURE = r5.UPDATES, r5.EXPOSURE
CELLS, COUNTS, METRICS = r5.CELLS, r5.COUNTS, r5.METRICS
TRAIN_COUNTS, VAL_COUNTS = r5.TRAIN_COUNTS, r5.VAL_COUNTS
TRAIN_POSITIVES, VAL_POSITIVES = r5.TRAIN_POSITIVES, r5.VAL_POSITIVES
PROTOCOL, IDENTITY, RUN_IDENTITY = r5.PROTOCOL, r5.IDENTITY, r5.RUN_IDENTITY
RESOURCE_FIELDS, COST_FIELDS = r5.RESOURCE_FIELDS, r5.COST_FIELDS
REFERENCE_MANIFEST, PINS = r5.REFERENCE_MANIFEST, r5.PINS
DEPENDENCY_ROOT, PYTHON, PATH_PREFIX = r5.DEPENDENCY_ROOT, r5.PYTHON, r5.PATH_PREFIX
frozen, metrics = r5.frozen, r5.metrics
require, read_json = r5.require, r5.read_json
sha_file, digest, write_json = r5.sha_file, r5.digest, r5.write_json
prioritize_dependency = r5.prioritize_dependency
load_inputs, historical_run = r5.load_inputs, r5.historical_run
PARITY_EPOCHS, CLEAN_COUNTERS = r5.PARITY_EPOCHS, r5.CLEAN_COUNTERS
fixed1_epoch_reference, verify_fixed1_parity = r5.fixed1_epoch_reference, r5.verify_fixed1_parity

WD_A2_REFERENCE_DIGEST = "bee2aed49b4f16bc46ce4fe45b85228d9ffb7a6cb5298ef975489a6d986b2046"
R5_REPORT = r5.REPORT
R5_AVAILABILITY = R5_REPORT / "tables/availability.json"
R5_AVAILABILITY_SHA256 = "05f795a57a15fabf86be539b7f544c43f06e9d4bdd11c60d840da43ea18828db"
R5_SOURCE_DIGEST = "f6eb526f740df67ef77df8c3269421ab0dc14354e33f9ef6a4814d4752b5c8c2"

LOCAL_SOURCES = ("provenance.py", "models.py", "worker.py", "examples/train.py",
                 "dispatch.py", "check_training.py", "build_tables.py")
APPROVED_DOCUMENTS = {PROMPT: PROMPT_SHA256, DESIGN: DESIGN_SHA256}
VENDOR = Path("experiments/mdmt_history_information_20261103")
V3 = VENDOR / "vendor/v3"
EMA02 = V3 / "vendor/ema02"
GA31 = EMA02 / "vendor/gradient_aug_20261031_v2/vendor_ga31"
EXTRA_DEPENDENCY_SOURCES = tuple(str(path / "__init__.py") for path in (
    VENDOR, VENDOR / "vendor", V3, V3 / "vendor", EMA02, EMA02 / "vendor",
    GA31.parent, GA31, GA31 / "utils",
)) + (str(GA31 / "utils/data.py"),)


def verify_import_origins():
    r5.verify_import_origins()
    for name, module in tuple(sys.modules.items()):
        if not (origin := getattr(module, "__file__", None)):
            continue
        if name.startswith(f"experiments.{HERE.name}."):
            require(Path(origin).resolve().is_relative_to(HERE),
                    f"Unexpected Round 6 import origin: {name} from {origin}")
        if name == VENDOR.as_posix().replace("/", ".") or name.startswith(f"experiments.{VENDOR.name}."):
            require(Path(origin).resolve().is_relative_to(DEPENDENCY_ROOT / VENDOR),
                    f"Unexpected historical vendor origin: {name} from {origin}")


def verify_r5_sources():
    """Recover the exact source manifest stored by the frozen Round 5 runs."""
    sources = r5.verify_local_sources()
    require(digest(sources) == R5_SOURCE_DIGEST, "Frozen Round 5 source manifest digest differs")
    return sources


def _verify_round_documents():
    for path, expected in APPROVED_DOCUMENTS.items():
        require(sha_file(path) == expected, f"Approved Round 6 document pin differs: {path}")
    return {str(path.relative_to(REPO)): expected for path, expected in APPROVED_DOCUMENTS.items()}


def _verify_extra_dependencies():
    pins = r5.r4.scheme1.git_blob_hashes(PINS["dependency_source_commit"], EXTRA_DEPENDENCY_SOURCES)
    for name, expected in pins.items():
        require(sha_file(DEPENDENCY_ROOT / name) == expected, f"Historical source digest differs: {name}")
    return pins


def verify_local_sources():
    verify_import_origins()
    return (verify_r5_sources() | _verify_round_documents() | _verify_extra_dependencies()
            | {str((HERE / name).relative_to(REPO)): sha_file(HERE / name) for name in LOCAL_SOURCES})


def verify_reference_receipt(receipt_path, seed):
    verify_import_origins()
    reference = r5.verify_reference_receipt(receipt_path, seed)
    require(reference["reference_hash"] == WD_A2_REFERENCE_DIGEST, "Frozen WD/A2 reference digest differs")
    return reference


def preflight():
    """Verify the approved sources, WD/A2 archives, Step 2 mirror and all 250 paired orders."""
    verify_import_origins()
    _verify_round_documents()
    verify_r5_sources()
    _verify_extra_dependencies()
    require(sha_file(R5_AVAILABILITY) == R5_AVAILABILITY_SHA256,
            f"Frozen Round 5 availability digest differs: {R5_AVAILABILITY}")
    document, groups, costs = r5.preflight()
    require(digest(document) == WD_A2_REFERENCE_DIGEST, "Frozen WD/A2 reference digest differs")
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

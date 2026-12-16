"""Authenticate Round 5 sources, frozen KuaiRand inputs and clean-path parity."""

import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from experiments.m3oe_pert_ema_r4_20261214 import provenance as r4

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REPORT = REPO / "research_report" / HERE.name
INSTANCE = r4.INSTANCE
ROUND = INSTANCE / "rounds/r007_e8d447"
PROMPT = ROUND / "prompt.md"
PROMPT_SHA256 = "db98ef84da5f9e7080d1fc6893126f9aa33d4fef09ea0faa811a943dd6cdc345"
DESIGN = REPORT / "DESIGN.md"
DESIGN_SHA256 = "15de3d36023f5d96aa6756fbca91ab6a1ec4d0d3f64110076783ed0ada28500c"
VERSION = "m3oe-havat-r5-20261215"

ARMS = ("M3_HAVAT_EMA", "M3_RESLIVE_HAVAT")
FIXED1, RESLIVE = ARMS
WD, HG = r4.WD, r4.HG
ONLINE, FAST = FROZEN_READOUTS = r4.READOUTS
TEACHER = "ema_teacher"
TEACHER_RHO = 0.9995
READOUTS = (*FROZEN_READOUTS, TEACHER)
MODEL, SEEDS, EPOCHS = r4.MODEL, r4.SEEDS, r4.EPOCHS
MODEL_BY_ARM = {FIXED1: MODEL, RESLIVE: "M3oE_ResLive"}
INPUT_ROOT, DATA_HASH = r4.INPUT_ROOT, r4.DATA_HASH
UPDATES, EXPOSURE = r4.UPDATES, r4.EXPOSURE
CELLS, COUNTS, METRICS = r4.CELLS, r4.COUNTS, r4.METRICS
TRAIN_COUNTS, VAL_COUNTS = r4.TRAIN_COUNTS, r4.VAL_COUNTS
TRAIN_POSITIVES, VAL_POSITIVES = r4.TRAIN_POSITIVES, r4.VAL_POSITIVES
PROTOCOL, IDENTITY, RUN_IDENTITY = r4.PROTOCOL, r4.IDENTITY, r4.RUN_IDENTITY
RESOURCE_FIELDS, COST_FIELDS = r4.RESOURCE_FIELDS, r4.COST_FIELDS
REFERENCE_MANIFEST, PINS = r4.REFERENCE_MANIFEST, r4.PINS
DEPENDENCY_ROOT, PYTHON, PATH_PREFIX = r4.DEPENDENCY_ROOT, r4.PYTHON, r4.PATH_PREFIX
frozen, metrics = r4.frozen, r4.metrics
require, read_json = r4.require, r4.read_json
sha_file, digest, write_json = r4.sha_file, r4.digest, r4.write_json
prioritize_dependency = r4.prioritize_dependency
load_inputs, historical_run = r4.load_inputs, r4.historical_run

LOCAL_SOURCES = ("provenance.py", "models.py", "worker.py", "examples/train.py",
                 "dispatch.py", "check_training.py", "build_tables.py")
REUSED_SOURCES = {
    "experiments/m3oe_hapsc_20261214/build_tables.py": "fc19a040a75767048538f6d41204447c3966bbf6fe328929158c955fe9571e8f",
    "experiments/m3oe_hapsc_20261214/models.py": "a967cc909a7fd279caeb08472823c51bb0e3ecfb869d47d9d0dac9134fedc5b5",
    "experiments/m3oe_hapsc_20261214/provenance.py": "0c4a106cab8a05f015760b2c01e3b26037d9ef9cdfec817de527a3e000cc7a56",
    "experiments/m3oe_hapsc_20261214/worker.py": "64404105750ab371893d7e16c266c0200ce13aa0cb28dcd43107e239920e6944",
    "experiments/m3oe_hapsc_r2_20261214/models.py": "957d607ec4a71179cd201b98244d44ddfeb8eb83b518e11da4c2c3ef023b1e9b",
    "experiments/m3oe_hapsc_r2_20261214/provenance.py": "30776c6112855d4885b02b71d441ed85ca41b66afbc5ded3048c67d9fba314ee",
    "experiments/m3oe_hapsc_r2_20261214/worker.py": "c3a627900735ef95aab189479086467028235996b148c0e4bcaea1e2479ab9c2",
    "experiments/m3oe_pert_ema_r4_20261214/build_tables.py": "596abb75944fd2cf7090118835a9d394a9da1e9d78286339d14503f29b5133b6",
    "experiments/m3oe_pert_ema_r4_20261214/models.py": "fde7949166f0d82b0d87a496a445e31d631c0b88fbc6b5946bec8c41fbc47691",
    "experiments/m3oe_pert_ema_r4_20261214/provenance.py": "72a047aeb2f66538b12450d3385790fecc66410d3668ce660d23d7b7647bc3de",
}
APPROVED_DOCUMENTS = {
    PROMPT: PROMPT_SHA256,
    DESIGN: DESIGN_SHA256,
    INSTANCE / "rounds/r004_5e842c/prompt.md": "5a0dd5f3443af2031e1b5269f4142a16a2de0e00555c92fccf1c801f2dfc5ac1",
    r4.PROMPT: r4.PROMPT_SHA256,
    **r4.PLAN_FILES,
}
PARITY_EPOCHS = (1, 3)
CLEAN_COUNTERS = ("updates", "optimizer_steps", "backward_calls", "ema_updates", "exposure_rows", "covered_rows")


def verify_import_origins():
    r4.verify_import_origins()
    packages = {Path(name).parent.name for name in REUSED_SOURCES} | {HERE.name}
    for name, module in tuple(sys.modules.items()):
        parts = name.split(".")
        if len(parts) > 2 and parts[0] == "experiments" and parts[1] in packages:
            if origin := getattr(module, "__file__", None):
                expected = REPO / "experiments" / parts[1]
                require(Path(origin).resolve().is_relative_to(expected),
                        f"Unexpected Round 5 dependency import origin: {name} from {origin}")


def _verify_approved_sources():
    verify_import_origins()
    pins = APPROVED_DOCUMENTS | {REPO / name: expected for name, expected in REUSED_SOURCES.items()}
    for path, expected in pins.items():
        require(sha_file(path) == expected, f"Approved Round 5 source pin differs: {path}")
    return {str(path.relative_to(REPO)): expected for path, expected in pins.items()}


def verify_local_sources():
    return (r4._verify_dependency_sources() | _verify_approved_sources()
            | {str((HERE / name).relative_to(REPO)): sha_file(HERE / name) for name in LOCAL_SOURCES})


def verify_reference_receipt(receipt_path, seed):
    result = r4.verify_reference_receipt(receipt_path, seed)
    raw = Path(receipt_path).read_bytes()
    document = json.loads(raw)
    require(hashlib.sha256(raw).hexdigest() == PINS["reference_manifest"]["sha256"]
            and digest(document) == result["reference_hash"],
            "Frozen reference receipt changed after verification")
    return result | {"wd_record": document["references"][WD][str(seed)]}


def fixed1_epoch_reference(wd_record, epoch):
    """Read a pinned WD epoch used to verify exact fixed1 clean-path behavior."""
    require(epoch in PARITY_EPOCHS, f"Unregistered parity epoch: {epoch}")
    path = Path(wd_record["directory"]) / f"epoch_{epoch:03d}.json"
    raw = path.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    require(sha256 == wd_record["files_sha256"][path.name], f"WD E{epoch} reference hash differs: {path}")
    rows = json.loads(raw)["rows"]
    require(tuple(row["readout"] for row in rows) == FROZEN_READOUTS, f"WD E{epoch} reference readouts differ: {path}")
    return path, sha256, {row["readout"]: row for row in rows}


def verify_fixed1_parity(wd_record, proof, rows_by_readout, train, epoch):
    path, sha256, historical = fixed1_epoch_reference(wd_record, epoch)
    clean = historical[ONLINE]
    validation_scalars = {name: {key: historical[name][key] for key in (*METRICS, *COUNTS)}
                          for name in FROZEN_READOUTS}
    expected = dict(
        passed=True, reference_path=str(path), reference_sha256=sha256, init_hash=wd_record["init_hash"],
        row_order_hash=clean["row_order_hash"], train_loss=clean["train_objective"]["loss"],
        model_hashes={name: historical[name]["model_hash"] for name in FROZEN_READOUTS},
        validation_scalars=validation_scalars,
    )
    require(proof == expected and proof["passed"] is True,
            f"Fixed1 E{epoch}: parity proof differs from frozen WD")
    require(train["train_sup_loss"] == expected["train_loss"]
            and train["row_order_hash"] == wd_record["row_order_hashes"][epoch - 1],
            f"Fixed1 E{epoch}: training loss or row order differs from frozen WD")
    for name in FROZEN_READOUTS:
        row, reference = rows_by_readout[name], historical[name]
        require(all(row[key] == reference[key] for key in ("init_hash", "model_hash", "row_order_hash"))
                and all(train[key] == reference[key] for key in CLEAN_COUNTERS)
                and all(row[key] == value for key, value in validation_scalars[name].items()),
                f"Fixed1 E{epoch}/{name}: clean counters, identity or Validation metrics differ from frozen WD")


@lru_cache(maxsize=len(SEEDS))
def reslive_init_hash(seed):
    """Independently reconstruct the seeded CPU ResLive initialization for receipt checks."""
    import torch
    from experiments.kuairand_diagnosis_20261205 import train as baseline
    from .worker import build_model

    require(seed in SEEDS, f"Unregistered ResLive seed: {seed}")
    path = INPUT_ROOT / "train_validation_inputs/kuairand/features.json"
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PINS["data"]["features_sha256"],
            f"ResLive initialization feature pin differs: {path}")
    bundle = SimpleNamespace(features=SimpleNamespace(**json.loads(raw)))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = build_model(bundle, RESLIVE)
    return baseline.state_digest(model.state_dict())


def preflight():
    """Check pinned sources, WD/A2 archives, the Step 2 mirror and all 250 orders."""
    _verify_approved_sources()
    return r4.preflight()


if __name__ == "__main__":
    document, groups, costs = preflight()
    print(json.dumps({
        "reference_hash": digest(document),
        "archive_files": sum(len(record["files_sha256"]) for archive in document["references"].values()
                             for record in archive.values()),
        "trajectories": len(costs), "validation_curves": len(groups),
        "test_access_count": document["test_access_count"],
    }, sort_keys=True))

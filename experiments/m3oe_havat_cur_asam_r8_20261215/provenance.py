"""Authenticate Round 8 sources, shared exposures and frozen Validation references."""

import hashlib
import json
import sys
from pathlib import Path

from experiments.m3oe_dsmh_cross_r7_20261215 import provenance as r7

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REPORT = REPO / "research_report" / HERE.name
INSTANCE = r7.INSTANCE
ROUND = INSTANCE / "rounds/r010_e8b079"
PROMPT = ROUND / "prompt.md"
DESIGN = REPORT / "DESIGN.md"
VERSION = "m3oe-havat-cur-asam-r8-20261215"
PROMPT_SHA256 = "822d25a8d80c215af35da1c988142ed49754ace1260e13b46421cf470e0fe5bc"
DESIGN_SHA256 = "180c20a0ec989bc411993072de9bb498d3ec658cf3432393bb5dcf12cdca5e98"

KUAI, ML, DATASETS = r7.KUAI, r7.ML, r7.DATASETS
CUR, ASAM = ARMS = ("M3_HAVAT_CUR_SWA", "M3_HAVAT_ASAM")
ARMS_BY_DATASET = dict.fromkeys(DATASETS, ARMS)
MODEL, SEEDS, EPOCHS = r7.MODEL, r7.SEEDS, r7.EPOCHS
MODEL_BY_ARM = dict.fromkeys(ARMS, MODEL)
ROSTER = tuple((dataset, arm, seed) for dataset in (ML, KUAI) for seed in SEEDS for arm in ARMS)
WD, HG = r7.WD, r7.HG
ONLINE, FAST, TEACHER, MH_LOGIT = r7.READOUTS
SLOW, SWA_WIN5 = "ema_slow", "swa_win5"
SWA = SWA_WIN5
READOUTS = (ONLINE, FAST, TEACHER, SLOW, MH_LOGIT, SWA_WIN5)
FROZEN_READOUTS = r7.FROZEN_READOUTS
FAST_RHO, TEACHER_RHO, SLOW_HALF_LIFE = 0.999, 0.9995, 3.0

INPUT_ROOT, REFERENCE_MANIFEST, PINS = r7.INPUT_ROOT, r7.REFERENCE_MANIFEST, r7.PINS
DEPENDENCY_ROOT, PYTHON, PATH_PREFIX = r7.DEPENDENCY_ROOT, r7.PYTHON, r7.PATH_PREFIX
WD_A2_REFERENCE_DIGEST, REFERENCE_DIGEST = r7.WD_A2_REFERENCE_DIGEST, r7.REFERENCE_DIGEST
R5_REPORT, R5_AVAILABILITY = r7.R5_REPORT, r7.R5_AVAILABILITY
R5_AVAILABILITY_SHA256, R5_SOURCE_DIGEST = r7.R5_AVAILABILITY_SHA256, r7.R5_SOURCE_DIGEST
R7_REPORT = r7.REPORT
R7_INCUMBENT = r7.INCUMBENT
R7_AVAILABILITY = R7_REPORT / "tables/availability.json"
R7_AVAILABILITY_SHA256 = "2fc2a048f4b601288ba2628f30fc6cace2811e6ec0cd0a5e84783d4927b52d83"
R7_SOURCE_DIGEST = "98953de5e8484d935ac3dc3a7b28788f44b54d5786286877e2e014c277733688"

TRAIN_COUNTS, VAL_COUNTS = r7.TRAIN_COUNTS, r7.VAL_COUNTS
TRAIN_POSITIVES, VAL_POSITIVES = r7.TRAIN_POSITIVES, r7.VAL_POSITIVES
EXPOSURE, UPDATES, TAIL = r7.EXPOSURE, r7.UPDATES, r7.TAIL
WEIGHT_DECAY = dict.fromkeys(DATASETS, 1e-5)
PROTOCOL = {dataset: r7.PROTOCOL[dataset] | {"weight_decay": WEIGHT_DECAY[dataset]} for dataset in DATASETS}
NONDOMAIN_DIM = r7.NONDOMAIN_DIM
PARAM_COUNTS = {KUAI: dict.fromkeys(ARMS, 1_614_254), ML: dict.fromkeys(ARMS, 773_470)}
DATA_MANIFEST, DATA_PINS, DATA_HASH = r7.DATA_MANIFEST, r7.DATA_PINS, r7.DATA_HASH
ML_RECEIPT_PINS = r7.ML_RECEIPT_PINS
ML_BASELINE_ROOT, ML_S5_ENDPOINTS, ML_HISTORY_ENDPOINTS = r7.ML_BASELINE_ROOT, r7.ML_S5_ENDPOINTS, r7.ML_HISTORY_ENDPOINTS
CELLS, COUNTS, METRICS = r7.CELLS, r7.COUNTS, r7.METRICS
IDENTITY, RUN_IDENTITY = r7.IDENTITY, r7.RUN_IDENTITY
RESOURCE_FIELDS, COST_FIELDS = r7.RESOURCE_FIELDS, r7.COST_FIELDS
PARITY_EPOCHS, CLEAN_COUNTERS = r7.PARITY_EPOCHS, r7.CLEAN_COUNTERS

frozen, metrics = r7.frozen, r7.metrics
require, read_json = r7.require, r7.read_json
sha_file, digest, write_json = r7.sha_file, r7.digest, r7.write_json
prioritize_dependency = r7.prioritize_dependency
historical_run, verify_r5_sources = r7.historical_run, r7.verify_r5_sources
load_inputs, source_config, verify_ml_receipts = r7.load_inputs, r7.source_config, r7.verify_ml_receipts
epoch_order, ordered_row_hash, order_hashes = r7.epoch_order, r7.ordered_row_hash, r7.order_hashes
kr_reference_document = r7.kr_reference_document
fixed1_epoch_reference, verify_fixed1_parity = r7.r6.fixed1_epoch_reference, r7.r6.verify_fixed1_parity

APPROVED_DOCUMENTS = {PROMPT: PROMPT_SHA256, DESIGN: DESIGN_SHA256}
LOCAL_SOURCES = ("provenance.py", "models.py", "worker.py", "examples/train.py",
                 "dispatch.py", "check_training.py", "build_tables.py")
R7_SOURCE_PINS = {
    "provenance.py": "4badfe0740745de14a032c9a65a8a0818ebc12beba5da265302ec14ec5d3a698",
    "models.py": "f0e83d0906e497eaecb3f2f63f34f02974eed03bc22602359bf485f8e4192b17",
    "worker.py": "8323afd85cea9236f47eb66542cabc6433d964df31d6ee2c67ad94a5e1b7450e",
    "examples/train.py": "89338f102f54871b97f37375cbd818abe19abbc9478ca93155e72d13adf0317f",
    "dispatch.py": "d27ff05026a9252a0d4bb05794db4a977116305dcb77dc08e10313cb4d1d0be0",
    "check_training.py": "5d9cbd1803c70e4a74768b747edcc89c40976075147d3d51c0c48ea46619f58d",
    "build_tables.py": "b7340688f16cce1b8d4404d5ad28184876c829dea133f3468ab88cca7eb2fbcf",
}
ML_BASE_INIT_HASHES = {
    2022: "8387180ab1f32c53f109695dd24a350afc17230cd2c6d15855fe45543905dadb",
    2023: "810d00921d2a131cf9585a8483ea5a0945086e15adf633c632dcb9c7172420dc",
    2024: "fbd8082cb35bc7220c90913b1d855392cc558faba430921e66bbca7d62204fb2",
    2025: "e41585664570570ea0285b3e0f9676a24eca9a7c65128b5ddfb93fcc6729b6cf",
    2026: "c30595d286fcc054ee94fd8a89957e3c1e4df6f99114b9a50e3dc51159364df1",
}


def ema_coefficients(dataset, arm):
    require(dataset in DATASETS and arm in ARMS, f"Unregistered arm: {dataset}/{arm}")
    return FAST_RHO, TEACHER_RHO, 0.5 ** (1.0 / (SLOW_HALF_LIFE * UPDATES[dataset]))


def _check_pin(path, expected):
    require(path.resolve() == path and sha_file(path) == expected, f"Frozen file SHA-256 or origin differs: {path}")


def _read_pinned_json(path, expected):
    require(path.resolve() == path, f"Unexpected file origin: {path}")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, f"Frozen file SHA-256 differs: {path}")
    return json.loads(raw)


def verify_import_origins():
    r7.verify_import_origins()
    for name, module in tuple(sys.modules.items()):
        if name.startswith(f"experiments.{HERE.name}.") and (origin := getattr(module, "__file__", None)):
            require(Path(origin).resolve().is_relative_to(HERE), f"Unexpected Round 8 import origin: {name} from {origin}")


def _verify_round_documents():
    verify_import_origins()
    for path, expected in APPROVED_DOCUMENTS.items():
        _check_pin(path, expected)
    return {str(path.relative_to(REPO)): expected for path, expected in APPROVED_DOCUMENTS.items()}


def verify_r7_sources():
    for name, expected in R7_SOURCE_PINS.items():
        _check_pin(r7.HERE / name, expected)
    sources = r7.verify_local_sources()
    require(digest(sources) == R7_SOURCE_DIGEST, "Frozen Round 7 source manifest digest differs")
    return sources


def _read_r7_availability():
    document = _read_pinned_json(R7_AVAILABILITY, R7_AVAILABILITY_SHA256)
    require(document["complete"] is True and document["split"] == "validation"
            and type(document["test_access_count"]) is int and document["test_access_count"] == 0
            and document["test_access_count_by_dataset"] == dict.fromkeys(DATASETS, 0)
            and document["source_hash"] == R7_SOURCE_DIGEST and document["reference_hash"] == REFERENCE_DIGEST,
            "Frozen Round 7 availability identity differs")
    return document


def verify_r7_incumbent():
    """Authenticate the five frozen 7R MovieLens attempts and their full Validation CSVs."""
    document = _read_r7_availability()
    attempts, locks = (
        [row for row in document[name] if row["dataset"] == ML and row["arm"] == R7_INCUMBENT]
        for name in ("attempts", "exposure_locks")
    )
    require(all(len(rows) == len(SEEDS) and {row["seed"] for row in rows} == set(SEEDS) for rows in (attempts, locks)),
            "Frozen Round 7 incumbent roster differs")
    locks = {row["seed"]: row for row in locks}
    for attempt in attempts:
        seed = attempt["seed"]
        path = R7_REPORT / "runs" / ML / R7_INCUMBENT / f"s{seed}" / "attempt1"
        require(attempt["attempt"] == path.name and attempt["path"] == str(path)
                and attempt["split"] == "validation" and attempt["test_access_count"] == 0
                and attempt["status"] == "completed" and attempt["epochs_recorded"] == len(EPOCHS)
                and attempt["validation_readouts_per_epoch"] == len(r7.READOUTS),
                f"Frozen Round 7 attempt identity differs: s{seed}")
        base = ML_BASE_INIT_HASHES[seed]
        lock = locks[seed]
        require(lock["observed_base_init_hash"] == lock["observed_full_init_hash"] == base
                and lock["expected_row_order_digest"] == lock["observed_row_order_digest"] == r7._ML_ORDER_DIGESTS[seed]
                and lock["verified_epoch_locks"] == len(EPOCHS),
                f"Frozen Round 7 exposure lock differs: s{seed}")
        identity = dict(dataset=ML, arm=R7_INCUMBENT, seed=seed, split="validation", test_access_count=0,
                        reference_hash=REFERENCE_DIGEST, source_hash=R7_SOURCE_DIGEST, data_hash=DATA_HASH[ML],
                        base_init_hash=base, init_hash=base, trajectory_id=attempt["trajectory_id"],
                        version=r7.VERSION, readouts=list(r7.READOUTS))
        manifest = _read_pinned_json(path / "run_manifest.json", attempt["manifest_sha256"])
        completion = _read_pinned_json(path / "_SUCCESS.json", attempt["completion_sha256"])
        require(all(record[key] == expected for record in (manifest, completion) for key, expected in identity.items())
                and manifest["attempt"] == str(path) and digest(manifest["local_sources"]) == R7_SOURCE_DIGEST
                and completion["complete"] is True and completion["epochs"] == len(EPOCHS)
                and completion["row_count"] == len(EPOCHS) * len(r7.READOUTS)
                and completion["csv_sha256"] == attempt["csv_sha256"]
                and FAST in completion["selected"],
                f"Frozen Round 7 attempt receipts differ: s{seed}")
        _check_pin(path / "validation_epochs.csv", attempt["csv_sha256"])
    return document


def verify_local_sources():
    round_docs = _verify_round_documents()
    sources = verify_r7_sources()
    _read_r7_availability()
    return sources | round_docs | {str(R7_AVAILABILITY.relative_to(REPO)): R7_AVAILABILITY_SHA256} | {
        str((HERE / name).relative_to(REPO)): sha_file(HERE / name) for name in LOCAL_SOURCES
    }


def base_init_hash(dataset, seed):
    """Return the pinned WD/7R initialization for the requested dataset and seed."""
    require(dataset in DATASETS and type(seed) is int and seed in SEEDS,
            f"Unregistered fixed1 initialization: {dataset}/s{seed}")
    if dataset == ML:
        return ML_BASE_INIT_HASHES[seed]
    document = r7.r6.r5.r4._reference_document(REFERENCE_MANIFEST)
    return document["references"][WD][str(seed)]["init_hash"]


def verify_reference_receipt(dataset, receipt_path, seed):
    verify_import_origins()
    reference = r7.verify_reference_receipt(dataset, receipt_path, seed)
    if dataset == ML:
        _read_r7_availability()
        init_hash = ML_BASE_INIT_HASHES[seed]
    else:
        init_hash = reference["wd_record"]["init_hash"]
    return reference | {"init_hash": init_hash}


def fixed1_parity_proof(wd_record, epoch):
    path, sha, rows = fixed1_epoch_reference(wd_record, epoch)
    clean = rows[ONLINE]
    require(all(row["init_hash"] == wd_record["init_hash"]
                and row["row_order_hash"] == wd_record["row_order_hashes"][epoch - 1] for row in rows.values()),
            f"Frozen WD Online/Fast identity differs at epoch {epoch}")
    return dict(passed=True, reference_path=str(path), reference_sha256=sha, init_hash=wd_record["init_hash"],
                row_order_hash=clean["row_order_hash"], train_loss=clean["train_objective"]["loss"],
                model_hashes={name: rows[name]["model_hash"] for name in FROZEN_READOUTS},
                validation_scalars={name: {key: rows[name][key] for key in (*METRICS, *COUNTS)} for name in FROZEN_READOUTS})


def preflight():
    """Verify pinned Round 7 references and all shared orders before an R8 run."""
    _verify_round_documents()
    verify_r7_sources()
    verify_r7_incumbent()
    return r7.preflight()


if __name__ == "__main__":
    document, groups, costs = preflight()
    print(json.dumps(dict(reference_hash=digest(document), frozen_curves=len(groups), frozen_costs=len(costs),
                          datasets=list(DATASETS), planned_trajectories=len(ROSTER), test_access_count=0), sort_keys=True))

"""Authenticate Round 7 sources, allowed splits, shared orders and frozen receipts."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from experiments.m3oe_havat_r6_20261215 import provenance as r6

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REPORT = REPO / "research_report" / HERE.name
INSTANCE = r6.INSTANCE
ROUND = INSTANCE / "rounds/r009_33cb6f"
PROMPT = ROUND / "prompt.md"
DESIGN = REPORT / "DESIGN.md"
VERSION = "m3oe-dsmh-cross-r7-20261215"
PROMPT_SHA256 = "d7eff77adcbdf2819c915f17098130a23526b372b9a8c5719a82ad1059078daa"
DESIGN_SHA256 = "3bb3d4b093a449693eb4220f2a2342f76fb87b008f5f5cf276f2391473200da3"

KUAI, ML = "kuairand", "movielens"
DATASETS = (KUAI, ML)
INCUMBENT, DS_MH, CROSS = ARMS = ("M3_HAVAT_EMA", "M3_DS_MH_HAVAT", "M3_CROSS_HAVAT")
R7R, R7A, R7B = ARMS
ARMS_BY_DATASET = {KUAI: (DS_MH, CROSS), ML: ARMS}
MODEL, SEEDS, EPOCHS = r6.MODEL, r6.SEEDS, r6.EPOCHS
MODEL_BY_ARM = {INCUMBENT: MODEL, DS_MH: MODEL, CROSS: "m3oe-cross"}
ROSTER = tuple((dataset, arm, seed) for dataset in (ML, KUAI) for seed in SEEDS for arm in ARMS_BY_DATASET[dataset])
WD, HG = r6.WD, r6.HG
ONLINE, FAST, TEACHER, MH_LOGIT = READOUTS = (r6.ONLINE, r6.FAST, r6.TEACHER, "mh_logit")
FROZEN_READOUTS = r6.FROZEN_READOUTS
INPUT_ROOT, REFERENCE_MANIFEST, PINS = r6.INPUT_ROOT, r6.REFERENCE_MANIFEST, r6.PINS
DEPENDENCY_ROOT, PYTHON, PATH_PREFIX = r6.DEPENDENCY_ROOT, r6.PYTHON, r6.PATH_PREFIX
WD_A2_REFERENCE_DIGEST = r6.WD_A2_REFERENCE_DIGEST
REFERENCE_DIGEST = "e904a8a6022f8c483c71d67f1892de9e9779bd22d4315df3956eb47de2d7f612"
R5_REPORT, R5_AVAILABILITY = r6.R5_REPORT, r6.R5_AVAILABILITY
R5_AVAILABILITY_SHA256, R5_SOURCE_DIGEST = r6.R5_AVAILABILITY_SHA256, r6.R5_SOURCE_DIGEST
CELLS, COUNTS, METRICS = r6.CELLS, r6.COUNTS, r6.METRICS
IDENTITY, RUN_IDENTITY = r6.IDENTITY, r6.RUN_IDENTITY
RESOURCE_FIELDS, COST_FIELDS = r6.RESOURCE_FIELDS, r6.COST_FIELDS
PARITY_EPOCHS, CLEAN_COUNTERS = r6.PARITY_EPOCHS, r6.CLEAN_COUNTERS
frozen, metrics = r6.frozen, r6.metrics
require, read_json = r6.require, r6.read_json
sha_file, digest, write_json = r6.sha_file, r6.digest, r6.write_json
prioritize_dependency = r6.prioritize_dependency
historical_run, verify_r5_sources = r6.historical_run, r6.verify_r5_sources

TRAIN_COUNTS = {KUAI: r6.TRAIN_COUNTS, ML: (155949, 318599, 325619)}
VAL_COUNTS = {KUAI: r6.VAL_COUNTS, ML: (27111, 35523, 37387)}
TRAIN_POSITIVES = {KUAI: r6.TRAIN_POSITIVES, ML: ((87494, 36615), (179455, 70158), (196071, 78007))}
VAL_POSITIVES = {KUAI: r6.VAL_POSITIVES, ML: ((14634, 5781), (21027, 8541), (22148, 8889))}
EXPOSURE = {dataset: sum(TRAIN_COUNTS[dataset]) for dataset in DATASETS}
UPDATES = {KUAI: r6.UPDATES, ML: 782}
TAIL = {KUAI: 116, ML: 423}
WEIGHT_DECAY = {KUAI: 1e-5, ML: 1e-4}
PROTOCOL = {
    dataset: r6.PROTOCOL | dict(weight_decay=WEIGHT_DECAY[dataset], expected_updates=len(EPOCHS) * UPDATES[dataset])
    for dataset in DATASETS
}
NONDOMAIN_DIM = {KUAI: 528, ML: 96}
PARAM_COUNTS = {KUAI: {DS_MH: 1_614_254, CROSS: 1_789_694},
                ML: {INCUMBENT: 773_470, DS_MH: 773_470, CROSS: 809_374}}

DATA_MANIFEST = INPUT_ROOT / "DATA_MANIFEST.json"
_MANIFEST_HASH = PINS["data"]["data_manifest_sha256"]
DATA_PINS = {
    KUAI: {key: PINS["data"][key] for key in (
        "data_manifest_sha256", "features_sha256", "data_hash", "exp069_data_hash",
        "array_file_sha256", "split_row_id_hashes", "split_row_fingerprints",
    )},
    ML: {
        "data_manifest_sha256": _MANIFEST_HASH,
        "features_sha256": "7918f578ae4ace8f0a008634f0b42c019762a32aeb47d390507ef028440719f2",
        "data_hash": "1cdbb70149262dd98ec8147132d8573ba4c8da9a4a12142a1df55da0f409da8b",
        "array_file_sha256": {
            "train_row_ids": "cce56fbd1b15bb6708b3d6912aaf0056bedadeac388609c0d0c3f0bd310b2471",
            "train_x": "d2f7ed6ac13360d2b2a1bd468bb6c3db4fc4beb98075c0cc6ba98d63c1e113c2",
            "train_y": "d69a0f802ca56182ff59393c69ce5fed89fdd647cd4c257a60129b6675912d8f",
            "val_row_ids": "5930142ad14d8674fdd5af27188db1675466a5fa383d46f821b7ca232c173a51",
            "val_x": "e700a7dfc6912038f04e356cff2ca0f86e97ac973cd3653a163bc63750fb31fa",
            "val_y": "dd79e306077a791e7395061d5045b9dc272020f650067afa66500d12786986fd",
        },
        "split_row_id_hashes": {
            "train": "a58f8ea1c284adad7bde05e3811c4055ba85db95613523048f613a220f93bcfe",
            "validation": "3cf4c7b1d5dab7ef3ef8d6783faecde7f580337bcdbe4e9c3af37fe1813bbea4",
        },
        "split_row_fingerprints": {
            "train": "3524e8f34c5ad86cae8ea298e95454e5d64c75f378ee9e03259e46f0ec93f154",
            "validation": "c2910f696310bbffaed6b3e921a5c54f26be9135f9052abdffb208195b60b2e6",
        },
    },
}
DATA_HASH = {dataset: DATA_PINS[dataset]["data_hash"] for dataset in DATASETS}

ML_BASELINE_ROOT = REPO / "artifacts/conditional_history_shared_update_20261122"
ML_S5_ENDPOINTS = ML_BASELINE_ROOT / "S5/endpoints.csv"
ML_HISTORY_ENDPOINTS = ML_BASELINE_ROOT / "tables/A_HISTORY/endpoints.csv"
ML_RECEIPT_PINS = {
    ML_S5_ENDPOINTS: "81c49bdef44e121e11538761327b296b122879e62f56bd02aecf0861c9439f32",
    ML_HISTORY_ENDPOINTS: "7d22cf5c76480d40108dfea4b73bce5f6a380fa3bf21b4923445bd534c77b570",
}

_SOURCE_PROTOCOL = str(r6.GA31 / "resolved_protocol.json")
APPROVED_DOCUMENTS = {PROMPT: PROMPT_SHA256, DESIGN: DESIGN_SHA256}
LOCAL_SOURCES = ("provenance.py", "models.py", "worker.py", "examples/train.py",
                 "dispatch.py", "check_training.py", "build_tables.py")
R6_SOURCE_PINS = {
    "provenance.py": "1d6b53ff3a6d8b4eae186b0d4377557526c1f65762f78b5c0720f4c9f761ba9b",
    "worker.py": "5cbe807dd65d74ccd8d9db843a39d8b9514e3005551198b55e194afd0dd28314",
    "build_tables.py": "37fdf6a19dc18b8b2abd871d6d6162a7d00865e59b3d6b4ec1d3134d09fcf76d",
    "examples/train.py": "431676f8dcc67fda8d4d181f1fe5e14ac51bc30d76d94e369e82616ec1cd6886",
    "dispatch.py": "d614d8a28192d1ec31431c274115980739f830f806316f99711ff0065c0a80ad",
    "check_training.py": "4e2ef23ece62675aa42d3bd584c007d3eba647980d3b8f0fe9b545ed8885e0f6",
    "models.py": "28c0e8856fdce1608f8bb996cdb7925bb3b7c7ff0e1eff7f4b3d506eb471001f",
}
_ORDER_KEY = "m3oe-dsmh-cross-r7-20261215|movielens|row_order"
_ML_ORDER_DIGESTS = {
    2022: "20120f284430b3cbaa07f6a05e920332c6bc2890c7f1b8e917751f27e214e73f",
    2023: "f79ffafaa7f9e1a5443ab5edfdc0c23bf25b40748453d1b6889780b091e17f98",
    2024: "6d98005af1daffc74de3b36c662169327034218e1b7f0a666c8d951ba6b2f073",
    2025: "d0e2960521d737880830ffb1c31cea46739cfb15ac61552e6caa508c51b0066a",
    2026: "5af5f8bed0a64809edf0b77a8fb30365892286de555bee003fbcbb806b731d63",
}


def ema_coefficients(dataset, arm):
    require(dataset in DATASETS and arm in ARMS_BY_DATASET[dataset], f"Unregistered arm: {dataset}/{arm}")
    if arm == INCUMBENT:
        return 0.999, 0.9995
    return tuple(0.5 ** (1 / (tau * UPDATES[dataset])) for tau in (0.5, 2.5))


def _check_pin(path, expected):
    require(not path.is_symlink() and sha_file(path) == expected, f"Frozen file SHA-256 differs: {path}")


def _read_pinned_json(path, expected):
    require(not path.is_symlink(), f"Unexpected symlink: {path}")
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, f"Frozen file SHA-256 differs: {path}")
    return json.loads(raw)


def verify_import_origins():
    r6.verify_import_origins()
    for name, module in tuple(sys.modules.items()):
        if name.startswith(f"experiments.{HERE.name}.") and (origin := getattr(module, "__file__", None)):
            require(Path(origin).resolve().is_relative_to(HERE), f"Unexpected Round 7 import origin: {name} from {origin}")


def _verify_round_pins():
    verify_import_origins()
    pins = APPROVED_DOCUMENTS | {r6.HERE / name: sha for name, sha in R6_SOURCE_PINS.items()} | {r6.DESIGN: r6.DESIGN_SHA256}
    for path, expected in pins.items():
        _check_pin(path, expected)
    return {str(path.relative_to(REPO)): expected for path, expected in pins.items()}


def verify_local_sources():
    pins = _verify_round_pins()
    return r6.verify_local_sources() | pins | {
        str((HERE / name).relative_to(REPO)): sha_file(HERE / name) for name in LOCAL_SOURCES
    }


def source_config():
    verify_import_origins()
    return _read_pinned_json(DEPENDENCY_ROOT / _SOURCE_PROTOCOL, PINS["dependency_files_sha256"][_SOURCE_PROTOCOL])


def verify_ml_receipts():
    for path, expected in ML_RECEIPT_PINS.items():
        _check_pin(path, expected)
    return {str(path): expected for path, expected in ML_RECEIPT_PINS.items()}


def load_inputs(dataset, data_root=INPUT_ROOT, *, train_only=False):
    """Load the frozen, explicitly named cache entries and authenticate both populations."""
    import numpy as np

    require(dataset in DATASETS, f"Unregistered dataset: {dataset}")
    root = Path(data_root)
    require(root.is_absolute() and root.resolve() == INPUT_ROOT.resolve(), f"Expected frozen data root {INPUT_ROOT}")
    directory = INPUT_ROOT / "train_validation_inputs" / dataset
    require(directory.resolve() == directory, f"Unexpected cache directory origin: {directory}")
    pins = DATA_PINS[dataset]
    manifest = _read_pinned_json(DATA_MANIFEST, pins["data_manifest_sha256"])[dataset]
    require(manifest["include_test"] is False and manifest["preprocessing_fit"] == "train_only"
            and manifest["dataset"] == dataset and manifest["split_id"] == "original"
            and all(manifest[key] == pins[key] for key in ("data_hash", "split_row_id_hashes", "split_row_fingerprints")),
            f"Frozen split manifest differs: {dataset}")
    if dataset == KUAI:
        identity = frozen.LOCK["data"]
        require(all(manifest[key] == value for key, value in identity.items()
                    if key not in ("exp069_data_hash", "exp069_cache_sha256"))
                and pins["array_file_sha256"] == identity["exp069_cache_sha256"],
                "Frozen KuaiRand input identity differs")
    features = _read_pinned_json(directory / "features.json", pins["features_sha256"])
    require(features == manifest["features"] and features["columns"][-1] == features["domain_column"] == "domain_indicator"
            and features["embedding_dim"] == 16 and features["oov_index"] == 0
            and 16 * (len(features["sparse_columns"]) - 1) == NONDOMAIN_DIM[dataset],
            f"Frozen feature layout differs: {dataset}")

    arrays = dict.fromkeys(pins["array_file_sha256"])
    splits = [("train", "train", TRAIN_COUNTS[dataset], TRAIN_POSITIVES[dataset])]
    if not train_only:
        splits.append(("validation", "val", VAL_COUNTS[dataset], VAL_POSITIVES[dataset]))
    for split, prefix, counts, positives in splits:
        rows = sum(counts)
        require(manifest["split_rows"][split] == rows, f"Frozen row count differs: {dataset}/{split}")
        for suffix, shape, dtype in (
            ("x", (rows, len(features["columns"])), "float32"),
            ("y", (rows, 2), "float32"),
            ("row_ids", (rows,), "int64"),
        ):
            key = f"{prefix}_{suffix}"
            path = directory / f"{split}_{suffix}.npy"
            _check_pin(path, pins["array_file_sha256"][key])
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            require(array.shape == shape and array.dtype == np.dtype(dtype), f"Frozen array geometry differs: {path}")
            expected = pins["split_row_id_hashes"][split] if suffix == "row_ids" else manifest["array_hashes"][key]
            actual = frozen.row_ids_hash(array) if suffix == "row_ids" else frozen.array_hash(array)
            require(actual == expected, f"Frozen array content identity differs: {path}")
            arrays[key] = array
        x, y, row_ids = (arrays[f"{prefix}_{suffix}"] for suffix in ("x", "y", "row_ids"))
        domain_masks = tuple(x[:, -1] == domain for domain in range(3))
        require(tuple(int(mask.sum()) for mask in domain_masks) == counts
                and tuple(tuple(y[mask].sum(axis=0)) for mask in domain_masks) == positives,
                f"Frozen domain or task populations differ: {dataset}/{split}")
        require(frozen.split_row_fingerprint(x, y, row_ids) == pins["split_row_fingerprints"][split],
                f"Frozen split row fingerprint differs: {dataset}/{split}")
    return SimpleNamespace(dataset=dataset, features=SimpleNamespace(**features), metadata=pins, **arrays,
                           x_train=arrays["train_x"], y_train=arrays["train_y"], train_ids=arrays["train_row_ids"],
                           x_val=arrays["val_x"], y_val=arrays["val_y"], val_ids=arrays["val_row_ids"])


def train_churn(dataset, train_x, features):
    """Compute temporal overlap from only the original Train-order features."""
    import numpy as np

    require(dataset in DATASETS and features.dataset == dataset
            and train_x.shape == (EXPOSURE[dataset], len(features.columns)), f"Unexpected Train churn inputs: {dataset}")
    early_end = len(train_x) * 4 // 5
    late_rows = len(train_x) - early_end
    result = []
    for name in features.sparse_columns:
        if name == features.domain_column:
            continue
        column = features.columns.index(name)
        early, late = train_x[:early_end, column], train_x[early_end:, column]
        unseen = int(np.count_nonzero(~np.isin(late, np.unique(early))))
        churn = unseen / late_rows
        p_sup, p_aux = (min(0.25, 0.25 * churn), min(0.60, 0.75 * churn)) if churn >= 0.02 else (0., 0.)
        result.append(dict(field=name, column=column, late_rows=late_rows, unseen_rows=unseen, c=churn,
                           p_sup=p_sup, p_aux=p_aux))
    return tuple(result)


compute_churn = train_churn


def epoch_order(dataset, seed, epoch, bundle=None):
    """Return a private CPU permutation shared across same-dataset arms."""
    require(dataset in DATASETS and seed in SEEDS and epoch in EPOCHS,
            f"Unregistered row order: {dataset}/s{seed}/E{epoch}")
    size = EXPOSURE[dataset]
    if bundle is not None:
        require(bundle.dataset == dataset and len(bundle.train_row_ids) == size, f"Unexpected order population: {dataset}")
    if dataset == KUAI:
        from experiments.kuairand_diagnosis_20261205 import train as baseline

        return baseline.epoch_order(seed, size, epoch, None)

    import torch

    key = f"{_ORDER_KEY}|{seed}|{epoch}".encode()
    private_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    generator = torch.Generator(device="cpu").manual_seed(private_seed)
    return torch.randperm(size, generator=generator, device="cpu", dtype=torch.int64)


def ordered_row_hash(dataset, order, bundle):
    require(bundle.dataset == dataset and len(order) == EXPOSURE[dataset], f"Unexpected hashed order: {dataset}")
    return frozen.bytes_sha(bundle.train_row_ids[order])


def order_hashes(dataset, seed, bundle=None):
    if bundle is None:
        bundle = load_inputs(dataset, train_only=True)
    if dataset == KUAI:
        return [ordered_row_hash(dataset, epoch_order(dataset, seed, epoch, bundle), bundle) for epoch in EPOCHS]

    import torch

    # The CPU batch of permutations is faster without a large OpenMP team for each one.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return [ordered_row_hash(dataset, epoch_order(dataset, seed, epoch, bundle), bundle) for epoch in EPOCHS]
    finally:
        torch.set_num_threads(threads)


def _pinned_ml_orders(seed, bundle=None):
    orders = order_hashes(ML, seed, bundle)
    require(digest(orders) == _ML_ORDER_DIGESTS[seed], f"Frozen MovieLens order digest differs: s{seed}")
    return orders


def _ml_reference(bundle):
    return dict(data=DATA_PINS[ML], split="validation", test_access_count=0, endpoints_sha256=verify_ml_receipts(),
                order_generator=dict(name="torch.randperm", device="cpu", key_prefix=_ORDER_KEY,
                                     seed_hash="SHA-256 first 8 bytes interpreted as unsigned big-endian",
                                     hash_payload="contiguous ordered int64 row IDs"),
                row_order_hashes={str(seed): _pinned_ml_orders(seed, bundle) for seed in SEEDS})


def kr_reference_document(document):
    """Recover the byte-independent canonical receipt consumed by Round 6."""
    return {key: value for key, value in document.items() if key != ML}


def verify_reference_receipt(dataset, receipt_path, seed):
    verify_import_origins()
    require(dataset in DATASETS and seed in SEEDS, f"Unregistered candidate seed: {dataset}/s{seed}")
    verify_ml_receipts()
    if dataset == KUAI:
        reference = r6.verify_reference_receipt(receipt_path, seed)
        orders = reference["wd_record"]["row_order_hashes"]
    else:
        require(digest(r6.r5.r4._reference_document(receipt_path)) == WD_A2_REFERENCE_DIGEST,
                "Frozen WD/A2 reference digest differs")
        reference = {}
        orders = _pinned_ml_orders(seed)
    return reference | dict(reference_hash=REFERENCE_DIGEST, kr_reference_hash=WD_A2_REFERENCE_DIGEST,
                            row_order_hashes=orders, order_hashes=dict(zip(EPOCHS, orders, strict=True)))


def fixed1_epoch_reference(wd_record, epoch):
    path, sha, rows = r6.fixed1_epoch_reference(wd_record, epoch)
    return path, sha, {ONLINE: rows[ONLINE]}


def _fixed1_proof(wd_record, epoch):
    path, sha, rows = fixed1_epoch_reference(wd_record, epoch)
    row = rows[ONLINE]
    require(row["init_hash"] == wd_record["init_hash"] and row["row_order_hash"] == wd_record["row_order_hashes"][epoch - 1],
            f"Frozen WD online reference identity differs at epoch {epoch}")
    proof = dict(passed=True, reference_path=str(path), reference_sha256=sha, init_hash=wd_record["init_hash"],
                 row_order_hash=row["row_order_hash"], train_loss=row["train_objective"]["loss"],
                 model_hashes={ONLINE: row["model_hash"]},
                 validation_scalars={ONLINE: {key: row[key] for key in (*METRICS, *COUNTS)}})
    return proof, row


def fixed1_parity_proof(wd_record, epoch):
    return _fixed1_proof(wd_record, epoch)[0]


def verify_fixed1_parity(wd_record, proof, rows_by_readout, train, epoch):
    expected, reference = _fixed1_proof(wd_record, epoch)
    require(proof == expected and proof["passed"] is True, f"KR 7A E{epoch}: online parity proof differs from frozen WD")
    require(train["train_sup_loss"] == expected["train_loss"] and train["row_order_hash"] == expected["row_order_hash"],
            f"KR 7A E{epoch}: training loss or row order differs from frozen WD")
    online = rows_by_readout[ONLINE]
    require(all(online[key] == reference[key] for key in ("init_hash", "model_hash", "row_order_hash", *METRICS, *COUNTS))
            and all(train[key] == reference[key] for key in CLEAN_COUNTERS),
            f"KR 7A E{epoch}: clean counters, online model identity or Validation metrics differ from frozen WD")


def preflight():
    """Audit frozen R6 references and orders, then authenticate the MovieLens provenance."""
    _verify_round_pins()
    kr, groups, costs = r6.preflight()
    document = kr | {ML: _ml_reference(load_inputs(ML))}
    require(digest(document) == REFERENCE_DIGEST, "Frozen Round 7 reference digest differs")
    return document, groups, costs

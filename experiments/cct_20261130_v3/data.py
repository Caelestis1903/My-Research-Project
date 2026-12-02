"""Verify and bind the frozen natural Train/Validation population."""
import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.conditional_information_momentum_20261102_v3.vendor.ema02.vendor.gradient_aug_20261031_v2.vendor_ga31 import audited_data as source

from .projection import ProjectionSchema, digest

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "research_plans/26-11-30_v3"
OUTPUT = ROOT / "artifacts/cct_20261130_v3"
ARCHIVED = Path("/home/xzf/Code/phase0-3/artifacts/history_information_20261124/train_validation_inputs")
CORROBORATION = ROOT / "artifacts/three_directions_20261128/DATA_AUDIT.json"
SCHEMA_CORROBORATION = ROOT / "artifacts/conditional_history_shared_update_20261122"
STUDY = "cct_20261130_v3"
SPLITS = ("train", "validation")
FIELDS = ("x", "y", "row_ids")
CACHE_FILES = ("features.json", *(f"{split}_{field}.npy" for split in SPLITS for field in FIELDS))


@dataclass(frozen=True)
class TrainValidation:
    dataset: str
    features: source.FeatureSchema
    train_x: np.ndarray
    train_y: np.ndarray
    train_row_ids: np.ndarray
    val_x: np.ndarray
    val_y: np.ndarray
    val_row_ids: np.ndarray
    identity: dict
    domain_num: int = 3
    task_num: int = 2

    @property
    def data_hash(self):
        return self.identity["data_hash"]


def _read(path):
    return json.loads(path.read_text())


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _pinned(dataset, plan):
    return (_read(plan / "protocol.json")["datasets"][dataset],
            _read(plan / "source_manifest.json")["expected_train_validation_identities"][dataset])


def _verified_bundle(dataset, cache, frozen, pinned, raw_sha256):
    features = source.FeatureSchema(**_read(cache / "features.json"))
    projection = ProjectionSchema.from_features(features)
    expected_columns = source.MOVIELENS_COLUMNS if dataset == "movielens" else source.KUAIRAND_FEATURE_COLUMNS
    expected_dense = ("age",) if dataset == "movielens" else ()
    if (features.dataset != dataset or tuple(features.columns) != expected_columns
            or tuple(features.dense_columns) != expected_dense or features.embedding_dim != 16
            or features.oov_index != 0 or projection.fields[-1] !=
            ("domain_indicator", projection.width - 3, 3)):
        raise ValueError(f"{dataset} frozen FeatureSchema mismatch")
    kept, identity = [], dict(dataset=dataset, split_id="original", raw_sha256=raw_sha256,
                             array_hashes={}, split_row_id_hashes={}, split_row_fingerprints={},
                             split_rows={}, features=features.as_dict(), encoder_hash=features.encoder_hash,
                             scaler_hash=features.scaler_hash, schema_hash=projection.schema_hash, include_test=False, preprocessing_fit="train_only")
    for split in SPLITS:
        x, y, ids = arrays = tuple(np.load(cache / f"{split}_{field}.npy", mmap_mode="r", allow_pickle=False)
                                   for field in FIELDS)
        if (x.dtype != np.float32 or y.dtype != np.float32 or ids.dtype != np.int64 or ids.ndim != 1
                or x.shape != (len(ids), len(features.columns)) or y.shape != (len(ids), 2)
                or len(ids) != frozen[f"{split}_rows"] or any(a.flags.writeable for a in arrays)
                or not np.isin(y, (0, 1)).all() or not np.isin(x[:, -1], (0, 1, 2)).all()):
            raise ValueError(f"Malformed {dataset}/{split} frozen arrays")
        prefix = "val" if split == "validation" else split
        identity["array_hashes"].update({f"{prefix}_x": source.array_hash(x), f"{prefix}_y": source.array_hash(y)})
        identity["split_row_id_hashes"][split] = source.row_ids_hash(ids)
        identity["split_row_fingerprints"][split] = source.split_row_fingerprint(x, y, ids)
        identity["split_rows"][split] = len(ids)
        kept.extend(arrays)
    identity["train_domain_counts"] = np.bincount(kept[0][:, -1].astype(np.int64), minlength=3).tolist()
    if identity["train_domain_counts"] != frozen["train_domain_counts"]:
        raise ValueError(f"{dataset} frozen domain population mismatch")
    for key in ("raw_sha256", "array_hashes", "split_row_id_hashes", "split_row_fingerprints",
                "encoder_hash", "scaler_hash"):
        if identity[key] != pinned[key]:
            raise ValueError(f"{dataset} frozen data identity mismatch: {key}")
    identity["data_hash"] = digest(identity)
    return TrainValidation(dataset, features, *kept, identity)


def load_train_validation(dataset, audit_path=None, *, plan=None, cache_root=None):
    plan = Path(plan) if plan is not None else PLAN
    frozen, pinned = _pinned(dataset, plan)
    raw = Path(frozen["raw_csv"])
    if audit_path is None:
        cache = (Path(cache_root) if cache_root is not None else ARCHIVED) / dataset
        return _verified_bundle(dataset, cache, frozen, pinned, file_hash(raw))
    receipt = _read(Path(audit_path))
    expected = receipt["datasets"][dataset]
    cache = Path(expected["cache"])
    if (receipt["study_id"] != STUDY or receipt["status"] != "TRAIN_VALIDATION_VERIFIED"
            or not cache.is_absolute() or expected["test_loaded"] is not False
            or expected["raw_path"] != str(raw)
            or receipt["plan_manifest_sha256"] != file_hash(plan / "source_manifest.json")):
        raise ValueError("Train/Validation audit identity mismatch")
    bundle = _verified_bundle(dataset, cache, frozen, pinned, expected["raw_sha256"])
    if any(expected[key] != value for key, value in bundle.identity.items()):
        raise ValueError(f"{dataset} cache does not match the Train/Validation audit")
    return bundle


def prepare_train_validation_cache(plan=None, output=None, *, cache_root=None):
    plan = Path(plan) if plan is not None else PLAN
    dest = Path(output) if output is not None else OUTPUT
    audit = dest if dest.suffix == ".json" else dest / "DATA_AUDIT.json"
    audit.parent.mkdir(parents=True, exist_ok=True)
    report = dict(study_id=STUDY, status="TRAIN_VALIDATION_VERIFIED", datasets={},
                  plan_manifest_sha256=file_hash(plan / "source_manifest.json"),
                  cache_allowlist=list(CACHE_FILES))
    historical = _read(CORROBORATION)["datasets"] if CORROBORATION.exists() else {}
    for dataset in _read(plan / "protocol.json")["datasets"]:
        frozen, pinned = _pinned(dataset, plan)
        raw = Path(frozen["raw_csv"])
        sha256 = file_hash(raw)
        if sha256 != pinned["raw_sha256"]:
            raise ValueError(f"{dataset} frozen raw CSV hash mismatch")
        cache = (Path(cache_root) if cache_root is not None else ARCHIVED) / dataset
        rebuilt = False
        if not all((cache / name).is_file() for name in CACHE_FILES):
            cache = audit.parent / "train_validation_inputs" / dataset
            if not all((cache / name).is_file() for name in CACHE_FILES):
                _rebuild(dataset, cache, frozen, pinned, sha256)
                rebuilt = True
        bundle = _verified_bundle(dataset, cache, frozen, pinned, sha256)
        if dataset in historical:
            for key in ("split_rows", "split_row_fingerprints", "split_row_id_hashes", "raw_sha256",
                        "train_domain_counts"):
                if bundle.identity[key] != historical[dataset][key]:
                    raise ValueError(f"{dataset} archived population differs: {key}")
            schema_receipt = SCHEMA_CORROBORATION / f"{dataset}_data_identity.json"
            if schema_receipt.exists() and bundle.features.as_dict() != _read(schema_receipt)["features"]:
                raise ValueError(f"{dataset} archived feature vocabulary or offsets differ")
        report["datasets"][dataset] = dict(bundle.identity, cache=str(cache.resolve()), raw_path=str(raw),
                                           test_loaded=False, rebuilt=rebuilt)
    with tempfile.NamedTemporaryFile("w", dir=audit.parent, delete=False) as output_file:
        json.dump(report, output_file, sort_keys=True, indent=2)
        output_file.write("\n")
    Path(output_file.name).replace(audit)
    return report


def _rebuild(dataset, cache, frozen, pinned, sha256):
    train_end = frozen["train_rows"]
    val_end = train_end + frozen["validation_rows"]
    raw = Path(frozen["raw_csv"])
    if dataset == "movielens":
        rows = pd.read_csv(raw, nrows=val_end)
        rows["cate_id"] = rows["genres"].astype(str).str.split("|").str[0]
        rows["domain_indicator"] = rows["age"].map({age: i for i, ages in enumerate(frozen["domains"])
                                                    for age in ages})
        rows["click"] = (rows["rating"].astype(int) > 3).astype(np.float32)
        rows["like"] = (rows["rating"].astype(int) > 4).astype(np.float32)
        columns, sparse, dense = source.MOVIELENS_COLUMNS, source.MOVIELENS_SPARSE_COLUMNS, ("age",)
        vocab = {c: source._fit_vocab(rows[c].iloc[:train_end]) for c in sparse if c != "domain_indicator"}
        ages = rows["age"].to_numpy(np.float64)
        low, high = float(ages[:train_end].min()), float(ages[:train_end].max())
        scale = dict(age_min=low, age_max=high)
        x = np.empty((len(rows), len(columns)), dtype=np.float32)
        for i, col in enumerate(columns):
            if col == "age":
                x[:, i] = (ages - low) / (high - low) if high != low else 0
            elif col == "domain_indicator":
                x[:, i] = rows[col].to_numpy()
            else:
                x[:, i] = source._apply_vocab(rows[col], vocab[col])
        y = rows[["click", "like"]].to_numpy(np.float32)
    else:
        columns, sparse, dense = source.KUAIRAND_FEATURE_COLUMNS, source.KUAIRAND_SPARSE_COLUMNS, ()
        cols = [name for name in source.KUAIRAND_SOURCE_COLUMNS if name != "tab"]
        strings = {"user_active_degree", "follow_user_num_range", "fans_user_num_range", "friend_user_num_range",
                   "register_days_range", "video_type", "upload_dt", "upload_type", "tag"}
        labels = ["is_click", "long_view"]
        kwargs = dict(usecols=list(source.KUAIRAND_SOURCE_COLUMNS) + labels, chunksize=250_000)
        kwargs["dtype"] = dict.fromkeys(["tab", *labels], "int8")
        for col in cols:
            float_column = col.startswith("onehot_feat") or col in ("server_width", "server_height", "music_type")
            kwargs["dtype"][col] = "string" if col in strings else "float32" if float_column else "int32"
        values = {col: set() for col in cols}
        for chunk in pd.read_csv(raw, nrows=train_end, **kwargs):
            for col in cols:
                values[col].update(map(source._safe_value, chunk[col].tolist()))
        vocab = {col: {value: j for j, value in enumerate(sorted(values[col]), 1)} for col in cols}
        x = np.empty((val_end, len(columns)), dtype=np.float32)
        y = np.empty((val_end, 2), dtype=np.float32)
        offset = 0
        for chunk in pd.read_csv(raw, nrows=val_end, **kwargs):
            end = offset + len(chunk)
            for i, col in enumerate(cols):
                x[offset:end, i] = source._apply_vocab(chunk[col], vocab[col])
            x[offset:end, -1] = chunk["tab"].map({0: 0, 1: 1, 4: 2}).to_numpy()
            y[offset:end] = chunk[labels].to_numpy(np.float32)
            offset = end
        if offset != val_end:
            raise ValueError("Incomplete KuaiRand Train/Validation source")
        scale = {}
    schema = source._feature_schema(dataset, columns, dense, sparse,
                                    {col: len(vocab[col]) + 1 if col in vocab else 3 for col in sparse},
                                    vocab, scale)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache.parent) as tmp:
        stage = Path(tmp) / dataset
        stage.mkdir()
        (stage / "features.json").write_text(json.dumps(schema.as_dict()))
        for split, (start, stop) in zip(SPLITS, ((0, train_end), (train_end, val_end))):
            for field, values in zip(FIELDS, (x[start:stop], y[start:stop], np.arange(start, stop, dtype=np.int64))):
                np.save(stage / f"{split}_{field}.npy", values, allow_pickle=False)
        _verified_bundle(dataset, stage, frozen, pinned, sha256)
        try:
            stage.rename(cache)
        except OSError:
            if not all((cache / name).is_file() for name in CACHE_FILES):
                raise


def _read_test(dataset, plan=None):
    """Private loader for a caller that has verified the complete Test gate."""
    frozen, pinned = _pinned(dataset, Path(plan) if plan is not None else PLAN)
    raw = Path(frozen["raw_csv"])
    if file_hash(raw) != pinned["raw_sha256"]:
        raise ValueError("Authorized Test raw source has changed")
    loader = source._load_movielens_base if dataset == "movielens" else source._load_kuairand_base
    bundle = loader(str(raw), "natural", 2022)
    source_meta = _read(ROOT / pinned["source"])["datasets"][dataset]
    if (bundle.features.encoder_hash != pinned["encoder_hash"] or bundle.features.scaler_hash != pinned["scaler_hash"]
            or bundle.split_fingerprints()["test"] != source_meta["split_row_fingerprints"]["test"]
            or bundle.row_id_fingerprints()["test"] != source_meta["split_row_id_hashes"]["test"]
            or source.array_hash(bundle.test_x) != source_meta["array_hashes"]["test_x"]
            or source.array_hash(bundle.test_y) != source_meta["array_hashes"]["test_y"]):
        raise ValueError("Authorized Test frozen identity mismatch")
    return bundle.features, bundle.test_x, bundle.test_y, bundle.test_row_ids

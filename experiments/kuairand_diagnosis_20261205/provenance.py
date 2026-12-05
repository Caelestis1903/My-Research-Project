"""Verify the frozen source closure and load only the authorized KuaiRand inputs."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments.mdmt_history_information_20261103.vendor.v3.vendor.ema02.vendor.gradient_aug_20261031_v2.vendor_ga31.audited_data import (
    array_hash, row_ids_hash, split_row_fingerprint,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
INPUT_ROOT = Path("/home/xzf/Code/phase0-3/artifacts/history_information_20261124")
RECSTUDIO = Path("/home/xzf/.cache/cct_20261130_v3/upstream/recstudio")
LOCK = json.loads((HERE / "SOURCE_LOCK.json").read_text())
TRAIN_COUNTS = (172782, 1743898, 89452)
VAL_COUNTS = (2692, 246232, 1843)
VAL_POSITIVES = ((245, 101), (51644, 27460), (1063, 829))


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bytes_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def verify_local_sources():
    files = LOCK["runtime_source_files"].copy()
    for relpath, expected in files.items():
        if sha_file(REPO / relpath) != expected:
            raise ValueError(f"Pinned source digest differs: {relpath}")
    for name in ("train.py", "provenance.py", "sources.py", "SOURCE_LOCK.json"):
        path = HERE / name
        files[str(path.relative_to(REPO))] = sha_file(path)
    return files


def load_inputs():
    directory = INPUT_ROOT / "train_validation_inputs" / "kuairand"
    manifest = json.loads((INPUT_ROOT / "DATA_MANIFEST.json").read_text())["kuairand"]
    identity = LOCK["data"]
    for key in identity.keys() - {"exp069_data_hash", "exp069_cache_sha256"}:
        if manifest[key] != identity[key]:
            raise ValueError(f"Current KuaiRand input manifest differs: {key}")
    features = json.loads((directory / "features.json").read_text())
    if (features != identity["features"] or len(features["columns"]) != 34
            or features["columns"][-1] != "domain_indicator"
            or features["columns"] != features["sparse_columns"]
            or features["dense_columns"]):
        raise ValueError("Unexpected KuaiRand feature schema")

    arrays = {}
    for split, prefix, counts in (
        ("train", "train", TRAIN_COUNTS), ("validation", "val", VAL_COUNTS),
    ):
        rows = sum(counts)
        for suffix, shape, dtype in (
            ("x", (rows, 34), "float32"), ("y", (rows, 2), "float32"),
            ("row_ids", (rows,), "int64"),
        ):
            key = f"{prefix}_{suffix}"
            path = directory / f"{split}_{suffix}.npy"
            if path.is_symlink() or sha_file(path) != identity["exp069_cache_sha256"][key]:
                raise ValueError(f"EXP069 input file digest differs: {path}")
            data = np.load(path, mmap_mode="r", allow_pickle=False)
            if data.shape != shape or data.dtype != np.dtype(dtype):
                raise ValueError(f"Unexpected input shape or dtype: {path}")
            hashed = (row_ids_hash(data) if suffix == "row_ids" else array_hash(data))
            expected = (identity["split_row_id_hashes"][split] if suffix == "row_ids"
                        else identity["array_hashes"][key])
            if hashed != expected:
                raise ValueError(f"Canonical input digest differs: {path}")
            arrays[key] = data
        x, y, row_ids = (arrays[f"{prefix}_{suffix}"] for suffix in ("x", "y", "row_ids"))
        domain = x[:, -1]
        if tuple(int((domain == d).sum()) for d in range(3)) != counts:
            raise ValueError(f"Unexpected {split} domain counts")
        if split_row_fingerprint(x, y, row_ids) != identity["split_row_fingerprints"][split]:
            raise ValueError(f"Unexpected {split} row fingerprint")
    if tuple(tuple(arrays["val_y"][arrays["val_x"][:, -1] == d].sum(axis=0))
             for d in range(3)) != VAL_POSITIVES:
        raise ValueError("Unexpected Validation positive counts")
    return SimpleNamespace(features=SimpleNamespace(**features), **arrays)

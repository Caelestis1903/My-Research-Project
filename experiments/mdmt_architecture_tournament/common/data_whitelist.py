"""Verify the pinned Train/Validation arrays before constructing any tensors."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from .config import DATA_HASHES, DATA_MANIFEST, FILE_HASHES, HOLDOUT, INPUT_FILES, MANIFEST_HASH, OFFICIAL

_HOLDOUT_QUOTAS = (7854, 0, 429, 356, 54215, 35, 10651, 22294, 1710, 4, 595, 2164)
_FIT_HASH = "3adcbe4d0acf60d6c121193ab49f4dc98b0a9f0042e337869cb33bc134a90f3a"
_HOLDOUT_HASH = "f07fcc71b7c683b820a5f7ddc28793fd334fff6df24d31a41f8f52de13d1720c"


@dataclass(frozen=True)
class Split:
    x: np.ndarray
    y: np.ndarray
    row_ids: np.ndarray
    indices: np.ndarray
    row_id_hash: str
    supports: dict


@dataclass(frozen=True)
class DatasetBundle:
    dataset_spec: dict
    data_hash: str
    fit: Split
    evaluation: Split
    valid_cells: np.ndarray
    file_hashes: dict
    test_access_count: int = 0


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_hash(*arrays):
    hasher = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        hasher.update(str(array.dtype).encode("ascii"))
        hasher.update(str(array.shape).encode("ascii"))
        hasher.update(memoryview(array).cast("B"))
    return hasher.hexdigest()


def _verified_path(path, digest):
    if path.resolve(strict=True) != path:
        raise ValueError(f"Frozen input path identity changed for {path.name}")
    if file_sha256(path) != digest:
        raise ValueError(f"Frozen file SHA-256 mismatch for {path.name}")
    return path


def _verify_arrays(x, y, ids, manifest, split):
    schema = manifest["features"]
    count = manifest["split_rows"][split]
    if (x.shape != (count, len(schema["columns"])) or x.dtype != np.float32
        or y.shape != (count, 2) or y.dtype != np.float32
        or ids.shape != (count,) or ids.dtype != np.int64):
        raise ValueError(f"Invalid array shape or dtype in {split}")
    prefix = "val" if split == "validation" else split
    if (
        array_hash(x) != manifest["array_hashes"][f"{prefix}_x"]
        or array_hash(y) != manifest["array_hashes"][f"{prefix}_y"]
        or array_hash(ids) != manifest["split_row_id_hashes"][split]
        or array_hash(x, y, ids) != manifest["split_row_fingerprints"][split]
    ):
        raise ValueError(f"Canonical array or row fingerprint mismatch in {split}")
    if np.any(ids < 0) or len(np.unique(ids)) != count:
        raise ValueError(f"Invalid row IDs in {split}")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError(f"Invalid binary labels in {split}")
    sparse = [i for i, name in enumerate(schema["columns"]) if name in schema["vocab_sizes"]]
    vocab_sizes = np.array([schema["vocab_sizes"][schema["columns"][i]] for i in sparse])
    domain_index = schema["columns"].index(schema["domain_column"])
    for start in range(0, count, 65536):
        block = x[start:start + 65536]
        if not np.isfinite(block).all():
            raise ValueError(f"Nonfinite features in {split}")
        if not np.isin(block[:, domain_index], (0, 1, 2)).all():
            raise ValueError(f"Invalid domain IDs in {split}")
        values = block[:, sparse]
        if np.any((values < 0) | (values >= vocab_sizes) | (values != np.floor(values))):
            raise ValueError(f"Invalid categorical IDs in {split}")


def _kr_holdout(x, y, ids, domain_index):
    stratum = 4 * x[:, domain_index].astype(np.int64) + 2 * y[:, 0].astype(np.int64) + y[:, 1].astype(np.int64)
    counts = np.bincount(stratum, minlength=12)
    quotas = counts // 20
    residual = (len(ids) + 10) // 20 - int(quotas.sum())
    priority = np.argsort(-(counts % 20), kind="stable")
    quotas[priority[:residual]] += 1
    if tuple(quotas) != _HOLDOUT_QUOTAS:
        raise ValueError("KuaiRand holdout stratum quotas changed")
    held = np.zeros(len(ids), dtype=bool)
    pack = struct.Struct("<Qq").pack
    for cell, quota in enumerate(quotas):
        if quota == 0:
            continue
        rows = np.flatnonzero(stratum == cell)
        row_ids = ids[rows]
        scores = np.fromiter(
            (hashlib.sha256(pack(20261212, row_id)).digest() for row_id in row_ids),
            dtype="S32", count=len(rows),
        )
        selected = np.lexsort((row_ids, scores))[:quota]
        held[rows[selected]] = True
    fit = np.flatnonzero(~held)
    evaluation = np.flatnonzero(held)
    evaluation = evaluation[np.argsort(ids[evaluation], kind="stable")]
    if (len(fit), len(evaluation)) != (1905825, 100307):
        raise ValueError("KuaiRand holdout row counts changed")
    if array_hash(ids[fit]) != _FIT_HASH or array_hash(ids[evaluation]) != _HOLDOUT_HASH:
        raise ValueError("KuaiRand holdout ordered IDs changed")
    return fit, evaluation


def _split(arrays, indices, domain_index, valid_cells):
    x, y, ids = arrays
    domains = x[indices, domain_index].astype(np.int64)
    counts = np.bincount(domains, minlength=3)
    supports = {}
    for task in range(2):
        positives = np.bincount(domains, weights=y[indices, task], minlength=3)
        for domain in range(3):
            if valid_cells[domain, task]:
                supports[f"d{domain}t{task}"] = {
                    "rows": int(counts[domain]), "positives": int(positives[domain]),
                }
    indices.setflags(write=False)
    return Split(x, y, ids, indices, array_hash(ids[indices]), dict(sorted(supports.items())))


def load_dataset(manifest_path, dataset, split_protocol):
    path = Path(manifest_path)
    if path != DATA_MANIFEST:
        raise ValueError("Only the pinned absolute data manifest path is allowed")
    if dataset not in DATA_HASHES or split_protocol not in (OFFICIAL, HOLDOUT):
        raise ValueError("Unregistered dataset or split protocol")
    if split_protocol == HOLDOUT and dataset != "kuairand":
        raise ValueError("The internal holdout applies to KuaiRand")
    manifest = json.loads(_verified_path(path, MANIFEST_HASH).read_text(encoding="utf-8"))[dataset]
    if manifest["dataset"] != dataset or manifest["data_hash"] != DATA_HASHES[dataset]:
        raise ValueError(f"Frozen dataset identity changed for {dataset}")

    input_dir = path.parent / "train_validation_inputs" / dataset
    hashes = dict(zip(INPUT_FILES, FILE_HASHES[dataset], strict=True))
    paths = {name: _verified_path(input_dir / name, digest) for name, digest in hashes.items()}
    schema = json.loads(paths["features.json"].read_text(encoding="utf-8"))
    if schema != manifest["features"]:
        raise ValueError(f"Frozen feature metadata changed for {dataset}")
    train = tuple(np.load(paths[f"train_{key}.npy"], mmap_mode="r", allow_pickle=False)
                  for key in ("x", "y", "row_ids"))
    validation = tuple(np.load(paths[f"validation_{key}.npy"], mmap_mode="r", allow_pickle=False)
                       for key in ("x", "y", "row_ids"))
    _verify_arrays(*train, manifest, "train")
    _verify_arrays(*validation, manifest, "validation")
    if np.intersect1d(train[2], validation[2], assume_unique=True).size:
        raise ValueError("The frozen row sets overlap")

    domain_index = schema["columns"].index(schema["domain_column"])
    valid_cells = np.ones((3, 2), dtype=bool)
    if dataset == "movielens":
        valid_cells[0, 1] = False
    valid_cells.setflags(write=False)
    if split_protocol == HOLDOUT:
        fit_indices, eval_indices = _kr_holdout(*train, domain_index)
        eval_arrays = train
    else:
        fit_indices = np.arange(len(train[2]), dtype=np.int64)
        eval_indices = np.argsort(validation[2], kind="stable")
        eval_arrays = validation

    fit = _split(train, fit_indices, domain_index, valid_cells)
    evaluation = _split(eval_arrays, eval_indices, domain_index, valid_cells)
    if any(not 0 < cell["positives"] < cell["rows"] for cell in evaluation.supports.values()):
        raise ValueError("Every eligible evaluation cell requires both label classes")
    if dataset == "movielens":
        age = train[0][fit_indices, schema["columns"].index("age")]
        schema["age_mean"] = float(age.mean(dtype=np.float64))
        schema["age_std"] = float(age.std(dtype=np.float64))
    hashes = {"DATA_MANIFEST.json": MANIFEST_HASH, **hashes}
    return DatasetBundle(schema, manifest["data_hash"], fit, evaluation, valid_cells, hashes)

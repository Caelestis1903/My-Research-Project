"""EXP068 data identity, temporary cache, and packed minibatches."""
from dataclasses import dataclass
from pathlib import Path
import fcntl
import json
import os
import tempfile
import time

import numpy as np
import torch

from ..mdmt_history_information_20261103 import protocol as exp068
from ..mdmt_history_information_20261103.vendor.v3.vendor.ema02.data import source as audited_data

IDENTITY_FIELDS = (
    "raw_sha256", "array_hashes", "split_row_fingerprints", "split_row_id_hashes",
    "encoder_hash", "scaler_hash", "train_domain_counts", "split_rows",
)
ROLE_PREFIX = {"train": "train", "validation": "val", "test": "test"}
GRAPH_FIELDS = ("__graph_user", "__graph_item", "__graph_time")


@dataclass(frozen=True)
class Batch:
    x: dict[str, torch.Tensor]
    y: torch.Tensor | None
    domain: torch.Tensor
    rows: torch.Tensor


def file_lock(path):
    handle = path.open("a")
    fcntl.flock(handle, fcntl.LOCK_EX)
    return handle


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, record):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write("\n")
    os.replace(handle.name, path)


class Population:
    """Cache the audited population once; expose held-out arrays at the endpoint."""

    def __init__(self, dataset, data_path, cache_dir):
        start = time.perf_counter()
        self.protocol = exp068.load_protocol()
        source = self.protocol["datasets"][dataset]["source"]
        before = data_path.stat()
        key = exp068.digest({
            "dataset": dataset, "path": str(data_path), "source": source,
            "file": [before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns,
                     before.st_ctime_ns],
        })
        self.path = cache_dir / key
        self.path.mkdir(mode=0o700, exist_ok=True)
        manifest = self.path / "manifest.json"
        with file_lock(self.path / ".lock"):
            hit = manifest.is_file()
            if not hit:
                p = {"datasets": {dataset: {"csv": str(data_path), "source": source}}}
                bundle, record = exp068.load_dataset(dataset, "original", p=p)
                after = data_path.stat()
                if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                    after.st_size, after.st_mtime_ns, after.st_ctime_ns
                ):
                    raise RuntimeError("Raw input changed during EXP068 preprocessing")
                started = time.perf_counter()
                for prefix in ROLE_PREFIX.values():
                    for suffix in ("x", "y", "row_ids"):
                        name = f"{prefix}_{suffix}"
                        np.save(self.path / f"{name}.npy", getattr(bundle, name), allow_pickle=False)
                record["cache_write_seconds"] = time.perf_counter() - started
                write_json(manifest, record)
            self.manifest = read_json(manifest)
        self.identity = {key: self.manifest[key] for key in IDENTITY_FIELDS}
        if self.identity != {key: source[key] for key in IDENTITY_FIELDS}:
            raise RuntimeError("EXP068 population identity mismatch")
        self.features = self.manifest["features"]
        self.cost = {"cache_hit": hit, "seconds": time.perf_counter() - start,
                     "cache_bytes": sum(path.stat().st_size for path in self.path.glob("*.npy"))}

    def _arrays(self, role):
        prefix = ROLE_PREFIX[role]
        arrays = tuple(
            np.load(self.path / f"{prefix}_{suffix}.npy", mmap_mode="c", allow_pickle=False)
            for suffix in ("x", "y", "row_ids")
        )
        expected = self.identity["split_row_fingerprints"][role]
        if audited_data.split_row_fingerprint(*arrays) != expected:
            raise RuntimeError(f"EXP068 {role} split row fingerprint mismatch")
        return arrays

    def fit_arrays(self):
        return {role: self._arrays(role) for role in ("train", "validation")}


class Packed:
    """Gather once per dtype, then expose named column views for the model."""

    def __init__(self, features, arrays, graph=None):
        x, y, rows = arrays
        dense = set(features["dense_columns"])
        columns = list(features["columns"])
        self.columns = columns + list(graph or {})
        self.sparse_columns = [name for name in self.columns if name not in dense]
        self.dense_columns = [name for name in columns if name in dense]
        self.sparse = torch.empty((len(x), len(self.sparse_columns)), dtype=torch.int64)
        for i, name in enumerate(self.sparse_columns):
            values = graph[name] if graph and name in graph else x[:, columns.index(name)]
            self.sparse[:, i].copy_(torch.from_numpy(values))
        self.dense = torch.from_numpy(x[:, [columns.index(name) for name in self.dense_columns]])
        self.domain_index = self.sparse_columns.index(features["domain_column"])
        self.domain = self.sparse[:, self.domain_index]
        self.rows = torch.from_numpy(rows)
        self.y = torch.from_numpy(y)

    def batch(self, positions, device, task=None, labels=True):
        sparse = self.sparse[positions].to(device)
        dense = self.dense[positions].to(device)
        fields = dict(zip(self.sparse_columns, sparse.unbind(dim=1)))
        fields.update(zip(self.dense_columns, dense.unbind(dim=1)))
        domain = sparse[:, self.domain_index]
        y = self.y[positions].to(device) if labels else None
        if y is not None and task is not None:
            y = y[:, task:task + 1]
        return Batch({name: fields[name] for name in self.columns}, y, domain,
                     self.rows[positions].to(device))

"""Process-safe cache for deterministic, weight-free MGOE inputs."""

import fcntl
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def array_hash(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def file_hash(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cached_arrays(cache_dir, kind, identity, build):
    if cache_dir is None:
        arrays, receipt = build()
        return arrays, {**receipt, "cache_hit": False}
    directory = Path(cache_dir) / "mgoe"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / f"{kind}-{digest(identity)}.npz"
    with open(path.with_suffix(".lock"), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        hit = path.exists()
        if hit:
            with np.load(path, allow_pickle=False) as cache:
                metadata = json.loads(str(cache["metadata"]))
                arrays = {key: cache[key] for key in cache.files if key != "metadata"}
                if metadata["identity"] != identity or metadata["hashes"] != {
                    key: array_hash(value) for key, value in arrays.items()
                }:
                    raise ValueError(f"MGOE cache identity or contents differ at {path}")
                receipt = metadata["receipt"]
        else:
            arrays, receipt = build()
            metadata = {
                "identity": identity, "receipt": receipt,
                "hashes": {key: array_hash(value) for key, value in arrays.items()},
            }
            with tempfile.NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as temp:
                try:
                    np.savez(temp, metadata=json.dumps(metadata), **arrays)
                    temp.close()
                    os.replace(temp.name, path)
                finally:
                    Path(temp.name).unlink(missing_ok=True)
    return arrays, {
        **receipt, "cache_key": path.stem, "cache_hit": hit,
        "cache_bytes": path.stat().st_size,
    }

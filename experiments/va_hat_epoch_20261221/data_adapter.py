"""Verified, read-only EXP088 population adapter with a sealed role boundary."""
from pathlib import Path
import time

import numpy as np

from experiments.published_models_20261215.data import (
    IDENTITY_FIELDS, Packed, audited_data, exp068, read_json,
)
from experiments.published_models_20261215.runner import sha

DATA_PATH = {
    "movielens": Path("/home_new/xzf/datasets/ml-1m/ml-1m.csv"),
    "kuairand": Path("/home_new/xzf/datasets/kuairand/processed/kuai_rand.csv"),
}
GRAPH_SOURCE = Path("/home_new/xzf/datasets/kuairand/kaggle_raw/KuaiRand-Pure/KuaiRand-Pure/data")
# An existing audited EXP068 Population cache. Selection of a cache requires
# full identity/schema equality with the canonical EXP088 POPULATION receipt.
CACHE_ROOT = Path("/home_new/xzf/ple_protocol_20261218_run/checked_cache/historical_G")
FIT_ROLES = {"train": "train", "validation": "val"}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_arrays(role, arrays, identity, features):
    x, y, rows = arrays
    prefix = {"train": "train", "validation": "val", "test": "test"}[role]
    expected = identity["split_rows"][role]
    require(x.dtype == y.dtype == np.float32 and rows.dtype == np.int64,
            f"{role}: unexpected array dtypes")
    require(x.shape == (expected, len(features["columns"])) and y.shape == (expected, 2)
            and rows.shape == (expected,), f"{role}: unexpected array shapes")
    for suffix, array in (("x", x), ("y", y)):
        require(audited_data.array_hash(array) == identity["array_hashes"][f"{prefix}_{suffix}"],
                f"{role}: {suffix} array hash mismatch")
    require(audited_data.row_ids_hash(rows) == identity["split_row_id_hashes"][role],
            f"{role}: row identity mismatch")
    require(audited_data.split_row_fingerprint(*arrays) == identity["split_row_fingerprints"][role],
            f"{role}: ordered split fingerprint mismatch")


def find_cache(dataset, identity, features):
    matches = []
    for path in CACHE_ROOT.glob("*/manifest.json"):
        manifest = read_json(path)
        if (manifest.get("dataset") == dataset
                and all(manifest.get(k) == identity[k] for k in IDENTITY_FIELDS)
                and manifest.get("features") == features):
            matches.append(path.parent)
    require(len(matches) == 1, f"{dataset}: expected one identity-matched historical cache, got {matches}")
    return matches[0]


class FitPopulation:
    """Open just verified Train/Validation mmap arrays from the archived population."""

    def __init__(self, dataset, archive_population, identity):
        start = time.perf_counter()
        self.manifest = archive_population
        self.features = archive_population["features"]
        frozen_source = exp068.load_protocol()["datasets"][dataset]["source"]
        require(archive_population["dataset"] == dataset, "Archived dataset mismatch")
        require(all(archive_population[k] == frozen_source[k] == identity[k]
                    for k in IDENTITY_FIELDS), "EXP068 canonical population mismatch")
        require(sha(DATA_PATH[dataset]) == identity["raw_sha256"], "Raw CSV SHA256 mismatch")
        self.identity = identity
        self.path = find_cache(dataset, identity, self.features)
        self._fit = {}
        for role, prefix in FIT_ROLES.items():
            arrays = tuple(np.load(self.path / f"{prefix}_{suffix}.npy", mmap_mode="c", allow_pickle=False)
                           for suffix in ("x", "y", "row_ids"))
            verify_arrays(role, arrays, identity, self.features)
            self._fit[role] = arrays
        self.cost = {
            "cache_hit": True, "cache_manifest": str(self.path / "manifest.json"),
            "cache_manifest_sha256": sha(self.path / "manifest.json"),
            "raw_sha256": identity["raw_sha256"], "seconds": time.perf_counter() - start,
            "roles": list(FIT_ROLES),
        }

    def _arrays(self, role):
        require(role in FIT_ROLES, f"FitPopulation cannot open role {role!r}")
        return self._fit[role]

    def fit_arrays(self):
        return dict(self._fit)

    def packed(self):
        return tuple(Packed(self.features, self._arrays(role)) for role in FIT_ROLES)

"""Verified, role-scoped identity channels for the EXP068 row population."""

import hashlib
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ._cache import array_hash, cached_arrays, file_hash

GRAPH_KEYS = ("__graph_user", "__graph_item", "__graph_time")
KR_FILES = (
    "log_standard_4_08_to_4_21_pure.csv",
    "log_standard_4_22_to_5_08_pure.csv",
    "log_random_4_22_to_5_08_pure.csv",
    "user_features_pure.csv",
    "video_features_basic_pure.csv",
    "video_features_statistic_pure.csv",
)
KR_ROOT = Path("/home_new/xzf/datasets/kuairand/kaggle_raw/KuaiRand-Pure/KuaiRand-Pure/data")
KR_PROJECTION = (
    "tab", "user_active_degree", "is_live_streamer", "is_video_author",
    "follow_user_num_range", "fans_user_num_range", "friend_user_num_range",
    "register_days_range", *(f"onehot_feat{i}" for i in range(18)),
    "video_type", "upload_dt", "upload_type", "server_width", "server_height",
    "music_type", "tag", "counts", "is_click", "long_view",
)
KR_IDENTITIES = ("user_id", "video_id", "time_ms")
ML_IDENTITIES = ("user_id", "movie_id", "timestamp")
LABELS = ("is_click", "long_view")
VERIFY_CHUNK = 100_000


def read_positions(path, rows, **kwargs):
    """Parse only the selected CSV payload rows, retaining original order."""
    if not len(rows):
        return pd.read_csv(path, nrows=0, **kwargs)
    if rows[-1] != len(rows) - 1:
        keep = np.zeros(int(rows[-1]) + 1, dtype=bool)
        keep[rows] = True
        kwargs["skiprows"] = lambda line: line > 0 and (
            line > len(keep) or not keep[line - 1]
        )
    return pd.read_csv(path, nrows=len(rows), **kwargs)


def p3_identity_index(paths):
    # Determine source positions using identity and ordering columns only.
    logs = []
    for log_id, path in enumerate(paths[:3]):
        log = pd.read_csv(path, usecols=["user_id", "video_id", "tab", "date", "time_ms"])
        log["log_row"] = np.arange(len(log), dtype=np.int32)
        log["log_id"] = np.int8(log_id)
        logs.append(log[log["tab"].isin((0, 1, 4))])
    index = pd.concat(logs, ignore_index=True).sort_values(
        ["date", "time_ms"], kind="stable"
    )
    del logs
    tables = (
        pd.read_csv(paths[3]),
        pd.read_csv(paths[4]),
        pd.read_csv(paths[5], usecols=["video_id", "counts"]),
    )
    for slot, (column, table) in enumerate(zip(("user_id", "video_id", "video_id"), tables)):
        positions = table[[column]].assign(**{f"table_{slot}": np.arange(len(table))})
        index = index.merge(positions, on=column, how="inner", sort=False)
    return index.sort_values(["date", "time_ms"], kind="stable"), tables


def kuairand_keys(processed, paths, split_rows):
    if tuple(pd.read_csv(processed, nrows=0)) != KR_PROJECTION:
        raise ValueError("Frozen KuaiRand schema differs from the P3 projection")
    index, tables = p3_identity_index(paths)
    arrays, receipts = {}, {}
    for role, rows in split_rows.items():
        if len(rows) == 0 or rows[-1] >= len(index):
            raise ValueError(f"KuaiRand {role} row keys are outside the reconstructed P3 table")
        selected = index.iloc[rows].reset_index(drop=True)
        role_labels = []
        for log_id, path in enumerate(paths[:3]):
            match = selected["log_id"].eq(log_id)
            if not match.any():
                continue
            positions, inverse = np.unique(selected.loc[match, "log_row"], return_inverse=True)
            labels = read_positions(path, positions, usecols=list(LABELS))
            if len(labels) != len(positions):
                raise ValueError(f"KuaiRand {role} label rows missing in {path.name}")
            role_labels.append(labels.iloc[inverse].set_axis(selected.index[match]))
        selected = selected.join(pd.concat(role_labels))
        projection_hash = hashlib.sha256()
        offset = 0
        with read_positions(
            processed, rows, dtype=str, keep_default_na=False, chunksize=VERIFY_CHUNK
        ) as reader:
            for observed in reader:
                end = offset + len(observed)
                record = selected.iloc[offset:end].reset_index(drop=True)
                features = [record[["tab", *LABELS]]]
                for slot, (column, table) in enumerate(zip(("user_id", "video_id", "video_id"), tables)):
                    features.append(
                        table.iloc[record[f"table_{slot}"]].drop(columns=column).reset_index(drop=True)
                    )
                expected = pd.concat(features, axis=1)
                for column in KR_PROJECTION:
                    values = expected[column].fillna(-1).astype(str).to_numpy()
                    different = np.flatnonzero(values != observed[column].to_numpy())
                    if len(different):
                        row = rows[offset + different[0]]
                        raise ValueError(f"KuaiRand {role} P3 mismatch at original row {row}, {column}")
                projection_hash.update(
                    pd.util.hash_pandas_object(observed, index=False).to_numpy().tobytes()
                )
                offset = end
        if offset != len(rows):
            raise ValueError(f"KuaiRand {role} processed rows missing")
        arrays.update({
            f"{role}_{key}": selected[column].to_numpy(dtype=np.int64)
            for key, column in zip(GRAPH_KEYS, KR_IDENTITIES)
        })
        receipts[role] = {"projection_columns": len(KR_PROJECTION),
                          "projection_sha256": projection_hash.hexdigest()}
    return arrays, receipts, len(index)


def prepare_graph_keys(*, dataset, data_path, split_rows, cache_dir, graph_source):
    if set(split_rows) not in ({"train", "validation"}, {"test"}):
        raise ValueError("Request Train and Validation together or an authorized Test role")
    for role, rows in split_rows.items():
        if rows.dtype != np.int64 or rows.ndim != 1 or not len(rows) or rows[0] < 0 \
                or np.any(rows[1:] <= rows[:-1]):
            raise ValueError(f"MGOE {role} requires increasing int64 original row positions")

    data_path = Path(data_path)
    if dataset == "kuairand":
        root = KR_ROOT if graph_source is None else Path(graph_source)
        sources = [root / name for name in KR_FILES]
    elif dataset == "movielens":
        sources = [data_path]
    else:
        raise ValueError(f"Unsupported MGOE dataset {dataset!r}")
    started = time.monotonic()
    source_hashes = {str(path): file_hash(path) for path in dict.fromkeys((*sources, data_path))}
    role_hashes = {role: array_hash(rows) for role, rows in split_rows.items()}
    identity = {
        "version": file_hash(Path(__file__)), "dataset": dataset,
        "sources": source_hashes, "role_row_hashes": role_hashes,
        "pandas": pd.__version__,
    }

    def build():
        build_started = time.monotonic()
        if dataset == "kuairand":
            arrays, receipts, total = kuairand_keys(data_path, sources, split_rows)
            receipt = {"source": "P3 projection and raw log identity", "raw_join_rows": total}
        else:
            arrays, receipts = {}, {}
            for role, rows in split_rows.items():
                fields = read_positions(
                    data_path, rows, usecols=list(ML_IDENTITIES), dtype=np.int64
                )
                if len(fields) != len(rows):
                    raise ValueError(f"MovieLens {role} CSV rows missing")
                arrays.update({
                    f"{role}_{key}": fields[column].to_numpy()
                    for key, column in zip(GRAPH_KEYS, ML_IDENTITIES)
                })
                receipts[role] = {}
            receipt = {"source": "MovieLens CSV original row positions"}

        for role, rows in split_rows.items():
            receipts[role].update({
                "rows": len(rows), "row_sha256": role_hashes[role],
                "key_sha256": {
                    key: array_hash(arrays[f"{role}_{key}"]) for key in GRAPH_KEYS
                },
            })
        return arrays, {
            **receipt, "roles": receipts, "source_sha256": source_hashes,
            "build_seconds": time.monotonic() - build_started,
            "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        }

    arrays, receipt = cached_arrays(cache_dir, "keys", identity, build)
    return {
        role: {key: arrays[f"{role}_{key}"] for key in GRAPH_KEYS} for role in split_rows
    }, {**receipt, "access_seconds": time.monotonic() - started}



def graph_source_identity(receipt):
    return {key: receipt[key] for key in ("source", "roles", "source_sha256")}

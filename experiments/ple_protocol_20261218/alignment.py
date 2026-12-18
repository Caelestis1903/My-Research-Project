"""Source event reconstruction and role-limited label reads for EXP093."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..published_models_20261215.data import audited_data
from ..mdmt_history_information_20261103.vendor.v3.vendor.ema02.data import sha_file

KEYS = ["user_id", "video_id", "time_ms", "tab"]
KR_X = list(audited_data.KUAIRAND_SOURCE_COLUMNS)
LOG_FILES = [
    "log_standard_4_08_to_4_21_pure.csv",
    "log_standard_4_22_to_5_08_pure.csv",
    "log_random_4_22_to_5_08_pure.csv",
]
FEATURE_FILES = ["user_features_pure.csv", "video_features_basic_pure.csv",
                 "video_features_statistic_pure.csv"]
HISTORY_COMMIT = "228cd7752754f248072c1793a46312aaaebc27e2"
LOG_HASHES = {
    LOG_FILES[0]: "5bb6eb0b3d9f47e5436cb5dc82ee1899b845ebf9750a5560b801e929e18bd41c",
    LOG_FILES[1]: "429e3b948828942e572f2c3a5be5a25799ffe75591d22d18cf417b9b534d31fd",
    LOG_FILES[2]: "60b80994da969cd53da4d50c37ba3dafd6fb185df804c92c8410df34845a9d2c",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_selected_labels(path, dataset, rows, *, raw_log=False):
    """Only retain labels of requested CSV row numbers, in requested order."""
    rows = np.asarray(rows, dtype=np.int64)
    result = np.empty((len(rows), 2), dtype=np.float32)
    if not len(rows):
        return result
    require(np.all(rows >= 0) and len(np.unique(rows)) == len(rows),
            "Label read requires nonnegative unique source rows")
    columns = ["rating"] if dataset == "movielens" else ["is_click", "long_view"]
    order = np.argsort(rows)
    ordered = rows[order]
    permitted = np.zeros(ordered[-1] + 1, dtype=bool)
    permitted[ordered] = True

    def skip(line):
        # Keep the header and only the requested source records.
        return line > 0 and (line > len(permitted) or not permitted[line - 1])

    selected = pd.read_csv(path, usecols=columns, skiprows=skip)
    require(len(selected) == len(rows), "Requested label row outside CSV")
    if dataset == "movielens":
        rating = selected["rating"].astype(int).to_numpy()
        y = np.stack((rating > 3, rating > 4), axis=1)
    else:
        y = selected[columns].to_numpy()
        if raw_log:
            # P3's source implementation fills missing labels with -1.
            y = np.where(pd.isna(y), -1, y)
    result[order] = y
    require(np.isin(result, (0, 1)).all(), "Nonbinary labels in permitted rows")
    return result


def reconstruct_p3(source_dir, p3_path):
    """Build historical ordered P3 event sidecar and verify every raw X token."""
    source_dir = Path(source_dir)
    source_hashes = {name: sha_file(source_dir / name)
                     for name in LOG_FILES + FEATURE_FILES}
    require(all(source_hashes[name] == digest for name, digest in LOG_HASHES.items()),
            "Raw log SHA-256 differs from EXP092 source receipt")
    logs = []
    for file_index, name in enumerate(LOG_FILES):
        frame = pd.read_csv(source_dir / name, usecols=KEYS + ["date"])
        frame["log_file"] = file_index
        frame["log_row"] = np.arange(len(frame), dtype=np.int64)
        logs.append(frame)
    joined = pd.concat(logs, ignore_index=True)
    joined["raw_log_row"] = np.arange(len(joined), dtype=np.int64)
    del logs
    joined = joined.sort_values(["date", "time_ms"], kind="mergesort").reset_index(drop=True)
    joined = joined[joined["tab"].isin((0, 1, 4))].copy()

    users = pd.read_csv(source_dir / FEATURE_FILES[0])
    basic = pd.read_csv(source_dir / FEATURE_FILES[1])
    stat = pd.read_csv(source_dir / FEATURE_FILES[2], usecols=["video_id", "counts"])
    join_counts = [len(joined)]
    joined = joined.merge(users, on="user_id", how="inner")
    join_counts.append(len(joined))
    joined = joined.merge(basic, on="video_id", how="inner").merge(stat, on="video_id", how="inner")
    join_counts.append(len(joined))
    joined = joined.sort_values(["date", "time_ms"], kind="mergesort").reset_index(drop=True)

    # Match P3's normalization column-wise before chunking the comparison.
    for col in KR_X:
        if joined[col].isna().any():
            joined[col] = joined[col].fillna(-1)
    offset = 0
    for chunk in pd.read_csv(p3_path, usecols=KR_X, dtype=str, keep_default_na=False,
                             chunksize=100_000):
        first, last = offset, offset + len(chunk)
        require(last <= len(joined), "P3 has more rows than reconstructed source")
        for col in KR_X:
            expected = joined[col].iloc[first:last].astype(str).to_numpy()
            actual = chunk[col].to_numpy()
            if not np.array_equal(expected, actual):
                row = first + int(np.flatnonzero(expected != actual)[0])
                raise ValueError(f"P3 reconstruction differs at row {row}, field {col}")
        offset = last
    require(offset == len(joined), "P3 has fewer rows than reconstructed source")
    sidecar = joined[KEYS + ["log_file", "log_row", "raw_log_row"]].copy()
    return sidecar, {"source_hashes": source_hashes, "join_rows": join_counts,
                     "verified_raw_input_rows": offset, "verified_fields": KR_X}


def verify_p3_labels(sidecar, p3_path, source_dir, rows):
    """Check both target labels for the P3 rows eligible under a diagnostic arm."""
    rows = np.asarray(rows, dtype=np.int64)
    selected = sidecar.iloc[rows]
    actual = read_selected_labels(p3_path, "kuairand", rows)
    expected = np.empty_like(actual)
    for file_index, name in enumerate(LOG_FILES):
        positions = np.flatnonzero(selected["log_file"].to_numpy() == file_index)
        log_rows = selected.iloc[positions]["log_row"].to_numpy(np.int64)
        unique_rows, inverse = np.unique(log_rows, return_inverse=True)
        expected[positions] = read_selected_labels(
            Path(source_dir) / name, "kuairand", unique_rows, raw_log=True)[inverse]
    require(np.array_equal(actual, expected), "P3 target label reconstruction mismatch")
    return {"verified_rows": len(rows), "row_hash": audited_data.row_ids_hash(rows),
            "label_hash": audited_data.array_hash(actual)}


def occurrence_permutation(p3_keys, author_keys):
    """Multiset-checked permutation: author-position -> P3 canonical row ID."""
    require(len(p3_keys) == len(author_keys), "P3/author key population lengths differ")
    require(not p3_keys[KEYS].isna().any().any() and not author_keys[KEYS].isna().any().any(),
            "Event identity keys contain missing values")
    p_order = p3_keys[KEYS].reset_index(drop=True).sort_values(KEYS, kind="mergesort")
    a_order = author_keys[KEYS].reset_index(drop=True).sort_values(KEYS, kind="mergesort")
    require(np.array_equal(p_order.to_numpy(), a_order.to_numpy()),
            "P3/author key multisets differ")
    p_indices = p_order.index.to_numpy(np.int64)
    a_indices = a_order.index.to_numpy(np.int64)
    permutation = np.empty(len(a_indices), dtype=np.int64)
    permutation[a_indices] = p_indices
    require(np.array_equal(np.sort(permutation), np.arange(len(permutation))),
            "Event mapping is not a bijection")

    # Collect only repeated-key runs. The sorted key comparison above retains multiplicity.
    duplicates = p_order.duplicated(KEYS, keep=False).to_numpy()
    repeat_positions = np.flatnonzero(duplicates)
    repeated = p_order.iloc[repeat_positions]
    groups = []
    for positions in repeated.groupby(KEYS, sort=False).indices.values():
        indices = repeat_positions[positions]
        groups.append((p_indices[indices], a_indices[indices]))
    return permutation, groups


def _same_rows(frame, positions):
    return len(frame.iloc[positions].drop_duplicates()) == 1


def _distinct_x_mapping(p3_x, author_x, p_rows, a_rows):
    def tuples(frame, rows):
        return [tuple(None if pd.isna(v) else v for v in values)
                for values in frame.iloc[rows].itertuples(index=False, name=None)]

    p_keys, a_keys = tuples(p3_x, p_rows), tuples(author_x, a_rows)
    if len(set(p_keys)) == len(p_rows) and set(p_keys) == set(a_keys):
        lookup = dict(zip(p_keys, p_rows))
        return [lookup[key] for key in a_keys]
    return None


def disambiguate_x(groups, p3_x, author_x, permutation, allowed):
    """Finalize distinguishable occurrences before selecting any target rows."""
    for p_rows, a_rows in groups:
        mapping = _distinct_x_mapping(p3_x, author_x, p_rows, a_rows)
        if mapping is not None:
            permutation[a_rows] = mapping
        elif allowed[a_rows].any():
            require(allowed[a_rows].all(), "Repeated event key straddles Test and permitted roles")
            require(_same_rows(p3_x, p_rows) and _same_rows(author_x, a_rows),
                    "Repeated event key has ambiguous model input values")


def verify_duplicate_groups(groups, p3_x, author_x, permutation, allowed_positions,
                            p3_labels, author_labels):
    """Validate repeated occurrences using identifiable X, or complete X/y equivalence.

    Label arrays are indexed in their respective population and contain NaN outside
    each lawful Train/Validation role. Repeats wholly in Test retain occurrence
    mapping; their labels are never consulted.
    """
    allowed = np.asarray(allowed_positions, dtype=bool)
    ambiguous_test_rows = []
    tally = {"duplicate_keys": len(groups), "duplicate_rows": 0,
             "x_disambiguated_keys": 0, "xy_equivalent_keys": 0,
             "test_only_occurrence_keys": 0}
    for p_rows, a_rows in groups:
        tally["duplicate_rows"] += len(p_rows)
        # Distinct raw input tuples can identify a repeated occurrence.
        mapping = _distinct_x_mapping(p3_x, author_x, p_rows, a_rows)
        if mapping is not None:
            require(np.array_equal(permutation[a_rows], mapping),
                    "Duplicate X mapping was not finalized before label selection")
            tally["x_disambiguated_keys"] += 1
            continue
        if not allowed[a_rows].any():
            tally["test_only_occurrence_keys"] += 1
            ambiguous_test_rows.extend(permutation[a_rows].tolist())
            continue
        # Every candidate must have lawfully observable labels if its occurrence
        # could enter Train or Validation. Refuse unresolved boundary-straddling keys.
        require(allowed[a_rows].all(), "Repeated event key straddles Test and permitted roles")
        require(_same_rows(p3_x, p_rows) and _same_rows(author_x, a_rows),
                "Repeated event key has ambiguous model input values")
        p_y, a_y = p3_labels[p_rows], author_labels[a_rows]
        require(np.isin(p_y, (0, 1)).all() and np.isin(a_y, (0, 1)).all(),
                "Repeated event equivalence requires permitted labels")
        require(np.all(p_y == p_y[0]) and np.all(a_y == a_y[0]),
                "Repeated event key has ambiguous labels")
        tally["xy_equivalent_keys"] += 1
    require(np.array_equal(np.sort(permutation), np.arange(len(permutation))),
            "Disambiguated permutation is not a bijection")
    tally["permutation_hash"] = audited_data.row_ids_hash(permutation)
    tally["ambiguous_test_canonical_rows"] = sorted(ambiguous_test_rows)
    tally["excluded_ambiguous_rows"] = len(ambiguous_test_rows)
    tally["verified_matched_rows"] = len(permutation) - len(ambiguous_test_rows)
    return tally


def compare_sources(p3_x, author_x, permutation, *, excluded_canonical_rows=()):
    """Aligned typed raw field agreement and category correspondence cardinalities."""
    verified_positions = np.flatnonzero(~np.isin(permutation, excluded_canonical_rows))
    matched_p3 = permutation[verified_positions]
    matched_count = len(verified_positions)
    results = {}
    for col in p3_x.columns:
        left = p3_x[col].iloc[matched_p3].reset_index(drop=True)
        right = author_x[col].iloc[verified_positions].reset_index(drop=True)
        missing_left = left.isna().to_numpy()
        missing_right = right.isna().to_numpy()
        equal = (left.eq(right).fillna(False).to_numpy(dtype=bool)
                 | (missing_left & missing_right))
        p_codes, _ = pd.factorize(left, use_na_sentinel=False)
        a_codes, _ = pd.factorize(right, use_na_sentinel=False)
        pairs = pd.DataFrame({"p3": p_codes, "author": a_codes}).drop_duplicates()
        one_to_many = int((pairs.groupby("p3").size() > 1).sum())
        many_to_one = int((pairs.groupby("author").size() > 1).sum())
        results[col] = {"verified_matched_rows": matched_count,
                        "excluded_ambiguous_rows": len(permutation) - matched_count,
                        "different_rows": int((~equal).sum()),
                        "missing_difference_rows": int((missing_left != missing_right).sum()),
                        "one_to_many": one_to_many, "many_to_one": many_to_one,
                        "category_bijection": (one_to_many == 0 and many_to_one == 0
                                               if matched_count else None)}
    return results

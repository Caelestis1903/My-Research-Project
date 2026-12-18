"""Independent EXP093 natural populations, encoding, and support diagnostics."""

from __future__ import annotations

import itertools
import json
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from ..published_models_20261215.data import (
    Population as HistoricalPopulation, audited_data, exp068, file_lock,
    read_json, write_json,
)
from ..mdmt_history_information_20261103.vendor.v3.vendor.ema02.data import sha_file
from .alignment import (
    KEYS, KR_X, HISTORY_COMMIT, compare_sources, disambiguate_play_time, disambiguate_x,
    occurrence_permutation,
    read_selected_labels, reconstruct_p3, require, verify_duplicate_groups,
    verify_p3_labels,
)

ROLES = ("train", "validation", "test")
ML = "movielens"
KR = "kuairand"
COLUMNS = {
    ML: list(audited_data.MOVIELENS_COLUMNS),
    KR: list(audited_data.KUAIRAND_FEATURE_COLUMNS),
}
COUNTS = {
    ML: [[168597, 21075, 21075], [316444, 39556, 39556], [315124, 39391, 39391]],
    KR: [[142469, 17809, 17809], [1789131, 223641, 223642], [74532, 9316, 9317]],
}
VIDEO_FIELDS = ["video_type", "upload_dt", "upload_type", "server_width",
                "server_height", "music_type", "tag", "counts"]
AUTHOR_SHA = "1791e29af552ebd21adb4c791136089624cb9d4c8defabf0f39524b4dad69798"
SOURCES = {
    ML: "f060ecb8fb7745f1e24998837ca5a1ec3e18b610f288e73549c0203a9822b5e4",
    KR: "a1872911e49cb9324a89faf84df1dbed2077357496edd760ba0ab7b8f4fc681f",
    "author": AUTHOR_SHA,
}
HISTORICAL_PATHS = ("experiments/history_exp/first/p3_prepare.py",
                    "m3oe/examples/run_kuaishou.py")
ENDPOINTS = {(ML, "E"), (KR, "A")}


def sha_array(values):
    return audited_data.array_hash(np.asarray(values))


def split_positions(domains, *, global_first=False):
    """Return position arrays in natural order, independently of model inputs."""
    domains = np.asarray(domains)
    require(np.isin(domains, (0, 1, 2)).all(), "Physical domain outside 0/1/2")
    split = {}
    for d in range(3):
        positions = np.flatnonzero(domains == d)
        if global_first:
            a, b = len(domains) * 8 // 10, len(domains) * 9 // 10
            bounds = (0, a, b, len(domains))
            split[d] = {role: positions[(positions >= lo) & (positions < hi)]
                        for role, lo, hi in zip(ROLES, bounds, bounds[1:])}
        else:
            a, b = len(positions) * 8 // 10, len(positions) * 9 // 10
            split[d] = dict(zip(ROLES, (positions[:a], positions[a:b], positions[b:])))
    joined = np.concatenate([split[d][role] for d in range(3) for role in ROLES])
    require(np.array_equal(np.sort(joined), np.arange(len(domains))),
            "Natural roles are not a partition of the source population")
    return split


def _counts(split):
    return [[len(split[d][role]) for role in ROLES] for d in range(3)]


def load_source(dataset, path, *, author=False, historical_types=False):
    """Read X only, preserving source row positions and inferred source types."""
    dtype = None
    if dataset == ML:
        columns = ["user_id", "movie_id", "gender", "age", "occupation", "zip", "genres"]
    else:
        columns = KR_X + (["user_id", "video_id", "time_ms"] if author else [])
        if historical_types:
            # Frozen EXP068 parse types, used exclusively for arm D's original encoding.
            strings = {"user_active_degree", "follow_user_num_range", "fans_user_num_range",
                       "friend_user_num_range", "register_days_range", "video_type",
                       "upload_dt", "upload_type", "tag"}
            dtype = {"tab": "int8"}
            for col in KR_X[1:]:
                dtype[col] = ("string" if col in strings else "float32"
                              if col.startswith("onehot_feat") or
                              col in ("server_width", "server_height", "music_type") else "int32")
    # Both source-style readers and historical ML use pandas' default inference.
    # Capture actual parser warnings alongside the already-frozen input identity.
    with warnings.catch_warnings(record=True) as parse_warnings:
        warnings.simplefilter("always", pd.errors.DtypeWarning)
        frame = pd.read_csv(path, usecols=columns, dtype=dtype)
    parser = {"mode": "historical_kr_explicit" if dtype is not None else "source_default",
              "parsed_dtypes": {c: str(frame[c].dtype) for c in frame.columns},
              "dtype_warnings": [str(w.message) for w in parse_warnings
                                 if issubclass(w.category, pd.errors.DtypeWarning)]}
    for warning in parse_warnings:
        warnings.warn(f"{path}: {warning.message}", warning.category)
    if dataset == ML:
        frame["cate_id"] = frame["genres"].str.split("|").str[0]
        frame["domain_indicator"] = frame["age"].map({
            1: 0, 18: 0, 25: 1, 35: 2, 45: 2, 50: 2, 56: 2,
        })
        require(frame["domain_indicator"].notna().all(), "Unknown MovieLens age domain")
        ids = frame[["user_id", "movie_id"]].copy()
    else:
        if author:
            frame = frame[frame["tab"].isin((0, 1, 4))]
        require(frame["tab"].isin((0, 1, 4)).all(), "Unexpected P3 tab")
        frame["domain_indicator"] = frame["tab"].map({0: 0, 1: 1, 4: 2})
        ids = frame[KEYS].reset_index(drop=True) if author else None
    source_rows = frame.index.to_numpy(np.int64)
    features = frame[COLUMNS[dataset]].reset_index(drop=True)
    features.attrs["source_parser"] = parser
    return features, ids, source_rows


def _preencoded_hash(frame):
    # Include field order, parsed dtypes and ordered values in the fingerprint.
    return audited_data._json_hash({
        c: {"dtype": str(frame[c].dtype),
            "hash": sha_array(pd.util.hash_pandas_object(frame[c], index=False).to_numpy())}
        for c in frame.columns
    })


def encode(frame, dataset, fit_positions, *, original=False):
    """Fit a single schema within the specified row scope and transform X.

    In the original/global mode the frame contains all physical domains.
    In the typed/local mode it contains one domain; its model domain is zero.
    """
    fit_positions = np.asarray(fit_positions, dtype=np.int64)
    require(len(fit_positions) > 0, "Empty encoder fit population")
    total_scope = len(fit_positions) == len(frame)
    columns = COLUMNS[dataset]
    dense = ["age"] if dataset == ML else []
    sparse = [c for c in columns if c not in dense]
    vocabs, vocab_sizes, oov_slots, scaler_payload = {}, {}, {}, {}
    result = np.empty((len(frame), len(columns)), dtype=np.float32)
    for j, col in enumerate(columns):
        series = frame[col]
        training = series.iloc[fit_positions]
        if col == "domain_indicator":
            result[:, j] = series.to_numpy() if original else 0
            vocab_sizes[col] = 3 if original else 1 if dataset == ML else 2
            oov_slots[col] = None
        elif col in dense:
            if original:
                lo, hi = float(training.min()), float(training.max())
                scaler_payload = {"age_min": lo, "age_max": hi}
                result[:, j] = (series.to_numpy(np.float64) - lo) / (hi - lo) if hi > lo else 0
            else:
                scaler = MinMaxScaler().fit(training.to_numpy(np.float64).reshape(-1, 1))
                result[:, j] = scaler.transform(series.to_numpy(np.float64).reshape(-1, 1))[:, 0]
                scaler_payload = {name: float(getattr(scaler, name)[0]) for name in
                                  ("data_min_", "data_max_", "data_range_", "scale_", "min_")}
        elif original:
            vocab = audited_data._fit_vocab(training)
            result[:, j] = audited_data._apply_vocab(series, vocab)
            vocabs[col] = vocab
            vocab_sizes[col] = len(vocab) + 1
            oov_slots[col] = 0
        else:
            encoder = LabelEncoder()
            try:
                if total_scope:
                    code = encoder.fit_transform(series)
                else:
                    encoder.fit(training)
                    # pandas Index provides typed lookup for unseen and missing values.
                    code = pd.Index(encoder.classes_).get_indexer(series.to_numpy())
                    known = code >= 0
                    code[known] = encoder.transform(series.iloc[np.flatnonzero(known)])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{dataset} typed encoder field {col} ({series.dtype}): {exc}") from exc
            classes = encoder.classes_
            if dataset == KR:
                code = code + 1
                oov_slots[col] = 0
                vocab_sizes[col] = len(classes) + 1
            else:
                code = np.where(code >= 0, code, len(classes))
                oov_slots[col] = None if total_scope else len(classes)
                vocab_sizes[col] = len(classes) if total_scope else len(classes) + 1
            result[:, j] = code
            vocabs[col] = {"dtype": str(classes.dtype),
                           "classes": [None if pd.isna(x) else x.item()
                                       if isinstance(x, np.generic) else x for x in classes]}
        if col in sparse:
            require(np.min(result[:, j]) >= 0 and np.max(result[:, j]) < vocab_sizes[col],
                    f"Embedding index out of range: {col}")
    schema = audited_data._feature_schema(dataset, columns, dense, sparse, vocab_sizes,
                                          vocabs, scaler_payload).as_dict()
    if not original:
        # Typed ML OOV is per-field at the tail; E uses no OOV.
        schema["oov_index"] = None if dataset == ML else 0
    detail = {"fit_rows": len(fit_positions), "fit_position_hash": sha_array(fit_positions),
              "fit_raw_x_hash": _preencoded_hash(frame if total_scope else frame.iloc[fit_positions]),
              "encoder_hash": schema["encoder_hash"], "scaler_hash": schema["scaler_hash"],
              "scaler": scaler_payload, "oov_slots": oov_slots,
              "source_dtypes": {c: str(frame[c].dtype) for c in frame.columns}}
    return result, schema, detail


def _joint_seen(train, evaluation, columns):
    train_key = pd.MultiIndex.from_frame(train[columns])
    query_key = pd.MultiIndex.from_frame(evaluation[columns])
    return query_key.isin(train_key)


def support_masks(dataset, frame, ids, train_positions, evaluation_positions, x, schema, oov_slots):
    """Compute same-physical-domain coverage on the original typed categories."""
    train = frame.iloc[train_positions]
    evaluation = frame.iloc[evaluation_positions]
    train_x, eval_x = x[train_positions], x[evaluation_positions]
    groups = {}
    if ids is not None:
        item_col = "movie_id" if dataset == ML else "video_id"
        for col, prefix in (("user_id", "user"), (item_col, "item")):
            seen = ids[col].iloc[evaluation_positions].isin(ids[col].iloc[train_positions]).to_numpy()
            groups[prefix + "_seen"] = seen
            groups[prefix + "_unseen"] = ~seen
    if dataset == KR:
        seen = _joint_seen(train, evaluation, VIDEO_FIELDS)
        groups["video_fields_seen"] = seen
        groups["video_fields_unseen"] = ~seen

    unseen_any = np.zeros(len(evaluation), dtype=bool)
    oov_any = np.zeros(len(evaluation), dtype=bool)
    encoded_unseen_any = np.zeros(len(evaluation), dtype=bool)
    fields = {}
    for col in schema["sparse_columns"]:
        j = schema["columns"].index(col)
        # Training has no OOV codes. Membership in observed encoded values is
        # therefore an exact test of coverage under this field's encoding.
        known = np.unique(train_x[:, j])
        seen = np.isin(eval_x[:, j], known)
        oov = np.zeros(len(evaluation), dtype=bool)
        if oov_slots[col] is not None:
            oov = eval_x[:, j] == oov_slots[col]
        unseen_any |= ~seen
        oov_any |= oov
        encoded_unseen = ~seen & ~oov
        encoded_unseen_any |= encoded_unseen
        # KR's local domain has a spare slot, though it is never emitted.
        reserved = int(oov_slots[col] is not None or
                       (dataset == KR and col == "domain_indicator" and schema["vocab_sizes"][col] == 2))
        fields[col] = {
            "train_unique_encoded_categories": len(known),
            "vocabulary_categories_unseen_in_domain_train": schema["vocab_sizes"][col] - reserved - len(known),
            "unseen_rows": int((~seen).sum()), "unseen_rate": float((~seen).mean()),
            "oov_rows": int(oov.sum()), "oov_rate": float(oov.mean()),
            "unseen_but_encoded_rows": int(encoded_unseen.sum()),
            "unseen_but_encoded_rate": float(encoded_unseen.mean()),
        }
    fields["any_sparse_field"] = {"unseen_rows": int(unseen_any.sum()),
                                  "unseen_rate": float(unseen_any.mean()),
                                  "oov_rows": int(oov_any.sum()), "oov_rate": float(oov_any.mean()),
                                  "unseen_but_encoded_rows": int(encoded_unseen_any.sum()),
                                  "unseen_but_encoded_rate": float(encoded_unseen_any.mean())}
    audit = {"rows": len(evaluation), "fields": fields,
             "groups": {name: {"rows": int(mask.sum()), "rate": float(mask.mean())}
                        for name, mask in groups.items()}}
    if ids is not None:
        audit["train_unique_ids"] = {
            "users": int(ids["user_id"].iloc[train_positions].nunique()),
            "items": int(ids["movie_id" if dataset == ML else "video_id"].iloc[train_positions].nunique()),
        }
    return groups, audit


def _path(directory, d, role, suffix):
    return directory / f"d{d}-{role}-{suffix}"


def _save_array(directory, d, role, suffix, values):
    np.save(_path(directory, d, role, suffix + ".npy"), values, allow_pickle=False)
    return sha_array(values)


def _read_array(directory, d, role, suffix, *, expected=None):
    values = np.load(_path(directory, d, role, suffix + ".npy"), mmap_mode="c", allow_pickle=False)
    if expected is not None:
        require(sha_array(values) == expected, f"Population cache {d}/{role}/{suffix} identity mismatch")
    return values


def _rates(y):
    return [float(value) for value in y.mean(axis=0)]


def _arm_directory(cache_dir, dataset, arm):
    return Path(cache_dir) / "populations" / dataset / arm


def _role_labels(path, dataset, source_rows, split):
    positions = np.concatenate([split[d][role] for d in range(3) for role in ROLES[:2]])
    labels = np.full((len(source_rows), 2), np.nan, dtype=np.float32)
    labels[positions] = read_selected_labels(path, dataset, source_rows[positions])
    return labels


def _population_ids(dataset, ids, positions):
    if ids is None:
        return None
    item_col = "movie_id" if dataset == ML else "video_id"
    return {"users": int(ids["user_id"].iloc[positions].nunique()),
            "items": int(ids[item_col].iloc[positions].nunique())}


def _write_arm(cache_dir, dataset, arm, path, source_sha, frame, ids, source_rows,
               canonical_rows, split, labels, *, identity_kind, historical=None,
               original_frame=None, historical_schema=None):
    directory = _arm_directory(cache_dir, dataset, arm)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": dataset, "arm": arm, "path": str(path), "raw_sha256": source_sha,
        "identity_kind": identity_kind, "canonical_rows_hash": sha_array(canonical_rows),
        "source_rows_hash": sha_array(source_rows),
        "source_dtypes": {c: str(frame[c].dtype) for c in frame.columns},
        "source_parser": frame.attrs.get("source_parser"),
        "fit_scope": ("global_train" if arm in ("G", "D") else
                      "domain_train" if arm == "T" else "domain_all_x"),
        "physical_domains": [],
    }
    fit_details = {}
    if arm == "D":
        manifest["encoder_source_parser"] = original_frame.attrs.get("source_parser")
        train = np.sort(np.concatenate([split[d]["train"] for d in range(3)]))
        encoded, schema, detail = encode(original_frame, dataset, train, original=True)
        detail["fit_row_id_hash"] = sha_array(canonical_rows[train])

    for d in range(3):
        positions = np.flatnonzero(frame["domain_indicator"].to_numpy() == d)
        domain_frame = frame.iloc[positions].reset_index(drop=True)
        domain_ids = ids.iloc[positions].reset_index(drop=True) if ids is not None else None
        local = {role: np.searchsorted(positions, split[d][role]) for role in ROLES}
        if arm == "G":
            schema = historical_schema
            d_x = np.empty((len(positions), len(frame.columns)), dtype=np.float32)
            for role in ROLES[:2]:
                hx, hy, hr = historical[role]
                keep = hx[:, -1] == d
                require(np.array_equal(hr[keep], canonical_rows[split[d][role]]),
                        "Historical G canonical row order mismatch")
                require(np.array_equal(hy[keep], labels[split[d][role]]),
                        "Historical G allowed labels mismatch")
                d_x[local[role]] = hx[keep]
            oov_slots = {c: 0 if c != "domain_indicator" else None
                         for c in schema["sparse_columns"]}
            fit_rows = np.sort(np.concatenate([canonical_rows[split[j]["train"]] for j in range(3)]))
            detail = {"encoder_hash": schema["encoder_hash"], "scaler_hash": schema["scaler_hash"],
                      "fit_rows": len(fit_rows), "fit_row_id_hash": sha_array(fit_rows),
                      "oov_slots": oov_slots}
        elif arm == "D":
            d_x = encoded[positions]
        else:
            fit = local["train"] if arm == "T" else np.arange(len(positions), dtype=np.int64)
            d_x, schema, detail = encode(domain_frame, dataset, fit)
            detail["fit_row_id_hash"] = sha_array(canonical_rows[positions[fit]])
        fit_details[str(d)] = detail
        domain = {"physical_domain": d, "features": schema, "fit": detail,
                  "full_unique_ids": _population_ids(dataset, ids, positions),
                  "roles": {}}
        for role in ROLES:
            pos, loc = split[d][role], local[role]
            role_record = {"rows": len(pos),
                           "row_ids_hash": _save_array(directory, d, role, "rows", canonical_rows[pos]),
                           "source_rows_hash": _save_array(directory, d, role, "source_rows", source_rows[pos])}
            if role != "test" or (dataset, arm) in ENDPOINTS:
                role_record["x_hash"] = _save_array(directory, d, role, "x", d_x[loc])
                role_record["preencoded_x_hash"] = _preencoded_hash(frame.iloc[pos])
            if role in ROLES[:2]:
                y = labels[pos]
                require(np.isin(y, (0, 1)).all(), "Missing eligible labels")
                role_record["y_hash"] = _save_array(directory, d, role, "y", y)
                role_record["positive_rate"] = _rates(y)
            if role == "validation" or (role == "test" and (dataset, arm) in ENDPOINTS):
                masks, coverage = support_masks(dataset, domain_frame, domain_ids, local["train"],
                                                loc, d_x, schema, detail["oov_slots"])
                mask_path = _path(directory, d, role, "support.npz")
                np.savez(mask_path, **masks)
                # All-X Test masks are prepared for endpoint use and their counts
                # become visible in the endpoint's authorized diagnostic metrics.
                role_record["support_sha256"] = sha_file(mask_path)
                coverage_path = _path(directory, d, role, "coverage.json")
                write_json(coverage_path, coverage)
                role_record["coverage_sha256"] = sha_file(coverage_path)
                if role == "validation":
                    role_record["coverage"] = coverage
            domain["roles"][role] = role_record
        manifest["physical_domains"].append(domain)
    write_json(directory / "manifest.json", manifest)
    return manifest


def _historical(cache_dir, dataset, path, labels, split):
    cache = Path(cache_dir) / "historical_G"
    cache.mkdir(parents=True, exist_ok=True)
    population = HistoricalPopulation(dataset, path, cache)
    arrays = population.fit_arrays()
    for role in ROLES:
        ids = np.sort(np.concatenate([split[d][role] for d in range(3)]))
        require(audited_data.row_ids_hash(ids) == population.identity["split_row_id_hashes"][role],
                f"Historical G {role} row identity mismatch")
    require([len(split[d]["train"]) for d in range(3)] == population.identity["train_domain_counts"],
            "Historical G physical training counts mismatch")
    return population, arrays


def _record_historical(cache_dir, dataset, path, source_sha, frame, sidecar, source_rows,
                       split, labels, historical):
    pop, arrays = historical
    manifest = _write_arm(cache_dir, dataset, "G", path, source_sha, frame, sidecar,
                          source_rows, source_rows, split, labels, identity_kind="canonical",
                          historical=arrays, historical_schema=pop.features)
    manifest["historical_identity"] = pop.identity
    write_json(_arm_directory(cache_dir, dataset, "G") / "manifest.json", manifest)


def _prepare_base_arms(cache_dir, dataset, path, frame, sidecar, source_rows):
    domain = frame["domain_indicator"].to_numpy()
    g_split = split_positions(domain, global_first=True)
    local_split = split_positions(domain)
    require(_counts(local_split) == COUNTS[dataset], f"{dataset} natural domain counts differ")
    require(np.array_equal(source_rows, np.arange(len(frame))), "Canonical source rows are not contiguous")
    g_y = _role_labels(path, dataset, source_rows, g_split)
    historical = _historical(cache_dir, dataset, path, g_y, g_split)
    _record_historical(cache_dir, dataset, path, SOURCES[dataset], frame, sidecar,
                       source_rows, g_split, g_y, historical)
    del g_y, historical
    labels = _role_labels(path, dataset, source_rows, local_split)
    original_frame = load_source(dataset, path, historical_types=True)[0] if dataset == KR else frame
    for arm in ("D", "T", "E"):
        _write_arm(cache_dir, dataset, arm, path, SOURCES[dataset], frame, sidecar,
                   source_rows, source_rows, local_split, labels, identity_kind="canonical",
                   original_frame=original_frame if arm == "D" else None)
    return g_split, local_split


def _prepare_ml(cache_dir, path):
    frame, ids, rows = load_source(ML, path)
    require(len(frame) == 1_000_209, "MovieLens population count mismatch")
    _prepare_base_arms(cache_dir, ML, path, frame, ids, rows)


def _eligible_positions(split):
    return np.sort(np.concatenate([split[d][role] for d in range(3) for role in ROLES[:2]]))


def _prepare_kr(cache_dir, p3_path, author_path):
    p3_x, _, p3_rows = load_source(KR, p3_path)
    a_x, a_keys, a_rows = load_source(KR, author_path, author=True)
    require(len(p3_x) == len(a_x) == 2_507_666, "KuaiRand population count mismatch")
    p3_domain = p3_x["domain_indicator"].to_numpy()
    g_split = split_positions(p3_domain, global_first=True)
    local_split = split_positions(p3_domain)
    a_split = split_positions(a_x["domain_indicator"].to_numpy())
    require(_counts(local_split) == _counts(a_split) == COUNTS[KR],
            "KuaiRand domain counts mismatch")
    a_labels = _role_labels(author_path, KR, a_rows, a_split)
    source_dir = p3_path.parent.parent / "kaggle_raw/KuaiRand-Pure/KuaiRand-Pure/data"
    alignment = {"p3_source_dir": str(source_dir), "p3_alignment_available": False,
                 "author_mapping_available": False}
    sidecar = None
    permutation = None
    base_allowed = np.union1d(_eligible_positions(g_split), _eligible_positions(local_split))
    try:
        sidecar, receipt = reconstruct_p3(source_dir, p3_path)
        require(len(sidecar) == len(p3_x), "Reconstructed P3 sidecar length mismatch")
        require(np.array_equal(sidecar["tab"].map({0: 0, 1: 1, 4: 2}).to_numpy(), p3_domain),
                "Reconstructed P3 physical domain mismatch")
        receipt["allowed_base_label_verification"] = verify_p3_labels(
            sidecar, p3_path, source_dir, base_allowed)
        alignment.update(receipt, p3_alignment_available=True)
    except (ValueError, OSError, TypeError, KeyError, pd.errors.ParserError) as exc:
        alignment["p3_alignment_error"] = f"{type(exc).__name__}: {exc}"
        sidecar = None

    if sidecar is not None:
        try:
            permutation, duplicates = occurrence_permutation(sidecar, a_keys)
            allowed = np.zeros(len(a_x), dtype=bool)
            allowed[_eligible_positions(a_split)] = True
            # Identify distinct X before any E_order label reads; this is
            # important if a repeated-key group crosses a role boundary.
            disambiguate_x(duplicates, p3_x, a_x, permutation, allowed)
            play_mappings = disambiguate_play_time(
                duplicates, p3_x, a_x, permutation, allowed,
                sidecar, source_dir, author_path, a_keys, a_rows)
            require(np.array_equal(p3_domain[permutation], a_x["domain_indicator"].to_numpy()),
                    "P3/author physical domains disagree after event mapping")
            candidate_rows = permutation[allowed]
            p3_y = np.full((len(p3_x), 2), np.nan, dtype=np.float32)
            p3_y[candidate_rows] = read_selected_labels(p3_path, KR, candidate_rows)
            try:
                receipt = verify_p3_labels(sidecar, p3_path, source_dir,
                                           np.setdiff1d(candidate_rows, base_allowed))
            except (ValueError, OSError, TypeError, KeyError, pd.errors.ParserError) as exc:
                sidecar = None
                alignment["p3_alignment_available"] = False
                alignment["p3_alignment_error"] = f"{type(exc).__name__}: {exc}"
                raise
            alignment["allowed_e_order_extra_label_verification"] = receipt
            duplicate_receipt = verify_duplicate_groups(
                duplicates, p3_x, a_x, permutation, allowed, p3_y, a_labels,
                play_mappings=play_mappings)
            alignment["duplicate_mapping"] = duplicate_receipt
            alignment["raw_field_comparison"] = compare_sources(
                p3_x, a_x, permutation,
                excluded_canonical_rows=duplicate_receipt["ambiguous_test_canonical_rows"])
            alignment["allowed_label_differences"] = {
                str(d): {role: (p3_y[permutation[a_split[d][role]]] !=
                                 a_labels[a_split[d][role]]).sum(axis=0).astype(int).tolist()
                         for role in ROLES[:2]} for d in range(3)}
            alignment["author_mapping_available"] = True
        except (ValueError, OSError, TypeError, KeyError, pd.errors.ParserError) as exc:
            alignment["author_mapping_error"] = f"{type(exc).__name__}: {exc}"
            permutation = None

    identity_directory = Path(cache_dir) / "identities" / KR
    identity_directory.mkdir(parents=True, exist_ok=True)
    if sidecar is not None:
        np.save(identity_directory / "p3_source_events.npy", sidecar.to_numpy(np.int64),
                allow_pickle=False)
        alignment["p3_source_event_columns"] = list(sidecar.columns)
        alignment["p3_source_events_sha256"] = sha_file(identity_directory / "p3_source_events.npy")
    np.save(identity_directory / "author_source_events.npy", a_keys[KEYS].to_numpy(np.int64),
            allow_pickle=False)
    alignment["author_source_events_sha256"] = sha_file(identity_directory / "author_source_events.npy")
    alignment["author_duplicate_key_rows"] = int(a_keys.duplicated(KEYS, keep=False).sum())

    _prepare_base_arms(cache_dir, KR, p3_path, p3_x, sidecar, p3_rows)
    if permutation is not None:
        np.save(identity_directory / "author_to_p3.npy", permutation, allow_pickle=False)
        alignment["permutation_file"] = str(identity_directory / "author_to_p3.npy")
        p3_in_author_order = p3_x.iloc[permutation].reset_index(drop=True)
        ids = sidecar.iloc[permutation].reset_index(drop=True)
        labels = _role_labels(p3_path, KR, permutation, a_split)
        _write_arm(cache_dir, KR, "E_order", p3_path, SOURCES[KR], p3_in_author_order, ids,
                   permutation, permutation, a_split, labels, identity_kind="canonical")
    canonical = permutation if permutation is not None else a_rows
    _write_arm(cache_dir, KR, "A", author_path, AUTHOR_SHA, a_x, a_keys, a_rows, canonical,
               a_split, a_labels, identity_kind="canonical" if permutation is not None else "author_source")
    if permutation is not None:
        e_order = read_json(_arm_directory(cache_dir, KR, "E_order") / "manifest.json")
        author = read_json(_arm_directory(cache_dir, KR, "A") / "manifest.json")
        alignment["encoded_comparison"] = {
            str(d): {
                "schema_equal": e_order["physical_domains"][d]["features"] ==
                                author["physical_domains"][d]["features"],
                "roles": {role: {field: e_order["physical_domains"][d]["roles"][role][field] ==
                                        author["physical_domains"][d]["roles"][role][field]
                                  for field in ("row_ids_hash", "x_hash", "y_hash",
                                                "preencoded_x_hash")}
                          for role in ROLES[:2]}}
            for d in range(3)}
    write_json(identity_directory / "alignment.json", alignment)
    return alignment


def _row_arrays(cache_dir, dataset, arm, manifest, d):
    directory = _arm_directory(cache_dir, dataset, manifest.get("base_arm", arm))
    return {role: _read_array(directory, d, role, "rows",
                              expected=manifest["physical_domains"][d]["roles"][role]["row_ids_hash"])
            for role in ROLES}


def overlap_matrix(left, right):
    """Counts for all 3x3 role pairs, using event identity and multiplicity checks."""
    return [[int(len(np.intersect1d(left[role_a], right[role_b], assume_unique=True)))
             for role_b in ROLES] for role_a in ROLES]


def common_support_masks(left_rows, left_y, right_rows, right_y):
    _, left_idx, right_idx = np.intersect1d(left_rows, right_rows, assume_unique=True,
                                            return_indices=True)
    events_l = np.zeros(len(left_rows), dtype=bool)
    events_r = np.zeros(len(right_rows), dtype=bool)
    same_l = np.zeros((len(left_rows), 2), dtype=bool)
    same_r = np.zeros((len(right_rows), 2), dtype=bool)
    same = left_y[left_idx] == right_y[right_idx]
    events_l[left_idx] = True
    events_r[right_idx] = True
    same_l[left_idx] = same
    same_r[right_idx] = same
    return (events_l, same_l), (events_r, same_r), {
        "common_events": len(left_idx), "label_disagreement": (~same).sum(axis=0).astype(int).tolist()}


def _manifests(cache_dir, dataset, alignment=None):
    requested = ["G", "D", "T", "E"] + (["E_order", "A"] if dataset == KR else [])
    manifests = {}
    for arm in requested:
        if arm == "E_order" and not alignment["author_mapping_available"]:
            continue
        manifests[arm] = read_json(_arm_directory(cache_dir, dataset, arm) / "manifest.json")
    base = "E" if dataset == ML else "A"
    # S inherits the identical data cache and fit identity.
    manifests["S"] = json.loads(json.dumps(manifests[base]))
    manifests["S"].update(arm="S", base_arm=base)
    _arm_directory(cache_dir, dataset, "S").mkdir(parents=True, exist_ok=True)
    return manifests


def _pairs(cache_dir, dataset, manifests):
    overlaps = {}
    adjacent = {("G", "D"), ("D", "T"), ("T", "E")}
    adjacent |= {("E", "S")} if dataset == ML else {("E", "E_order"),
                                                   ("E_order", "A"), ("A", "S")}
    for left, right in itertools.combinations(manifests, 2):
        pair_name = f"{left}-{right}"
        a, b = manifests[left], manifests[right]
        if a["identity_kind"] != b["identity_kind"]:
            overlaps[pair_name] = {"available": False, "reason": "Author event alignment unavailable"}
            continue
        pair = {"available": True, "role_order": list(ROLES), "domains": {}}
        for d in range(3):
            left_rows = _row_arrays(cache_dir, dataset, left, a, d)
            right_rows = _row_arrays(cache_dir, dataset, right, b, d)
            matrix = overlap_matrix(left_rows, right_rows)
            pair["domains"][str(d)] = {"role_overlap": matrix}
            if (left, right) not in adjacent:
                continue
            role = "validation"
            a_dir = _arm_directory(cache_dir, dataset, a.get("base_arm", left))
            b_dir = _arm_directory(cache_dir, dataset, b.get("base_arm", right))
            a_y = _read_array(a_dir, d, role, "y", expected=a["physical_domains"][d]["roles"][role]["y_hash"])
            b_y = _read_array(b_dir, d, role, "y", expected=b["physical_domains"][d]["roles"][role]["y_hash"])
            masks_l, masks_r, stats = common_support_masks(left_rows[role], a_y, right_rows[role], b_y)
            pair["domains"][str(d)]["common_validation"] = stats
            for arm, neighbor, manifest, masks in ((left, right, a, masks_l),
                                                   (right, left, b, masks_r)):
                directory = _arm_directory(cache_dir, dataset, arm)
                mask_path = _path(directory, d, role, f"common-{neighbor}.npz")
                np.savez(mask_path, events=masks[0], same_labels=masks[1])
                record = manifest["physical_domains"][d]["roles"][role]
                record.setdefault("common", {})[neighbor] = {
                    "sha256": sha_file(mask_path), **stats}
        overlaps[pair_name] = pair
    if dataset == KR and "E_order" not in manifests:
        for arm in ("G", "D", "T", "E", "A", "S"):
            overlaps[f"{arm}-E_order"] = {"available": False, "reason": "E_order event alignment failed"}
    return overlaps


def _verify_matched_roles(manifests, left, right):
    for d in range(3):
        a = manifests[left]["physical_domains"][d]["roles"]
        b = manifests[right]["physical_domains"][d]["roles"]
        for role in ROLES:
            require(a[role]["row_ids_hash"] == b[role]["row_ids_hash"],
                    f"{left}/{right} ordered row identity differs in d{d}/{role}")
            if role != "test" and left in ("D", "T") and right in ("T", "E"):
                require(a[role]["y_hash"] == b[role]["y_hash"] and
                        a[role]["preencoded_x_hash"] == b[role]["preencoded_x_hash"],
                        f"{left}/{right} raw X/y differs in d{d}/{role}")


def _source_receipt():
    root = Path(__file__).resolve().parents[2]
    blobs = {}
    for path in HISTORICAL_PATHS:
        blob = subprocess.check_output(["git", "-C", str(root), "rev-parse",
                                        f"{HISTORY_COMMIT}:{path}"], text=True).strip()
        blobs[path] = blob
    return {"historical_kr_commit": HISTORY_COMMIT, "historical_kr_blobs": blobs,
            "official_ml_commit": "1b30217477836cac8f9bb68329a91e1c805aa4f5",
            "pandas_version": pd.__version__}


def prepare_all(cache_dir: Path, ml_path: Path, p3_path: Path, author_path: Path) -> dict:
    """Build the shared diagnosis cache before any model training."""
    cache_dir = Path(cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {ML: Path(ml_path).resolve(), KR: Path(p3_path).resolve(),
             "author": Path(author_path).resolve()}
    with file_lock(cache_dir / ".prepare.lock"):
        for name, path in paths.items():
            require(sha_file(path) == SOURCES[name], f"{name} source SHA-256 mismatch")
        audit_path = cache_dir / "AUDIT.json"
        if audit_path.exists():
            audit_path.unlink()
        audit = {"sources": {name: {"path": str(path), "sha256": SOURCES[name]}
                             for name, path in paths.items()},
                 "source_receipt": _source_receipt(), "populations": {},
                 "overlaps": {}, "diagnostic_test_endpoints": [[ML, "E"], [KR, "A"]]}
        _prepare_ml(cache_dir, paths[ML])
        alignment = _prepare_kr(cache_dir, paths[KR], paths["author"])
        audit["kr_alignment"] = alignment
        for dataset in (ML, KR):
            manifests = _manifests(cache_dir, dataset, alignment)
            _verify_matched_roles(manifests, "D", "T")
            _verify_matched_roles(manifests, "T", "E")
            if dataset == KR and "E_order" in manifests:
                _verify_matched_roles(manifests, "E_order", "A")
            audit["overlaps"][dataset] = _pairs(cache_dir, dataset, manifests)
            audit["populations"][dataset] = {}
            for arm, manifest in manifests.items():
                directory = _arm_directory(cache_dir, dataset, arm)
                manifest_path = directory / "manifest.json"
                write_json(manifest_path, manifest)
                audit["populations"][dataset][arm] = {
                    "available": True, "manifest_path": str(manifest_path),
                    "manifest_sha256": sha_file(manifest_path),
                    "identity_kind": manifest["identity_kind"],
                    "source_parser": manifest["source_parser"],
                    "encoder_source_parser": manifest.get("encoder_source_parser"),
                    "fit_scope": manifest["fit_scope"], "physical_domains": [
                        {"physical_domain": d["physical_domain"], "full_unique_ids": d["full_unique_ids"],
                         "role_rows": {role: d["roles"][role]["rows"] for role in ROLES},
                         "fit": d["fit"], "features": d["features"],
                         "coverage": d["roles"]["validation"]["coverage"]}
                        for d in manifest["physical_domains"]]}
            if dataset == KR and "E_order" not in manifests:
                audit["populations"][dataset]["E_order"] = {
                    "available": False, "reason": alignment.get("author_mapping_error",
                                                                alignment.get("p3_alignment_error"))}
        for name, path in paths.items():
            require(sha_file(path) == SOURCES[name], f"{name} input changed during preprocessing")
        write_json(audit_path, audit)
        return audit


class Population:
    """Read an admitted immutable cache; Test targets are read only on authorization."""

    def __init__(self, dataset: str, arm: str, cache_dir: Path):
        self.cache_dir = Path(cache_dir).resolve()
        self.dataset, self.arm = dataset, arm
        audit = read_json(self.cache_dir / "AUDIT.json")
        record = audit["populations"][dataset][arm]
        require(record["available"], f"{dataset}/{arm} unavailable: {record.get('reason')}")
        self.directory = _arm_directory(self.cache_dir, dataset, arm)
        manifest_path = self.directory / "manifest.json"
        require(sha_file(manifest_path) == record["manifest_sha256"], "Population manifest differs from audit")
        self.manifest = read_json(manifest_path)
        self.array_directory = _arm_directory(self.cache_dir, dataset,
                                               self.manifest.get("base_arm", arm))
        self.features = [entry["features"] for entry in self.manifest["physical_domains"]]
        if (dataset, arm) == (KR, "A") and self.manifest["identity_kind"] == "canonical":
            self.ambiguous_test_canonical_rows = np.asarray(
                audit["kr_alignment"]["duplicate_mapping"]["ambiguous_test_canonical_rows"], dtype=np.int64)
        self.test_label_audit = None

    def _authorize(self, role, authorized):
        require(role in ROLES, f"Unknown population role: {role}")
        if role == "test":
            require(authorized is True and (self.dataset, self.arm) in ENDPOINTS,
                    f"Test labels and diagnostics unavailable for {self.dataset}/{self.arm}")

    def _role_array(self, d, role, name):
        entry = self.manifest["physical_domains"][d]["roles"][role]
        hash_name = "row_ids_hash" if name == "rows" else name + "_hash"
        return _read_array(self.array_directory, d, role, name, expected=entry[hash_name])

    def arrays(self, role, *, authorized=False):
        self._authorize(role, authorized)
        if role != "test":
            return [(self._role_array(d, role, "x"), self._role_array(d, role, "y"),
                     self._role_array(d, role, "rows")) for d in range(3)]

        source_path = Path(self.manifest["path"])
        expected_hash = self.manifest["raw_sha256"]
        require(sha_file(source_path) == expected_hash, "Authorized Test source SHA-256 mismatch")
        source_rows = [self._role_array(d, role, "source_rows") for d in range(3)]
        labels = read_selected_labels(source_path, self.dataset, np.concatenate(source_rows))
        require(sha_file(source_path) == expected_hash, "Authorized Test source changed while reading")
        bounds = np.cumsum([0] + [len(rows) for rows in source_rows])
        output = [(self._role_array(d, role, "x"), labels[bounds[d]:bounds[d + 1]],
                   self._role_array(d, role, "rows")) for d in range(3)]
        if (self.dataset, self.arm) == (KR, "A"):
            self.test_label_audit = self._authorized_author_comparison(output)
        return output

    def _authorized_author_comparison(self, output):
        if self.manifest["identity_kind"] != "canonical":
            return {"available": False, "reason": "P3/author event alignment unavailable"}
        p3_populations = [Population(KR, arm, self.cache_dir) for arm in ("G", "D")]
        records = {}
        for d, (_, a_y, a_rows) in enumerate(output):
            ambiguous = np.isin(a_rows, self.ambiguous_test_canonical_rows)
            overlap = np.zeros(len(a_rows), dtype=bool)
            found = np.zeros(len(a_rows), dtype=bool)
            p3_y = np.full((len(a_rows), 2), np.nan, dtype=np.float32)
            for p3 in p3_populations:
                for role in ROLES[:2]:
                    rows = p3._role_array(d, role, "rows")
                    y = p3._role_array(d, role, "y")
                    _, a_idx, p_idx = np.intersect1d(a_rows, rows, assume_unique=True,
                                                    return_indices=True)
                    overlap[a_idx] = True
                    verified = ~ambiguous[a_idx]
                    a_idx, p_idx = a_idx[verified], p_idx[verified]
                    existing = found[a_idx]
                    require(np.array_equal(p3_y[a_idx[existing]], y[p_idx[existing]]),
                            "Previously allowed P3 labels disagree")
                    p3_y[a_idx] = y[p_idx]
                    found[a_idx] = True
            records[str(d)] = {"author_test_rows": len(a_rows),
                               "candidate_lawful_p3_rows": int(overlap.sum()),
                               "common_lawful_p3_rows": int(found.sum()),
                               "verified_matched_rows": int(found.sum()),
                               "excluded_ambiguous_rows": int(ambiguous.sum()),
                               "excluded_ambiguous_lawful_p3_rows": int((overlap & ambiguous).sum()),
                               "label_disagreement": (p3_y[found] != a_y[found]).sum(axis=0).astype(int).tolist()}
        return {"available": True, "p3_label_scope": "union of G and D Train/Validation",
                "domains": records}

    def diagnostics(self, role, *, authorized=False):
        self._authorize(role, authorized)
        require(role in ("validation", "test"), "Diagnostics require evaluation role")
        diagnostics = []
        for d in range(3):
            record = self.manifest["physical_domains"][d]
            role_record = record["roles"][role]
            support_path = _path(self.array_directory, d, role, "support.npz")
            require(sha_file(support_path) == role_record["support_sha256"], "Support mask hash mismatch")
            with np.load(support_path, allow_pickle=False) as source:
                support = {key: source[key] for key in source.files}
            coverage_path = _path(self.array_directory, d, role, "coverage.json")
            require(sha_file(coverage_path) == role_record["coverage_sha256"], "Support coverage hash mismatch")
            common = {}
            for neighbor, entry in role_record.get("common", {}).items():
                path = _path(self.directory, d, role, f"common-{neighbor}.npz")
                require(sha_file(path) == entry["sha256"], "Common event mask hash mismatch")
                with np.load(path, allow_pickle=False) as source:
                    common[neighbor] = {key: source[key] for key in source.files}
            diagnostics.append({"support": support, "common": common,
                                "train_positive_rate": record["roles"]["train"]["positive_rate"],
                                "coverage": read_json(coverage_path)})
        return diagnostics

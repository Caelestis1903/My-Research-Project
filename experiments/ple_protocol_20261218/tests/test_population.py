"""Synthetic checks for population roles, typed encoding, and event alignment."""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

from experiments.ple_protocol_20261218 import alignment, population as pop
from experiments.ple_protocol_20261218.alignment import (
    compare_sources, disambiguate_x, occurrence_permutation, read_selected_labels,
    verify_duplicate_groups,
)


def ml_frame():
    return pd.DataFrame({
        "user_id": [10, 2, 10, 8, 2, 3],
        "movie_id": [100, 20, 100, 20, 200, 300],
        "gender": ["M", "F", "M", "F", "F", "M"],
        "age": [1, 1, 1, 18, 18, 18],
        "occupation": [2, 10, 2, 11, 2, 10],
        "zip": ["a", "b", "a", "c", "b", "a"],
        "cate_id": ["Drama", "Action", "Drama", "Comedy", "Action", "Drama"],
        "domain_indicator": [0] * 6,
    })


def kr_frame(size=6):
    data = {c: np.arange(size) % 2 for c in pop.COLUMNS[pop.KR]}
    data["domain_indicator"] = np.full(size, 2)
    data["tag"] = ["b", "a", None, "c", "a", None][:size]
    data["server_height"] = [10, 2, 10, 8, 2, 3][:size]
    return pd.DataFrame(data)


def test_split_preserves_canonical_relative_order_and_uses_domain_before_split():
    domains = np.tile(np.array([2, 1, 0]), 10)
    local = pop.split_positions(domains)
    global_first = pop.split_positions(domains, global_first=True)
    assert pop._counts(local) == [[8, 1, 1]] * 3
    for d in range(3):
        source = np.flatnonzero(domains == d)
        np.testing.assert_array_equal(np.concatenate(list(local[d].values())), source)
    uneven = np.array([0] * 10 + [1] * 10 + [2] * 10)
    assert pop._counts(pop.split_positions(uneven, global_first=True)) != pop._counts(local)
    np.testing.assert_array_equal(global_first[2]["train"], np.arange(0, 24, 3))


def test_ml_typed_encoder_matches_sklearn_and_tail_oov():
    frame = ml_frame()
    e_x, e_schema, e_detail = pop.encode(frame, pop.ML, np.arange(len(frame)))
    for name in e_schema["sparse_columns"]:
        j = e_schema["columns"].index(name)
        expected = LabelEncoder().fit_transform(frame[name])
        np.testing.assert_array_equal(e_x[:, j], expected)
        assert e_schema["vocab_sizes"][name] == frame[name].nunique()
    np.testing.assert_allclose(e_x[:, 3], MinMaxScaler().fit_transform(frame[["age"]])[:, 0])
    assert e_detail["oov_slots"]["movie_id"] is None
    t_x, t_schema, t_detail = pop.encode(frame, pop.ML, np.arange(3))
    assert t_schema["vocab_sizes"]["movie_id"] == 3
    assert t_detail["oov_slots"]["movie_id"] == 2
    assert t_x[4, t_schema["columns"].index("movie_id")] == 2
    # sklearn's constant train-age scaler maps held-out age by raw offset.
    assert t_x[3, 3] == 17
    np.testing.assert_array_equal(t_x[:, -1], 0)


def test_kr_typed_encoder_missing_and_physical_route():
    frame = kr_frame()
    x, schema, detail = pop.encode(frame, pop.KR, np.arange(len(frame)))
    j = schema["columns"].index("tag")
    np.testing.assert_array_equal(x[:, j], LabelEncoder().fit_transform(frame["tag"]) + 1)
    assert schema["vocab_sizes"]["domain_indicator"] == 2
    np.testing.assert_array_equal(x[:, -1], 0)
    np.testing.assert_array_equal(frame["domain_indicator"], 2)
    train_x, _, _ = pop.encode(frame, pop.KR, np.array([0, 1, 2]))
    assert train_x[3, j] == 0
    assert detail["oov_slots"]["tag"] == 0


def test_original_train_encoding_keeps_physical_domains_and_string_rules():
    frame = ml_frame()
    frame.loc[3:, "domain_indicator"] = 2
    x, schema, detail = pop.encode(frame, pop.ML, np.array([0, 1, 3]), original=True)
    assert schema["vocab_sizes"]["domain_indicator"] == 3
    np.testing.assert_array_equal(x[:, -1], frame["domain_indicator"])
    # String ordering puts "10" before "2" rather than typed numeric ordering.
    assert x[0, 0] == 1 and x[1, 0] == 2
    assert x[5, 0] == 0
    assert detail["oov_slots"]["user_id"] == 0


def test_ml_source_default_inference_preserves_chunk_typed_zip(tmp_path):
    source = tmp_path / "ml.csv"
    source.write_text("user_id,movie_id,gender,age,occupation,zip,genres,rating\n"
                      + "1,2,M,1,3,00005,Drama,5\n" * 160_000
                      + "1,2,M,25,3,ABC,Drama,4\n")
    with pytest.warns(pd.errors.DtypeWarning):
        expected = pd.read_csv(source)
    with pytest.warns(pd.errors.DtypeWarning):
        features, ids, rows = pop.load_source(pop.ML, source)
    pd.testing.assert_series_equal(features["zip"], expected["zip"])
    assert features["zip"].iat[0] == 5
    assert features["zip"].iat[-1] == "ABC"
    assert features.attrs["source_parser"]["mode"] == "source_default"
    assert features.attrs["source_parser"]["parsed_dtypes"]["zip"] == "object"
    assert features.attrs["source_parser"]["dtype_warnings"]
    assert "rating" not in features.attrs["source_parser"]["parsed_dtypes"]
    pd.testing.assert_frame_equal(ids, expected[["user_id", "movie_id"]])
    np.testing.assert_array_equal(rows, np.arange(len(expected)))


def test_kr_source_default_and_historical_explicit_parse_types(tmp_path):
    source = tmp_path / "kr.csv"
    raw = pd.DataFrame({c: [1, 2] for c in alignment.KR_X})
    raw["tab"] = [4, 4]
    raw["tag"] = ["001", "002"]
    raw["user_id"], raw["video_id"], raw["time_ms"] = [10, 20], [50, 60], [100, 200]
    raw["is_click"], raw["long_view"] = [1, 0], [0, 1]
    raw.to_csv(source, index=False)
    expected = pd.read_csv(source)
    for author in (False, True):
        features, _, _ = pop.load_source(pop.KR, source, author=author)
        pd.testing.assert_series_equal(features["tag"], expected["tag"])
        assert features.attrs["source_parser"]["mode"] == "source_default"
        x, schema, _ = pop.encode(features, pop.KR, np.arange(len(features)))
        for col in schema["columns"][:-1]:
            np.testing.assert_array_equal(x[:, schema["columns"].index(col)],
                                          LabelEncoder().fit_transform(expected[col]) + 1)
    historical, _, _ = pop.load_source(pop.KR, source, historical_types=True)
    assert historical.attrs["source_parser"]["mode"] == "historical_kr_explicit"
    assert historical["tag"].tolist() == ["001", "002"]
    assert str(historical["tag"].dtype) == "string"
    assert str(historical["onehot_feat0"].dtype) == "float32"


def test_event_alignment_preserves_repeated_keys_and_proves_equivalence():
    p3 = pd.DataFrame([[1, 1, 10, 0], [1, 1, 10, 0], [2, 3, 4, 4]],
                      columns=alignment.KEYS)
    author = p3.iloc[[2, 0, 1]].reset_index(drop=True)
    permutation, groups = occurrence_permutation(p3, author)
    np.testing.assert_array_equal(permutation, [2, 0, 1])
    px = pd.DataFrame({"x": [8, 8, 3]})
    ax = px.iloc[permutation].reset_index(drop=True)
    allowed = np.ones(3, dtype=bool)
    py = np.array([[1, 0], [1, 0], [0, 1]])
    ay = py[permutation]
    disambiguate_x(groups, px, ax, permutation, allowed)
    receipt = verify_duplicate_groups(groups, px, ax, permutation, allowed, py, ay)
    assert receipt["xy_equivalent_keys"] == 1
    assert receipt["excluded_ambiguous_rows"] == 0
    with pytest.raises(ValueError, match="ambiguous labels"):
        verify_duplicate_groups(groups, px, ax, permutation, allowed,
                                np.array([[1, 0], [0, 0], [0, 1]]), ay)
    with pytest.raises(ValueError, match="straddles Test"):
        disambiguate_x(groups, px, ax, permutation, np.array([True, True, False]))
    altered = author.copy()
    altered.loc[1, "video_id"] = 999
    with pytest.raises(ValueError, match="multisets"):
        occurrence_permutation(p3, altered)


def test_distinct_duplicate_x_resolves_before_allowed_label_selection():
    keys = pd.DataFrame([[1, 1, 2, 4], [1, 1, 2, 4]], columns=alignment.KEYS)
    permutation, groups = occurrence_permutation(keys, keys)
    px = pd.DataFrame({"x": [1, 2]})
    ax = pd.DataFrame({"x": [2, 1]})
    allowed = np.array([True, False])
    disambiguate_x(groups, px, ax, permutation, allowed)
    np.testing.assert_array_equal(permutation, [1, 0])
    receipt = verify_duplicate_groups(groups, px, ax, permutation, allowed,
                                      np.array([[np.nan, np.nan], [0, 1]]),
                                      np.array([[0, 1], [np.nan, np.nan]]))
    assert receipt["x_disambiguated_keys"] == 1
    assert receipt["verified_matched_rows"] == 2


@pytest.mark.parametrize("p_pair,a_pair,resolved", [
    ([101, 202], ["202.0", "101.00"], True),
    ([101, 202], [202, 303], False),
    ([101, 101], [101, 101], False),
    ([101, 202], [202, "invalid"], False),
])
def test_duplicate_play_time_identity_is_role_limited_and_label_independent(
        tmp_path, monkeypatch, p_pair, a_pair, resolved):
    rows = np.arange(20, dtype=np.int64)
    keys = pd.DataFrame({"user_id": rows, "video_id": rows, "time_ms": rows, "tab": 0})
    keys.iloc[16], keys.iloc[3], keys.iloc[19] = keys.iloc[0], keys.iloc[2], keys.iloc[18]
    order = rows.copy()
    order[[0, 16]] = order[[16, 0]]
    a_keys = keys.iloc[order].reset_index(drop=True)
    px = pd.DataFrame({"x": keys["user_id"]})
    ax = px.iloc[order].reset_index(drop=True)
    permutation, groups = occurrence_permutation(keys, a_keys)
    np.testing.assert_array_equal(permutation, rows)
    split = pop.split_positions(np.zeros(len(rows), dtype=np.int64))
    allowed = np.isin(rows, pop._eligible_positions(split))

    p_play = np.full(len(rows), "unused", dtype=object)
    p_play[[0, 16]], p_play[[2, 3]], p_play[18:] = p_pair, [5, 5], "sealed"
    a_play = p_play[order].copy()
    a_play[[0, 16]] = a_pair
    py = np.tile(np.array([[0, 1]], dtype=object), (len(rows), 1))
    py[0], py[18:] = [1, 0], "sealed"
    ay = py[order].copy()
    ay[0] = [1, 1]  # An actual target disagreement survives play-time alignment.
    labels = ["is_click", "long_view"]

    # Original source row numbers differ from canonical and author positions.
    sidecar = keys.copy()
    expected_reads = {}
    raw = keys.assign(play_time_ms=p_play, is_click=py[:, 0], long_view=py[:, 1])
    for i, name in enumerate(alignment.LOG_FILES):
        positions = rows[rows % len(alignment.LOG_FILES) == i][::-1]
        raw.iloc[positions].to_csv(tmp_path / name, index=False)
        sidecar.loc[positions, "log_file"] = i
        sidecar.loc[positions, "log_row"] = np.arange(len(positions))
        expected_reads[name] = np.flatnonzero(np.isin(positions, [0, 2, 3, 16])).tolist()
    a_source_rows = rows * 2 + 1
    author = tmp_path / "author.csv"
    a_raw = a_keys.assign(play_time_ms=a_play, is_click=ay[:, 0], long_view=ay[:, 1])
    a_raw.index = a_source_rows
    a_raw.reindex(np.arange(len(rows) * 2), fill_value="excluded").to_csv(author, index=False)
    expected_reads[author.name] = a_source_rows[[0, 2, 3, 16]].tolist()
    p3_source = tmp_path / "p3.csv"
    pd.DataFrame(py, columns=labels).to_csv(p3_source, index=False)

    # Inspect the actual parser selection. Only wholly eligible duplicate rows
    # and identity/auxiliary columns may reach this CSV reader.
    actual_read_csv = pd.read_csv
    aux_reads = {}

    def checked_read_csv(path, **kwargs):
        if "play_time_ms" in kwargs.get("usecols", []):
            assert set(kwargs["usecols"]) == set(alignment.KEYS + ["play_time_ms"])
            skip = kwargs["skiprows"]
            assert not skip(0)
            selected = [r for r in range(len(rows) * 2) if not skip(r + 1)]
            aux_reads[path.name] = selected
            assert selected == expected_reads[path.name]
        return actual_read_csv(path, **kwargs)

    monkeypatch.setattr(alignment.pd, "read_csv", checked_read_csv)
    disambiguate_x(groups, px, ax, permutation, allowed)
    mappings = alignment.disambiguate_play_time(
        groups, px, ax, permutation, allowed, sidecar, tmp_path, author, a_keys, a_source_rows)
    assert aux_reads == {name: selected for name, selected in expected_reads.items() if selected}
    np.testing.assert_array_equal(permutation, order if resolved else rows)

    p_y = pop._role_labels(p3_source, pop.KR, permutation, split)
    a_y = pop._role_labels(author, pop.KR, a_source_rows, split)
    assert np.isnan(p_y[~allowed]).all() and np.isnan(a_y[~allowed]).all()
    # The verifier receives P3 labels in canonical row order.
    p_y = p_y[np.argsort(permutation)]
    if not resolved:
        assert not mappings
        with pytest.raises(ValueError, match="ambiguous labels"):
            verify_duplicate_groups(groups, px, ax, permutation, allowed, p_y, a_y,
                                    play_mappings=mappings)
        return

    receipt = verify_duplicate_groups(groups, px, ax, permutation, allowed, p_y, a_y,
                                      play_mappings=mappings)
    assert receipt["play_time_ms_checked_keys"] == 2
    assert receipt["play_time_ms_checked_rows"] == 4
    assert receipt["play_time_ms_disambiguated_keys"] == 1
    assert receipt["play_time_ms_disambiguated_rows"] == 2
    assert receipt["xy_equivalent_keys"] == 1
    assert receipt["test_only_occurrence_keys"] == 1
    assert receipt["ambiguous_test_canonical_rows"] == [18, 19]
    assert receipt["verified_matched_rows"] == 18
    assert receipt["permutation_hash"] == pop.audited_data.row_ids_hash(order)
    assert permutation[split[0]["train"]][0] == 16
    assert permutation[split[0]["validation"]][0] == 0
    comparison = compare_sources(px, ax, permutation, excluded_canonical_rows=[18, 19])
    assert comparison["x"]["different_rows"] == 0
    for role, expected in (("train", [1, 0]), ("validation", [0, 0])):
        pos = split[0][role]
        np.testing.assert_array_equal(p_y[permutation[pos]], np.asarray(py[order[pos]], dtype=float))
        np.testing.assert_array_equal(a_y[pos], np.asarray(ay[pos], dtype=float))
        assert (p_y[permutation[pos]] != a_y[pos]).sum(axis=0).tolist() == expected

    changed = permutation.copy()
    changed[[0, 16]] = changed[[16, 0]]
    with pytest.raises(ValueError, match="mapping changed after label selection"):
        verify_duplicate_groups(groups, px, ax, changed, allowed, p_y, a_y,
                                play_mappings=mappings)


def test_raw_category_bijection_and_label_specific_common_support():
    px = pd.DataFrame({"x": ["a", "b", None, "a"]})
    ax = pd.DataFrame({"x": [11, 10, 12, 10]})
    receipt = compare_sources(px, ax, np.array([1, 0, 2, 3]))
    assert receipt["x"]["category_bijection"]
    assert receipt["x"]["missing_difference_rows"] == 1
    l, r, stats = pop.common_support_masks(np.array([5, 7, 8]), np.array([[0, 1], [1, 1], [1, 0]]),
                                            np.array([8, 9, 5]), np.array([[0, 0], [1, 0], [0, 1]]))
    assert stats == {"common_events": 2, "label_disagreement": [1, 0]}
    np.testing.assert_array_equal(l[0], [True, False, True])
    np.testing.assert_array_equal(l[1], [[True, True], [False, False], [False, True]])
    np.testing.assert_array_equal(r[0], [True, False, True])


def test_held_out_duplicate_occurrences_are_excluded_from_source_and_author_test_audits(tmp_path):
    # Domain 0 has three Test rows in author order, including a repeated key
    # whose occurrences have identical X and distinct permitted P3 labels.
    domains = np.r_[np.repeat([0, 1, 2], [24, 8, 8]), [0, 0, 0, 1, 2], [0, 0, 0, 1, 2]]
    rows = np.arange(len(domains), dtype=np.int64)
    px = pd.DataFrame({c: np.ones(len(rows), dtype=np.int64) for c in pop.COLUMNS[pop.KR]})
    px["domain_indicator"] = domains
    px["tag"] = "a"
    keys = pd.DataFrame({"user_id": rows, "video_id": rows, "time_ms": rows,
                         "tab": np.array([0, 1, 4])[domains]})
    keys.iloc[1] = keys.iloc[0]
    d0 = np.flatnonzero(domains == 0)
    order = np.r_[d0[3:], d0[2], d0[:2], np.flatnonzero(domains != 0)]
    ax = px.iloc[order].reset_index(drop=True)
    ax.loc[28:29, "tag"] = "b"
    a_keys = keys.iloc[order].reset_index(drop=True)
    permutation, duplicates = occurrence_permutation(keys, a_keys)
    a_split = pop.split_positions(ax["domain_indicator"])
    allowed = np.zeros(len(rows), dtype=bool)
    allowed[pop._eligible_positions(a_split)] = True
    disambiguate_x(duplicates, px, ax, permutation, allowed)
    np.testing.assert_array_equal(permutation, order)
    py = np.tile(np.array([[0, 1]], dtype=np.float32), (len(rows), 1))
    py[1] = [1, 0]
    ay = py[order].copy()
    ay[28:30] = ay[28:30][::-1]
    permitted_p = np.full_like(py, np.nan)
    permitted_p[permutation[allowed]] = py[permutation[allowed]]
    permitted_a = np.full_like(ay, np.nan)
    permitted_a[allowed] = ay[allowed]
    receipt = verify_duplicate_groups(duplicates, px, ax, permutation, allowed,
                                      permitted_p, permitted_a)
    assert receipt["ambiguous_test_canonical_rows"] == [0, 1]
    assert receipt["test_only_occurrence_keys"] == 1
    assert receipt["verified_matched_rows"] == len(rows) - 2
    comparison = compare_sources(px, ax, permutation,
                                 excluded_canonical_rows=receipt["ambiguous_test_canonical_rows"])
    assert comparison["tag"]["different_rows"] == 0
    assert comparison["tag"]["category_bijection"] is True
    assert comparison["tag"]["excluded_ambiguous_rows"] == 2
    naive = compare_sources(px, ax, permutation)
    assert naive["tag"]["different_rows"] == 2 and not naive["tag"]["category_bijection"]

    source = tmp_path / "author.csv"
    pd.DataFrame(ay, columns=["is_click", "long_view"]).to_csv(source, index=False)
    manifests = {"A": pop._write_arm(tmp_path, pop.KR, "A", source, pop.sha_file(source),
                                     ax, a_keys, rows, permutation, a_split, permitted_a,
                                     identity_kind="canonical")}
    # G/D permit both repeated occurrences. Build their real role arrays so the
    # authorized A endpoint can exercise the audit against distinct P3 labels.
    for arm in ("G", "D"):
        split = pop.split_positions(domains, global_first=(arm == "G"))
        allowed_p3 = pop._eligible_positions(split)
        assert {0, 1}.issubset(allowed_p3)
        labels = np.full_like(py, np.nan)
        labels[allowed_p3] = py[allowed_p3]
        kwargs = {"original_frame": px}
        if arm == "G":
            train = np.sort(np.concatenate([split[d]["train"] for d in range(3)]))
            x, schema, _ = pop.encode(px, pop.KR, train, original=True)
            history = {}
            for role in pop.ROLES[:2]:
                pos = np.sort(np.concatenate([split[d][role] for d in range(3)]))
                history[role] = x[pos], labels[pos], rows[pos]
            kwargs = {"historical": history, "historical_schema": schema}
        manifests[arm] = pop._write_arm(tmp_path, pop.KR, arm, source, pop.sha_file(source),
                                        px, keys, rows, rows, split, labels,
                                        identity_kind="canonical", **kwargs)
    audit = {"populations": {pop.KR: {}}, "kr_alignment": {"duplicate_mapping": receipt}}
    for arm in manifests:
        path = pop._arm_directory(tmp_path, pop.KR, arm) / "manifest.json"
        audit["populations"][pop.KR][arm] = {"available": True, "manifest_sha256": pop.sha_file(path)}
    pop.write_json(tmp_path / "AUDIT.json", audit)
    population = pop.Population(pop.KR, "A", tmp_path)
    with pytest.raises(ValueError, match="Test labels"):
        population.arrays("test")
    native = population.arrays("test", authorized=True)
    for d, (_, labels, ids) in enumerate(native):
        np.testing.assert_array_equal(ids, permutation[a_split[d]["test"]])
        np.testing.assert_array_equal(labels, ay[a_split[d]["test"]])
    assert population.test_label_audit["domains"]["0"] == {
        "author_test_rows": 3, "candidate_lawful_p3_rows": 3,
        "common_lawful_p3_rows": 1, "verified_matched_rows": 1,
        "excluded_ambiguous_rows": 2, "excluded_ambiguous_lawful_p3_rows": 2,
        "label_disagreement": [0, 0],
    }


def test_joint_video_support_uses_eight_field_combination():
    frame = kr_frame()
    # Two new combinations whose individual field values were both seen.
    frame.loc[4, "server_height"] = 2
    for col in pop.VIDEO_FIELDS:
        if col != "server_height":
            frame.loc[4, col] = frame.loc[0, col]
    x, schema, detail = pop.encode(frame, pop.KR, np.arange(len(frame)))
    ids = pd.DataFrame({"user_id": [1, 2, 1, 3, 1, 4], "video_id": [3, 4, 3, 5, 3, 6]})
    masks, audit = pop.support_masks(pop.KR, frame, ids, np.array([0, 1]), np.array([4, 5]),
                                    x, schema, detail["oov_slots"])
    assert masks["item_seen"][0]
    assert not masks["video_fields_seen"][0]
    assert audit["fields"]["server_height"]["unseen_rows"] == 1


def test_role_limited_labels_and_population_guard(tmp_path):
    source = tmp_path / "ratings.csv"
    pd.DataFrame({"rating": [3, 4, "sealed", 5],
                  "other": ["a", "b\nc", "d", "e"]}).to_csv(source, index=False)
    np.testing.assert_array_equal(read_selected_labels(source, pop.ML, [3, 0, 1]),
                                  [[1, 1], [0, 0], [1, 0]])
    p = object.__new__(pop.Population)
    p.dataset, p.arm = pop.ML, "E"
    with pytest.raises(ValueError, match="Test labels"):
        p.arrays("test")
    p.arm = "D"
    with pytest.raises(ValueError, match="Test labels"):
        p.arrays("test", authorized=True)
    p.arm = "G"
    with pytest.raises(ValueError, match="Test labels"):
        p.diagnostics("test", authorized=True)


def test_reconstruction_checks_all_x_before_role_limited_labels(tmp_path, monkeypatch):
    # A minimal P3 source with all 34 input fields, two feature joins, and tied times.
    logs = [
        pd.DataFrame({"user_id": [1, 2], "video_id": [4, 5], "tab": [0, 1],
                      "date": [2, 1], "time_ms": [20, 10], "is_click": [1, 0], "long_view": [0, 1]}),
        pd.DataFrame({"user_id": [1], "video_id": [4], "tab": [0], "date": [2],
                      "time_ms": [20], "is_click": [0], "long_view": [1]}),
        pd.DataFrame({"user_id": [2], "video_id": [5], "tab": [4], "date": [3],
                      "time_ms": [30], "is_click": [9], "long_view": [9]}),
    ]
    for name, frame in zip(alignment.LOG_FILES, logs):
        frame.to_csv(tmp_path / name, index=False)
    monkeypatch.setattr(alignment, "LOG_HASHES", {
        name: alignment.sha_file(tmp_path / name) for name in alignment.LOG_FILES})
    users = pd.DataFrame({"user_id": [1, 2], **{c: [0, 1] for c in alignment.KR_X[1:26]}})
    basic = pd.DataFrame({"video_id": [4, 5], **{c: [2, 3] for c in alignment.KR_X[26:-1]}})
    stat = pd.DataFrame({"video_id": [4, 5], "counts": [6, 7]})
    for name, frame in zip(alignment.FEATURE_FILES, (users, basic, stat)):
        frame.to_csv(tmp_path / name, index=False)
    joined = pd.concat(logs, ignore_index=True).sort_values(["date", "time_ms"], kind="mergesort")
    joined = joined.merge(users, on="user_id").merge(basic, on="video_id").merge(stat, on="video_id")
    joined = joined.sort_values(["date", "time_ms"], kind="mergesort")
    source = tmp_path / "p3.csv"
    joined[alignment.KR_X + ["is_click", "long_view"]].to_csv(source, index=False)
    sidecar, receipt = alignment.reconstruct_p3(tmp_path, source)
    assert receipt["verified_raw_input_rows"] == 4
    np.testing.assert_array_equal(sidecar["raw_log_row"], [1, 0, 2, 3])
    assert alignment.verify_p3_labels(sidecar, source, tmp_path, np.array([0, 1, 2]))["verified_rows"] == 3
    bad = pd.read_csv(source)
    bad.loc[3, "counts"] = 999
    bad.to_csv(source, index=False)
    with pytest.raises(ValueError, match="field counts"):
        alignment.reconstruct_p3(tmp_path, source)


def test_domain_cache_roundtrip_and_authorized_test_read(tmp_path):
    blocks = []
    for d, age in enumerate((1, 25, 35)):
        frame = pd.concat([ml_frame(), ml_frame()], ignore_index=True)
        frame["domain_indicator"] = d
        frame["age"] = age
        blocks.append(frame)
    frame = pd.concat(blocks, ignore_index=True)
    rows = np.arange(len(frame), dtype=np.int64)
    ids = frame[["user_id", "movie_id"]]
    ratings = np.resize(np.array([2, 4, 5]), len(frame))
    y_full = np.stack((ratings > 3, ratings > 4), axis=1).astype(np.float32)
    source = tmp_path / "ml.csv"
    pd.DataFrame({"rating": ratings}).to_csv(source, index=False)
    split = pop.split_positions(frame["domain_indicator"])
    y = np.full((len(rows), 2), np.nan, dtype=np.float32)
    allowed = pop._eligible_positions(split)
    y[allowed] = y_full[allowed]

    manifests = {}
    for arm in ("T", "E"):
        manifests[arm] = pop._write_arm(tmp_path, pop.ML, arm, source, pop.sha_file(source),
                                        frame, ids, rows, rows, split, y,
                                        identity_kind="canonical")
    pop._verify_matched_roles(manifests, "T", "E")
    overlap = pop._pairs(tmp_path, pop.ML, manifests)
    assert overlap["T-E"]["domains"]["1"]["common_validation"]["common_events"] == 1
    audit = {"populations": {pop.ML: {}}}
    for arm, manifest in manifests.items():
        directory = pop._arm_directory(tmp_path, pop.ML, arm)
        path = directory / "manifest.json"
        pop.write_json(path, manifest)
        audit["populations"][pop.ML][arm] = {"available": True, "manifest_sha256": pop.sha_file(path)}
        assert not list(directory.glob("*test-y.npy"))
    pop.write_json(tmp_path / "AUDIT.json", audit)
    population = pop.Population(pop.ML, "E", tmp_path)
    for d, (x, labels, identity) in enumerate(population.arrays("validation")):
        np.testing.assert_array_equal(x[:, -1], 0)
        np.testing.assert_array_equal(identity, split[d]["validation"])
        np.testing.assert_array_equal(labels, y_full[identity])
        metadata = population.diagnostics("validation")[d]
        assert metadata["common"]["T"]["events"].all()
        assert metadata["common"]["T"]["same_labels"].all()
    with pytest.raises(ValueError, match="Test labels"):
        population.arrays("test")
    for d, (_, labels, identity) in enumerate(population.arrays("test", authorized=True)):
        np.testing.assert_array_equal(identity, split[d]["test"])
        np.testing.assert_array_equal(labels, y_full[identity])
        assert population.diagnostics("test", authorized=True)[d]["coverage"]["rows"] == len(labels)

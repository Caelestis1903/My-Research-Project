import pytest

from experiments.ple_protocol_20261218.tables import (
    ARMS, CELLS, SEEDS, contrasts, domain_peaks, pairs, regional, summaries, summarize,
)


def test_summary_complete_or_missing_seed():
    row = summarize([1, 2, 3, 4, 5], 5)
    assert row["mean"] == 3
    assert row["sample_sd"] == pytest.approx(1.5811388300841898)
    assert row["ci95_low"] == pytest.approx(1.036756838477)
    assert row["positive"] == 5
    rows = [dict(model="PLE", seed=seed, auc=.7 + i/100) for i, seed in enumerate(SEEDS[:-1])]
    five, four = summaries(rows, ("model",), ("auc",))
    assert five["n"] == four["n"] == 4
    assert five["complete"] is False and four["complete"] is True
    assert five["missing_seeds"] == [2026] and four["missing_seeds"] == []
    assert five["ci95_low"] is None and four["ci95_low"] is not None


def test_regional_macro_undefined_if_any_cell_missing():
    cells = {c: dict(auc=.7, logloss=.4, n=10, positive=4) for c in CELLS[:-1]}
    macro = regional(cells, "macro")
    assert macro["auc"] is macro["logloss"] is macro["n"] is None
    cells[CELLS[-1]] = dict(auc=None, logloss=None, n=0, positive=0)
    macro = regional(cells, "macro")
    assert macro["auc"] is macro["logloss"] is None
    assert macro["n"] == 50 and macro["positive_rate"] == .4


def test_earliest_domain_peak_and_pair_interaction():
    curves = [
        dict(epoch=epoch, validation={f"{c}_{metric}": (.8 if metric == "auc" else .3)
                                     for c in CELLS for metric in ("auc", "logloss")})
        for epoch in (1, 2)
    ]
    assert [r["domain_peak_epoch"] for r in domain_peaks({}, curves, 2)] == [1]*3
    for dataset in ARMS:
        adjacent, all_pairs = pairs(dataset)
        assert adjacent[-1] == (ARMS[dataset][-2], "S")
        assert len(all_pairs) == len(adjacent)+1
    rows = []
    for model, a, b in (("PLE", .6, .7), ("MMoE", .7, .72)):
        for arm, other, value in (("G", "D", a), ("D", "G", b)):
            for subset, neighbor, val in (
                ("native", "", value),
                ("common_events", other, value+(0.02 if arm == "G" else 0)),
                ("common_same_labels", other, value+(0.02 if arm == "G" else 0)),
            ):
                rows.append(dict(dataset="movielens", model=model, seed=2022, role="validation",
                                 stage="selected", region="d0t0", epoch=10, n=20, positive=10,
                                 subset=subset, arm=arm, neighbor=neighbor, auc=val, logloss=val,
                                 label_mismatch_count=0))
    outputs = [r for r in contrasts(rows) if r["dataset"] == "movielens" and r["seed"] == 2022
               and r["stage"] == "selected" and r["region"] == "d0t0" and r["comparison"] == "D-G"]
    interaction = next(r for r in outputs if r["kind"] == "interaction" and r["subset"] == "native")
    assert interaction["auc"] == pytest.approx(.08)
    component = next(r for r in outputs if r["kind"] == "evaluation_membership_component" and r["model"] == "PLE")
    assert component["auc"] == pytest.approx(.02)
    rows[1]["label_mismatch_count"] = 1
    outputs = contrasts(rows)
    component = next(r for r in outputs if r["dataset"] == "movielens" and r["seed"] == 2022
                     and r["stage"] == "selected" and r["region"] == "d0t0" and r["comparison"] == "D-G"
                     and r["kind"] == "evaluation_membership_component" and r["model"] == "PLE")
    assert component["auc"] is None


def test_export_partial_matrix(tmp_path, monkeypatch):
    import csv
    import json

    import numpy as np
    from experiments.ple_protocol_20261218 import tables
    from experiments.ple_protocol_20261218.metrics import diagnostics

    raw, output = tmp_path / "raw", tmp_path / "tables"
    directory = raw / "movielens" / "E" / "PLE"
    directory.mkdir(parents=True)
    labels = np.array([[0, 0], [1, 1]], dtype=np.float32)
    probabilities = np.array([[.2, .3], [.7, .8]], dtype=np.float32)
    meta = {"support": {}, "common": {}, "train_positive_rate": [.5, .5]}
    diag = diagnostics([labels]*3, [probabilities]*3, [meta]*3)
    scores = {f"{c}_{key}": diag["native"][c][value] for c in CELLS
              for key, value in (("auc", "auc"), ("logloss", "logloss"),
                                  ("count", "n"), ("positive", "positive"))}
    scores.update({f"macro_{k}": v for k, v in diag["macro"].items()})
    train = [dict(route=d, rows=10, cumulative_updates=2, objective={"loss": .5}) for d in range(3)]
    stage = dict(epoch=1, metrics=scores, diagnostics=diag, updates=[2]*3, training=train)
    selection = dict(epoch=1, updates=[2]*3, validation=scores, state_sha256=["a"]*3)
    run = dict(dataset="movielens", arm="E", model="PLE", seed=2022, config={},
               selection=selection, last_epoch=1, stop_reason="synthetic", extended=False,
               curve=[dict(epoch=1, validation=scores)],
               stages={s: stage for s in tables.STAGES}, cost={})
    (directory / "seed_2022.json").write_text(json.dumps(run))
    monkeypatch.setattr(tables, "historical_endpoint", lambda *args:
                        ({"metrics": scores, "selection": selection}, "archive", "digest"))
    counts = tables.export(raw, output)
    assert counts["matrix_status"] == 120
    assert counts["calibration_bins"] == 4*6*10
    summary = list(csv.DictReader((output / "seed_summary.csv").open()))
    selected = next(r for r in summary if r["dataset"] == "movielens" and r["arm"] == "E"
                    and r["model"] == "PLE" and r["role"] == "validation" and r["stage"] == "selected"
                    and r["subset"] == "native" and r["region"] == "macro" and r["statistic"] == "auc"
                    and r["seed_range"] == "2022-2026")
    assert selected["n"] == "1" and selected["complete"] == "False"
    assert selected["ci95_low"] == "NA"
    assert json.loads(selected["missing_seeds"]) == [2023, 2024, 2025, 2026]
    paper_summary = list(csv.DictReader((output / "paper_summary.csv").open()))
    assert {"auc", "logloss"} == {row["metric"] for row in paper_summary}

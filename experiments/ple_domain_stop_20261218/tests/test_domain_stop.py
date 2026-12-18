import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.ple_domain_stop_20261218 import history, replay, tables
from experiments.ple_protocol_20261218 import runner as original


def decision(values):
    curve = [dict(epoch=i, validation={"d2t0_auc": v, "d2t1_auc": v})
             for i, v in enumerate(values, 1)]
    return history.inspect_domain(curve, 2)


def test_patience_and_strict_ties():
    assert decision([.5] * 10)["status"] == "censored"  # Nine consecutive failures.
    result = decision([.5] * 11 + [.9])
    assert (result["H"], result["b"], result["r"], result["non_improvement"]) == (11, 1, 1, 10)
    assert result["branch"] == "patience"
    assert decision([0.] * 9)["status"] == "censored"
    result = decision([0.] * 10)
    assert (result["status"], result["H"], result["b"], result["r"]) == ("unavailable", 10, None, None)
    assert decision([.5, float("nan")])["status"] == "unavailable"


def test_cap_and_reset():
    increasing = [.5 + .001 * i for i in range(40)]
    result = decision(increasing + [increasing[-1]] * 10)
    assert (result["H"], result["b"], result["r"], result["branch"]) == (50, 40, 40, "patience")
    result = decision(increasing + [.6] + [.55] * 9)
    assert (result["H"], result["b"], result["r"], result["branch"]) == (50, 41, 50, "cap")
    result = decision([.5] * 10 + [.7] + [.6] * 10)
    assert (result["H"], result["b"], result["r"]) == (21, 11, 11)
    assert decision(increasing + [.7] + [.6] * 8)["status"] == "censored"


def test_prefix_event_reader_stops_at_freeze(tmp_path):
    events = [{"event": "start"}]
    for seed in history.SEEDS:
        for kind in ("fit_start", "validation_peak", "fit_complete"):
            events.append({"event": kind, "seed": seed, "epoch": 1})
    events.append({"event": "configuration_frozen", "configuration_sha256": "hash"})
    path = tmp_path / "events.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in events) + "\nINVALID POST-FREEZE RECORD\n")
    _, fits, peaks, complete, digest = history.validation_events(path, "hash")
    assert set(fits) == set(peaks) == set(complete) == set(history.SEEDS)
    assert len(digest) == 64
    with pytest.raises(ValueError, match="Freeze event hash"):
        history.validation_events(path, "wrong")


@pytest.mark.parametrize("model", history.MODELS)
@pytest.mark.parametrize("arm", ("E", "S"))
def test_synthetic_one_route_matches_original(model, arm):
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    schema = dict(columns=["signal", "category", "domain_indicator"], dense_columns=["signal"],
                  sparse_columns=["category", "domain_indicator"], domain_column="domain_indicator",
                  vocab_sizes={"category": 7, "domain_indicator": 3})
    splits = []
    for d in range(3):
        x = np.column_stack([np.linspace(-2, 2, 5), np.arange(5) % 7, np.zeros(5)]).astype(np.float32)
        y = np.column_stack([x[:, 0] > 0, x[:, 0] >= 0]).astype(np.float32)
        splits.append(original.PhysicalPacked(schema, (x, y, np.arange(100 + d * 5, 105 + d * 5)), d))
    config = dict(embedding_dim=3, expert_hidden=[4, 3] if model == "PLE" else 4,
                  experts_per_group=2, num_experts=2, tower_hidden=[3], task_loss_weights=[.5, .5],
                  task_loss_decay=[1., 1.], lr=.01, adam_betas=[.9, .999], adam_eps=1e-8,
                  adam_weight_decay=1e-5, scalar_dense=True, embedding_std=1e-4, batch_size=2)
    original_members = original.build_members("movielens", arm, model, config, [schema] * 3, splits, 2022, cpu)
    d = 2
    single = replay.build_member("movielens", arm, model, config, schema, splits[d], 2022, d, cpu)
    assert replay.member_identity(single) == replay.member_identity(original_members[d])
    assert replay.optimizer_settings(single) == replay.optimizer_settings(original_members[d])
    assert replay.state_digests([single.model.state_dict()]) == replay.state_digests([original_members[d].model.state_dict()])
    for e in (1, 2):
        all_training = [original.train_epoch(m, split, config, cpu, "final", e, None)
                        for m, split in zip(original_members, splits)]
        training = replay.train_epoch(single, splits[d], config, cpu, "final", e, None)
        assert all(training[k] == all_training[d][k] for k in history.TRAIN_FIELDS)
        scores, _, _ = original.score_split(original_members, splits, config, cpu)
        one_scores, _ = replay.score_domain(single, splits[d], config, cpu)
        assert one_scores == history.domain_metrics(scores, d)
        assert replay.state_digests([single.model.state_dict()]) == replay.state_digests([original_members[d].model.state_dict()])
    with pytest.raises(ValueError, match="Only Train and Validation"):
        replay.packed_domain(None, d, "test")


def test_aggregate_missing_and_pair_arithmetic():
    cells = {c: {"auc": .5 + i / 100, "logloss": .6, "count": 10, "positive": 4, "negative": 6}
             for i, c in enumerate(tables.CELLS)}
    assert tables.aggregate(cells, "macro")["auc"] == pytest.approx(.525)
    del cells["d2t1"]
    assert tables.aggregate(cells, "macro")["auc"] is None
    assert tables.aggregate(cells, "domain0")["auc"] == pytest.approx(.505)
    assert tables.aggregate(cells, "task1")["auc"] is None
    assert tables.aggregate(cells, "macro")["covered_cells"] == 5
    assert tables.difference({"auc": .8, "logloss": None}, {"auc": .6, "logloss": .5}) == {
        "auc": pytest.approx(.2), "logloss": None}


def test_missing_freeze_export_keeps_full_matrix(tmp_path):
    args = SimpleNamespace(output=tmp_path / "raw", analysis=tmp_path / "analysis")
    result = tables.export_tables(args, {}, {})
    assert result["domain_records"] == 120
    assert result["complete_domains"] == 0
    assert (args.analysis / "paired_summary.csv").is_file()


def test_endpoint_epochs_and_cap50_sensitivity():
    scores = {f"{c}_{k}": v for c in tables.CELLS for k, v in
              (("auc", .6), ("logloss", .5), ("count", 10), ("positive", 4), ("negative", 6), ("positive_rate", .4))}
    curve = [dict(epoch=e, validation=dict(scores, macro_auc=.6 + e / 1000),
                  training=[dict(objective={"loss": .4}, cumulative_updates=e) for _ in range(3)])
             for e in range(1, 56)]
    manifest = {"physical_domains": [{"roles": {"train": {"rows": 20, "positive_rate": [.5, .5]}}}
                                     for _ in range(3)]}
    group = {"population": SimpleNamespace(manifest=manifest)}
    run = {"last_epoch": 55, "selection": {"epoch": 55}, "curve": curve}
    sources = [(curve, dict(H=15, b=5, r=5, branch="patience", non_improvement=10,
                            final_status="covered", source="original")),
               (curve, dict(H=50, b=48, r=50, branch="cap", non_improvement=2,
                            final_status="covered", source="original")),
               (None, dict(H=None, b=10, r=None, branch=None, non_improvement=4,
                           final_status="unavailable", source=None))]
    assert tables.cell_rows(group, run, sources, tables.CAP_SELECTED)["d2t1"]["epoch"] == 50
    assert tables.cell_rows(group, run, sources, tables.CAP_LAST)["d0t0"]["epoch"] == 50
    actual = tables.cell_rows(group, run, sources, tables.ACTUAL)
    assert actual["d0t0"]["epoch"] == 5 and actual["d1t1"]["epoch"] == 50
    assert actual["d2t1"].get("auc") is None
    assert tables.aggregate(actual, "macro")["auc"] is None
    assert tables.cell_rows(group, run, sources, tables.BEST)["d1t1"]["epoch"] == 48
    assert tables.cell_rows(group, run, sources, tables.END)["d0t0"]["epoch"] == 15
    run = dict(run, last_epoch=30, stop_reason="patience", curve=curve[:30])
    assert tables.cell_rows(group, run, sources, tables.CAP_SELECTED)["d0t0"]["epoch"] == 30
    assert tables.cell_rows(group, run, sources, tables.CAP_LAST)["d0t0"]["epoch"] is None

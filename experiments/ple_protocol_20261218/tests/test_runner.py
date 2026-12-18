import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.ple_protocol_20261218 import runner
from experiments.published_models_20261215.data import Packed
from experiments.published_models_20261215.runner import evaluate
from experiments.published_models_20261217.runner import build_members as historical_members

CPU = torch.device("cpu")
SCHEMA = dict(columns=["signal", "category", "domain_indicator"], dense_columns=["signal"],
              sparse_columns=["category", "domain_indicator"], domain_column="domain_indicator",
              vocab_sizes={"category": 7, "domain_indicator": 3})


def fixture_arrays():
    domains = np.tile(np.arange(3), 5)
    signal = np.repeat(np.linspace(-2, 2, 5), 3)
    labels = np.column_stack([signal > 0, signal >= 0]).astype(np.float32)
    features = np.column_stack([signal, np.arange(15) % 7, domains]).astype(np.float32)
    rows = np.arange(100, 115, dtype=np.int64)
    return features, labels, rows


def fixture_splits(local=False):
    arrays = fixture_arrays()
    splits = []
    for d in range(3):
        selected = arrays[0][:, -1] == d
        x, y, rows = (values[selected].copy() for values in arrays)
        if local:
            x[:, -1] = 0
        splits.append(runner.PhysicalPacked(SCHEMA, (x, y, rows), d))
    return splits


def small_config(name):
    config = runner.config_for("movielens", "G", name)
    config.update(batch_size=2, embedding_dim=3, tower_hidden=[3])
    config["expert_hidden"] = [4, 3] if name == "PLE" else 4
    return config


@pytest.mark.parametrize("name", ["PLE", "MMoE"])
def test_global_member_equivalence_and_local_domain_routing(name):
    torch.set_num_threads(1)
    historical = Packed(SCHEMA, fixture_arrays())
    module = importlib.import_module(f"experiments.published_models_20261217.{name}")
    config = small_config(name)
    population = SimpleNamespace(features=SCHEMA, manifest={"dataset": "movielens"})
    old = historical_members(module, config, population, historical, 2022, CPU, "final")
    split = fixture_splits()
    new = runner.build_members("movielens", "G", name, config, [SCHEMA] * 3, split, 2022, CPU)
    assert runner.state_digests([m.model.state_dict() for m in old]) == runner.state_digests(
        [m.model.state_dict() for m in new])
    for original, current, domain_split in zip(old, new, split, strict=True):
        before = runner.train_epoch(original, historical, config, CPU, "final", 1, None)
        after = runner.train_epoch(current, domain_split, config, CPU, "final", 1, None)
        assert before["objective"] == after["objective"]
        assert before["updates"] == after["updates"] == 3
        assert before["rows"] == after["rows"] == 5
        assert before["labels"] == after["labels"] == 10
        assert before["domain_rows"] == after["domain_rows"]
        assert runner.state_digests([original.model.state_dict()]) == runner.state_digests(
            [current.model.state_dict()])
    before, _ = evaluate(old, historical, config["batch_size"], CPU)
    after, predictions, detail = runner.score_split(new, split, config, CPU)
    for name in runner.METRICS:
        assert after[name] == pytest.approx(before[name], abs=1e-14)
    assert [p.shape for p in predictions] == [(5, 2)] * 3
    assert [record["rows"] for record in detail["members"]] == [5] * 3

    # Local schema's domain_indicator is zero for all model inputs; actual route still equals d.
    for d, packed in enumerate(fixture_splits(local=True)):
        batch = packed.batch(torch.tensor([0, 2, 4]), CPU)
        assert batch.x["domain_indicator"].tolist() == [0, 0, 0]
        assert batch.domain.tolist() == [d, d, d]
        assert new[d].positions(packed).tolist() == list(range(5))
        if d != 0:
            assert len(new[0].positions(packed)) == 0


def source_schema(dataset):
    columns = [f"field_{i}" for i in range(7 if dataset == "movielens" else 33)]
    columns.append("domain_indicator")
    dense = ["field_0"] if dataset == "movielens" else []
    return dict(columns=columns, dense_columns=dense, sparse_columns=[c for c in columns if c not in dense],
                domain_column="domain_indicator",
                vocab_sizes={c: 4096 if c != "domain_indicator" else 2
                             for c in columns if c not in dense})


@pytest.mark.parametrize("dataset,width", [("movielens", 7 * 16 + 1), ("kuairand", 34 * 16)])
@pytest.mark.parametrize("name", ["PLE", "MMoE"])
def test_fixed_source_representation(dataset, width, name):
    config = runner.config_for(dataset, "S", name)
    base = runner.config_for(dataset, "E", name)
    assert config["batch_size"] == 40960
    assert config["adam_weight_decay"] == 1e-5
    assert config["lr"] == (0.01 if dataset == "movielens" else 0.003)
    for key in base.keys() - {"lr", "batch_size", "adam_weight_decay"}:
        assert config[key] == base[key]
    model_class = runner.SourcePLE if name == "PLE" else runner.SourceMMoE
    model = model_class(source_schema(dataset), config)
    assert model.encoder.output_dim == width
    for field in model.encoder.fields:
        if isinstance(field, torch.nn.Embedding) and field.num_embeddings > 100:
            assert 0.95e-4 < field.weight.detach().std().item() < 1.05e-4
    first = model.first_layer.experts[0][0][0] if name == "PLE" else model.experts[0][0]
    assert first.in_features == width


def test_earliest_peak_and_fixed_stages(monkeypatch, tmp_path):
    torch.set_num_threads(1)
    config = small_config("MMoE")
    split = fixture_splits(local=True)
    original_score = runner.score_split
    reported = []

    def fixed_score(members, splits, config, device):
        scores, probabilities, cost = original_score(members, splits, config, device)
        scores["macro_auc"] = .6
        reported.append(probabilities)
        return scores, probabilities, cost

    def stage_record(entry, predictions, validation, metadata):
        assert predictions is reported[entry["epoch"] - 1]
        return dict(epoch=entry["epoch"], metrics=entry["validation"],
                    updates=[r["cumulative_updates"] for r in entry["training"]],
                    training=entry["training"])

    monkeypatch.setattr(runner, "score_split", fixed_score)
    monkeypatch.setattr(runner, "stage_record", stage_record)
    summary, weights = runner.fit("movielens", "E", "MMoE", config, [SCHEMA] * 3,
                                  split, split, [], 2022, CPU, tmp_path / "events.jsonl")
    assert summary["selection"]["epoch"] == 1
    assert summary["last_epoch"] == 20
    assert summary["stop_reason"] == "patience"
    assert {key: value["epoch"] for key, value in summary["stages"].items()} == {
        "E1": 1, "E10": 10, "selected": 1, "last": 20}
    assert summary["selection"]["state_sha256"] == runner.state_digests(weights)
    assert summary["selection"]["updates"] == [3, 3, 3]


def test_matrix_and_approval_handshake(tmp_path):
    assert sum(len(arms) for arms in runner.MATRIX["arms"].values()) * 2 * len(runner.SEEDS) == 120
    assert [(dataset, arm) for dataset, arms in runner.MATRIX["arms"].items() for arm in arms
            if runner.eligible_test(dataset, arm)] == [("movielens", "E"), ("kuairand", "A")]
    path = tmp_path / "APPROVE_TEST.json"
    assert not runner.await_test_approval(tmp_path, "frozen", 0)
    runner.write_json(path, dict(configuration_sha256="different"))
    assert not runner.await_test_approval(tmp_path, "frozen", 0)
    runner.write_json(path, dict(configuration_sha256="frozen"))
    assert runner.await_test_approval(tmp_path, "frozen", 0)


def test_test_readout_verifies_before_access(monkeypatch, tmp_path):
    args = SimpleNamespace(dataset="movielens", arm="E")
    calls = []

    class Population:
        def arrays(self, role, **kwargs):
            calls.append(role)
            raise AssertionError("Premature endpoint label access")

    def reject(*args):
        raise RuntimeError("Frozen group rejected")

    monkeypatch.setattr(runner, "verify_group", reject)
    with pytest.raises(RuntimeError, match="Frozen group rejected"):
        runner.test_readout(args, Population(), [], tmp_path, {}, "frozen", [], [],
                            tmp_path / "events.jsonl")
    assert calls == []
    assert not (tmp_path / "TEST_AUTHORIZED.json").exists()

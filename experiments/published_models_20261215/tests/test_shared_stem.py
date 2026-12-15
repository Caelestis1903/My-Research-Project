from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from experiments.published_models_20261215 import STEM
from experiments.published_models_20261215.data import (
    IDENTITY_FIELDS, ROLE_PREFIX, Packed, Population, audited_data,
)
from experiments.published_models_20261215.runner import (
    Member, Selection, batches, build_members, evaluate, exp068, matrix_record, route_keys,
    train_epoch, verify_matrix,
)

CPU = torch.device("cpu")
SCHEMA = {"columns": ["item", "age", "domain_indicator"], "dense_columns": ["age"],
          "sparse_columns": ["item", "domain_indicator"], "domain_column": "domain_indicator",
          "vocab_sizes": {"item": 8, "domain_indicator": 3}}


def fixture():
    x = np.array([[item, item / 10, item % 3] for item in range(6)], dtype=np.float32)
    y = np.array([[0, 1]] * 3 + [[1, 0]] * 3, dtype=np.float32)
    return Packed(SCHEMA, (x, y, np.arange(10, 16, dtype=np.int64)))


@pytest.mark.parametrize("suffix", ["x", "y", "row_ids"])
def test_cached_population_rejects_modified_validation_payload(tmp_path, monkeypatch, suffix):
    raw_path = tmp_path / "input.csv"
    raw_path.touch()
    arrays = dict(x=np.array([[0, 0, 0], [1, 0, 1]], dtype=np.float32),
                  y=np.array([[0, 1], [1, 0]], dtype=np.float32),
                  row_ids=np.array([10, 11], dtype=np.int64))
    bundle = SimpleNamespace(**{f"{prefix}_{name}": values for prefix in ROLE_PREFIX.values()
                                for name, values in arrays.items()})
    identity = dict.fromkeys(IDENTITY_FIELDS)
    fingerprint = audited_data.split_row_fingerprint(**arrays)
    identity["split_row_fingerprints"] = dict.fromkeys(ROLE_PREFIX, fingerprint)
    monkeypatch.setattr(exp068, "load_protocol", lambda: {"datasets": {"movielens": {"source": identity}}})
    monkeypatch.setattr(exp068, "load_dataset", lambda *args, **kwargs: (bundle, dict(identity, features=SCHEMA)))

    population = Population("movielens", raw_path, tmp_path)
    (population.path / "test_y.npy").unlink()
    population.fit_arrays()
    np.save(population.path / f"val_{suffix}.npy", arrays[suffix][::-1], allow_pickle=False)

    cached = Population("movielens", raw_path, tmp_path)
    assert cached.cost["cache_hit"]
    with pytest.raises(RuntimeError, match="EXP068 validation split row fingerprint mismatch"):
        cached.fit_arrays()


def member(model, domain=None, task=None, route=0):
    seed = 2022 + 100_000 * route
    return Member(route, domain, task, seed, model, torch.optim.Adam(model.parameters()),
                  torch.Generator().manual_seed(seed), exp068.rng_state(CPU))


def upstream_recurrence(layer, x):
    # Task and shared loops from upstream models/STEM.py at 769e2af.
    specific = [[layer.specific_experts[i](x[i])] for i in range(2)]
    shared = [layer.shared_expert(x[-1])]
    outputs = []
    for target in range(3):
        candidates = []
        for source in range(2):
            values = specific[source]
            if target < 2 and source != target:
                values = [value.detach() for value in values]
            candidates.extend(values)
        candidates.extend(shared)
        gate_input = x[target] + x[-1] if target < 2 else x[-1]
        gate = layer.gates[target](gate_input).softmax(dim=1)
        outputs.append(torch.sum(gate.unsqueeze(-1) * torch.stack(candidates, dim=1), dim=1))
    return outputs


def test_stem_upstream_recurrence_and_cross_task_gradients():
    torch.set_num_threads(1)
    torch.manual_seed(2022)
    data = fixture()
    model = STEM.build_model(SCHEMA, num_domains=1, num_tasks=2, config=STEM.CONFIG,
                             train_data=data.batch(slice(None), CPU))
    layer = model.stem
    x = [torch.randn(3, 48) for _ in range(3)]
    for actual, expected in zip(layer(x), upstream_recurrence(layer, x), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    batch = data.batch(slice(0, 3), CPU)
    for task in range(2):
        model.zero_grad(set_to_none=True)
        opposite = 1 - task
        output = model(batch)
        F.binary_cross_entropy_with_logits(output[:, task], batch.y[:, task]).backward()
        own, other, shared = model.fields[0].weight.grad.split(16, dim=1)
        task_grad = (own, other)
        assert task_grad[task].abs().sum() > 0
        assert task_grad[opposite].abs().sum() == 0
        assert shared.abs().sum() > 0
        assert model.fields[0].weight.grad[0].abs().sum() > 0
        assert sum(p.grad.abs().sum() for p in layer.specific_experts[task].parameters()) > 0
        assert sum(p.grad.abs().sum() for p in layer.shared_expert.parameters()) > 0
        assert layer.gates[task][-1].weight.grad[opposite].abs().sum() > 0
        assert all(p.grad is None or torch.count_nonzero(p.grad) == 0
                   for p in layer.specific_experts[opposite].parameters())
        with torch.no_grad():
            bias = layer.specific_experts[opposite][-2].bias
            bias.add_(1)
            assert torch.all(model(batch)[:, task] != output[:, task])
            bias.sub_(1)
    before = model.fields[0].weight.detach().clone()
    train_epoch(member(model), data, slice(None), dict(STEM.CONFIG, batch_size=5), CPU, 1)
    assert not torch.equal(before, model.fields[0].weight)


class Predictor(torch.nn.Module):
    def __init__(self, task):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.task = task
        self.evaluated = []

    def forward(self, batch):
        if not self.training:
            assert batch.y is None
            self.evaluated.extend(batch.rows.tolist())
        values = batch.x["age"] * self.weight
        result = torch.stack([values, -values], dim=1)
        return result if self.task is None else result[:, self.task:self.task + 1]


@pytest.mark.parametrize("routing", ["mtl", "mdmt", "mdr"])
def test_routing_and_ram_tuple_restore(routing):
    torch.set_num_threads(1)
    data = fixture()
    members = [member(Predictor(task), domain, task, i)
               for i, (domain, task) in enumerate(route_keys(routing))]
    tracker = Selection()
    for route in members:
        rows = route.positions(data)
        seen = list(batches(route, data, rows, 5, CPU, shuffle=True))
        assert sorted(row for batch in seen for row in batch.rows.tolist()) == data.rows[rows].tolist()
        train_epoch(route, data, rows, dict(STEM.CONFIG, batch_size=5), CPU, 1)
    values, _ = evaluate(members, data, 5, CPU)
    assert values["macro_auc"] == 1
    tracker.update(1, values, members, monitor=1)
    for route in members:
        route.model.weight.data.fill_(-1)
        route.optimizer.param_groups[0]["lr"] = 5
    tracker.update(2, values, members, monitor=1)
    assert tracker.best["epoch"] == 1 and tracker.bad == 1
    assert tracker.best["plateau_best"] == 1
    assert len({route.model.weight.data_ptr() for route in members}) == len(members)
    assert evaluate(members, data, 5, CPU)[0]["macro_auc"] == 0
    for route, state in zip(members, tracker.best["state"], strict=True):
        route.restore(state)
        assert exp068.equal(route.snapshot(), state)
    assert evaluate(members, data, 5, CPU)[0] == values
    for route in members:
        assert route.model.evaluated == data.rows[route.positions(data)].tolist() * 3


def test_configuration_freezes_published_rate_at_tie():
    identity = {"config": {"learning_rates": [0.001, 0.0005]}}
    candidates = [
        {"lr": rate, "best_epoch": 2, "validation": {"macro_auc": 0.7}}
        for rate in identity["config"]["learning_rates"]
    ]
    frozen = matrix_record(identity, candidates, 0)
    verify_matrix(frozen, identity)
    assert [row["seed"] for row in frozen["matrix"]] == [2022, 2023, 2024, 2025, 2026]
    frozen["matrix"][-1] = dict(frozen["matrix"][-1], lr=0.0005)
    with pytest.raises(RuntimeError, match="matrix"):
        verify_matrix(frozen, identity)


def test_stem_member_states_restore_exact_predictions(tmp_path):
    data = fixture()
    population = SimpleNamespace(features=SCHEMA, manifest={"dataset": "movielens"}, identity={})
    members = build_members(STEM, STEM.CONFIG, population, data, 2022, 0.001, CPU, tmp_path)
    assert [member.seed for member in members] == [2022, 102022, 202022]
    assert not torch.equal(members[0].model.fields[0].weight, members[1].model.fields[0].weight)
    tracker = Selection()
    before = []
    for member in members:
        positions = member.positions(data)
        train_epoch(member, data, positions, STEM.CONFIG, CPU, 1)
        before.append(member.model(data.batch(positions, CPU, labels=False)).detach())
    tracker.update(1, {"macro_auc": 0.7}, members)
    for member, state, expected in zip(members, tracker.best["state"], before, strict=True):
        positions = member.positions(data)
        train_epoch(member, data, positions, STEM.CONFIG, CPU, 2)
        member.restore(state)
        actual = member.model(data.batch(positions, CPU, labels=False))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        restored = member.snapshot()
        train_epoch(member, data, positions, STEM.CONFIG, CPU, 2)
        member.restore(state)
        assert exp068.equal(member.snapshot(), restored)

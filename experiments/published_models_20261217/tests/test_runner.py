import copy
import importlib
import math
from pathlib import Path
import statistics
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.published_models_20261217 import STAR, runner

CPU = torch.device("cpu")
CONFIG = dict(runner.BUDGET, batch_size=2, lr=0.001, adam_betas=[0.9, 0.999],
              adam_eps=1e-8, adam_weight_decay=0)
FEATURES = {
    "columns": ["signal", "domain_indicator"],
    "dense_columns": ["signal"],
    "domain_column": "domain_indicator",
}
TEST_ARRAYS = (
    np.array([[-3, 0], [-2, 1], [-1, 2], [1, 0], [2, 2], [3, 1], [4, 0]], dtype=np.float32),
    np.array([[0, 1], [0, 1], [0, 1], [1, 0], [1, 0], [1, 0], [1, 0]], dtype=np.float32),
    np.array([31, 47, 53, 86, 90, 107, 201], dtype=np.int64),
)


class Probe(torch.nn.Module):
    def __init__(self, tasks, config):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.rand(()))
        self.register_buffer("route_bias", torch.tensor(float(config["route_id"])))
        self.tasks = (0, 1) if tasks == 2 else (config["route_id"],)
        self.visited = []

    def forward(self, batch):
        assert self.training == (batch.y is not None)
        if self.training:
            self.visited.append((batch.rows.tolist(), batch.y.tolist()))
        signal = batch.x["signal"] + self.weight + self.route_bias
        return {"logits": torch.stack([signal if task == 0 else -signal for task in self.tasks], dim=1)}


def fixture_module(routing):
    def build_model(schema, *, num_domains, num_tasks, config, train_data):
        assert schema == FEATURES
        assert config["route_seed"] == config["seed"] + 100_000 * config["route_id"]
        assert train_data.y.shape[1] == num_tasks
        assert train_data.domain.device.type == "cpu"
        if routing == "mtl":
            assert num_domains == 1
            assert train_data.domain.unique().tolist() == [config["route_id"]]
        else:
            assert num_domains == 3
            np.testing.assert_array_equal(train_data.y[:, 0].numpy(), TEST_ARRAYS[1][:, config["route_id"]])
        return Probe(num_tasks, config)

    return SimpleNamespace(ROUTING=routing, build_model=build_model)


def fake_population():
    return SimpleNamespace(features=FEATURES, manifest={"dataset": "movielens", "features": FEATURES})


class FixtureOptimizer:
    def __init__(self, parameter):
        self.parameter = parameter
        self.steps = 0

    def zero_grad(self, *, set_to_none):
        assert set_to_none
        self.parameter.grad = None

    def step(self):
        assert torch.isfinite(self.parameter.grad)
        self.steps += 1


@pytest.mark.parametrize("name,count", [("MMoE", 4), ("PLE", 4), ("STAR", 2), ("MultiFS", 3)])
def test_approved_configuration(name, count, tmp_path):
    module = importlib.import_module(f"experiments.published_models_20261217.{name}")
    path = runner.HERE / name / "config.json"
    configs = runner.resolved_configs(name, module, path)
    assert len(configs) == count
    assert configs == [dict(module.CONFIG["base"], **candidate) for candidate in module.CONFIG["candidates"]]
    invalid = copy.deepcopy(module.CONFIG)
    invalid["candidates"][0]["lr"] = 0
    path = tmp_path / "bad.json"
    runner.write_json(path, invalid)
    with pytest.raises(ValueError, match="must match"):
        runner.resolved_configs(name, module, path)
    with pytest.raises(ValueError, match="Invalid candidate override"):
        runner.resolved_configs(name, SimpleNamespace(CONFIG=invalid), path)


def test_cli_requires_explicit_group_and_paths():
    argv = ["--model", "MMoE", "--dataset", "movielens", "--device", "cuda:0",
            "--data", "/data.csv", "--config", str(runner.HERE / "MMoE" / "config.json"),
            "--output", "/output", "--cache-dir", "/cache", "--seeds", *map(str, runner.SEEDS)]
    args = runner.parse_args(argv)
    assert args.config.is_file() and args.output / args.model / args.dataset == Path("/output/MMoE/movielens")
    assert not args.authorize_test
    assert runner.parse_args([*argv, "--authorize-test"]).authorize_test
    for old, invalid in (("2026", "2021"), ("/data.csv", "data.csv"), ("cuda:0", "cpu")):
        with pytest.raises(SystemExit):
            runner.parse_args([invalid if arg == old else arg for arg in argv])


@pytest.mark.parametrize("routing,star", [("mtl", False), ("mdr", False), ("mdr", True)])
def test_training_routes_keep_every_label_and_tail(routing, star):
    train = runner.Packed(FEATURES, TEST_ARRAYS)
    module = fixture_module(routing)
    members = runner.build_members(module, CONFIG, fake_population(), train, 2022, CPU, None)
    repeated = runner.build_members(module, CONFIG, fake_population(), train, 2022, CPU, None)
    assert [member.seed for member in members] == [2022 + 100_000 * i for i in range(len(members))]
    assert len({member.model.weight.data_ptr() for member in members}) == len(members)
    for member, duplicate in zip(members, repeated, strict=True):
        assert torch.equal(member.model.weight, duplicate.model.weight)
        assert torch.equal(member.generator.get_state(), duplicate.generator.get_state())
        member.optimizer = FixtureOptimizer(member.model.weight)

    iterator = STAR.iter_train_positions if star else None
    rows = TEST_ARRAYS[2].tolist()
    updates = 0
    for member in members:
        result = runner.train_epoch(member, train, CONFIG, CPU, "final", 1, iterator)
        expected = rows if member.domain is None else train.rows[train.domain == member.domain].tolist()
        assert sorted(row for batch, _ in member.model.visited for row in batch) == expected
        assert result["rows"] == len(expected)
        assert result["labels"] == len(expected) * (2 if routing == "mtl" else 1)
        for batch_rows, labels in member.model.visited:
            indices = [rows.index(row) for row in batch_rows]
            expected_labels = TEST_ARRAYS[1][indices]
            if member.task is not None:
                expected_labels = expected_labels[:, member.task:member.task + 1]
            assert labels == expected_labels.tolist()
            if star:
                assert len(set(TEST_ARRAYS[0][indices, 1])) == 1
        if star:
            assert result["pn_domain_batches"] == [2, 1, 1]
            assert result["pn_tail_rows"] == [1, 0, 0]
        updates += result["updates"]
    assert updates == (4 if routing == "mtl" else 8)


@pytest.mark.parametrize("routing", ["mtl", "mdr"])
def test_eval_restores_row_positions_and_applies_one_sigmoid(routing, monkeypatch):
    packed = runner.Packed(FEATURES, TEST_ARRAYS)
    members = runner.build_members(fixture_module(routing), CONFIG, fake_population(), packed, 2022, CPU, None)
    original = runner.exp068.metrics

    def check(y, predictions, domain):
        np.testing.assert_array_equal(y, TEST_ARRAYS[1])
        np.testing.assert_array_equal(domain, TEST_ARRAYS[0][:, 1])
        signal = packed.dense[:, 0]
        if routing == "mtl":
            bias = torch.stack([(m.model.weight + m.model.route_bias).detach() for m in members])
            value = signal + bias[packed.domain]
            expected = torch.stack([value, -value], dim=1)
        else:
            value0 = signal + members[0].model.weight.detach() + members[0].model.route_bias
            value1 = signal + members[1].model.weight.detach() + members[1].model.route_bias
            expected = torch.stack([value0, -value1], dim=1)
        np.testing.assert_array_equal(predictions, expected.sigmoid().numpy())
        return original(y, predictions, domain)

    monkeypatch.setattr(runner.exp068, "metrics", check)
    scores, _ = runner.score_split(members, packed, CONFIG, CPU)
    assert scores["macro_auc"] == math.fsum(scores[f"{cell}_auc"] for cell in runner.CELLS) / 6
    assert sum(scores[f"{cell}_count"] for cell in runner.CELLS) == 2 * len(TEST_ARRAYS[2])


@pytest.mark.parametrize("field,value", [("d2t1_auc", None), ("d2t1_logloss", math.inf)])
def test_undefined_or_nonfinite_cell_stops_evaluation(monkeypatch, field, value):
    packed = runner.Packed(FEATURES, TEST_ARRAYS)
    members = runner.build_members(fixture_module("mdr"), CONFIG, fake_population(), packed, 2022, CPU, None)
    metrics = runner.exp068.metrics

    def bad_cell(*args):
        return dict(metrics(*args), **{field: value})

    monkeypatch.setattr(runner.exp068, "metrics", bad_cell)
    with pytest.raises(RuntimeError, match="EXP068 requires all six AUC cells|Nonfinite or undefined"):
        runner.score_split(members, packed, CONFIG, CPU)


def test_multifs_phase_hooks_keep_natural_tails_and_count_fields():
    train = runner.Packed(FEATURES, TEST_ARRAYS)
    member = runner.build_members(fixture_module("mdr"), CONFIG, fake_population(), train, 2022, CPU, None)[0]
    model = member.model
    member.optimizer = FixtureOptimizer(model.weight)
    hooks = []
    model.begin_search_epoch = lambda epoch: hooks.append(("begin", epoch))
    model.search_diagnostics = lambda: {"temperature": 1.0, "threshold": 0.95}

    def loss(batch, output, *, epoch, batch_index):
        value = output["logits"].mean().square()
        hooks.append(("objective", epoch, batch_index))
        return dict(loss=value, domain_bce=value, shared_bce=value * 2)

    def coverage(batch):
        assert not torch.is_grad_enabled()
        n = torch.bincount(batch.domain, minlength=3)
        return {"masked_fields": n, "total_fields": n * 2}

    model.training_loss = loss
    model.final_batch_coverage = coverage
    search = runner.train_epoch(member, train, CONFIG, CPU, "search", 1, None)
    final = runner.train_epoch(member, train, CONFIG, CPU, "final", 1, None)
    assert search["search_diagnostics"] == {"temperature": 1.0, "threshold": 0.95}
    assert "hard_ticket_coverage" not in search
    assert final["hard_ticket_coverage"] == {"masked_fields": [3, 2, 2], "total_fields": [6, 4, 4]}
    assert hooks == [("begin", 1)] + [("objective", 1, step) for step in range(4)] * 2
    for stage_batches in (model.visited[:4], model.visited[4:]):
        assert [len(rows) for rows, _ in stage_batches] == [2, 2, 2, 1]
        assert sorted(row for rows, _ in stage_batches for row in rows) == TEST_ARRAYS[2].tolist()
    assert model.visited[:4] != model.visited[4:]


@pytest.mark.parametrize(
    "mode,selected,last,reason", [
        ("ties", 1, 20, "patience"),
        ("patience_at_boundary", 40, 50, "patience"),
        ("below_boundary", 49, 50, "epoch_limit"),
        ("patience_after_extension", 50, 60, "patience"),
        ("full_extension", 75, 75, "extended_epoch_limit"),
    ]
)
def test_full_trajectory_selection(monkeypatch, tmp_path, mode, selected, last, reason):
    train = runner.Packed(FEATURES, TEST_ARRAYS)
    module = fixture_module("mdr")
    built = runner.build_members(module, CONFIG, fake_population(), train, 2022, CPU, None)
    optimizers = [object() for _ in built]
    generators = [member.generator for member in built]
    searches = []
    for member, optimizer in zip(built, optimizers, strict=True):
        member.optimizer = optimizer
        member.model.finish_search = lambda: {"ticket": True}
        member.model.make_optimizer = lambda **_: SimpleNamespace(state={})
    monkeypatch.setattr(runner, "build_members", lambda *args: built)
    monkeypatch.setattr(runner, "optimizer_settings", lambda *args: [])
    monkeypatch.setattr(runner, "emit", lambda *args: None)

    def epoch_scores(members, train, validation, config, device, stage, epoch, iterator, log, context):
        if stage == "search":
            assert [member.optimizer for member in members] == optimizers
            searches.append(epoch)
            auc = 0.99
        else:
            assert all(member.optimizer not in optimizers for member in members)
            assert [member.generator for member in members] == generators
            if mode == "ties":
                auc = 0.5
            elif mode == "full_extension":
                auc = epoch / 100
            else:
                auc = epoch / 100 if epoch <= selected else (selected - 1) / 100
        for member in members:
            with torch.no_grad():
                member.model.weight.fill_(epoch * 10 + member.route)
                member.model.route_bias.fill_(epoch * 100 + member.route)
        cost = dict(runner.memory(CPU), seconds=0, accelerator_seconds=0)
        return {"macro_auc": auc, "macro_logloss": epoch / 100}, cost, cost

    monkeypatch.setattr(runner, "run_epoch", epoch_scores)
    summary, states = runner.fit(
        module, dict(CONFIG, search_epochs=2), fake_population(), train, train, 2022, CPU,
        tmp_path / "events.jsonl", 1,
    )
    assert searches == [1, 2]
    assert summary["selection"]["epoch"] == selected
    assert summary["selection"]["validation"]["macro_logloss"] == selected / 100
    assert summary["last_epoch"] == last
    assert summary["extended"] == (last > 50)
    assert summary["stop_reason"] == reason
    assert all(state["weight"].item() == selected * 10 + route for route, state in enumerate(states))
    assert all(state["route_bias"].item() == selected * 100 + route for route, state in enumerate(states))


def test_candidate_ranking_uses_five_seeds_and_exact_first_tie(monkeypatch, tmp_path):
    def fake_fit(module, config, population, train, validation, seed, device, log, candidate):
        auc = 0.5 if candidate == 1 else (0.25 if seed == 2022 else 0.75)
        epoch = 75 if candidate == 3 and seed in (2022, 2023) else 40
        return dict(seed=seed, selection=dict(epoch=epoch, validation=dict(macro_auc=auc))), (candidate, seed)

    monkeypatch.setattr(runner, "fit", fake_fit)
    candidates, winner, weights = runner.run_candidates(
        None, [CONFIG] * 3, None, None, None, CPU, tmp_path / "log",
    )
    assert winner["index"] == 2
    assert winner["score"] == math.fsum([0.25, 0.75, 0.75, 0.75, 0.75]) / 5
    assert weights == [(2, seed) for seed in runner.SEEDS]
    assert runner.budget_review(candidates) == [3]


@pytest.fixture
def endpoint_group(tmp_path):
    path = tmp_path / "raw-fixture"
    path.touch()
    cache = tmp_path / "mock-population"
    cache.mkdir()
    args = SimpleNamespace(
        data=path, config=runner.HERE / "STAR" / "config.json", model="STAR", dataset="movielens",
        seeds=list(runner.SEEDS), authorize_test=True, device=CPU,
    )
    module = fixture_module("mdr")
    module.CONFIG = STAR.CONFIG
    population = fake_population()
    population.path = cache
    population.identity = dict(split_row_fingerprints={"test": "mock-test"}, split_row_id_hashes={"test": "mock-rows"})
    population.protocol = {"datasets": {"movielens": {"source": population.identity}}}
    population.manifest.update(population.identity)
    runner.write_json(cache / "manifest.json", population.manifest)
    runner.write_json(tmp_path / "POPULATION.json", population.manifest)
    accesses = []

    def arrays(role):
        assert role == "test" and (tmp_path / "TEST_AUTHORIZED.json").is_file()
        accesses.append(role)
        return TEST_ARRAYS

    population._arrays = arrays
    source = runner.source_receipt("STAR", args.config)
    runner.write_json(tmp_path / "SOURCE.json", source)
    train = runner.Packed(FEATURES, TEST_ARRAYS)
    configs = runner.resolved_configs("STAR", module, args.config)
    weights = []
    runs = []
    for seed in runner.SEEDS:
        members = runner.build_members(module, configs[0], population, train, seed, CPU, None)
        states = tuple(runner.exp068.cpu_copy(member.model.state_dict()) for member in members)
        weights.append(states)
        runs.append(dict(
            seed=seed, members=[runner.member_identity(member) for member in members],
            selection=dict(epoch=10, validation={"macro_auc": 0.75},
                           state_sha256=runner.state_digests(states)),
        ))
    candidates = [dict(index=index, config=config, score=0.75, seeds=copy.deepcopy(runs))
                  for index, config in enumerate(configs, start=1)]
    frozen = dict(
        model=args.model, dataset=args.dataset, seeds=list(runner.SEEDS), routing=module.ROUTING,
        population=runner.population_identity(args, population, tmp_path), protocol=runner.PROTOCOL,
        source=source, candidates=candidates, winner=1, budget_review_candidates=[],
    )
    freeze_path = tmp_path / "CONFIGURATION_FROZEN.json"
    runner.write_json(freeze_path, frozen)
    return SimpleNamespace(args=args, module=module, population=population, train=train, directory=tmp_path,
                           frozen=frozen, freeze_sha=runner.sha(freeze_path), weights=weights,
                           accesses=accesses, path=freeze_path, log=tmp_path / "events.jsonl")


def endpoint(group):
    return runner.final_evaluate(
        group.args, group.module, group.population, group.train, group.directory,
        group.frozen, group.freeze_sha, group.weights, group.log,
    )


@pytest.mark.parametrize("reason", ["unauthorized", "budget"])
def test_validation_only_never_opens_test(endpoint_group, reason):
    group = endpoint_group
    if reason == "budget":
        group.frozen["budget_review_candidates"] = [2]
    else:
        group.args.authorize_test = False
    assert endpoint(group)["status"] == ("BUDGET_REVIEW" if reason == "budget" else "VALIDATION_ONLY")
    assert group.accesses == []
    assert not (group.directory / "TEST_AUTHORIZED.json").exists()


@pytest.mark.parametrize("change", ["frozen", "config", "source", "population", "seeds", "weights", "dtype"])
def test_invalid_group_never_opens_test(endpoint_group, change):
    group = endpoint_group
    if change == "frozen":
        group.path.write_text(group.path.read_text() + "\n")
    elif change == "config":
        group.args.config = group.directory / "changed-config.json"
        runner.write_json(group.args.config, {"base": {}, "candidates": []})
    elif change == "source":
        runner.write_json(group.directory / "SOURCE.json", {"sha256": "wrong"})
    elif change == "population":
        group.args.data.write_text("new raw identity")
    elif change == "seeds":
        group.args.seeds[-1] = 2027
    elif change == "weights":
        group.weights[-1][-1]["weight"].add_(1.0)
    else:
        state = group.weights[-1][-1]
        state["weight"] = state["weight"].view(torch.int32)
        assert runner.state_digests(group.weights[-1]) == group.frozen["candidates"][0]["seeds"][-1]["selection"]["state_sha256"]
    with pytest.raises(RuntimeError, match="Test gate rejected"):
        endpoint(group)
    assert group.accesses == []
    assert not (group.directory / "TEST_AUTHORIZED.json").exists()


def test_frozen_group_opens_one_split_and_emits_five_joint_endpoints(endpoint_group):
    group = endpoint_group
    result = endpoint(group)
    assert group.accesses == ["test"]
    receipt = runner.read_json(group.directory / "TEST_AUTHORIZED.json")
    assert receipt["seeds"] == list(runner.SEEDS)
    assert receipt["test_split_row_fingerprint"] == "mock-test"
    endpoints = [runner.read_json(group.directory / f"seed_{seed}.json") for seed in runner.SEEDS]
    assert endpoints == result["endpoints"]
    assert [r["selection"]["state_sha256"] for r in endpoints] == [runner.state_digests(s) for s in group.weights]
    assert len(set(r["test_receipt_sha256"] for r in endpoints)) == 1
    for metric in runner.METRICS:
        values = [row["metrics"][metric] for row in endpoints]
        assert result["aggregate"][metric] == {"mean": math.fsum(values) / 5, "sample_sd": statistics.stdev(values)}
    assert not list(group.directory.rglob("*.pt"))

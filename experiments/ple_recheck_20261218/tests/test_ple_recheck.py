import copy
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.ple_recheck_20261218 import runner
from experiments.published_models_20261217 import PLE

core = runner.core
CPU = torch.device("cpu")
SCHEMA = {
    "columns": ["item", "domain_indicator"], "dense_columns": [],
    "domain_column": "domain_indicator", "vocab_sizes": {"item": 4, "domain_indicator": 3},
}
ARRAYS = (
    np.asarray([[item, d] for d in range(3) for item in range(4)], dtype=np.float32),
    np.asarray([[0, 1], [0, 1], [1, 0], [1, 0]] * 3, dtype=np.float32),
    np.arange(12, dtype=np.int64),
)


@pytest.mark.parametrize("dataset", tuple(runner.PAPER_LR))
def test_approved_configs_and_historical_receipts(dataset, tmp_path):
    history = runner.historical_receipt(dataset)
    path = runner.HERE / f"config_{dataset}.json"
    configs = runner.resolved_configs(dataset, path, history)
    control = history["candidates"][runner.CONTROL[dataset] - 1]["config"]
    assert configs == [dict(control, lr=runner.PAPER_LR[dataset], batch_size=batch)
                       for batch in (2048, 40960)]
    assert history["winner"] == f"C{runner.CONTROL[dataset]}"
    assert runner.source_receipt(path, history)["history"]["freeze_sha256"] == runner.HISTORICAL_FREEZE_SHA
    config = core.read_json(path)
    config["base"]["adam_weight_decay"] = 1e-5
    bad = tmp_path / "config.json"
    core.write_json(bad, config)
    with pytest.raises(RuntimeError, match="Configuration differs"):
        runner.resolved_configs(dataset, bad, history)


def test_two_distinct_choices_follow_exact_ties():
    history = {"candidates": [dict(id=f"C{i}", score=.75) for i in range(1, 5)]}
    rs = [dict(id="R1", score=.75), dict(id="R2", score=.75)]
    assert runner.choose(history, rs) == ("R1", "C1")
    rs[1]["score"] = .750000000000001
    assert runner.choose(history, rs) == ("R2", "R2")
    with pytest.raises(RuntimeError, match="Incomplete"):
        runner.choose(history, rs[:1])


def test_real_ple_adam_and_tail():
    packed = core.Packed(SCHEMA, ARRAYS)
    population = SimpleNamespace(features=SCHEMA, manifest={"dataset": "movielens"})
    base = dict(PLE.CONFIG["base"], experts_per_group=2, lr=.01, batch_size=3)
    configs = [base, dict(base, batch_size=5)]
    members = [core.build_members(PLE, c, population, packed, 2022, CPU, "final") for c in configs]
    for left, right in zip(*members, strict=True):
        assert torch.equal(left.generator.get_state(), right.generator.get_state())
        assert core.state_digests([left.model.state_dict()]) == core.state_digests([right.model.state_dict()])
    for config, routes in zip(configs, members, strict=True):
        for member in routes:
            optimizer = core.optimizer_settings(member)
            assert optimizer[0]["lr"] == .01
            assert optimizer[0]["weight_decay"] == 1e-6
            result = core.train_epoch(member, packed, config, CPU, "final", 1, None)
            assert result["rows"] == 4
            assert result["labels"] == 8
            assert result["updates"] == math.ceil(4 / config["batch_size"])
        scores, _ = core.score_split(routes, packed, config, CPU)
        runner.validate_scores(scores, len(packed.y))


@pytest.fixture
def group(tmp_path, monkeypatch):
    packed = core.Packed(SCHEMA, ARRAYS)
    data = tmp_path / "mock.csv"
    data.touch()
    cache = tmp_path / "cache"
    cache.mkdir()
    args = SimpleNamespace(model="PLE", dataset="movielens", seeds=list(runner.SEEDS),
                           config=tmp_path / "config.json", data=data, device=CPU, authorize_test=True)
    fingerprint = dict(
        train_domain_counts=[4] * 3, split_rows={role: 12 for role in ("train", "validation", "test")},
        split_row_fingerprints={"test": "test-fingerprint"}, split_row_id_hashes={"test": "test-rows"},
    )
    population = SimpleNamespace(features=SCHEMA, path=cache, identity=fingerprint,
                                 protocol={"datasets": {"movielens": {"source": fingerprint}}},
                                 manifest=dict(dataset="movielens", features=SCHEMA, **fingerprint))
    core.write_json(cache / "manifest.json", population.manifest)
    core.write_json(tmp_path / "POPULATION.json", population.manifest)
    accessed = []

    def arrays(role):
        assert role == "test" and (tmp_path / "TEST_AUTHORIZED.json").exists()
        accessed.append(role)
        return ARRAYS

    population._arrays = arrays
    base = dict(PLE.CONFIG["base"], experts_per_group=2, lr=.01, batch_size=3,
                expert_hidden=[4, 2], tower_hidden=[2], embedding_dim=2)
    configs = [base, dict(base, batch_size=5)]
    source = {"sha256": "source"}
    core.write_json(args.config, configs)
    core.write_json(tmp_path / "SOURCE.json", source)
    identity = core.population_identity(args, population, tmp_path)
    log_path = tmp_path / "events.jsonl"
    candidates, weights = [], []
    for index, config in enumerate(configs, 1):
        trajectories, retained = [], []
        for seed in runner.SEEDS:
            members = core.build_members(PLE, config, population, packed, seed, CPU, "final")
            states = tuple(core.exp068.cpu_copy(m.model.state_dict()) for m in members)
            retained.append(states)
            identities = [core.member_identity(m) for m in members]
            context = dict(candidate=index, seed=seed)
            scores, _ = core.score_split(members, packed, config, CPU)
            steps = math.ceil(4 / config["batch_size"])
            # A synthetic constant curve exercises the earliest-tie and patience rules.
            selection = dict(epoch=1, validation=scores, state_sha256=core.state_digests(states),
                             updates=[steps] * 3)
            run = dict(seed=seed, selection=selection, members=identities, last_epoch=20,
                       last_validation=scores, stop_reason="patience", extended=False,
                       final_macro_auc_curve=[scores["macro_auc"]] * 20)
            trajectories.append(run)
            start = dict(context, event="fit_start", config=config, members=identities,
                         optimizers=[core.optimizer_settings(m) for m in members])
            events = [start]
            for epoch in range(1, 21):
                training = [dict(route=d, rows=4, labels=8, updates=steps, cumulative_updates=epoch * steps,
                                 domain_rows=[4 if d == i else 0 for i in range(3)],
                                 objective=dict(loss=.7, task0_bce=.7, task1_bce=.7,
                                                task0_weight=.5, task1_weight=.5)) for d in range(3)]
                events.append(dict(context, event="epoch", stage="final", epoch=epoch,
                                   training=training, validation=scores,
                                   validation_cost={"members": [{"rows": 4}] * 3}))
            events.append(dict(context, event="fit_complete", **run))
            with log_path.open("a") as handle:
                for event in events:
                    handle.write(json.dumps(event) + "\n")
        candidates.append(dict(index=index, id=f"R{index}", config=config, seeds=trajectories,
                               score=core.candidate_score(trajectories)))
        weights.append(retained)
    history = dict(population={k: identity[k] for k in ("schema", "fingerprint")},
                   candidates=[dict(copy.deepcopy(candidates[0]), id=f"C{i}") for i in range(1, 5)])
    monkeypatch.setattr(runner, "historical_receipt", lambda _: history)
    monkeypatch.setattr(runner, "source_receipt",
                        lambda path, _: source if core.read_json(path) == configs else {"sha256": "changed"})
    monkeypatch.setattr(runner, "resolved_configs", lambda *_: configs)
    paper, unified = runner.choose(history, candidates)
    selected = weights[int(paper[-1]) - 1]
    frozen = dict(model="PLE", dataset=args.dataset, routing=PLE.ROUTING, seeds=list(runner.SEEDS),
                  protocol=core.PROTOCOL, source=source, population=identity, history=history,
                  candidates=candidates, choice_order=runner.CHOICE_ORDER, paper_lr_winner=paper,
                  unified_winner=unified, budget_review_candidates=[])
    path = tmp_path / "CONFIGURATION_FROZEN.json"
    core.write_json(path, frozen)
    return SimpleNamespace(args=args, population=population, train=packed, directory=tmp_path,
                           frozen=frozen, freeze_path=path, sha=core.sha(path), weights=selected,
                           log=log_path, accessed=accessed)


def evaluate(group):
    return runner.final_evaluate(group.args, group.population, group.train, group.directory,
                                 group.frozen, group.sha, group.weights, group.log)


def test_only_one_paper_winner_is_evaluated(group):
    result = evaluate(group)
    assert group.accessed == ["test"]
    assert result["paper_lr_winner"] == "R1"
    assert result["unified_winner"] == "C1"
    receipt = core.read_json(group.directory / "TEST_AUTHORIZED.json")
    assert receipt["winner"] == "R1"
    assert len(receipt["selections"]) == len(runner.SEEDS)
    assert [e["seed"] for e in result["endpoints"]] == list(runner.SEEDS)
    assert all(e["candidate"] == "R1" for e in result["endpoints"])
    assert len(list(group.directory.glob("seed_*.json"))) == 5
    with pytest.raises(RuntimeError, match="already exist"):
        evaluate(group)
    assert group.accessed == ["test"]


@pytest.mark.parametrize("reason", ["unauthorized", "budget"])
def test_validation_only(group, reason):
    if reason == "unauthorized":
        group.args.authorize_test = False
    else:
        group.frozen["budget_review_candidates"] = [1]
    assert evaluate(group)["status"] == ("VALIDATION_ONLY" if reason == "unauthorized" else "BUDGET_REVIEW")
    assert group.accessed == []


@pytest.mark.parametrize("change", [
    "freeze", "config", "source", "population", "state", "geometry", "missing", "winner", "optimizer",
])
def test_invalid_group_never_opens_test(group, change):
    if change == "freeze":
        group.freeze_path.write_text(group.freeze_path.read_text() + "\n")
    elif change == "config":
        core.write_json(group.args.config, [])
    elif change == "source":
        core.write_json(group.directory / "SOURCE.json", {"sha256": "bad"})
    elif change == "population":
        group.args.data.write_text("changed")
    elif change in ("state", "geometry"):
        tensor = next(iter(group.weights[-1][-1].values()))
        if change == "state":
            tensor.add_(1)
        else:
            state = group.weights[-1][-1]
            key = next(iter(state))
            state[key] = tensor.view(torch.int32)
    elif change in ("missing", "winner"):
        if change == "missing":
            group.frozen["candidates"].pop()
        else:
            group.frozen["paper_lr_winner"] = "R2"
        core.write_json(group.freeze_path, group.frozen)
        group.sha = core.sha(group.freeze_path)
    elif change == "optimizer":
        events = [json.loads(line) for line in group.log.read_text().splitlines()]
        events[0]["optimizers"][0][0]["lr"] = .123
        group.log.write_text("".join(json.dumps(event) + "\n" for event in events))
    with pytest.raises(RuntimeError):
        evaluate(group)
    assert group.accessed == []
    assert not (group.directory / "TEST_AUTHORIZED.json").exists()

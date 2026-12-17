"""Toy checks for snapshot promotion and the MPT-Rec adapter."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.published_models_20261215.data import Batch, read_json, write_json
from experiments.published_models_20261215.recheck import mpt_rec, run


FEATURES = {
    "columns": ["item", "age", "domain"],
    "sparse_columns": ["item", "domain"],
    "dense_columns": ["age"],
    "domain_column": "domain",
    "vocab_sizes": {"item": 4, "domain": 3},
}


def test_recheck_grl_keeps_original_first_ten_epochs():
    original, candidates, _ = run.resolve_group("MPT-Rec", "movielens")
    batch = Batch(
        x={"item": torch.tensor([0, 1, 2]), "age": torch.tensor([0.0, 0.2, 0.7])},
        y=torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        domain=torch.tensor([0, 0, 0]), rows=torch.tensor([104, 11, 82]),
    )
    configs = [dict(original.CONFIG, route_seed=2022), dict(candidates[0]["config"], route_seed=2022)]
    models = []
    for builder, config in zip((original, mpt_rec), configs, strict=True):
        torch.manual_seed(2022)
        models.append(builder.build_model(FEATURES, num_domains=1, num_tasks=2,
                                          config=config, train_data=batch))
    old, recheck = models
    assert configs[1]["max_epochs"] == 60 and recheck.config["max_epochs"] == 10
    assert run.exp068.state_digest(old.state_dict()) == run.exp068.state_digest(recheck.state_dict())
    outputs = [model(batch) for model in models]
    for epoch in range(1, 11):
        for batch_index in (0, 19, 38):
            left, right = [model.training_loss(batch, output, epoch=epoch, batch_index=batch_index)
                           for model, output in zip(models, outputs, strict=True)]
            assert all(torch.equal(left[key], right[key]) for key in left)
    coefficients = [
        recheck.training_loss(batch, outputs[1], epoch=epoch, batch_index=0)["grl_coefficient"].item()
        for epoch in range(1, 61)
    ]
    assert coefficients == sorted(coefficients)
    assert coefficients[-1] > coefficients[9]
    for model in models:
        assert "reassignment_examples" not in model.after_train_epoch([batch], epoch=1)
        assert model.after_train_epoch([batch], epoch=2)["reassignment_examples"] == 3
    assert torch.equal(old.latent_assignments, recheck.latent_assignments)


def test_approved_group_binding_ignores_other_candidate_groups(tmp_path):
    explicit = tmp_path / "configs.json"
    configs = read_json(run.CONFIG_PATH)
    expected = run.recheck_source_receipt("MPT-Rec", "movielens")
    configs["MMFI"]["movielens"][0]["lr"] = 0.002
    write_json(explicit, configs)
    assert run.recheck_source_receipt("MPT-Rec", "movielens", explicit) == expected
    configs["MPT-Rec"]["movielens"][0]["lr"] = 0.002
    write_json(explicit, configs)
    with pytest.raises(ValueError, match="approved"):
        run.recheck_source_receipt("MPT-Rec", "movielens", explicit)


def test_exact_ties_follow_epoch_and_candidate_order():
    tracker = run.runner.Selection()
    member = SimpleNamespace(snapshot=lambda: {"weights": "selected"})
    tracker.update(1, {"macro_auc": 0.6}, [member])
    tracker.update(2, {"macro_auc": 0.6}, [member])
    assert tracker.best["epoch"] == 1
    _, candidates, _ = run.resolve_group("MPT-Rec", "movielens")
    identity = dict(candidate_configs=candidates, data_identity={"test": "sealed"})
    selections = [dict(id=spec["id"], lr=spec["lr"], best_epoch=1, validation={"macro_auc": 0.6})
                  for spec in candidates]
    promoted = dict(candidate_id=candidates[0]["id"], epoch=1, validation={"macro_auc": 0.6})
    frozen = run.matrix_record(identity, selections, promoted)
    run.verify_matrix(frozen, identity)
    assert frozen["selected_id"] == candidates[0]["id"]
    for key, value in [("seed", 2027), ("candidate_id", candidates[1]["id"]),
                       ("data_identity", {"test": "changed"})]:
        altered = deepcopy(frozen)
        altered["matrix"][0][key] = value
        with pytest.raises(RuntimeError, match="differs"):
            run.verify_matrix(altered, identity)


def test_actual_toy_fit_promotes_seed_and_authorizes_once(tmp_path, monkeypatch):
    directory = tmp_path / "raw"
    directory.mkdir()
    cache = tmp_path / "cache"
    cache.mkdir()
    args = SimpleNamespace(model="MPT-Rec", dataset="movielens", data=tmp_path / "toy.csv",
                           config=run.CONFIG_PATH, seed=2022, graph_source=None,
                           device=torch.device("cpu"), threads=1)
    test_calls = []
    original, candidates, modules = run.resolve_group(args.model, args.dataset)
    for candidate in candidates:
        candidate["config"].update(min_epochs=2, max_epochs=2, batch_size=3)

    def arrays(first):
        rows = np.arange(first, first + 12, dtype=np.int64)
        x = np.column_stack([np.tile(np.arange(4), 3), np.linspace(0, 1, 12),
                             np.repeat(np.arange(3), 4)]).astype(np.float32)
        y = np.tile(np.asarray([[0, 1], [1, 0], [0, 0], [1, 1]], dtype=np.float32), (3, 1))
        return x, y, rows

    class ToyPopulation:
        def __init__(self, dataset, data_path, cache_dir):
            self.path = cache_dir
            self.manifest = {"dataset": dataset}
            self.identity = {"split_row_fingerprints": {"test": "toy"},
                             "split_row_id_hashes": {"test": "toy-rows"}}
            self.features = FEATURES
            self.cost = {"seconds": 0.0}
            write_json(cache_dir / "manifest.json", self.manifest)

        def fit_arrays(self):
            assert len(test_calls) == args.seed - 2022
            return {"train": arrays(0), "validation": arrays(100)}

        def _arrays(self, role):
            assert role == "test"
            files = list(directory.glob(f"seed_{args.seed}_attempts/*/TEST_AUTHORIZED.json"))
            assert len(files) == 1
            test_calls.append(args.seed)
            return arrays(200)

    monkeypatch.setattr(run, "resolve_group", lambda *args: (original, candidates, modules))
    monkeypatch.setattr(run, "Population", ToyPopulation)
    first = run.run_seed(args, original, candidates, modules, directory, cache)
    frozen = read_json(directory / "CONFIGURATION_FROZEN.json")
    assert first["test"]["selection"]["state_sha256"] == frozen["promoted_selection"]["state_sha256"]
    search = read_json(Path(first["attempt"]) / "CANDIDATE_SEARCH.json")
    assert [trial["candidate_id"] for trial in search["candidates"]] == [item["id"] for item in candidates]
    assert search["winner"] == first["candidate_id"]
    for trial in search["candidates"]:
        trajectory = read_json(Path(trial["events"]).with_name("TRAJECTORY.json"))
        for route in trajectory["epochs"][-1]["training"]:
            assert route["cumulative_optimizer_calls"] == 4
            assert route["refresh"]["reassignment_examples"] == 4
    test_seal = read_json(Path(first["attempt"]) / "TEST_AUTHORIZED.json")
    assert test_seal["state_sha256"] == frozen["promoted_selection"]["state_sha256"]
    assert run.run_seed(args, original, candidates, modules, directory, cache) == first
    assert test_calls == [2022]
    args.seed = 2023
    second = run.run_seed(args, original, candidates, modules, directory, cache)
    assert second["candidate_id"] == first["candidate_id"]
    assert second["test"]["selection"]["matrix_entry"]["seed"] == 2023
    assert test_calls == [2022, 2023]
    (directory / "seed_2023.json").unlink()
    with pytest.raises(RuntimeError, match="authorization already consumed"):
        run.run_seed(args, original, candidates, modules, directory, cache)
    assert test_calls == [2022, 2023]

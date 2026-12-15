"""CPU correctness fixtures for supervised recovery and the endpoint gate."""
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.published_models_20261215 import recovery
from experiments.published_models_20261215 import runner as r
from experiments.published_models_20261215.tests.test_shared_stem import CPU, SCHEMA


def population(model):
    schema = dict(SCHEMA)
    if model == "MMFI":
        fields = [f"field{i}" for i in range(33)]
        schema.update(columns=[*fields, "domain_indicator"], dense_columns=[],
                      sparse_columns=[*fields, "domain_indicator"],
                      vocab_sizes={name: 3 for name in [*fields, "domain_indicator"]})
    rows = np.arange(18, dtype=np.int64)
    domain = rows % 3
    x = (np.stack([*(rows % 3 for _ in fields), domain], axis=1)
         if model == "MMFI" else np.stack([rows % 8, rows / 10, domain], axis=1))
    y = np.stack([(rows // 3) % 2, ((rows // 3) % 3) != 0], axis=1)
    arrays = {"train": (x.astype(np.float32), y.astype(np.float32), rows),
              "validation": (x.astype(np.float32), y.astype(np.float32), rows + 30)}
    identity = {"fixture": model}
    if model == "MGOE":
        identity["split_row_id_hashes"] = {"train": "fixture-train"}
    return SimpleNamespace(
        features=schema, identity=identity, manifest={"dataset": "kuairand"},
        fit_arrays=lambda: arrays, cost={"cache_hit": False, "seconds": 0.0, "cache_bytes": 0},
    )


def worker(root, model, mode, pattern, threads):
    directory = root / model
    directory.mkdir(parents=True, exist_ok=True)
    module = importlib.import_module(f"experiments.published_models_20261215.{model}")
    config = dict(r.resolved_config(module, None), max_epochs=2, min_epochs=2,
                  batch_size=6 if model == "MMFI" else 4)
    if model == "MPT-Rec":
        config.update(reassignment_interval=1,
                      plateau={"threshold": 1e-6, "factor": 0.1, "min_lr": 1e-7})
    args = SimpleNamespace(model=model, dataset="kuairand", seed=2022, device=CPU,
                           threads=threads, data=root / "fixture.csv", graph_source=None,
                           abandon=mode == "abandon")
    fixture = population(model)
    r.Population = lambda *_: fixture
    if model == "MGOE":
        def fixture_keys(module, dataset, path, arrays, cache_dir, source):
            return {role: {"__graph_user": 40 + rows % 7, "__graph_item": 20 + rows % 5,
                           "__graph_time": 100 + rows}
                    for role, (_, _, rows) in arrays.items()}, {"fixture": True}
        r.graph_keys = fixture_keys
        module.graph_source_identity = lambda receipt: receipt

    def trace(kind, record):
        r.emit(root / f"{kind}.jsonl", record)

    def endpoint(module, args, population, cache_dir, members, weights, seal, run_dir, *_):
        trace("endpoint", {"calls": 1, "weights": seal["state_sha256"]})
        r.write_json(run_dir / "TEST_AUTHORIZED.json", {"fixture": True})
        if mode == "authorization":
            os._exit(79)
        return {"fixture": True}

    r.final_evaluate = endpoint
    build = r.build_members
    evaluate = r.evaluate
    select = r.Selection.update

    def observe_build(module, config, population, train, seed, lr, device, cache_dir):
        members = build(module, config, population, train, seed, lr, device, cache_dir)
        for member in members:
            def loss(batch, output, *, epoch, batch_index, loss=member.model.training_loss,
                     route=member.route):
                trace("rows", dict(lr=lr, route=route, epoch=epoch, index=batch_index,
                                   rows=batch.rows.tolist()))
                return loss(batch, output, epoch=epoch, batch_index=batch_index)
            member.model.training_loss = loss
        return members

    def observe_evaluation(members, *inputs, **kwargs):
        metrics, costs = evaluate(members, *inputs, **kwargs)
        trace("metrics", metrics)
        if pattern != "natural":
            auc = 0.5 if pattern == "tie" or members[0].optimizer.param_groups[0]["lr"] != config[
                "learning_rates"][0] else 0.75
            for domain in range(3):
                for task in range(2):
                    metrics[f"d{domain}t{task}_auc"] = auc
            metrics["macro_auc"] = auc
        return metrics, costs

    def observe_selection(self, epoch, metrics, members, *rest):
        trace("scientific", dict(
            epoch=epoch, learned=[r.exp068.state_digest(member.snapshot()) for member in members],
            graph=[getattr(member.model, "graph_receipt", {}).get("cache_key") for member in members],
        ))
        return select(self, epoch, metrics, members, *rest)

    r.build_members = observe_build
    r.evaluate = observe_evaluation
    r.Selection.update = observe_selection
    if mode == "reference":
        r.backend(CPU, threads)
        arrays = fixture.fit_arrays()
        keys, _ = r.graph_keys(module, "kuairand", args.data, arrays, root, None)
        train, validation = (r.Packed(fixture.features, arrays[role], keys.get(role))
                             for role in ("train", "validation"))
        for lr in config["learning_rates"]:
            r.fit(module, config, fixture, train, validation, 2022, lr, CPU, root,
                  root / "reference.jsonl")
        return

    commit = recovery.Checkpoints.commit
    save = torch.save

    def observe_commit(self, state, members=()):
        cursor = recovery.progress(state)
        if mode == "staging" and cursor["stage"] == "train" and cursor["batch"] == 2:
            def exit_during_save(value, file, *args, **kwargs):
                file.write(b"interrupted generation")
                file.flush()
                os._exit(79)
            torch.save = exit_during_save
        try:
            commit(self, state, members)
        finally:
            torch.save = save
        if cursor["stage"] in {"train", "route_completion"} and cursor["batch"]:
            partial = state["active"]["partial"]
            trace("partial", dict(cursor=cursor,
                                  learned=[r.exp068.state_digest(member.snapshot())
                                           for member in members],
                                  objective=r.exp068.state_digest({
                                      key: partial[key] for key in partial if key != "cost"
                                  })))
            if mode == "partial" and cursor["candidate"] == 1 and cursor["batch"] == 1:
                os._exit(79)
        if mode == "routes" and cursor["stage"] == "validation" and cursor["epoch"] == 1:
            os._exit(79)

    recovery.INTERVAL = 0
    recovery.Checkpoints.commit = observe_commit
    with r.file_lock(directory / ".seed_2022.lock"):
        recovery.run_seed(args, module, config, directory, root)


def invoke(root, model, mode, pattern="natural", code=0, threads=1):
    project = Path(__file__).resolve().parents[3]
    command = [sys.executable, "-B", "-m",
               "experiments.published_models_20261215.tests.test_recovery",
               str(root), model, mode, pattern, str(threads)]
    result = subprocess.run(command, cwd=project, text=True, capture_output=True, timeout=90)
    assert result.returncode == code, result.stdout + result.stderr
    return result


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def metadata(root, model):
    path, = (root / model / "seed_2022_attempts").glob("run_*/RECOVERY.json")
    return path, r.read_json(path)


def validations(path):
    events = [event for event in records(path) if event["event"] == "validation"]
    for event in events:
        event["evaluation"].pop("metrics_seconds")
        for member in event["evaluation"]["members"]:
            member.pop("seconds")
        for member in event["training"]:
            member.pop("seconds")
            member.pop("refresh_cost", None)
            member.get("refresh", {}).pop("reassignment_seconds", None)
    return events


@pytest.mark.parametrize("model,interruption,pattern", [
    ("MMFI", "partial", "first_wins"),
    ("MPT-Rec", "routes", "natural"),
    ("MGOE", "partial", "tie"),
])
def test_matches_reviewed_trajectory_after_process_exit(tmp_path, model, interruption, pattern):
    reference, straight, restarted = (tmp_path / name for name in ("reference", "straight", "restart"))
    invoke(reference, model, "reference", pattern)
    invoke(straight, model, "complete", pattern)
    try:
        invoke(restarted, model, interruption, pattern, code=79)
        path, before = metadata(restarted, model)
        pointer = r.read_json(Path(before["ram_path"]) / "CURRENT.json")
        assert pointer["cursor"]["stage"] == ("train" if interruption == "partial" else "validation")
        if interruption == "partial":
            assert (pointer["cursor"]["candidate"], pointer["cursor"]["batch"]) == (1, 1)
        invoke(restarted, model, "complete", pattern)
        after = r.read_json(path)
        assert after["status"] == "COMPLETE"
        assert after["invocations"][1]["restore"]["cursor"] == pointer["cursor"]
        assert not Path(after["ram_path"]).exists()

        paths = [metadata(root, model)[0].parent for root in (straight, restarted)]
        assert validations(reference / "reference.jsonl") == validations(paths[0] / "events.jsonl")
        assert validations(paths[0] / "events.jsonl") == validations(paths[1] / "events.jsonl")
        for name in ("rows", "metrics", "scientific"):
            assert records(reference / f"{name}.jsonl") == records(straight / f"{name}.jsonl")
            assert records(straight / f"{name}.jsonl") == records(restarted / f"{name}.jsonl")
        assert records(straight / "partial.jsonl") == records(restarted / "partial.jsonl")
        search = r.read_json(paths[1] / "LR_SEARCH.json")
        if pattern != "natural":
            assert search["winner"] == 0
        for lr, candidate in zip((0, 1), search["candidates"], strict=True):
            fit_rows = validations(paths[1] / "events.jsonl")[lr * 2:lr * 2 + 2]
            assert candidate["cost"]["optimizer_calls"] == sum(
                member["optimizer_calls"] for epoch in fit_rows for member in epoch["training"])
            assert candidate["cost"]["train_labels"] == 2 * 18 * 2
        endpoint, = records(restarted / "endpoint.jsonl")
        assert endpoint["weights"] == search["candidates"][search["winner"]]["selected_state_sha256"]
        official = r.read_json(restarted / model / "seed_2022.json")
        assert official["tuning_seconds"] == sum(item["cost"]["seconds"] for item in search["candidates"])
        assert official["extra_search_seconds"] == search["candidates"][1 - search["winner"]]["cost"]["seconds"]
        invoke(restarted, model, "complete", pattern)
        assert records(restarted / "endpoint.jsonl") == [endpoint]
    finally:
        if (restarted / model).is_dir():
            invoke(restarted, model, "abandon", pattern)


def test_partial_write_and_authorization_exit(tmp_path):
    model = "MMFI"
    try:
        invoke(tmp_path, model, "staging", code=79)
        path, before = metadata(tmp_path, model)
        ram = Path(before["ram_path"])
        pointer = r.read_json(ram / "CURRENT.json")
        assert pointer["cursor"]["batch"] == 1
        assert len(list(ram.glob("generation_*.pt"))) == 2
        mismatch = invoke(tmp_path, model, "complete", code=1, threads=2)
        assert "sources or execution backend changed" in mismatch.stderr
        assert r.read_json(ram / "CURRENT.json") == pointer
        invoke(tmp_path, model, "authorization", code=79)
        assert len(list(ram.glob("generation_*.pt"))) == 1
        assert r.read_json(path)["invocations"][1]["restore"]["cursor"] == pointer["cursor"]
        blocked = invoke(tmp_path, model, "complete", code=1)
        assert "authorization already exists" in blocked.stderr
        assert r.read_json(path)["status"] == "TEST_INDETERMINATE"
        assert len(records(tmp_path / "endpoint.jsonl")) == 1
        assert not (tmp_path / model / "seed_2022.json").exists()
    finally:
        if (tmp_path / model).is_dir():
            invoke(tmp_path, model, "abandon")
    assert not ram.exists()
    assert (path.parent / "TEST_AUTHORIZED.json").exists()


if __name__ == "__main__":
    root, model, mode, pattern, threads = sys.argv[1:]
    worker(Path(root), model, mode, pattern, int(threads))

import copy
import json
from unittest.mock import Mock

import pytest
import torch

from experiments.cct_20261130_v3 import data, diagnostics, protocol, reporting, runner, selection
from experiments.cct_20261130_v3.state import _unlink
from experiments.cct_20261130_v3.tests.test_core import SmallModel, fixture


@pytest.fixture
def worker(tmp_path, monkeypatch, fixture):
    _, _, _, bundle = fixture
    bundle.data_hash = "fixture"
    bundle.identity = dict(train_domain_counts=[4, 4, 4])
    device = torch.device("cpu")
    monkeypatch.setattr(runner, "torch", Mock(wraps=torch, device=Mock(return_value=device), cuda=Mock()))
    monkeypatch.setattr(runner, "_cuda_residency", lambda *args: dict(cuda_usable=0, process_bytes=0))
    monkeypatch.setattr(runner, "execution_source", lambda *args, **kwargs: dict(source_hash="source"))
    monkeypatch.setattr(runner, "make_model", lambda *args: SmallModel())
    monkeypatch.setattr(runner, "L2_EPOCHS", {1})
    monkeypatch.setattr(runner, "RELATIONSHIP_EPOCHS", {1})
    monkeypatch.setattr(data, "load_train_validation", lambda *args, **kwargs: bundle)
    monkeypatch.setattr(diagnostics, "parameter_registry", lambda model, features: dict(
        records=[dict(name=name, group="OTHER", start=0, stop=param.numel())
                 for name, param in model.named_parameters()],
        counts={"OTHER": sum(param.numel() for param in model.parameters())}))
    seed = 2022
    runner.v3.setup(seed, device)
    initial = SmallModel()
    scope = protocol.digest(runner.model_manifest(initial, bundle))
    protocol.write(tmp_path / "PARAMETER_MANIFEST.json", dict(datasets={
        bundle.dataset: {protocol.M3OE: dict(initial_model_hashes={
            str(seed): runner.v3.state_digest(initial.state_dict())})}}))
    plan, matrix, *_ = protocol.load_plan()
    plan["training"]["batch_size"] = 7
    arms = {arm["id"]: arm for arm in matrix["core"]}
    index = {}

    def job(method, role, overrides=None, *, dose=None):
        arm = arms[method]
        config = protocol.resolve_config(plan, arm, bundle.dataset, overrides, epochs=1 if role == "check" else 50)
        spec = protocol.RunSpec.make(arm, role, bundle.dataset, seed, config, "source",
                                    dict(data_hash=bundle.data_hash, schema_hash="schema"), scope,
                                    dose_reference=dose)
        return selection.physical_job(selection._record(spec, index))

    try:
        yield job
    finally:
        for path in tmp_path.rglob("RAM_JOURNAL.json"):
            journal = protocol.read(path)
            for receipt in (*journal["epochs"], *journal["compact"].values()):
                _unlink(receipt["name"])


def _steps(tmp_path, job, epoch):
    path = tmp_path / job["directory"] / epoch["step_log"]
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_clean_reference_replays_the_worker_epoch(tmp_path, worker):
    job = worker("C00", "check")
    outcome = runner.run_worker(tmp_path, job, "cpu", tmp_path / "clean")
    result = runner.complete_run(tmp_path, job)
    epoch, = result["curve"]
    trace = _steps(tmp_path, job, epoch)
    clean = result["clean_parity"]
    assert outcome["status"] == "COMPLETE_VALIDATION"
    assert [step["rows"] for step in trace] == [7, 5]
    assert clean["status"] == "PASS"
    assert clean["implementation"].endswith("vendor.ema02.objectives")
    assert clean["steps"] == len(trace)
    assert clean["order_hash"] == epoch["order_hash"]
    assert set(clean["state_hashes"]) == {"model", "optimizer", "ema", "loader", "rng", "modes"}
    assert clean["state_hashes"]["model"] == epoch["validation"]["online"]["model_hash"]
    assert clean["state_hashes"]["ema"] == epoch["validation"]["fixed_ema"]["model_hash"]


def test_diagnostic_replay_compares_committed_worker_epochs(tmp_path, worker):
    owner = worker("C02", "dev", dict(alpha_pair=.05, M=16))
    shape = dict(K=8, M=16, beta_h=.97, rho_ridge=.1, projection_salt=1)
    replay = worker("C02", "matched", dict(shape, alpha_pair=.05), dose=dict(shape, lambda_cct=.3))
    assert owner["spec"]["run_id"] == replay["spec"]["run_id"] != replay["evidence_id"]
    for name, job in (("owner", owner), ("replay", replay)):
        assert runner.run_worker(tmp_path, job, "cpu", tmp_path / name)["status"] == "COMPLETE_VALIDATION"
    original = runner.complete_run(tmp_path, owner)
    observed = runner.complete_run(tmp_path, replay)
    epoch = observed["curve"][0]
    steps = _steps(tmp_path, replay, epoch)
    assert epoch["last_step_l2"]["dose_reference"]["config"] == replay["spec"]["dose_reference"]
    assert runner._numeric_curve(original["curve"]) == runner._numeric_curve(observed["curve"])
    assert epoch["numerical_steps_hash"] == runner._numerical_steps_hash(steps)

    directory = tmp_path / replay["directory"]
    result = protocol.read(directory / "COMPLETE.json")
    for field in ("row_id_hash", "pair_hash", "prediction_hash", "loss", "order"):
        changed = copy.deepcopy(steps)
        if field == "pair_hash":
            next(iter(changed[0]["diagnostics"]["cells"].values()))[field] = "0" * 64
        elif field == "order":
            changed.reverse()
        else:
            changed[0][field] = 0. if field == "loss" else "0" * 64
        altered = dict(epoch, numerical_steps_hash=runner._numerical_steps_hash(changed))
        protocol.write(directory / "epoch_01.json", altered)
        changed_curve = [altered, *observed["curve"][1:]]
        protocol.write(directory / "COMPLETE.json", dict(result, curves_hash=protocol.digest(changed_curve)))
        with pytest.raises(ValueError, match="Diagnostic replay differs"):
            runner.complete_run(tmp_path, replay, verify_ram=False)


@pytest.mark.parametrize("final_role,status", [("matched", "TRIGGERED"), ("competitive", "NOT_TRIGGERED")])
def test_cross_gate_uses_final_role(tmp_path, final_role, status):
    datasets = ("movielens", "kuairand")
    gate = dict(final_method="C06", role="competitive" if final_role == "matched" else "matched",
                final_role=final_role, systematic_harm=dict.fromkeys(datasets, False))
    gates = {"CROSS_BACKBONE": {"both": gate}}
    scores = {}
    methods = [(ref, "matched", .70) for ref in ("C00", "C01", "C02", "C07")]
    methods.extend([("C06", "matched", .71), ("C06", "competitive", .69)])
    for dataset in datasets:
        for seed in protocol.FORMAL_SEEDS:
            for method, role, auc in methods:
                scores[dataset, method, role, seed, "fixed_ema"] = dict(
                    macro_auc=auc, **{f"{cell}_auc": auc for cell in reporting.CELLS})
    reporting._cross_gate(tmp_path, gates, scores, datasets)
    decided = gates["CROSS_BACKBONE"]["both"]
    assert decided["status"] == status
    assert decided["final_role"] == final_role
    for row in decided["complete_five_seed"].values():
        assert row["macro_auc"]["mean"] == pytest.approx(.01 if final_role == "matched" else -.01)

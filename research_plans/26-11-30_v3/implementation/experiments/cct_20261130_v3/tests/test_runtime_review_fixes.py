import copy
from dataclasses import replace
import subprocess

import pytest
import torch

from experiments.cct_20261130_v3 import diagnostics, protocol, runner, selection
from experiments.cct_20261130_v3.baselines import baseline_config, make_baseline
from experiments.cct_20261130_v3.objectives import _pointwise, make_training_parts
from experiments.cct_20261130_v3.tests.test_baselines import example
from experiments.cct_20261130_v3.tests.test_core import CTX, SmallModel, assert_tree, config, fixture


def _arm(method):
    _, matrix, _, _ = protocol.load_plan()
    return next(arm for arm in (*matrix["core"], *matrix["conditional"]) if arm["id"] == method)


def _spec(method, role, values=None, *, seed=2022, dataset="movielens", dose=None):
    plan, *_ = protocol.load_plan()
    arm = _arm(method)
    cfg = protocol.resolve_config(plan, arm, dataset, values)
    return protocol.RunSpec.make(arm, role, dataset, seed, cfg, "source",
                                dict(data_hash="data", schema_hash="schema"), "scope",
                                dose_reference=dose)


def test_alpha_zero_alias_has_formal_relationship_evidence():
    dev = _spec("C02", "dev", {"alpha_pair": 0.0})
    clean = _spec("C00", "matched")
    index = {}
    owner = selection._record(dev, index)
    formal = selection._record(clean, index)
    assert dev.run_id == clean.run_id
    assert formal["directory"] == owner["directory"]
    assert "evidence_id" not in formal

    results = {"selected": {"online": {"selected_epoch": 3}, "fixed_ema": {"selected_epoch": 40}}}
    curve = [{"relationships": {}} for _ in range(50)]
    cells = {str(cell): {"pair_hash": format(cell, "064x"), "margins": [float(cell)] * 2048}
             for cell in range(6)}
    for name, score in results["selected"].items():
        for epoch in protocol.RELATIONSHIP_EPOCHS | {score["selected_epoch"]}:
            curve[epoch - 1]["relationships"][name] = cells
    runner._verify_formal_evidence(clean, results, curve)
    for epoch, name in ((3, "online"), (40, "fixed_ema"), (10, "online"), (50, "fixed_ema")):
        missing = copy.deepcopy(curve)
        del missing[epoch - 1]["relationships"][name]
        with pytest.raises(ValueError, match=f"{name} E{epoch}"):
            runner._verify_formal_evidence(clean, results, missing)


def test_c02_noncanonical_formal_config_creates_one_content_bound_evidence_owner():
    index = {}
    dev = _spec("C02", "dev", {"alpha_pair": .05})
    shape = dict(K=32, M=256, beta_h=.97, rho_ridge=.1, projection_salt=1)
    dose = dict(shape, lambda_cct=.3)
    formal = _spec("C02", "matched", dict(shape, alpha_pair=.05), dose=dose)
    dev_job = selection._record(dev, index)
    evidence = selection._record(formal, index)
    assert formal.run_id == dev.run_id
    assert evidence["numeric_owner"] == dict(spec=dev.record(), directory=dev_job["directory"])
    assert evidence["directory"] != dev_job["directory"]
    assert selection._record(formal, index) == evidence
    assert protocol.execution_id(evidence) != formal.run_id
    changed = replace(formal, dose_reference=dict(dose, lambda_cct=.4))
    assert protocol.execution_id(selection._record(changed, index)) != protocol.execution_id(evidence)


@pytest.mark.parametrize("method,gamma", [("C02", 0.0), ("M06", 1.0)])
def test_matched_raw_dose_is_observed_without_changing_on(fixture, method, gamma, monkeypatch):
    monkeypatch.setattr(diagnostics, "parameter_registry", lambda model, features: dict(
        records=[dict(name=n, group="OTHER", start=0, stop=p.numel()) for n, p in model.named_parameters()],
        counts={"OTHER": sum(p.numel() for p in model.parameters())}))
    x, y, rows, bundle = fixture
    base = config(method, lambda_cct=0., gamma=gamma,
                  control="NONNEG_PAIR" if method == "M06" else "SIGNED")
    reference = dict(K=6, M=12, beta_h=.97, rho_ridge=.1, projection_salt=1, lambda_cct=.3)
    current = dict(base, **{key: val for key, val in reference.items() if key != "lambda_cct"}) if method == "C02" else base
    observed = dict(current, dose_reference=reference)
    original = SmallModel()
    replay = copy.deepcopy(original)
    ema, replay_ema = (copy.deepcopy(m).requires_grad_(False) for m in (original, replay))
    optimizer, adapter = make_training_parts(original, current, bundle)
    replay_optimizer, replay_adapter = make_training_parts(replay, observed, bundle)
    for step in (1, 2, 3):
        ctx = dict(CTX, global_step=step)
        before = replay_adapter.dose_adapter or replay_adapter
        old = before.history.read(0, reference["rho_ridge"])
        normal = adapter.step(original, optimizer, ema, x, y, rows, current, ctx)
        checked = replay_adapter.step(replay, replay_optimizer, replay_ema, x, y, rows, observed, ctx,
                                      diagnostics_level=2 if step == 3 else 0)
        assert_tree(normal["pred"], checked["pred"])
    assert_tree(original.state_dict(), replay.state_dict())
    assert_tree(optimizer.state_dict(), replay_optimizer.state_dict())
    assert_tree(ema.state_dict(), replay_ema.state_dict())
    l2 = checked["diagnostics"]["L2"]
    assert l2["on_matches_actual"]
    if method == "C02":
        assert l2["marginal_update_norm"] == 0
    else:
        assert l2["marginal_update_norm"] > 0
    evidence = l2["dose_reference"]
    assert evidence["config"] == reference
    assert evidence["old_cells"][0]["count"] == 2
    assert evidence["old_cells"][0]["slope"] == old.slope.tolist()
    assert l2["alternatives"]["SIGNED"]["raw_strength"] == .3
    assert l2["alternatives"]["SIGNED"]["raw_update_norm"] > 0


def test_relationship_probe_preserves_training_state(fixture):
    _, _, _, bundle = fixture
    model = SmallModel().train()
    model.tower[0].eval()
    state = copy.deepcopy(model.state_dict())
    modes = [part.training for part in model.modules()]
    rng = torch.get_rng_state()
    probe = runner._relationship(model, bundle, torch.device("cpu"))
    assert set(probe) == set(range(6))
    assert len(probe[0]["margins"]) == 2048
    assert_tree(state, model.state_dict())
    assert modes == [part.training for part in model.modules()]
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("name", ["HyperGate", "MMoE"])
def test_external_cct_and_pair_share_gaussian_evidence(name):
    schema, x, y = example()
    first = make_baseline(name, schema, baseline_config(name, "movielens")).train()
    second = copy.deepcopy(first)
    with torch.no_grad():
        next(second.parameters()).add_(.001)
    context = dict(CTX, global_step=11)
    trace_a = _pointwise(first, x.T, y, config("X02", gaussian=True), context, True)[4]
    trace_b = _pointwise(second, x.T, y, config("X06", gaussian=True), context, True)[4]
    assert trace_a == trace_b
    assert len(trace_a["hash"]) == len(trace_a["dropout_key_hash"]) == 64
    assert trace_a["dropout_key"] == f"CCT-DROPOUT-AUG-v1|{name}|movielens|2022|11|gaussian"
    assert trace_a["rows"] == 2


def test_scheduler_sources_are_pinned_raw_git_bytes():
    rows = protocol._scheduler_sources()
    assert set(rows) == set(protocol.SCHEDULER_SOURCES)
    for path, receipt in rows.items():
        data = subprocess.check_output(["git", "-C", str(protocol.ROOT), "show", f"{protocol.MAIN}:{path}"])
        assert receipt["sha256"] == protocol.file_digest(data) == protocol.file_digest((protocol.ROOT / path).read_bytes())


def test_direct_transfer_freeze_for_completed_original(tmp_path, monkeypatch):
    plan, *_ = protocol.load_plan()
    source = []
    slots = {}
    for dataset in plan["datasets"]:
        for seed in protocol.FORMAL_SEEDS:
            spec = _spec("C05", "matched", dict(alpha_pair=.05, lambda_cct=.3, beta_h=.97, rho_ridge=.1),
                         seed=seed, dataset=dataset)
            row = selection._record(spec, slots)
            source.append(row)
    selection.write(tmp_path / "CONDITIONAL_GATES.json", dict(gates={
        "CROSS_BACKBONE": {"both": {"status": "TRIGGERED", "final_method": "C05", "role": "matched"}}
    }))
    monkeypatch.setattr(selection, "execution_source", lambda *args: {"source_hash": "source"})
    monkeypatch.setattr(selection, "complete_run", lambda *args: dict(curves_hash="curve", selected={}))
    monkeypatch.setattr(selection, "_baseline_config", lambda *args: baseline_config(args[1], args[2]))
    freeze = selection._freeze_transfer(tmp_path, protocol.PLAN, plan, source)
    assert len(freeze["donors"]["movielens"]) == 5
    assert not (tmp_path / selection.REFINEMENT).exists()
    for method in ("X00", "X01", "X02", "X05"):
        cfg = selection._formal_config(tmp_path, plan, _arm(method), "movielens", {}, None, None, freeze)
        assert cfg["alpha_pair"] == (0 if method == "X00" else .05)
        assert cfg["lambda_cct"] == (.3 if method in ("X02", "X05") else 0)
        if method in ("X02", "X05"):
            assert (cfg["beta_h"], cfg["rho_ridge"]) == (.97, .1)


def _exercise_smoke_recovery(directory, phase):
    import numpy as np

    from experiments.cct_20261130_v3.state import Journal

    _, _, _, bundle = fixture.__wrapped__()
    bundle.train_x = np.tile(bundle.train_x, (16, 1))
    bundle.train_y = np.tile(bundle.train_y, (16, 1))
    bundle.train_row_ids = np.arange(len(bundle.train_y))
    bundle.identity = dict(train_domain_counts=[64, 64, 64])
    spec = _spec("C05", "matched", dict(alpha_pair=.05, lambda_cct=.2))
    cfg = config("C05", batch_size=12)
    runner.v3.setup(spec.seed, torch.device("cpu"))
    model = SmallModel()
    ema = copy.deepcopy(model).requires_grad_(False)
    optimizer, adapter = make_training_parts(model, cfg, bundle)
    loader = torch.Generator().manual_seed(spec.seed + 11000)
    runtime = model, optimizer, ema, adapter, loader
    journal = Journal(directory, spec.binding)
    with journal.writer():
        attempt = journal.new_attempt("cpu")
        return runner._trained_recovery(runtime, bundle, spec, cfg, torch.device("cpu"), journal,
                                        attempt, phase, lambda _: None, lambda: False)


def test_trained_recovery_smoke_crosses_writer_exit(tmp_path):
    from experiments.cct_20261130_v3.state import _unlink

    reference = _exercise_smoke_recovery(tmp_path / "reference", "reference")
    root = tmp_path / "restart"
    script = ("from experiments.cct_20261130_v3.tests.test_runtime_review_fixes "
              "import _exercise_smoke_recovery; import sys; _exercise_smoke_recovery(sys.argv[1], 'checkpoint')")
    subprocess.run([protocol.PYTHON, "-c", script, str(root)], check=True)
    checkpoint = protocol.read(root / "RECOVERY_CHECKPOINT.json")
    try:
        recovered = _exercise_smoke_recovery(root, "resume")
        assert recovered["exited_writer"] == checkpoint["writer"] != recovered["writer"]
        for key in ("trace", "state_hash", "selectors", "log_count"):
            assert recovered[key] == reference[key]
        assert recovered["log_count"] == 12
        assert set(recovered["selectors"]) == {"online", "fixed_ema"}
    finally:
        _unlink(checkpoint["checkpoint"]["name"])

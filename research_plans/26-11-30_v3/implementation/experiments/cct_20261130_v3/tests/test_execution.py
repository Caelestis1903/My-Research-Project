import json

import numpy as np
import pytest

from experiments.cct_20261130_v3 import reporting
from experiments.cct_20261130_v3.cli import _argv_parser
from experiments.cct_20261130_v3.evaluation import metrics, select_curve
from experiments.cct_20261130_v3.protocol import (COMPETITIVE_CANDIDATES, EXCLUDED_DEFENSIVE_ARMS, PLAN,
                                                  RunSpec, load_plan, resolve_config)
from experiments.cct_20261130_v3.selection import _candidate, _competitive_specs, _trials_advance
from experiments.cct_20261130_v3.supervisor import CCT_RESIDENCY_LIMIT, admission, supervise


def _score(auc, loss):
    out = dict(macro_auc=auc, macro_logloss=loss)
    for d in range(3):
        for t in range(2):
            name = f"d{d}t{t}"
            out[f"{name}_count"] = 2
            out[f"{name}_positive"] = 1
    return out


def test_independent_exact_selection_with_loss_coupling():
    curve = [
        dict(epoch=1, global_step=20, validation={"online": _score(.8, .8), "fixed_ema": _score(.6, .3)}),
        dict(epoch=2, global_step=40, validation={"online": _score(.8, .1), "fixed_ema": _score(.7, .5)}),
        dict(epoch=3, global_step=60, validation={"online": _score(.7, .1), "fixed_ema": _score(.7, .1)}),
    ]
    selected = select_curve(curve, ("online", "fixed_ema"), 3)
    assert selected["online"]["selected_epoch"] == 1
    assert selected["online"]["macro_logloss"] == .8
    assert selected["fixed_ema"]["selected_epoch"] == 2
    assert selected["fixed_ema"]["macro_logloss"] == .5
    with pytest.raises(ValueError, match="every registered"):
        select_curve(curve[:-1], ("online", "fixed_ema"), 3)


def test_vendor_logloss_floor_and_natural_six_cells():
    domains = np.repeat((0, 1, 2), 4)
    y = np.tile([[1, 0], [0, 1], [1, 0], [0, 1]], (3, 1))
    p = np.tile([[0., 1.], [0., 1.], [np.exp(-99), .25], [.75, 1.]], (3, 1))
    expected = -(y*np.maximum(np.log(np.maximum(p, np.exp(-100))), -100)
                 + (1-y)*np.log(np.maximum(1-p, np.exp(-100))))
    row = metrics(y, p, domains, [1, 5, 20])
    for d in range(3):
        for t in range(2):
            assert row[f"d{d}t{t}_logloss"] == pytest.approx(expected[domains == d, t].mean())
    assert row["macro_logloss"] == pytest.approx(expected.mean())
    assert row["train_weighted_logloss"] == pytest.approx(expected.mean())
    with pytest.raises(ValueError, match="both labels"):
        metrics(np.zeros_like(y), p, domains)
    with pytest.raises(ValueError, match="Malformed"):
        metrics(y, p + 1e-7, domains)


def test_physical_identity_and_unresolved_numeric_config():
    protocol, matrix, _, _ = load_plan()
    arms = {row["id"]: row for row in matrix["core"]}
    data = dict(data_hash="verified", schema_hash="schema")
    base = resolve_config(protocol, arms["C00"], "movielens")
    pair_zero = resolve_config(protocol, arms["C02"], "movielens", {"alpha_pair": 0.0})
    a = RunSpec.make(arms["C00"], "matched", "movielens", 2022, base, "src", data, "scope")
    b = RunSpec.make(arms["C02"], "dev", "movielens", 2022, pair_zero, "src", data, "scope")
    assert a.run_id == b.run_id
    assert a.slot_id != b.slot_id
    positive = resolve_config(protocol, arms["C02"], "movielens", {"alpha_pair": .05})
    history_off = resolve_config(protocol, arms["C05"], "movielens", {"alpha_pair": .05, "lambda_cct": 0.0})
    c = RunSpec.make(arms["C02"], "matched", "movielens", 2022, positive, "src", data, "scope")
    d = RunSpec.make(arms["C05"], "dev", "movielens", 2022, history_off, "src", data, "scope")
    assert c.run_id == d.run_id
    with pytest.raises(ValueError, match="Invalid numeric"):
        resolve_config(protocol, arms["C05"], "movielens", {"lambda_cct": "HPO_SELECTION"})
    with pytest.raises(ValueError, match="Unknown"):
        resolve_config(protocol, arms["C05"], "movielens", {"gradient_clip": .5})


def test_hpo_logical_slots_keep_shared_physical_trajectory():
    protocol, matrix, _, _ = load_plan(PLAN)
    arms = {row["id"]: row for row in matrix["core"]}
    config = resolve_config(protocol, arms["C05"], "movielens", {"alpha_pair": .05, "lambda_cct": .2})
    data = dict(data_hash="verified", schema_hash="schema")
    original = RunSpec.make(arms["C05"], "dev", "movielens", 2022, config, "src", data, "scope",
                            logical_family="original", candidate_id="candidate-a")
    competitive = RunSpec.make(dict(arms["C05"], stage=3), "dev", "movielens", 2022, config,
                               "src", data, "scope", logical_family="competitive:C05",
                               candidate_id="candidate-b")
    assert original.run_id == competitive.run_id
    assert original.slot_id != competitive.slot_id


def test_competitive_hpo_uses_registered_six_point_families():
    protocol, matrix, _, _ = load_plan(PLAN)
    rows = _competitive_specs(protocol, matrix)
    assert {row[0]["method_id"] for row in rows} == {"C05", "C06", "M03", "M04", "M06"}
    assert all(len(row[2]) == 6 for row in rows)


def test_registered_strength_search_and_ties():
    protocol, *_ = load_plan(PLAN)
    configured = {}
    for _ in range(10):
        batch, done = _trials_advance(protocol, ("lambda_cct", "beta_h", "rho_ridge"), configured, original=True)
        if done:
            break
        for item in batch:
            configured[item["config_id"]] = dict(item, mean=.7)
    assert 12 <= len(configured) <= 16
    assert done["any"]["values"]["lambda_cct"] == 0
    assert done["positive"]["values"] == dict(lambda_cct=.01, beta_h=.9, rho_ridge=1.0)
    settings = {"lambda_cct": .2}
    assert _candidate(settings) == _candidate(dict(settings))


def test_defensive_arms_and_shuffle_hpo_excluded():
    _, matrix, _, _ = load_plan(PLAN)
    assert {"H10", "H11", "H12", "H13", "H20", "P01", "P02", "P03", "P04", "P05", "S06", "S07"} <= EXCLUDED_DEFENSIVE_ARMS
    assert "M02" not in COMPETITIVE_CANDIDATES
    assert "M00" not in COMPETITIVE_CANDIDATES
    assert "M01" not in COMPETITIVE_CANDIDATES
    assert {"C05", "C06", "M03", "M04", "M06"} == COMPETITIVE_CANDIDATES
    comps = list(reporting._comparisons(matrix))
    assert all(m not in EXCLUDED_DEFENSIVE_ARMS and r not in EXCLUDED_DEFENSIVE_ARMS
               for m, _, r, _ in comps)


def test_card_admission_and_oom_capacity_fit():
    gpu = dict(index=0, uuid="A", used=80, total=100, watts=84, limit=100)
    measurement = dict(host=dict(used_fraction=.89), processes=[
        dict(pid=1, uuid="A", bytes=CCT_RESIDENCY_LIMIT - 1),
        dict(pid=2, uuid="A", bytes=CCT_RESIDENCY_LIMIT),
        dict(pid=3, uuid="B", bytes=CCT_RESIDENCY_LIMIT)])
    active = [dict(pid=1, uuid="A", allocated=True), dict(pid=3, uuid="B", allocated=True)]
    decision, tracked = admission(gpu, measurement, active)
    assert decision == "launch"
    assert tracked["cct_bytes"] == CCT_RESIDENCY_LIMIT - 1
    assert [r["pid"] for r in tracked["other_pids"]] == [2]
    assert admission(dict(gpu, watts=85), measurement, active)[0] is None
    assert admission(gpu, measurement, [dict(active[0], allocated=False)])[0] is None
    capacity = dict(oom=True, workloads={"x": dict(complete=True, cuda_usable=100, peak_process=21)})
    assert admission(gpu, measurement, active, capacity=capacity, workload="x")[0] is None
    capacity["workloads"]["x"]["peak_process"] = 20
    assert admission(gpu, measurement, active, capacity=capacity, workload="x")[0] == "launch"
    assert admission(dict(gpu, uuid="B"), measurement, active)[0] is None


def test_test_guard_fails_before_any_state_or_test_call(tmp_path, monkeypatch):
    from experiments.cct_20261130_v3 import data

    calls = []
    monkeypatch.setattr(data, "_read_test", lambda *args: calls.append(args))
    monkeypatch.setattr(reporting, "_fresh_selected", lambda *args: calls.append(args))
    with pytest.raises(FileNotFoundError, match="Validation freeze"):
        reporting.evaluate_test(tmp_path, tmp_path / "roster", tmp_path / "freeze",
                                tmp_path / "authorization", tmp_path)
    assert calls == []
    frozen = tmp_path / "freeze"
    roster = tmp_path / "roster"
    auth = tmp_path / "authorization"
    exact = dict(study_id=reporting.STUDY, test_status="FROZEN_PENDING_AUTHORIZATION", jobs=[{}])
    roster.write_text(json.dumps(exact))
    reporting._freeze(frozen, dict(status="VALIDATION_COMPLETE_TEST_PENDING_AUTHORIZATION",
                                   exact_test_roster_hash=reporting.digest(exact)))
    auth.write_text(json.dumps(dict(study_id=reporting.STUDY, freeze_hash="stale",
                                    authorization_id="auth-1", test_authorized=True)))
    with pytest.raises(ValueError, match="Explicit user authorization"):
        reporting.evaluate_test(tmp_path, roster, frozen, auth, tmp_path)
    assert calls == []


def test_only_seven_public_commands():
    assert set(_argv_parser()._subparsers._group_actions[0].choices) == {
        "audit", "check", "roster", "run", "select-hparams", "analyze", "evaluate-test"}


def test_run_advance_has_stage_cutoff_and_supervised_mode():
    args = _argv_parser().parse_args(["run", "--advance", "--through-stage", "3", "--supervised"])
    assert args.command == "run"
    assert args.advance is True
    assert args.through_stage == 3
    assert args.supervised is True


def test_supervisor_rejects_empty_job_list(tmp_path):
    with pytest.raises(ValueError, match="empty roster"):
        supervise(tmp_path, [], PLAN)


def test_registered_factorials_and_conditional_gate(tmp_path):
    _, matrix, _, _ = load_plan()
    dataset = "movielens"
    scores = {}
    levels = {"C00": .69, "C01": .70, "C02": .69, "C05": .70, "G01": .70, "G00": .713}
    for seed in reporting.FORMAL_SEEDS:
        for arm, auc in levels.items():
            for readout in ("online", "fixed_ema"):
                scores[dataset, arm, "matched", seed, readout] = _score(auc, .9 - auc)
    seeds, summary = reporting._factorials(matrix, scores, [dataset])
    assert {r["factorial_id"] for r in summary} == {"TOTAL_PACKAGE", "HISTORY_COMPONENT"}
    assert all(r["n"] == 5 for r in summary)
    gates = reporting._numerical_gates(tmp_path, scores, [dataset], seeds)["gates"]
    assert gates["AUG_PAIR_VIEW"][dataset]["status"] == "TRIGGERED"
    assert "H20" not in gates

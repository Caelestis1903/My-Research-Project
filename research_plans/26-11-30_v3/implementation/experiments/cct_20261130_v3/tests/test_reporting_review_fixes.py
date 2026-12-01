import csv
import json
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from experiments.cct_20261130_v3 import data, evaluation, mechanism_tables as tables, reporting, runner
from experiments.cct_20261130_v3.protocol import M3OE, PLAN, STUDY, digest, read, sha, write
from experiments.cct_20261130_v3.state import _unlink

H = "a" * 64


def _spec(method="C00", *, role="matched"):
    return dict(method_id=method, role=role, dataset="movielens", seed=2022, stage="S2",
                readouts=["online", "fixed_ema"], config=dict(backbone=M3OE, batch_size=12, alpha_pair=0.,
                    lambda_cct=0., gamma=0., history_group="CELL", aggregation="equal", gaussian=False, M=256),
                config_hash=H, scope_hash=H, source_hash=H, data_hash=H, selection="fixture",
                projection_identity={}, pair_identity={}, view_identity={}, dose_reference=None,
                run_id=digest(method), slot_id=digest([method, role]))


def _score(epoch, value=.6, model=H):
    cells = {f"d{d}t{t}_{k}": v for d in range(3) for t in range(2) for k, v in
             (("count", 4), ("positive", 2), ("auc", value), ("logloss", .65))}
    return dict(cells, model_hash=model, prediction_hash=H, selected_epoch=epoch,
                selected_global_step=epoch, macro_auc=value, macro_logloss=.65)


def _entry(root, method, epochs, initial, later):
    spec = _spec(method)
    directory = root / method
    directory.mkdir()
    job = dict(spec=spec, physical_spec=spec, directory=method)
    probes = {c: dict(pair_hash=digest(c), unique_pairs=12, unique_endpoints=4) for c in tables.SIX}
    early = np.resize(initial, 2048).tolist()
    late = np.resize(later, 2048).tolist()
    selected = {r: _score(e) for r, e in zip(spec["readouts"], epochs, strict=True)}
    identities = {r: dict(reporting._identity(job, r, score), slot_id=spec["slot_id"], scope_hash=H,
                          physical_slot_id=spec["slot_id"], evidence_id=spec["run_id"])
                  for r, score in selected.items()}
    curve = []
    for epoch in range(1, 51):
        step_path = f"step_{epoch}.jsonl"
        row = dict(context=dict(epoch=epoch, phase="train", dataset="movielens", seed=2022, global_step=epoch,
                                batch=1, last_batch=True), row_id_hash=H, rows=12, loss=.65, real_loss=.65,
                   counts={"optimizer_calls": 1}, diagnostics={})
        (directory / step_path).write_text(json.dumps(row) + "\n")
        relation = {r: {c: dict(p, margins=early if epoch in (5, 10) else late) for c, p in probes.items()}
                    for r in selected if epoch in (5, 10, 50, selected[r]["selected_epoch"])}
        curve.append(dict(epoch=epoch, phase="train", global_step=epoch, rows=12, order_hash=H, step_log=step_path,
                          relationships=relation, validation={r: _score(epoch) for r in selected},
                          resources={"steps": 1}))
    return (("movielens", method, "matched", 2022), dict(job=job, identities=identities,
            result=dict(selected=selected, curve=curve, resources=[], selected_prestep_l2=[])), probes)


def test_registered_mechanism_exports(tmp_path, monkeypatch):
    a, method, probes = _entry(tmp_path, "C05", (4, 39), [1, -1, 0, .0005], [-1, 1, 1, -.0005])
    b, ref, _ = _entry(tmp_path, "C02", (9, 32), [-1, 1, 1, .0005], [1, -1, 0, -.0005])
    entries = {a: method, b: ref}
    evidence = dict(train=[(4, 2)] * 6, validation=[(4, 2)] * 6, data_hash=H, probes=probes, train_rows=12)
    monkeypatch.setattr(tables, "_data_evidence", lambda *_: evidence)
    comparison = dict(dataset="movielens", role="matched", seed=2022, readout_method="fixed_ema",
                      readout_reference="fixed_ema", method_run_id=method["job"]["spec"]["run_id"],
                      reference_run_id=ref["job"]["spec"]["run_id"], selected_epoch_reference=32,
                      delta_macro_auc=.01, delta_macro_logloss=-.01, delta_d0t0_auc=-.0005,
                      comparison_id="C05:matched:fixed_ema-vs-C02:matched:fixed_ema")
    observed = tables.export_mechanisms(tmp_path, tmp_path, PLAN, entries, [comparison])
    body = {k: v for k, v in observed.items() if k != "evidence_hash"}
    assert digest(body) == observed["evidence_hash"]
    assert tables.export_mechanisms(tmp_path, tmp_path, PLAN, entries, [comparison]) == observed
    with (tmp_path / "analysis/mechanism_selected.csv").open() as handle:
        summaries = list(csv.DictReader(handle))
    common = next(row for row in summaries if row["window"] == "common_selected_prefix")
    assert (common["first_epoch"], common["last_epoch"], common["reference_selected_epoch"]) == ("1", "32", "32")
    assert common["delta_macro_auc"] == "0.01" and common["minimum_cell_delta_auc"] == "-0.0005"
    early = next(r for r in summaries if r["method_id"] == "C05" and r["readout"] == "online"
                 and r["window"] == "early_5")
    assert early["window_status"] == "NON_PROSPECTIVE"
    with (tmp_path / "analysis/relationship_selected.csv").open() as handle:
        rel = list(csv.DictReader(handle))
    own = next(r for r in rel if r["method_id"] == "C05" and r["readout"] == "fixed_ema"
               and r["origin_mode"] == "each_arm_origin" and r["window"] == "own_selected")
    share = next(r for r in rel if r["method_id"] == "C05" and r["readout"] == "fixed_ema"
                 and r["origin_mode"] == "shared_reference_origin" and r["window"] == "own_selected")
    assert (own["denominator"], own["correct_to_error"], own["robust_correct_to_error"]) == ("2048", "1024", "512")
    assert own["historical_correct_set_hash"] != share["historical_correct_set_hash"]
    assert share["origin_run_id"] == ref["job"]["spec"]["run_id"]
    no_window = next(r for r in rel if r["method_id"] == "C05" and r["readout"] == "online"
                     and r["window"] == "own_selected")
    assert no_window["window_status"] == "NOT_FORWARD_WINDOW" and no_window["correct_to_error"] == "NA"
    arrow = pq.read_table(tmp_path / "diagnostics/pair_effects.parquet")
    assert arrow.num_rows == observed["relationship_windows"] and arrow.num_rows > len(rel)
    assert arrow.schema.field("global_step").type.bit_width == 64
    for name in ("gradient_components", "history_organization", "adam_shadow"):
        assert "pre_state_hash" in pq.read_schema(tmp_path / f"diagnostics/{name}.parquet").names
    method["result"]["curve"][4]["relationships"]["online"]["0"]["pair_hash"] = "b" * 64
    with pytest.raises(ValueError, match="ordered audited Train pairs"):
        tables.export_mechanisms(tmp_path, tmp_path, PLAN, entries, [comparison])
    assert read(tmp_path / "MECHANISM_EVIDENCE.json") == observed


def test_mechanism_clock_cohort_and_lossless_r2():
    cfg = _spec()["config"]
    ctx = {"global_step": 1}
    cell = dict(n_pos=2, n_neg=2, n_cell=4, pair_count=256, pair_hash=H, old_clock=0,
                last_global_step=-1, history_group=0)
    event = dict(old_clock=0, new_clock=1, pre_model_step=0, read_step=1, write_step=1,
                 pre_update_moment_hash=H, support={"cells": [0], "pair_count": 256})
    d = dict(cells={"0": cell}, history_events={"0": event}, cell_weights={"0": 1.},
             effective_cells=[0], valid_natural_mass=.5)
    clocks, last = defaultdict(int), defaultdict(lambda: -1)
    tables._state_step(cfg, ctx, d, clocks, last, rows=4)
    assert clocks["0"] == last["0"] == 1
    with pytest.raises(ValueError, match="previous committed"):
        tables._state_step(cfg, {"global_step": 2}, d, clocks, last, rows=4)
    with pytest.raises(ValueError, match="audited six"):
        tables._cohort(_score(1), [(4, 1)] * 6)
    totals = {1: {"preq_count": (1, 4), "preq_sse_mean": (1, 10), "preq_sse_raw": (1, 5)},
              2: {"preq_count": (1, 2), "preq_sse_mean": (1, 1), "preq_sse_raw": (1, 2)}}
    assert tables._window_values(totals, 2)["preq_r2_vs_history_mean"] == 1 - 7 / 11


@pytest.fixture
def frozen_test(tmp_path, monkeypatch):
    spec = _spec()
    job = dict(spec=spec, physical_spec=spec, directory="run")
    journal = reporting.journal_for(tmp_path, job)
    weights = {"x": torch.tensor([2.])}
    with journal.writer():
        attempt = journal.new_attempt("cpu")
        compact = journal.commit_model(attempt, "online-selected", "online", 7, weights, 7)
    row = dict(job=job, readout="online", validation=_score(7, model=compact["identity"]["model_hash"]),
               compact=compact)
    exact = dict(study_id=STUDY, schema="cct-test-roster-v1", plan=str(PLAN), jobs=[row],
                 test_status="FROZEN_PENDING_AUTHORIZATION")
    candidate = dict(test_readouts=[dict(slot_id=spec["slot_id"], readout="online")])
    review = dict(verdict="PASS", blocking_issues=[], candidate_hash=digest(candidate),
                  formal_roster_hash=H, mechanism_evidence_hash=H)
    freeze_path, roster_path, auth_path = (tmp_path / n for n in ("freeze.json", "roster.json", "auth.json"))
    audit_path = tmp_path / "DATA_AUDIT.json"
    write(audit_path, dict(datasets={"movielens": {"train_domain_counts": [4, 4, 4], "data_hash": H}}))
    binding = reporting._freeze(freeze_path, dict(status="VALIDATION_COMPLETE_TEST_PENDING_AUTHORIZATION",
        candidate=candidate, validation_review=review, exact_test_roster_hash=digest(exact),
        formal_roster_hash=H, mechanism_evidence_hash=H, data_audit_hash=sha(audit_path),
        evaluation={"selection": "fixture"}))
    write(roster_path, exact)
    write(auth_path, dict(study_id=STUDY, freeze_hash=binding["freeze_hash"], test_authorized=True,
                         message_role="user", message_reference="synthetic authorization", authorized_at=2,
                         authorization_id="fixture"))
    monkeypatch.setattr(reporting, "_control_roots", lambda _: (tmp_path, tmp_path / "source"))
    monkeypatch.setattr(reporting, "execution_source", lambda *a, **kw: {"source_hash": H})
    calls = []
    monkeypatch.setattr(data, "_read_test", lambda *args: calls.append(args) or (None, [], [], None))
    model = SimpleNamespace(load_state_dict=lambda state: torch.testing.assert_close(state["x"], weights["x"]))
    monkeypatch.setattr(runner, "make_model", lambda *a: model)
    monkeypatch.setattr(evaluation, "evaluate", lambda *a, **kw: (row["validation"], None))
    try:
        yield tmp_path, roster_path, freeze_path, auth_path, calls, compact
    finally:
        _unlink(compact["name"])


def _stop(path, *, study=STUDY, role="user"):
    write(path / "USER_STOPPED", dict(study_id=study, status="USER_STOPPED", message_role=role,
                                     message_reference="synthetic stop", stopped_at=1))


@pytest.mark.parametrize("state", ["active", "paused", "both_latches", "other_study", "agent_stop", "stale_auth",
                                   "wrong_roster", "wrong_data", "missing_state"])
def test_test_loader_stays_closed(frozen_test, monkeypatch, state):
    temp, roster, freeze, auth, calls, compact = frozen_test
    if state == "paused":
        (temp / "PAUSE_TRAINING").touch()
    if state == "both_latches":
        _stop(temp)
        (temp / "PAUSE_TRAINING").touch()
    if state == "other_study":
        _stop(temp, study="other")
    if state == "agent_stop":
        _stop(temp, role="assistant")
    if state == "stale_auth":
        _stop(temp)
        write(auth, dict(read(auth), freeze_hash="previous"))
    if state == "wrong_roster":
        _stop(temp)
        write(roster, dict(read(roster), plan="other"))
    if state == "wrong_data":
        _stop(temp)
        write(temp / "DATA_AUDIT.json", {})
    if state == "missing_state":
        _stop(temp)
        _unlink(compact["name"])
        monkeypatch.setattr(reporting, "_reconstruct_selected", lambda *a: [])
    with pytest.raises(ValueError):
        reporting.evaluate_test(temp, roster, freeze, auth, temp)
    assert calls == []
    assert not (temp / "TEST_ACCESS_LOG.jsonl").exists()


def test_stopped_and_authorized_uses_fresh_ram_and_one_loader_spy(frozen_test):
    temp, roster, freeze, auth, calls, _ = frozen_test
    _stop(temp / "source")
    completed = reporting.evaluate_test(temp, roster, freeze, auth, temp)
    assert completed["status"] == "COMPLETE" and completed["readouts"] == 1
    assert calls == [("movielens", str(PLAN))]
    log = json.loads((temp / "TEST_ACCESS_LOG.jsonl").read_text())
    assert log["stop_hash"] == completed["stop_hash"] and log["freeze_hash"] == completed["freeze_hash"]
    assert reporting.evaluate_test(temp, roster, freeze, auth, temp) == completed
    assert len(calls) == 1


def test_shadow_exports_sampled_jvp_and_rejects_wrong_panel_or_positions():
    state = dict(steps={"x": 2}, update_norm=.2)
    hashes = {"model": H, "optimizer": H, "ema": H}
    panel = {"train": {"0": {"row_hash": H, "cells": {"0": {"n_pos": 2, "n_neg": 2, "pair_hash": H}}}}}
    sample = dict(positions=[1], hash=H, a=[.2], p=[.8], derivative=[.01])
    effect = dict(positions=[1], hash=H, actual_margin_change=[.02], jvp_training_graph=[.01])
    shadow = dict(status="COMPLETE", on_state_hashes=hashes, on_matches_actual=True, on=state, off=state,
                  panel=dict.fromkeys(("online_on", "online_off", "ema_on", "ema_off"), panel),
                  on_none_mask=[], off_none_mask=["x"], marginal_update_norm=.04, alternatives={},
                  source_to_receiver={"ALL": {"0": {"0": .02}}},
                  receiver={"0": {"sample": effect, "jvp_training_graph": {"mean": .01}}})
    records, cells = defaultdict(list), {"0": {"sample": sample, "pair_hash": H}}
    tables._shadow(records, {"pre_state_hash": H}, shadow, cells, panel, post_on=hashes)
    measured = next(r for r in records["pair_effects"] if r["record_type"] == "SAMPLED_ADAM_EFFECT")
    assert (measured["position"], measured["a"], measured["derivative"], measured["jvp_training_graph"]) == (
        1, .2, .01, .01)
    shadow["panel"]["ema_off"] = {}
    with pytest.raises(ValueError, match="registered Train or Validation"):
        tables._shadow(records, {"pre_state_hash": H}, shadow, cells, panel)
    shadow["panel"]["ema_off"] = panel
    effect["positions"] = [0]
    with pytest.raises(ValueError, match="sampled positions"):
        tables._shadow(records, {"pre_state_hash": H}, shadow, cells, panel)


def test_balanced_route_rebuilds_common_252_position_bank():
    from experiments.cct_20261130_v3.controls import pooled_positions
    from experiments.cct_20261130_v3.pairs import ordered_ids_hash

    context = dict(dataset="movielens", seed=2022, epoch=1, global_step=1)
    pairs = {c: SimpleNamespace(M=256) for c in range(6)}
    cells = {str(c): {"pair_count": 256} for c in pairs}
    results, events = {}, {}
    for mode in ("CELL", "GLOBAL", "DOMAIN", "TASK"):
        for target, sources in pooled_positions(mode, pairs, context).items():
            events[str(target)] = dict(support=dict(
                pair_count=252, source_positions={str(c): len(v) for c, v in sources.items()},
                position_hashes={str(c): ordered_ids_hash(v) for c, v in sources.items()}))
        results[mode] = tables._balanced(context, cells, events, mode)
    assert len(results["GLOBAL"]) == 6 and len({tuple(r.values()) for r in results.values()}) == 1
    events["0"]["support"]["pair_count"] = 251
    with pytest.raises(ValueError, match="receiver route"):
        tables._balanced(context, cells, events, "TASK")


def test_factorial_fixed_and_common_prefix_are_seed_paired():
    factor = dict(id="fixture", training_arms=["C00", "C01", "C05", "G00"], readouts=["online", "fixed_ema"])
    scores, epochs = {}, []
    for method in factor["training_arms"]:
        for readout in factor["readouts"]:
            selected = 3 if method == "G00" else 5
            key = ("movielens", method, "matched", 2022, readout)
            scores[key] = {"selected_epoch": selected}
            epochs.extend(dict(dataset=key[0], method_id=method, role=key[2], seed=key[3], readout=readout,
                               epoch=e, macro_auc=.6 + .001 * e if method == "G00" else .6, macro_logloss=.5)
                          for e in range(1, 51))
    rows, summaries = reporting._factorial_windows({"factorials": [factor]}, scores, epochs, ("movielens",))
    row = next(r for r in rows if r["window"] == "common_selected_prefix" and r["metric"] == "macro_auc"
               and r["interaction"] == "GC_online")
    assert (row["first_epoch"], row["last_epoch"]) == (1, 3) and row["value"] == pytest.approx(.002)
    assert all(r["n"] == 1 and r["status"] == "INCOMPLETE" for r in summaries)


def test_validation_freeze_needs_no_test_consent(tmp_path, monkeypatch):
    spec = dict(_spec("S01", role="sensitivity"), readouts=["online"])
    job = dict(spec=spec, physical_spec=spec, directory="run")
    score = _score(3)
    roster = dict(roster_hash=H, pending=[], jobs=[job])
    candidate = dict(test_readouts=[dict(slot_id=spec["slot_id"], readout="online")])
    evidence = {"evidence_hash": H, "checked_slots": [spec["slot_id"]]}
    selected = tmp_path / "SELECTED.csv"
    selected.write_text("frozen selected\n")
    write(tmp_path / "FINAL_CANDIDATE.json", candidate)
    write(tmp_path / "FINAL_REVIEW.json", dict(verdict="PASS", blocking_issues=[], candidate_hash=digest(candidate),
        formal_roster_hash=H, selected_table_hash=sha(selected), mechanism_evidence_hash=H))
    write(tmp_path / "DATA_AUDIT.json", {"synthetic": True})

    def complete(_artifacts, _job, *, verify_ram):
        assert verify_ram is False
        return dict(selected={"online": score},
                    compact={"online": {"identity": reporting._selected_identity("online", score)}})

    monkeypatch.setattr(reporting, "complete_run", complete)
    reporting._freeze_validation(tmp_path, tmp_path, roster, PLAN, evidence)
    assert read(tmp_path / "VALIDATION_FREEZE.json")["status"] == "VALIDATION_COMPLETE_TEST_PENDING_AUTHORIZATION"
    assert (tmp_path / "TEST_ACCESS_LOG.jsonl").stat().st_size == 0

import csv
import json
from pathlib import Path

import pytest

from common import tournament as routing
from common.config import BASELINES, CONTROL, NO_ROUTER, PRIMARY, SEEDS


def test_registered_matrix_and_carry_forward():
    matrix = routing.load_matrix()
    routing._load_routing()
    assert sum(row["import_shared"] for row in matrix["stage1"]) == 20
    assert sum(not row["import_shared"] for row in matrix["stage1"]) == 20
    assert len(matrix["stage2"]) == 30
    carry = [row for row in matrix["stage2"] if row["reuse_stage1"]]
    assert len(carry) == 10
    assert {row["dataset"] for row in carry} == {"movielens"}
    assert {row["arm"] for row in carry} == {PRIMARY, CONTROL}
    row = carry[0]
    path = routing._row_parent(row) / "attempt1"
    cfg = routing.resolve_config(
        dataset=row["dataset"], arm=row["arm"], stage=1, seed=row["seed"], device="cuda:0",
        epochs=50, batch_size=1024, lr=0.001, ema_rho=0.999, precision="fp32",
        disable_amp=True, disable_tf32=True, data_manifest=routing.DATA_MANIFEST, output=str(path),
    )
    cfg["config_id"] = routing._hash_json({
        key: value for key, value in cfg.items() if key not in routing._CONFIG_ID_EXCLUSIONS
    })
    cfg["trajectory_id"] = "original"
    run = routing.Run(cfg, (), path, 1)
    assert routing._carry(run, row).identity["trajectory_id"] == "original"
    cfg["config_id"] = "wrong"
    with pytest.raises(ValueError, match="changes the trajectory"):
        routing._carry(run, row)


def test_shared_copy_preserves_payload_and_rejects_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(routing, "SUITE_ROOT", tmp_path / "local")
    row = next(row for row in routing._matrix_rows(1) if row["arm"] == BASELINES[0])
    payloads = {"run_manifest.json": b'{"key":"producer"}\n'}
    run = routing.Run({"trajectory_id": "shared"}, (), tmp_path / "producer/attempt1", 1,
                      artifact_hashes={"run_manifest.json": "bound_digest"})
    imported = routing._copy_baseline(run, row, payloads)
    assert imported.import_source == run.path
    assert (imported.path / "run_manifest.json").read_bytes() == payloads["run_manifest.json"]
    assert routing._copy_baseline(run, row, payloads) == imported
    (imported.path / "run_manifest.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Local baseline copy differs"):
        routing._copy_baseline(run, row, payloads)


def _diagnostic_panel(arm, *, partial_cosine=False, bad_router=False, one_seed_only=False):
    cells = ("d0t0", "d1t0", "d1t1", "d2t0", "d2t1")
    panel = {}
    for seed in SEEDS:
        records = []
        for epoch in range(1, 51):
            online = {f"{cell}_member_cosine": 0.4 for cell in cells}
            online.update({f"member_{k}_macro_auc": 0.6 for k in range(3)})
            online.update({f"router_weight_{k}": 1 / 3 for k in range(3)})
            online["router_entropy"] = 1.000000003 if arm == NO_ROUTER else 0.9
            if epoch <= 5 and seed == SEEDS[0] and one_seed_only:
                online["d0t0_member_cosine"] = 1
            if epoch == 1 and seed == SEEDS[0] and partial_cosine:
                online["d0t0_member_cosine"] = None
                online["d0t0_member_cosine_reason"] = "zero_centered_logit_norm"
            if epoch <= 3 and bad_router:
                online["router_entropy"] = 1
            records.append({
                "diagnostics": {
                    "validation": {"online": online, "ema": online},
                    **{f"private_shared_norm_ratio_{k}": 1 for k in range(3)},
                    **{f"assignment_fraction_{k}": 1 / 3 for k in range(3)},
                },
                "train": {"clip_fraction": 0.0, "objectives": {}},
            })
        panel[seed] = routing.Run({"valid_cells": cells}, tuple(records), Path("/unused"), 1)
    return {("movielens", arm): panel}


def test_collapse_check_uses_only_five_seed_means():
    thresholds = routing._load_routing()["diagnostic_thresholds"]
    _, alerts, decision = routing._aggregate_diagnostics(1, _diagnostic_panel(PRIMARY, one_seed_only=True), thresholds)
    assert decision is True and alerts == []
    records, _, decision = routing._aggregate_diagnostics(1, _diagnostic_panel(PRIMARY, partial_cosine=True), thresholds)
    assert decision is None
    assert records[0]["collapse_checks"][0]["reasons"] == ["zero_centered_logit_norm"]
    _, alerts, decision = routing._aggregate_diagnostics(
        1, _diagnostic_panel(PRIMARY, partial_cosine=True, bad_router=True), thresholds,
    )
    assert decision is False
    assert any(alert["unexpected_collapse"] and alert["epoch"] == 3 for alert in alerts)


def test_uniform_router_entropy_is_expected():
    thresholds = routing._load_routing()["diagnostic_thresholds"]
    records, alerts, decision = routing._aggregate_diagnostics(2, _diagnostic_panel(NO_ROUTER), thresholds)
    assert decision is True
    assert alerts[0]["expected"] is True and alerts[0]["unexpected_collapse"] is False
    assert records[0]["epochs"][0]["validation_online_d0t1_member_cosine"] is None


def test_replay_writes_trajectory_alert_and_decision(tmp_path, monkeypatch):
    identity = {"split_protocol": routing.OFFICIAL, "trajectory_id": "uniform-trajectory"}
    epochs = ({
        "epoch": 3, "alerts": [{"code": "ROUTER_ENTROPY", "expected": True}],
        "unexpected_collapse": False,
    },)
    run = routing.Run(identity, epochs, tmp_path / "attempt1", 1,
                      artifact_hashes={"epoch_003.json": "digest"})
    panels = {("movielens", NO_ROUTER): {SEEDS[0]: run}}
    receipt = {"stage": 2, "status": "CONFIRMED", "execution_status": "COMPLETE"}
    monkeypatch.setattr(routing, "load_matrix", lambda: {})
    monkeypatch.setattr(routing, "_load_routing", lambda: {})
    monkeypatch.setattr(routing, "REPORT_ROOT", tmp_path)
    monkeypatch.setattr(routing, "_TOURNAMENT_ROOT", tmp_path)
    monkeypatch.setattr(routing, "replay", lambda stage, *_: (receipt, [], routing._alerts(stage, panels)))

    assert routing.main(["--stage", "2"]) == 0
    with (tmp_path / "diagnostic_alerts.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows == [{
        "stage": "2", "dataset": "movielens", "arm": NO_ROUTER, "seed": str(SEEDS[0]),
        "split_protocol": routing.OFFICIAL, "trajectory_id": "uniform-trajectory", "reused_stage1": "False",
        "scope": "trajectory", "epoch": "3", "code": "ROUTER_ENTROPY",
        "expected": "True", "unexpected_collapse": "False", "details": "",
    }]
    for name in ("stage_2_confirmation_summary.json", "final_decision.json"):
        assert json.loads((tmp_path / name).read_text()) == receipt


def test_stage_thresholds_have_different_cell_inequalities():
    config = routing._load_routing()
    comparison = {"selected_online_mean_deltas": {"macro_auc": 0.003, "d0t0_auc": -0.001}, "cells": ["d0t0"]}
    assert routing._stage1_checks(comparison, comparison, config["stage1_gates"])["matched_control_cells"] is False
    assert routing._stage2_checks(comparison, comparison, comparison, config["stage2_gates"])["published_cells"] is True


def test_preflight_does_not_wait_for_shared_runs(monkeypatch):
    matrix = routing.load_matrix()

    def receipt(dataset, arm, mode):
        return {"dataset": dataset, "arm": arm, "mode": mode, "estimated_50_epoch_seconds": 12}

    monkeypatch.setattr(routing, "_preflight_record", receipt)
    monkeypatch.setattr(routing, "_producer_sources", lambda: {"file": "digest"})
    monkeypatch.setattr(routing, "_PRODUCER_ROOT", Path("/no_shared_runs_yet"))
    result = routing.preflight(matrix, routing._load_routing())
    assert result["status"] == "READY"
    assert result["run_counts"]["stage1_shared_baseline"] == 20
    assert result["queue_estimate"]["stage2_new_gpu_seconds"] == 240

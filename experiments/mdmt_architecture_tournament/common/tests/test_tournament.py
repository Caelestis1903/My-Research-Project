import csv
import hashlib
import json
from pathlib import Path

import pytest

from common import tournament as routing
from common.config import BASELINES, CONTROL, NO_BRIDGE, PRIMARY, SEEDS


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


def test_pinned_baseline_binds_original_and_exact_bytes(tmp_path, monkeypatch):
    row = next(row for row in routing._matrix_rows(1) if row["arm"] == BASELINES[0])
    monkeypatch.setattr(routing, "_IMPORT_ROOT", tmp_path / "pinned")
    pinned = routing._row_parent(row, routing._IMPORT_ROOT) / "attempt2"
    pinned.mkdir(parents=True)
    producer = tmp_path / "producer/attempt2"
    payloads = {"run_manifest.json": b'{"key":"producer"}\n'}
    hashes = {key: hashlib.sha256(value).hexdigest() for key, value in payloads.items()}
    run = routing.Run({"trajectory_id": "shared"}, (), producer, 1, artifact_hashes=hashes)
    binding = dict(source_path=str(producer), trajectory_id="shared", artifact_hashes=hashes)
    assert routing._IMPORT_COMMIT.startswith("f16c200bd")
    monkeypatch.setattr(routing, "_import_bindings", lambda: (pinned / "_IMPORT.json",))
    encoded = json.dumps(binding).encode()
    monkeypatch.setattr(routing, "_tracked", lambda *args: encoded)
    monkeypatch.setattr(routing, "_audit_attempt",
                        lambda path, actual: (run, payloads) if (path, actual) == (producer, row) else None)
    (pinned / "run_manifest.json").write_bytes(payloads["run_manifest.json"])
    imported = routing.audit_row(row)
    assert imported.path == pinned and imported.import_source == producer
    assert imported.import_binding_sha256 == hashlib.sha256(encoded).hexdigest()
    (pinned / "run_manifest.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Pinned baseline bytes differ"):
        routing.audit_row(row)


def _diagnostic_panel(arm, *, grad_streak=0, one_seed_only=False, missing=False, coupled_norm=1):
    cells = ("d0t0", "d1t0", "d1t1", "d2t0", "d2t1")
    panel = {}
    for seed in SEEDS:
        records = []
        for epoch in range(1, 51):
            train = {key: 1 for key in routing._TRAIN_DIAGNOSTICS}
            train["calibration_backbone_grad_norm"] = coupled_norm if arm == CONTROL else 0
            train.update({f"{cell}_{suffix}": 1 for cell in cells for suffix in routing._CELL_SUFFIXES})
            train["d0t0_margin_mean"] = -0.5 if epoch > 5 else 0.0
            if epoch <= grad_streak and (not one_seed_only or seed == SEEDS[0]):
                train["d0t0_pair_grad_norm_mean"] = 0
            if missing and epoch == 10 and seed == SEEDS[0]:
                del train["d0t0_coverage_y1"]
            records.append({"diagnostics": {"training": train}, "train": {"objectives": {}}})
        panel[seed] = routing.Run({"valid_cells": cells}, tuple(records), Path("/unused"), 1)
    return {("movielens", arm): panel}


def test_collapse_check_uses_only_five_seed_means_and_consecutive_epochs():
    thresholds = routing._load_routing()["diagnostic_thresholds"]
    for panel in (_diagnostic_panel(PRIMARY, grad_streak=3, one_seed_only=True),
                  _diagnostic_panel(PRIMARY, grad_streak=2)):
        records, alerts, decision = routing._aggregate_diagnostics(1, panel, thresholds)
        assert decision is True and alerts == []
        assert records[0]["epochs"][0]["training_d0t1_coverage_y0"] is None
    records, alerts, decision = routing._aggregate_diagnostics(
        1, _diagnostic_panel(PRIMARY, grad_streak=3), thresholds,
    )
    assert decision is False and len(alerts) == 1
    assert alerts[0]["unexpected_collapse"] and alerts[0]["epoch"] == 3
    _, alerts, decision = routing._aggregate_diagnostics(1, _diagnostic_panel(CONTROL, coupled_norm=0), thresholds)
    assert decision is False and alerts[0]["code"] == "training_calibration_backbone_grad_norm"


def test_missing_diagnostic_leaves_gate_incomplete_even_when_another_collapses():
    thresholds = routing._load_routing()["diagnostic_thresholds"]
    records, alerts, decision = routing._aggregate_diagnostics(
        1, _diagnostic_panel(NO_BRIDGE, missing=True, grad_streak=3), thresholds,
    )
    assert decision is None
    assert any(check["missing_epochs"] == [10] for check in records[0]["collapse_checks"])
    assert any(alert["unexpected_collapse"] and alert["epoch"] == 3 for alert in alerts)


def test_diagnostic_audit_counts_calibration_tail_and_pair_fallback():
    stats = dict.fromkeys(routing._TRAIN_DIAGNOSTICS, 1)
    stats.update(calibration_rows=129, calibration_labels=258, sampled_rows=32, max_added_rows_per_step=32)
    stats.update({f"{cell}_{suffix}": None for cell in routing._CELLS for suffix in routing._CELL_SUFFIXES})
    cell = dict(anchors_y0=2, anchors_y1=1, fallback_steps=1, sampled_y0=16, sampled_y1=16,
                unique_y0=2, unique_y1=1, coverage_y0=1, coverage_y1=1, pairs=304,
                margin_mean=-0.25, pair_grad_norm_mean=0.2, pair_grad_entries=35, pair_grad_finite_fraction=1)
    stats.update({f"d0t0_{key}": value for key, value in cell.items()})
    record = {"train": dict(updates=2, tail_rows=1, ranking_forwards=2, calibration_forwards=2,
                            objective_step_count=2, objective_calibration_label_count=258, valid_labels=3,
                            objective_reduction="optimizer_step_mean_with_calibration_eligible_label_mean"),
              "diagnostics": {"training": stats}}
    manifest = {"dataset": "kuairand", "scheme_3_fit": {"class_counts": {"d0t0": [2, 1]}}, "bridge_scales": [1, 1, 1]}
    routing._audit_scheme_training(record, manifest)
    stats["calibration_rows"] = 256
    with pytest.raises(ValueError, match="calibration denominators"):
        routing._audit_scheme_training(record, manifest)


def test_replay_writes_trajectory_alert_and_decision(tmp_path, monkeypatch):
    identity = {"split_protocol": routing.OFFICIAL, "trajectory_id": "bridge-trajectory"}
    epochs = ({
        "epoch": 3, "alerts": [{"code": "FREQUENT_CLIP", "expected": True}],
        "unexpected_collapse": False,
    },)
    run = routing.Run(identity, epochs, tmp_path / "attempt1", 1,
                      artifact_hashes={"epoch_003.json": "digest"})
    panels = {("movielens", NO_BRIDGE): {SEEDS[0]: run}}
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
        "stage": "2", "dataset": "movielens", "arm": NO_BRIDGE, "seed": str(SEEDS[0]),
        "split_protocol": routing.OFFICIAL, "trajectory_id": "bridge-trajectory", "reused_stage1": "False",
        "scope": "trajectory", "epoch": "3", "code": "FREQUENT_CLIP",
        "expected": "True", "unexpected_collapse": "False", "details": "",
    }]
    for name in ("stage_2_confirmation_summary.json", "final_decision.json"):
        assert json.loads((tmp_path / name).read_text()) == receipt


def test_stage_thresholds_have_different_cell_inequalities():
    config = routing._load_routing()
    comparison = {"selected_online_mean_deltas": {"macro_auc": 0.003, "d0t0_auc": -0.001}, "cells": ["d0t0"]}
    assert routing._stage1_checks(comparison, comparison, config["stage1_gates"])["matched_control_cells"] is False
    assert routing._stage2_checks(comparison, comparison, comparison, config["stage2_gates"])["published_cells"] is True


def test_five_seed_stage_replay_exports_raw_and_respects_unavailable_published_ml(monkeypatch):
    config = routing._load_routing()
    panels = {}
    supports = {"d0t0": {"rows": 10}, "d1t0": {"rows": 20}}
    monkeypatch.setattr(routing, "_smallest_kr_cells", lambda _protocol: {"d0t0": 10, "d1t0": 20})
    monkeypatch.setattr(routing, "_summarize_runs", lambda _panels: [])

    def panel(dataset, arm, auc, raw=None):
        runs = {}
        for seed in SEEDS:
            identity = dict.fromkeys((*routing._PAIR_KEYS, "source_id", "init_seed", "dropout_seed"))
            identity.update(dataset=dataset, split_protocol=routing.OFFICIAL, arm=arm, seed=seed,
                            valid_cells=list(supports), supports={"fit": supports, "evaluation": supports})
            metrics = dict.fromkeys(routing._METRICS, auc)
            diagnostic = _diagnostic_panel(arm)["movielens", arm][seed].epochs if arm in routing._ARMS else ()
            raw_per_view = dict.fromkeys(routing._RAW_METRICS, raw)
            records = tuple(dict(
                epoch=epoch, epoch_row_order_hash=f"{seed}-{epoch}", online=metrics, ema=metrics,
                diagnostics={"training": diagnostic[epoch - 1]["diagnostics"]["training"],
                             "validation": {"online": raw_per_view, "ema": raw_per_view}} if diagnostic else {},
                train={"objectives": {}},
            ) for epoch in range(1, 51))
            runs[seed] = routing.Run(identity, records, Path("/unused"), 1)
        panels[dataset, arm] = runs

    for dataset in config["datasets"]:
        panel(dataset, PRIMARY, 0.603, 0.608)
        panel(dataset, CONTROL, 0.6015, 0.605)
        panel(dataset, NO_BRIDGE, 0.602, 0.606)
        panel(dataset, BASELINES[0], 0.6025)
        panel(dataset, BASELINES[1], 0.6025)
    receipt, pairs, _ = routing._receipt(1, config, panels, [])
    assert receipt["status"] == "ADVANCE"
    kr = receipt["datasets"]["kuairand"]
    assert kr["comparisons"]["same_protocol_baseline"]["right_arm"] == min(BASELINES)
    assert kr["smallest_kr_fitting_cells"][0]["selected_online_primary_minus_same_protocol_auc"] == 0.0005
    assert any(row["metric"] == "raw_macro_auc" and row["mean_delta"] == 0.003 for row in pairs)
    assert any(row["metric"] == "calibrated_minus_raw_macro_auc" for row in pairs)

    for arm in config["baseline_ids"]["stage2_published"]["kuairand"]:
        panel("kuairand", arm, 0.599)
    receipt, pairs, _ = routing._receipt(2, config, panels, [])
    assert receipt["execution_status"] == "COMPLETE" and receipt["qualification"] == "INCOMPLETE"
    assert receipt["datasets"]["movielens"]["comparisons"]["published_baseline"]["reason"] == (
        "NO_VERIFIED_COMPATIBLE_PUBLISHED_PANEL"
    )
    assert any(row["comparison"] == "no_shared_gradient_bridge" and row["metric"] == "raw_traffic_auc"
               for row in pairs)


def test_preflight_requires_pinned_baselines_and_resource_fit(monkeypatch):
    matrix = routing.load_matrix()

    def receipt(dataset, arm, mode):
        return {"dataset": dataset, "arm": arm, "mode": mode, "estimated_50_epoch_seconds": 12,
                "full_process_peak_mib": routing.SESSION_MIB, "path": "/benchmark"}

    def baseline(row):
        assert row["import_shared"]
        return routing.Run({"trajectory_id": "original", "source_id": "source"}, (),
                           Path("/pinned"), 1, import_source=Path("/producer"))

    monkeypatch.setattr(routing, "_preflight_record", receipt)
    monkeypatch.setattr(routing, "audit_row", baseline)
    monkeypatch.setattr(routing, "_audit_cpu_preflight", lambda _: {"status": "PASS"})
    result = routing.preflight(matrix, routing._load_routing())
    assert result["status"] == "READY"
    assert result["run_counts"]["stage1_shared_baseline"] == len(result["shared_baselines"]) == 20
    assert result["queue_estimate"]["stage2_new_gpu_seconds"] == 240

    def unavailable(_row):
        raise ValueError("pinned import unavailable")

    monkeypatch.setattr(routing, "audit_row", unavailable)
    monkeypatch.setattr(routing, "_preflight_record",
                        lambda *args: dict(receipt(*args), full_process_peak_mib=routing.SESSION_MIB + 1))
    blocked = routing.preflight(matrix, routing._load_routing())
    assert blocked["status"] == "BLOCKED_PREFLIGHT"
    assert len(blocked["issues"]) == 28

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from common import atomic_io, config, dispatch, tournament
from common.config import BASELINES, PRIMARY, SEEDS
from common.worker import _diagnostics, _finish, _hash_json


def _scores(cells, macro, first_cell=None):
    values = {key: macro if key.endswith("_auc") else 0.5 for key in tournament._METRICS}
    for cell in set(tournament._CELLS) - set(cells):
        values[f"{cell}_auc"] = values[f"{cell}_logloss"] = None
    if first_cell is not None:
        values[f"{cells[0]}_auc"] = first_cell
    return values


def _identity(row):
    dataset = row["dataset"]
    supports = {cell: {"rows": 2, "positives": 1} for cell in tournament._CELLS
                if dataset != "movielens" or cell != "d0t1"}
    return {
        **row, "valid_cells": list(supports), "supports": {"fit": supports, "evaluation": supports},
        "data_hash": config.DATA_HASHES[dataset], "fit_row_id_hash": "fit", "eval_row_id_hash": "eval",
        "epochs": 50, "batch_size": 1024, "test_access_count": 0,
        "metric_protocol": config.METRIC_PROTOCOL, "selection_view": "online",
        "initial_state_hash": "common-seed", "source_id": "source", "config_id": "config",
        "trajectory_id": f"{dataset}-{row['split_protocol']}-{row['arm']}-{row['seed']}",
    }


def _run(row, auc, *, first_cell=None, collapse=False):
    identity = _identity(row)
    online = _scores(identity["valid_cells"], auc, first_cell)
    records = tuple({
        "epoch": e, "epoch_row_order_hash": f"order{e}", "online": online, "ema": online,
        "alerts": [{"code": "GATE_SD", "expected": False}] if collapse and e == 3 else [],
        "unexpected_collapse": collapse and e == 3,
    } for e in range(1, 51))
    return tournament.Run(identity, records, Path("/record"), 1, row["reuse_stage1"])


def _screening_run(row, **kwargs):
    values = dict(zip(SEEDS, [0.698, 0.699, 0.703, 0.704, 0.706], strict=True))
    auc = values[row["seed"]] if row["arm"] == PRIMARY else 0.7
    return _run(row, auc, **kwargs)


def test_matrix_and_stage1_decision_use_all_seeds(monkeypatch):
    matrix = tournament.load_matrix()
    assert len(matrix["stage1"]) == 40
    assert len(matrix["stage2"]) == 30
    assert sum(row["reuse_stage1"] for row in matrix["stage2"]) == 10
    monkeypatch.setattr(tournament, "audit_row", _screening_run)

    receipt, pairs, _ = tournament.replay(1, matrix, tournament._load_routing())
    assert receipt["status"] == "ADVANCE"
    assert receipt["datasets"]["movielens"]["comparisons"]["same_protocol_baseline"]["right_arm"] == min(BASELINES)
    comparison = next(row for row in pairs if row["dataset"] == "movielens" and row["comparison"] == "matched_control"
                      and row["metric"] == "macro_auc" and row["view"] == "online" and row["endpoint"] == "selected")
    assert comparison["wins"] == 3
    assert comparison["mean_delta"] == 0.002
    assert comparison["valid_cell_count"] == 5
    assert all(row["metric"] != "d0t1_auc" for row in pairs if row["dataset"] == "movielens")


def test_stage1_incomplete_seed_and_collapse(monkeypatch):
    def incomplete(row):
        if row["dataset"] == "movielens" and row["arm"] == BASELINES[1] and row["seed"] == 2026:
            raise ValueError("missing receipt")
        return _screening_run(row)

    inputs = (1, tournament.load_matrix(), tournament._load_routing())
    monkeypatch.setattr(tournament, "audit_row", incomplete)
    receipt, _, _ = tournament.replay(*inputs)
    assert receipt["status"] == "INCOMPLETE"
    assert receipt["issues"][0]["seed"] == 2026

    monkeypatch.setattr(tournament, "audit_row", lambda row: _screening_run(
        row, collapse=row["arm"] == PRIMARY and row["seed"] == 2026,
    ))
    receipt, _, alerts = tournament.replay(*inputs)
    assert receipt["status"] == "STOP"
    assert len(alerts) == 2


def test_stage1_cell_boundary_is_strict(monkeypatch):
    monkeypatch.setattr(tournament, "audit_row", lambda row: _screening_run(
        row, first_cell=0.699 if row["arm"] == PRIMARY else None,
    ))
    receipt, _, _ = tournament.replay(1, tournament.load_matrix(), tournament._load_routing())
    assert receipt["status"] == "STOP"
    assert receipt["datasets"]["kuairand"]["checks"]["matched_control_cells"] is False


def test_stage2_dispatch_requires_matching_current_stage1_advance(monkeypatch, tmp_path):
    monkeypatch.setattr(dispatch, "REPORT_ROOT", tmp_path)
    monkeypatch.setattr(tournament, "audit_row", lambda row: _screening_run(row))
    matrix, routing = tournament.load_matrix(), tournament._load_routing()
    receipt, _, _ = tournament.replay(1, matrix, routing)
    route = tmp_path / "stage_1_screening_summary.json"
    dispatch.write_json(route, receipt)
    sup = dispatch.Supervisor(tmp_path, -1)
    assert [len(items) for items in dispatch.formal_roster(sup, 2, None)] == [0, 30, 40]

    receipt["runs"][0]["trajectory_id"] = "stale"
    dispatch.write_json(route, receipt)
    with pytest.raises(RuntimeError, match="differs from the current replay"):
        dispatch.formal_roster(sup, 2, None)

    receipt, _, _ = tournament.replay(1, matrix, routing)
    dispatch.write_json(route, receipt)
    monkeypatch.setattr(tournament, "audit_row", lambda row: _screening_run(
        row, collapse=row["stage"] == 1 and row["arm"] == PRIMARY and row["seed"] == 2026,
    ))
    collapsed, _, _ = tournament.replay(1, matrix, routing)
    assert collapsed["runs"] == receipt["runs"]
    with pytest.raises(RuntimeError, match="Replay returned STOP"):
        dispatch.formal_roster(sup, 2, None)

    monkeypatch.setattr(tournament, "audit_row", lambda row: _screening_run(row))
    routing["stage1_gates"]["both_datasets_mean_delta_vs_matched_control_min"] = 0.003
    monkeypatch.setattr(tournament, "_load_routing", lambda: routing)
    with pytest.raises(RuntimeError, match="Replay returned STOP"):
        dispatch.formal_roster(sup, 2, None)


def test_stage2_formal_panel_completes_with_ml_published_unavailable(monkeypatch):
    def audited(row):
        if row["stage"] == 1:
            return _screening_run(row)
        if row["reuse_stage1"]:
            return replace(_screening_run({**row, "stage": 1}), reused_stage1=True)
        return _run(row, 0.705 if row["arm"] == PRIMARY else 0.7)

    def archive(arm):
        runs = {
            seed: _run(dict(dataset="kuairand", arm=arm, seed=seed, stage=2,
                            split_protocol="official", reuse_stage1=False), 0.7)
            for seed in SEEDS
        }
        return {
            "records": {seed: run.epochs for seed, run in runs.items()},
            "provenance": {seed: {**run.identity, "archive_root": "/locked"} for seed, run in runs.items()},
            "available": True, "baseline_id": arm,
        }

    monkeypatch.setattr(tournament, "audit_row", audited)
    monkeypatch.setattr(tournament.baseline_reuse, "load_locked", archive)
    receipt, pairs, _ = tournament.replay(2, tournament.load_matrix(), tournament._load_routing())
    assert receipt["execution_status"] == "COMPLETE"
    assert receipt["qualification"] == "INCOMPLETE"
    assert receipt["datasets"]["kuairand"]["checks"]["published_macro"] is True
    assert receipt["datasets"]["movielens"]["checks"]["published_macro"] is None
    assert sum(run["reused_stage1"] for run in receipt["runs"]) == 20
    assert {row["endpoint"] for row in pairs if row["comparison"] == "no_condition_stream"} == {
        "selected", "e10", "e50",
    }


def test_physical_success_receipt_and_exact_online_replay(monkeypatch, tmp_path):
    suite_root = tmp_path / "suite"
    monkeypatch.setattr(config, "SUITE_ROOT", suite_root)
    monkeypatch.setattr(tournament, "SUITE_ROOT", suite_root)
    monkeypatch.setattr(atomic_io, "SUITE_ROOT", suite_root)
    row = next(row for row in tournament._matrix_rows(1)
               if row["dataset"] == "movielens" and row["arm"] == PRIMARY)
    path = tournament._row_parent(row) / "attempt1"
    path.mkdir(parents=True)
    cfg = config.resolve_config(
        dataset=row["dataset"], arm=row["arm"], stage=row["stage"], seed=row["seed"],
        device="cuda:0", epochs=50, batch_size=1024, lr=1e-3, ema_rho=0.999, precision="fp32",
        disable_amp=True, disable_tf32=True, data_manifest=config.DATA_MANIFEST, output=path,
    )
    basic = _identity(row)
    fit = SimpleNamespace(row_ids=np.arange(6), indices=np.arange(6), row_id_hash="fit",
                          supports=basic["supports"]["fit"])
    evaluation = SimpleNamespace(indices=np.arange(6), row_id_hash="eval", supports=basic["supports"]["evaluation"])
    bundle = SimpleNamespace(fit=fit, evaluation=evaluation, data_hash=basic["data_hash"],
                             dataset_spec={"dataset": "movielens"}, file_hashes={"features.json": "hash"})
    monkeypatch.setattr(tournament, "_bundle", lambda *_: bundle)
    monkeypatch.setattr(tournament, "_order_hashes", tournament._order_hashes.__wrapped__)
    sources = {"worker.py": "pinned"}
    monkeypatch.setattr(tournament, "_current_sources", lambda _: sources)

    data = {key: basic[key] for key in (*tournament._DATA_KEYS, "test_access_count")}
    data.update(fit_rows=6, eval_rows=6)
    physical = {
        "source_id": _hash_json(sources),
        "config_id": _hash_json({key: value for key, value in cfg.items() if key not in tournament._CONFIG_ID_EXCLUSIONS}),
        "initial_state_hash": "0" * 64,
    }
    manifest = {
        **cfg, **data, **physical,
        "source_hashes": sources, "trajectory_id": _hash_json({**data, **physical}),
        "metric_protocol": config.METRIC_PROTOCOL, "selection_view": "online",
        "provenance_lock": bundle.file_hashes, "feature_schema": bundle.dataset_spec,
    }
    atomic_io.write_json(path / "run_manifest.json", manifest)
    sums = dict(g_cross_sq=1, c_cross_sq=1, g_linear_sq=1, c_linear_sq=1,
                g_l2_sum=12, c_l2_sum=12, stream_rows=6, affine_abs_sum=1,
                affine_elements=10, gate_sd_weighted_sum=1, gate_sd_weight=5,
                gate_entropy_sum=9.8, gate_entropy_count=10)
    streak, records = {}, []
    for epoch, order in enumerate(tournament._order_hashes("movielens", "official", 2022), 1):
        diagnostics, flags, collapse = _diagnostics(sums, epoch, PRIMARY, 0.0, streak)
        online_auc = 0.70000000000001 if epoch in (2, 4) else 0.7
        record = dict(
            epoch=epoch, epoch_row_order_hash=order,
            online=_scores(basic["valid_cells"], online_auc),
            ema=_scores(basic["valid_cells"], 0.75 if epoch == 3 else 0.68),
            train=dict(rows=6, valid_labels=10, tail_rows=6, updates=1, forwards=1, backwards=1, ema_updates=1,
                       clipped_updates=0, clip_fraction=0.0, objectives=dict(loss=1, main=0.5, aux=0.5),
                       grad_norm_pre_mean=1, grad_norm_post_mean=1),
            timing=dict(eval_rows=12, train_seconds=1, eval_seconds=1, metric_seconds=1, wall_seconds=4),
            memory=dict(peak_cuda_allocated_bytes=1, peak_cuda_reserved_bytes=2,
                        current_cuda_reserved_bytes=2, nvml_process_bytes=3),
            diagnostics=diagnostics, alerts=flags, unexpected_collapse=collapse,
        )
        atomic_io.write_json(path / f"epoch_{epoch:03d}.json", record)
        records.append(record)
    _finish(path, records, manifest, lambda: None)
    run = tournament.audit_row(row)
    assert run.selected_epoch == 2
    assert run.endpoint("selected")["ema"]["macro_auc"] == 0.68
    carry = {**row, "stage": 2, "reuse_stage1": True}
    assert tournament.audit_row(carry).identity["trajectory_id"] == run.identity["trajectory_id"]

    extra = path / "epoch_051.json"
    extra.write_text("{}")
    with pytest.raises(ValueError, match="exact 50-file epoch set"):
        tournament.audit_row(row)
    extra.unlink()
    epoch3 = path / "epoch_003.json"
    epoch3.unlink()
    with pytest.raises(ValueError, match="exact 50-file epoch set"):
        tournament.audit_row(row)
    for group, key in (("timing", "train_seconds"), ("memory", "nvml_process_bytes")):
        incomplete = {**records[2], group: {k: v for k, v in records[2][group].items() if k != key}}
        atomic_io.write_json(epoch3, incomplete)
        with pytest.raises(ValueError, match="Epoch 3 has invalid runtime scalars"):
            tournament.audit_row(row)
    atomic_io.write_json(epoch3, records[2])

    receipt_path = path / "_SUCCESS.json"
    receipt = json.loads(receipt_path.read_text())
    receipt_path.unlink()
    with pytest.raises(ValueError, match="_SUCCESS.json"):
        tournament.audit_row(row)
    atomic_io.write_json(receipt_path, receipt)
    with (path / "validation_epochs.csv").open("a") as file:
        file.write("\n")
    with pytest.raises(ValueError, match="validation digest"):
        tournament.audit_row(carry)


def test_stage1_stop_writes_mechanical_artifacts(monkeypatch, tmp_path):
    matrix = tournament.load_matrix()
    routing = tournament._load_routing()
    monkeypatch.setattr(tournament, "load_matrix", lambda: matrix)
    monkeypatch.setattr(tournament, "_load_routing", lambda: routing)
    monkeypatch.setattr(tournament, "REPORT_ROOT", tmp_path / "report")
    monkeypatch.setattr(tournament, "_TOURNAMENT_ROOT", tmp_path / "tournament")
    monkeypatch.setattr(tournament, "audit_row", lambda row: _run(row, 0.7))

    assert tournament.main(["--stage", "1"]) == 0
    report = tmp_path / "report"
    assert json.loads((report / "stage_1_screening_summary.json").read_text())["status"] == "STOP"
    assert json.loads((report / "final_decision.json").read_text())["status"] == "STOP"
    csv_path = report / "paired_comparison.csv"
    assert csv_path.read_bytes() == (tmp_path / "tournament/final_comparison.csv").read_bytes()
    assert "delta_2026" in csv_path.read_text().splitlines()[0]
    assert (report / "diagnostic_alerts.csv").read_text().startswith("stage,dataset,arm,seed,")

"""CPU-only checks for the frozen selector and registered attempt identities."""
from pathlib import Path
import math

import pytest

from experiments.mdmt_t1_selective_history import provenance as p, selection as s


def metric_fixture(auc, ll=.5):
    values = {field: auc if field.endswith("auc") else ll for field in p.va.METRICS}
    for cell in p.va.CELLS:
        values.update({f"{cell}_n": 12, f"{cell}_negative": 7, f"{cell}_positives": 5})
    return values


def row(epoch, auc, ll=.5):
    return dict(epoch=epoch, evaluations={p.FAST: dict(metric_fixture(auc, ll), model_hash=str(epoch).zfill(64))},
                evaluation_kernel="forward_clean_logits")


def test_earliest_strict_peak_preserves_same_point_metrics():
    rows = [row(epoch, .5) for epoch in p.EPOCHS]
    rows[4], rows[8] = row(5, .8, .62), row(9, .8, .2)
    selected = s.select_endpoint(rows)
    assert selected["selected_epoch"] == 5
    assert selected["metrics"]["macro_logloss"] == .62
    assert selected["selected_model_hash"] == str(5).zfill(64)


def test_missing_epoch_and_missing_class_are_rejected():
    rows = [row(epoch, .5) for epoch in p.EPOCHS]
    with pytest.raises(Exception, match="Missing, duplicate"):
        s.select_endpoint(rows[:-1])
    rows[9]["evaluations"][p.FAST]["d0t1_positives"] = 0
    with pytest.raises(Exception, match="Missing class"):
        s.select_endpoint(rows)


def test_screen_and_five_seed_selection():
    def point(auc, ll):
        return {"metrics": metric_fixture(auc, ll)}
    assert s.screen_winner({.25: point(.7, .6), 1.: point(.7, .6)}) == .25
    assert s.screen_winner({.25: point(.7, .6), 1.: point(.7, .5)}) == 1.
    assert s.screen_winner({.25: point(.71, .7), 1.: point(.7, .5)}) == .25
    with pytest.raises(Exception, match="Both"):
        s.screen_winner({.25: point(.7, .5)})
    points = {seed: point(.61 + .01 * i, .5) for i, seed in enumerate(p.SEEDS)}
    assert s.configuration_score(points) == (math.fsum(point["metrics"]["macro_auc"] for point in points.values()) / 5, .5)
    points.pop(2026)
    with pytest.raises(Exception, match="Five"):
        s.configuration_score(points)


def test_roster_paths_attempt_identity_and_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "OUTPUT", tmp_path)
    monkeypatch.setattr(p, "verify_sources", lambda: {"locked": "a" * 64})
    monkeypatch.setattr(p, "verify_environment", lambda: {})
    monkeypatch.setattr(p, "assert_running", lambda: None)
    path = tmp_path / "roster.json"
    roster = s.create_screen(path, 40)
    assert len(roster["entries"]) == 4
    assert len({entry["output"] for entry in roster["entries"].values()}) == 4
    for profile in p.PROFILES:
        assert {entry["h"]: entry["attempt"] for entry in roster["entries"].values()
                if entry["profile"] == profile} == {.25: 1, 1.: 2}
    assert s.load_roster(path) == roster
    # A changed h without recomputing the digest must fail first.
    changed = p.read_json(path)
    next(iter(changed["entries"].values()))["h"] = .5
    p.atomic_json(path, changed, replace=True)
    with pytest.raises(Exception, match="Roster digest"):
        s.load_roster(path)
    # A correctly rehashed but wrong output path still fails.
    changed = roster
    next(iter(changed["entries"].values()))["output"] = str(tmp_path / "other")
    changed["roster_hash"] = p.canonical_hash({k: v for k, v in changed.items() if k != "roster_hash"})
    p.atomic_json(path, changed, replace=True)
    with pytest.raises(Exception, match="attempt output"):
        s.load_roster(path)


def test_atomic_receipts_cannot_overwrite(tmp_path):
    path = tmp_path / "receipt.json"
    p.atomic_json(path, {"ok": True})
    with pytest.raises(FileExistsError):
        p.atomic_json(path, {"ok": False})
    assert p.read_json(path) == {"ok": True}


def test_wrong_attempt_source_configuration_rejected():
    with pytest.raises(Exception, match="Source configuration"):
        p.config("ML_A00", "G", .25, 2022)
    cfg = p.config("ML_A00", "G", .25, 2022, source_config_hash="a" * 64)
    p.check_config(cfg)
    cfg["eps_rel"] = .1
    with pytest.raises(Exception, match="Configuration"):
        p.check_config(cfg)


def test_historical_table_hashing_uses_only_validation_and_training_pins(monkeypatch):
    allowed = {"validation_selected.csv", "validation_epochs.csv", "roster.csv",
               "trajectory_costs.csv", "train_dose.csv.gz"}
    table_pins = {name: p.canonical_hash(name) for name in (*allowed, "domain_attributes.csv")}
    frozen = {"sources": {}, "source_hash": p.digest({})}
    frozen["freeze_hash"] = p.digest(frozen)
    freeze = p.REPORT / "VALIDATION_SELECTION_FROZEN.json"
    pins = dict(start_sha256="start", protocol_sha256="protocol", reference_manifest_sha256="reference",
                exp094_freeze_file_sha256="freeze", exp094_embedded_freeze_hash=frozen["freeze_hash"],
                exp094_table_sha256=table_pins)
    expected = {p.PRIVATE / "START.md": "start", p.CONTROL / "PROTOCOL.md": "protocol",
                p.REFERENCE_MANIFEST: "reference", freeze: "freeze", p.DESIGN: p.DESIGN_SHA256,
                p.WORKTREE / "requirements-phase0-3.lock": "lock", p.PREFLIGHT: p.PREFLIGHT_SHA,
                **{p.REPORT / "tables" / name: table_pins[name] for name in allowed}}
    hashed = []

    def mock_sha(path):
        hashed.append(path)
        return expected[path]

    monkeypatch.setattr(p, "preflight", lambda: dict(verified_sources=pins, runtime={"lock_sha256": "lock"},
                                                     imports={"module_origins": {}}))
    monkeypatch.setattr(p, "sha_file", mock_sha)
    monkeypatch.setattr(p, "read_json", lambda path: {freeze: frozen}[path])
    monkeypatch.setattr(p.va.r7, "verify_import_origins", lambda: None)
    assert p.verify_historical.__wrapped__() == {str(path): sha for path, sha in expected.items()}
    assert set(hashed) == set(expected)
    expected[p.REPORT / "tables" / "validation_epochs.csv"] = "changed"
    with pytest.raises(Exception, match="Pinned source differs"):
        p.verify_historical.__wrapped__()
    del table_pins["roster.csv"]
    with pytest.raises(KeyError, match="roster.csv"):
        p.verify_historical.__wrapped__()


@pytest.mark.parametrize("repaired", [False, True])
def test_complete_receipt_and_promotion_roundtrip(tmp_path, monkeypatch, repaired):
    """Mock scalar receipts only; exercise the actual aggregator-facing contract."""
    from experiments.mdmt_t1_selective_history import aggregate as a

    monkeypatch.setattr(a, "PRIVATE", tmp_path)
    monkeypatch.setattr(p, "OUTPUT", tmp_path / "output")
    source_pins = {"locked": "a" * 64}
    monkeypatch.setattr(p, "verify_sources", lambda: source_pins)
    monkeypatch.setattr(p, "verify_environment", lambda: {})
    monkeypatch.setattr(p, "assert_running", lambda: None)
    monkeypatch.setattr(p.va, "expected_init", lambda key: "b" * 64)
    order_hashes = [str(e).zfill(64) for e in p.EPOCHS]
    monkeypatch.setattr(p.va, "expected_order", lambda key: p.digest(order_hashes))
    monkeypatch.setattr(p, "assert_order", lambda cfg, epoch, actual: None)
    path = p.OUTPUT / "roster.json"
    roster = s.create_screen(path, 30)
    prior_ledger = []
    prior_hashes = {}

    def fail_first_ml(roster):
        entry = next(e for e in s.active_entries(roster).values()
                     if e["profile"] == "ML_A00" and e["h"] == .25)
        folder = Path(entry["output"])
        folder.mkdir(parents=True)
        p.atomic_json(folder / "FAILED.json", {"reason": "synthetic failure"})
        return entry["key"]

    def registered_attempts(roster, profile):
        return {e["h"]: e["attempt"] for e in s.active_entries(roster).values() if e["profile"] == profile}

    if repaired:
        # Both revisions have failed and unstarted reservations. In particular,
        # the retried ML point is reserved but never creates its directory.
        fail_first_ml(roster)
        prior = path
        prior_hashes[prior] = p.sha_file(prior)
        source_pins["locked"] = "b" * 64
        path = p.OUTPUT / "repair1.json"
        roster = s.create_screen(path, 30, prior=prior)
        for profile in p.PROFILES:
            assert registered_attempts(roster, profile) == {.25: 3, 1.: 4}
        # A validly rehashed roster cannot take the predecessor's unstarted
        # h=1 output for a different h, nor allow an altered ancestor pin.
        collision = p.read_json(path)
        target = next(e for e in collision["entries"].values() if e["profile"] == "ML_A00" and e["h"] == .25)
        del collision["entries"][target["key"]]
        target["attempt"] = 2
        target["key"] = s.key_id("screen", "ML_A00", "P", .25, "bce", 2022, 2)
        target["output"] = str(s.attempt_root("screen", "ML_A00", "P", 2022) / "attempt_2")
        collision["entries"][target["key"]] = target
        collision["roster_hash"] = p.canonical_hash({k: v for k, v in collision.items() if k != "roster_hash"})
        bad_path = p.OUTPUT / "collision.json"
        p.atomic_json(bad_path, collision)
        with pytest.raises(Exception, match="attempt reservation reused"):
            s.load_roster(bad_path)
        tampered = p.read_json(path)
        tampered["recovery"]["prior_roster_sha256"] = "0" * 64
        tampered["roster_hash"] = p.canonical_hash({k: v for k, v in tampered.items() if k != "roster_hash"})
        p.atomic_json(bad_path, tampered, replace=True)
        with pytest.raises(Exception, match="Prior roster source identity differs"):
            s.load_roster(bad_path)
        failed = fail_first_ml(roster)
        roster = s.retry_attempt(path, failed)
        assert registered_attempts(roster, "ML_A00") == {.25: 5, 1.: 4}
        prior = path
        prior_hashes[prior] = p.sha_file(prior)
        source_pins["locked"] = "c" * 64
        path = p.OUTPUT / "repair2.json"
        roster = s.create_screen(path, 30, prior=prior)
        assert registered_attempts(roster, "ML_A00") == {.25: 6, 1.: 7}
        assert registered_attempts(roster, "KR_R5") == {.25: 5, 1.: 6}
        roster = s.retry_attempt(path, fail_first_ml(roster))
        assert registered_attempts(roster, "ML_A00") == {.25: 8, 1.: 7}
        assert s.load_roster(path) == roster
        prior_ledger = a.prior_failure_ledger(roster)
        assert len(prior_ledger) == 9
        assert sum(row["status"] == "FAILED" for row in prior_ledger) == 2
        assert sum(row["status"] == "PREDECESSOR_UNSTARTED" for row in prior_ledger) == 7
        combined_entries = [*roster["entries"].values(), *(row["entry"] for row in prior_ledger)]
        assert len({e["key"] for e in combined_entries}) == len(combined_entries)
        assert len({e["output"] for e in combined_entries}) == len(combined_entries)

    def make_attempt(entry, auc):
        folder = Path(entry["output"])
        folder.mkdir(parents=True)
        cfg = entry["config"]
        dataset = cfg["dataset"]
        identity = dict(key=entry["key"], config=cfg, config_hash=cfg["config_hash"],
                        source_hash=roster["source_hash"], data_hash=p.DATA_HASH[dataset],
                        init_hash="b" * 64, test_access_count=0, saved_weights=0)
        p.atomic_json(folder / "manifest.json", dict(**identity, sources=p.verify_sources(), data_receipt=p.DATA_PINS[dataset]))
        rows = []
        for epoch in p.EPOCHS:
            values = metric_fixture(auc if epoch > 3 else .5, .5)
            for index, cell in enumerate(p.va.CELLS):
                d, t = divmod(index, 2)
                n = p.va.r7.VAL_COUNTS[dataset][d]
                positives = p.va.r7.VAL_POSITIVES[dataset][d][t]
                values.update({f"{cell}_n": n, f"{cell}_negative": n - positives, f"{cell}_positives": positives})
            fast = dict(values, model_hash="c" * 64)
            data = dict(epoch=epoch, evaluations={role: fast for role in p.va.READOUTS},
                        evaluation_kernel="forward_clean_logits", test_access_count=0,
                        train=dict(row_order_hash=order_hashes[epoch-1], updates=cfg["steps_per_epoch"],
                                   backward_calls=cfg["steps_per_epoch"], ema_fast_updates=cfg["steps_per_epoch"],
                                   ema_teacher_updates=cfg["steps_per_epoch"], optimizer_steps=epoch*cfg["steps_per_epoch"],
                                   exposure_rows=cfg["train_rows"], diagnostics=dict(
                                       total_slots=2*cfg["train_rows"] if epoch > 3 else 0,
                                       action_slots=1 if epoch > 3 else 0, action_prefix_digest="d" * 64,
                                       eligible_slots=1 if epoch > 3 else 0, changed_slots=0, shuffle_eligible_slots=0,
                                       changed_rows=0, shuffle_eligible_rows=0, single_eligible_rows=0, gate={"cells": []})))
            data["selected_to_date"] = s.select_endpoint([*rows, data], require_complete=False)
            rows.append(data)
            p.atomic_json(folder / f"epoch_{epoch:03d}.json", data)
        monkeypatch.setattr(p, "reference_epoch", lambda cfg, epoch: dict(
            rows[epoch - 1]["evaluations"][p.FAST], evaluation_kernel="forward_clean_logits"))
        (folder / "actions.jsonl.gz").write_bytes(b"scalar mock")
        receipt = dict(**identity, **s.select_endpoint(rows), complete=True, epochs=50, split="validation",
                       row_order_hashes=order_hashes, row_order_digest=p.digest(order_hashes),
                       optimizer_steps=cfg["expected_updates"], action_prefix_digests=["d"*64]*50,
                       action_sha256=p.sha_file(folder / "actions.jsonl.gz"),
                       manifest_sha256=p.sha_file(folder / "manifest.json"),
                       epoch_sha256={str(e): p.sha_file(folder / f"epoch_{e:03d}.json") for e in p.EPOCHS})
        p.atomic_json(folder / "validation_selected.json", receipt)
        p.atomic_json(folder / "costs.json", dict(exit_code=0, saved_weights=0, test_access_count=0,
                                                  peak_process_gpu_mib=100, process_gpu_resident_samples=1))
        p.atomic_json(folder / "COMPLETE.json", dict(
            key=entry["key"], receipt_sha256=p.sha_file(folder / "validation_selected.json"),
            costs_sha256=p.sha_file(folder / "costs.json")))
        assert s.validate_completed(entry, roster) == receipt
        return rows

    ml_entries = [entry for entry in s.active_entries(roster).values() if entry["profile"] == "ML_A00"]
    for entry in ml_entries:
        rows = make_attempt(entry, .7 if entry["h"] == .25 else .8)
    # Warmup references match both synthetic ML runs.
    promoted = s.promote_screens(path)
    assert promoted["screening"]["ML_A00"]["h"] == 1.
    assert len(promoted["entries"]) == (10 if repaired else 9)
    winner = next(e for e in promoted["entries"].values() if e["phase"] == "formal" and e["seed"] == 2022)
    expected_winner = next(entry for entry in ml_entries if entry["h"] == 1.)
    assert winner["promoted_from"] == expected_winner["key"]
    assert winner["output"] == expected_winner["output"]
    assert s.validate_completed(winner, promoted)["selected_epoch"] == 4
    registered = s.register_controls(path)
    for arm in ("G", "D"):
        control = next(e for e in registered["entries"].values() if e["arm"] == arm)
        assert control["source_key"] == winner["key"] and control["attempt"] == 1
    completed, _, ledger = a.load_attempts(registered)
    assert len(completed) == 3
    assert sum(r["status"] == "FAILED" for r in ledger) == int(repaired)
    assert a.prior_failure_ledger(registered) == prior_ledger
    assert all(p.sha_file(prior) == sha for prior, sha in prior_hashes.items())
    assert s.load_roster(path) == registered
    # A source log modified after completion must be rejected.
    ep = Path(winner["output"]) / "epoch_004.json"
    changed = p.read_json(ep)
    changed["train"]["diagnostics"]["action_prefix_digest"] = "e"*64
    p.atomic_json(ep, changed, replace=True)
    with pytest.raises(Exception, match="Epoch receipt identity"):
        s.validate_completed(winner, promoted)

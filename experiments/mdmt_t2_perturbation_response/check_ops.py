"""CPU-only synthetic selection and authorization rejection checks for §7.1."""
from __future__ import annotations

import copy
import hashlib
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "experiments.mdmt_t2_perturbation_response"

from . import summarize as s, eval_test as e


def metrics(auc=.6, ll=.5, cells=None):
    """All cells have artificial equal support; only aggregate test inputs."""
    values = {key: auc if key.endswith("auc") else ll for key in s.METRICS}
    for cell in s.CELLS:
        values.update({f"{cell}_n": 20, f"{cell}_positives": 10, f"{cell}_negative": 10})
    if cells is not None:
        for cell, value in zip(s.CELLS, cells, strict=True):
            values[f"{cell}_auc"] = value
        values["macro_auc"] = sum(cells)/6
        values["sample_weighted_cell_auc"] = values["macro_auc"]
        values["worst_cell_auc"] = min(cells)
        for d in range(3):
            values[f"domain{d}_macro_auc"] = sum(cells[2*d:2*d+2])/2
        for t in range(2):
            values[f"task{t}_macro_auc"] = sum(cells[t::2])/3
    return values


def synthetic_epoch(epoch, auc=.6, ll=.5):
    return dict(epoch=epoch, train=dict(row_order_hash=f"{epoch:064x}"), evaluation_kernel="synthetic",
                evaluations={role: metrics(auc, ll) | dict(model_hash=f"{epoch+100:064x}") for role in s.READOUTS})


def _record(phase, profile, arm, seed, auc, sign=1, family="P", variant="HIST"):
    rows = [synthetic_epoch(i, auc, .5) for i in range(1, 51)]
    selected = {role: s.select_epoch(rows, role) for role in s.READOUTS}
    config = s._settings(family, variant, sign)
    manifest = dict(phase=phase, profile=profile, arm=arm, seed=seed, config=config,
                    config_hash=s.canonical_hash(config), init_hash="synthetic_init")
    complete = dict(selected=selected, row_order_digest="synthetic_order")
    return s.RunRecord(Path("synthetic"), manifest, rows, complete)


def expect_rejection(operation):
    try:
        operation()
    except (ValueError, PermissionError, KeyError, TypeError, FileExistsError):
        return
    raise AssertionError("Expected rejection did not occur")


def selection_checks():
    first = synthetic_epoch(1, .7, .5)
    tied = synthetic_epoch(2, .7, .4)
    last = synthetic_epoch(3, .6, .3)
    assert s.select_epoch([first, tied, last])["selected_epoch"] == 1
    assert s.select_sign({"P_PLUS": metrics(.7, .5), "P_MINUS": metrics(.7, .4)}) == "P_MINUS"
    assert s.select_sign({"P_PLUS": metrics(.7, .5), "P_MINUS": metrics(.7, .5)}) == "P_PLUS"
    expect_rejection(lambda: s.select_epoch([first, first]))
    expect_rejection(lambda: s.select_epoch([first, last]))
    malformed = copy.deepcopy(first)
    del malformed["evaluations"][s.FAST]["d0t0_auc"]
    expect_rejection(lambda: s.select_epoch([malformed]))
    expect_rejection(lambda: s.select_sign({"P_PLUS": metrics()}))
    baseline = {seed: metrics() for seed in s.SEEDS}
    passing = {seed: metrics(.602) for seed in s.SEEDS}
    failing = {seed: metrics(.6001) for seed in s.SEEDS}
    protected = {seed: metrics(cells=(.598, .605, .605, .605, .605, .605)) for seed in s.SEEDS}
    assert s.performance_gate(passing, baseline)["passed"]
    assert not s.performance_gate(failing, baseline)["passed"]
    assert not s.performance_gate(protected, baseline)["passed"]
    expect_rejection(lambda: s.performance_gate({2022: metrics()}, baseline))
    assert s.rank_configs({"C": baseline, "P": baseline}, ("P", "C"))[0]["arm"] == "P"
    stats = s.paired_statistics([1, 0, -1, 1, 1], "macro_auc")
    assert (stats["wins"], stats["ties"], stats["losses"]) == (3, 1, 1)
    ll_stats = s.paired_statistics([1, 0, -1, 1, 1], "macro_logloss")
    assert (ll_stats["wins"], ll_stats["ties"], ll_stats["losses"]) == (1, 1, 3)

    refs = {"selected": {(profile, s.ANCHORS[profile], seed, s.FAST): metrics()
                         for profile in s.PROFILES for seed in s.SEEDS}}
    runs = {}
    for profile in s.PROFILES:
        for arm, sign in (("P_PLUS", 1), ("P_MINUS", -1)):
            record = _record("screen", profile, arm, 2022, .602 if sign==1 else .59, sign=sign)
            runs[record.key] = record
    ml = "ML_A00"
    kr = "KR_R5"
    ml_p = [_record("formal", ml, "P", seed, .602) for seed in s.SEEDS]
    for record in ml_p:
        runs[record.key] = record
    decision = s.stage2a_decision(runs, refs)
    assert decision["C_trigger"] is None and decision["profiles"][ml]["H_family"] is None
    assert all(row["status"] == "contingent" for row in decision["roster"]
               if row["profile"] == ml and row["arm"] in ("C", *s.CONTROL_ARMS))
    kr_p = [_record("formal", kr, "P", seed, .602) for seed in s.SEEDS]
    for record in kr_p:
        runs[record.key] = record
    assert s.stage2a_decision(runs, refs)["C_trigger"] is False
    # An asynchronous ML failure triggers its backup and controls immediately.
    for record in kr_p:
        del runs[record.key]
    for seed in s.SEEDS[1:]:
        record = _record("formal", ml, "P", seed, .599)
        runs[record.key] = record
    decision = s.stage2a_decision(runs, refs)
    assert decision["C_trigger"] is True and decision["profiles"][ml]["H_family"] is None
    for seed in s.SEEDS:
        record = _record("formal", ml, "C", seed, .603, family="C")
        runs[record.key] = record
    decision = s.stage2a_decision(runs, refs)
    assert decision["profiles"][ml]["H_family"] == "C"
    assert all(row["status"] == "required" and row["settings"]["t2_family"] == "C"
               for row in decision["roster"] if row["profile"] == ml and row["arm"] in s.CONTROL_ARMS)
    # A changed formal 2022 state cannot be counted as an independent paired seed.
    bad = copy.deepcopy(runs)
    bad["formal", ml, "P", 2022].epochs[3]["evaluations"][s.FAST]["model_hash"] = "a"*64
    expect_rejection(lambda: s.stage2a_decision(bad, refs))
    # Duplicate completion attempts must fail before any formal selection.
    with tempfile.TemporaryDirectory(prefix="t2-mock-receipt-", dir=s.TRACK_ROOT / "tmp") as directory:
        root = Path(directory)
        for number in (1, 2):
            path = root / "output/screen/ML_A00/P_PLUS/s2022" / f"attempt{number}"
            path.mkdir(parents=True)
            (path / "complete.json").write_text("{}")
        with patch.object(s, "verify_run", return_value=runs["screen", ml, "P_PLUS", 2022]):
            expect_rejection(lambda: s.gather_runs(root, {}, {}))
    return dict(earliest_strict_peak=True, sign_ties=True, five_seed_gate=True, six_cell_guard=True,
                missing_seed_rejected=True, duplicate_epoch_rejected=True, duplicate_attempt_rejected=True,
                missing_cell_rejected=True, stage2a_contingency=True, formal_replay_mismatch_rejected=True)


def _mock_freeze_release():
    item = dict(key=["ML_A00", "P", 2022], config={"dataset": "movielens"}, config_hash="synthetic_config",
                data_hash="synthetic_data", selected=s.select_epoch([synthetic_epoch(1)]))
    freeze = dict(study_id=s.STUDY, track_id=s.TRACK, protocol_version=s.PROTOCOL, main_sha=s.MAIN_SHA,
                  split="validation", endpoint_rule="earliest_strict_max_fast_ema_macro_auc", test_access_count=0,
                  saved_weights=0, created_utc="2026-12-21T00:00:00+00:00", trajectories=[item],
                  eligible_endpoint_ids=[s.endpoint_id(item)])
    freeze["freeze_hash"] = s.canonical_hash(freeze)
    release = dict(study_id=s.STUDY, track_id=s.TRACK, protocol_version=s.PROTOCOL, freeze_hash=freeze["freeze_hash"],
                   executor=e.EXECUTOR, endpoints=freeze["eligible_endpoint_ids"], one_shot=True,
                   issued_utc="2026-12-21T00:01:00+00:00", expires_utc="2026-12-22T00:00:00+00:00", release_id="synthetic")
    release["signature"] = hashlib.sha256(s.canonical_bytes(release)).hexdigest()
    return freeze, release


def authorization_checks():
    now = datetime(2026, 12, 21, 1, tzinfo=timezone.utc)
    # Deliberately noncryptographic mock verifier for exercising the authorization state machine.
    # Production uses the fixed supervisor key and detached Ed25519 verification.
    def verifier(message, signature):
        return hashlib.sha256(message).hexdigest() == signature

    cases = ("missing_freeze", "wrong_signature", "wrong_executor", "wrong_state", "wrong_freeze_hash",
             "stale_release", "old_claim", "existing_results", "missing_lease", "stopped", "release_changed", "repeat")
    checks = {}
    for case in cases:
        freeze, release = _mock_freeze_release()
        calls = {"replay": 0, "load": 0, "infer": 0, "authorize": 0}
        with tempfile.TemporaryDirectory(prefix="t2-mock-release-", dir=s.TRACK_ROOT / "tmp") as directory:
            root = Path(directory)
            (root / "state").mkdir()
            output = root / "RESULTS.csv"
            signed = copy.deepcopy(release)
            if case == "missing_freeze":
                freeze = {}
            elif case == "wrong_signature":
                signed["signature"] = "bad"
            elif case == "wrong_executor":
                signed["executor"] = "OTHER"
            elif case == "wrong_freeze_hash":
                signed["freeze_hash"] = "wrong"
            elif case == "stale_release":
                signed["expires_utc"] = "2026-12-21T00:30:00+00:00"
            elif case == "old_claim":
                s.write_json(root / "state" / e.CLAIM_NAME, {"freeze_hash": "old"})
            elif case == "existing_results":
                output.write_text("already exists")
            if case in ("wrong_executor", "wrong_freeze_hash", "stale_release"):
                signed["signature"] = hashlib.sha256(s.canonical_bytes({k:v for k,v in signed.items() if k != "signature"})).hexdigest()

            def authorize():
                calls["authorize"] += 1
                if case == "release_changed" and calls["authorize"] > 1:
                    return False
                e.validate_release(freeze, signed, verifier, now=now)
                return True

            def replay(_):
                calls["replay"] += 1
                if case == "wrong_state":
                    raise PermissionError("Synthetic replay hash differs")
                return object()

            def load(_dataset, _claim):
                calls["load"] += 1
                return object(), {"synthetic": True}

            def infer(*_):
                calls["infer"] += 1
                return metrics()

            def lease():
                if case == "missing_lease":
                    raise PermissionError("Synthetic missing lease")

            def operation():
                items = e.validate_release(freeze, signed, verifier, now=now)
                return e.orchestrate_one_shot(freeze, signed, items, root, output, replay=replay,
                                              authorize_again=authorize, stopped=lambda: case == "stopped",
                                              lease_guard=lease, load_dataset=load, infer=infer,
                                              cache_key=s.endpoint_id, result_writer=lambda rows, claim: {"synthetic": "hash"})
            if case == "repeat":
                result = operation()
                assert result["inference_passes"] == calls["load"] == calls["infer"] == 1
                calls["load"] = calls["infer"] = 0
            expect_rejection(operation)
            assert calls["load"] == calls["infer"] == 0, f"Rejected grant opened mock loader: {case}"
            checks[case] = dict(rejected=True, loader_calls=0, inference_calls=0)
    return checks


def stage2b_checks():
    with tempfile.TemporaryDirectory(prefix="t2-mock-stage-", dir=s.TRACK_ROOT / "tmp") as directory:
        root = Path(directory)
        (root / "handoff").mkdir()
        path = root / "handoff/stage2b_execute_spec.json"
        expect_rejection(lambda: s.stage2b_approval(root))
        valid = dict(workflow_stage="execute", task_type="gpu_experiment",
                     idempotency_key="mdmt_4track_20261221_t2_stage2b_v2",
                     research_question_and_goal="KR_R5 formal Validation execution")
        for bad in ({"workflow_stage": "design"}, {"task_type": "analysis"},
                    {"idempotency_key": "mdmt_4track_20261221_t2_stage2a_v1"},
                    {"idempotency_key": "mdmt_4track_20261221_t1_stage2b_v1"},
                    {"idempotency_key": "other_study_t2_stage2b_v1"},
                    {"research_question_and_goal": "KR_R5 screen Validation"}):
            s.write_json(path, valid | bad)
            expect_rejection(lambda: s.stage2b_approval(root))
        s.write_json(path, valid)
        assert s.stage2b_approval(root) == s.sha_file(path)
    return dict(missing_approval_rejected=True, wrong_stage_rejected=True, wrong_track_rejected=True,
                wrong_study_rejected=True, wrong_workflow_rejected=True, wrong_task_rejected=True,
                missing_formal_scope_rejected=True, synthetic_correct_approval_verified=True)


def run():
    checks = dict(selection=selection_checks(), authorization=authorization_checks(), stage2b=stage2b_checks())
    return dict(passed=True, checks=checks, test_access_count=0, saved_weights=0)


if __name__ == "__main__":
    import json
    print(json.dumps(run(), sort_keys=True))

"""CPU-only tests for Validation accounting and the preregistered branch gate."""
from pathlib import Path

import pytest

from experiments.mdmt_t1_selective_history import aggregate as a, freeze as f


def _trajectory(auc=.7, ll=.4, rate=.5, flipped=4):
    values = {name: auc if name.endswith("auc") else ll for name in a.METRICS}
    values["pooled_task_mean_auc"] = auc
    selected = {"metrics": values, "selected_epoch": 1, "selected_model_hash": "mock", "evaluation_kernel": "routed"}
    return {"selected": selected, "curve": [{"metrics": values} for _ in range(50)],
            "action_diagnostics": {"activation_rate": rate, "flippable": 8, "flipped": flipped}}


def _arm(auc=.7, ll=.4, rate=.5, flipped=4):
    return {seed: _trajectory(auc, ll, rate, flipped) for seed in a.SEEDS}


def test_historical_validation_reference_integrity():
    references, attrs, published = a.load_references()
    assert len(references) == 50
    assert all(len(row["curve"]) == 50 for row in references.values())
    assert all(row["origin"] == "EXP094_REUSED_VALIDATION" for row in references.values())
    assert set(attrs) == set(a.DATASETS.values())
    assert set(published) == set(a.PROFILES)


def test_screen_ties_and_missing_point():
    arms = {.25: _trajectory(), 1.: _trajectory()}
    assert a.choose_screen(arms) == .25
    arms[1.] = _trajectory(ll=.39)
    assert a.choose_screen(arms) == 1.
    assert a.choose_screen({.25: arms[.25]}) is None


def test_effect_pairing_sign_and_interval():
    result = a.effect([1., 2., 3., 4., 5.])
    assert result["mean"] == 3 and result["wins"] == 5
    assert result["ci95"][0] < 3 < result["ci95"][1]
    assert a.effect([-1., 0., 1., 1., 1.], lower_better=True)["wins"] == 1
    with pytest.raises(ValueError, match="Five"):
        a.effect([1., 2.])


def test_complete_core_gate_and_near_constant_pivot():
    groups = {profile: {a.ANCHORS[profile]: _arm(.700), a.MATCHED_A5[profile]: _arm(.700),
                         "P": _arm(.704), "G": _arm(.701), "D": _arm(.702)} for profile in a.PROFILES}
    gates = {profile: a.gate(groups[profile], profile, "P") for profile in a.PROFILES}
    assert all(row["status"] == "PASS" for row in gates.values())
    assert a._branch(groups, gates, dict.fromkeys(a.PROFILES, .25), 40, "mock")["arms"] == ["L"]
    groups["KR_R5"]["D"] = _arm(.702, flipped=0)
    groups["KR_R5"]["P"] = _arm(.704, rate=.009)
    gates["KR_R5"] = a.gate(groups["KR_R5"], "KR_R5", "P")
    assert gates["KR_R5"]["status"] == "FAIL"
    branch = a._branch(groups, gates, dict.fromkeys(a.PROFILES, .25), 50, "mock")
    assert branch["choice"] == "PIVOT" and branch["signal"] == "rank" and branch["arms"] == ["B", "GB"]
    del groups["KR_R5"]["D"][2026]
    gates["KR_R5"] = a.gate(groups["KR_R5"], "KR_R5", "P")
    assert a._branch(groups, gates, dict.fromkeys(a.PROFILES, .25), 50, "mock")["status"] == "PENDING"


def test_partial_stage_concrete_and_conditional_roster(tmp_path, monkeypatch):
    from experiments.mdmt_t1_selective_history import selection

    monkeypatch.setattr(a, "PRIVATE", tmp_path)
    roster_path = tmp_path / "output/roster.json"
    roster_path.parent.mkdir()
    roster_path.write_text("{}")
    roster = dict(study_id=a.STUDY, track_id=a.TRACK, protocol_version=a.PROTOCOL,
                  design_sha256=a.DESIGN_SHA, formal_budget=30)
    monkeypatch.setattr(selection, "load_roster", lambda _: roster)
    references = {}
    for profile in a.PROFILES:
        for arm in a.REF_ARMS[profile]:
            for seed in a.SEEDS:
                references[profile, arm, seed] = dict(**_trajectory(), arm=arm, seed=seed)
    monkeypatch.setattr(a, "load_references", lambda: (references, dict.fromkeys(a.DATASETS.values(), {}),
                        {profile: {"macro_auc": .7} for profile in a.PROFILES}))
    completed, attempts = {}, {}
    for profile in a.PROFILES:
        for attempt, h in enumerate((.25, 1.), 1):
            logical = "screen", profile, "P", h, "bce", 2022
            key = a._attempt_key(logical, attempt)
            entry = dict(key=key, phase="screen", profile=profile, arm="P", h=h, signal="bce", seed=2022,
                         attempt=attempt, output=str(roster_path.parent / key))
            attempts[logical] = [entry]
            if profile == "ML_A00" or h == .25:
                completed[logical] = dict(**_trajectory(.71 if h == 1. else .7), entry=entry)
    # Complete ML screening and no formal runs: exact remaining keys include promotion attempt 2.
    monkeypatch.setattr(a, "load_attempts", lambda _: (completed, attempts, []))
    result = a.build_summary(roster_path, 30)
    assert result["status"] == "INCOMPLETE_STAGE2" and result["branch"]["status"] == "PENDING"
    assert len(result["remaining_roster"]) == 16
    assert result["counts"]["screen_complete"] == 3 and result["counts"]["formal_complete"] == 0
    source = next(row for row in result["remaining_roster"] if row["phase"] == "formal" and row["arm"] == "P" and row["seed"] == 2022)
    assert source["status"] == "PROMOTE_IF_IDENTICAL" and source["attempt"] == 2
    for arm in ("G", "D"):
        control = next(row for row in result["remaining_roster"] if row["arm"] == arm and row["seed"] == 2022)
        assert control["source_key"] == source["key"]
    assert len(result["conditional_after_screen"]["KR_R5"]) == 2
    assert all(len(row["core_targets"]) == 15 for row in result["conditional_after_screen"]["KR_R5"])
    with pytest.raises(ValueError, match="Freeze requires"):
        f._verify_full(result, roster)


def test_stage_gate_only_compares_supported_cells():
    fields = ("samples", "positives", "negatives", "supported_samples", "supported_bce_diff_sum",
              "supported_teacher_better", "supported_rank_pairs", "supported_rank_total",
              "supported_rank_batch_sum", "supported_rank_batches", "rank_skipped_batches")
    base = dict.fromkeys(fields, 0)
    inactive = dict(base, d=0, t=1, a=0, supported_samples=2, supported_bce_diff_sum=.2)
    active = dict(base, d=0, t=1, a=1, supported_samples=2, supported_bce_diff_sum=.6)
    curve = [{"epoch": 4, "train": {"diagnostics": {"gate": {"cells": [inactive, active]}, "action_slots": 2, "total_slots": 4}}}]
    result = a.stage_gate_diagnostics(curve)["E4-9"]
    assert result["activation_rate"] == .5
    assert result["cells"][1]["supported_action_contrast"]["supported_mean_bce_diff"] == pytest.approx(.2)
    assert result["cells"][0]["supported_action_contrast"]["supported_mean_bce_diff"] is None

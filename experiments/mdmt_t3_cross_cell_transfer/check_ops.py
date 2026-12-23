"""Deterministic CPU acceptance fixtures for DESIGN §8.2(5)."""
import copy
import json
import math
from pathlib import Path
import tempfile
from unittest.mock import patch

from . import aggregate as a, eval_test as ev


def metrics(auc, ll):
    values = {m: auc if "auc" in m else ll for m in a.METRICS}
    for c in a.CELLS:
        values.update({f"{c}_n": 10, f"{c}_negative": 6, f"{c}_positives": 4})
    return values


def rejects(action, exception=(PermissionError, ValueError)):
    try:
        action()
    except exception:
        return True
    raise AssertionError("Expected rejection")


def screening_fixture(folder):
    """Full ML recovery receipt with synthetic selection events and pinned Val identities."""
    from . import provenance as prov
    from .selector import domain_summary

    profile, seed, arm = "ML_A00", 2022, "FORCE_VAT"
    config = prov.config(profile, seed)
    reference = prov.reference_rows(profile, seed)
    native_key = prov.native_key(profile, seed)
    attempt = folder / profile / arm / f"s{seed}" / "attempt_synthetic"
    attempt.mkdir(parents=True)
    identity = dict(profile=profile, arm=arm, seed=seed, variant="A0.5", mode="force-vat",
                    dataset=config["dataset"], split="validation", readout="ema_fast", study_id=a.STUDY,
                    track_id="T3", protocol_version=a.PROTOCOL, locked_sha=a.LOCKED_SHA,
                    source_hash=prov.source_hash(), config_hash=a.digest(config),
                    data_hash=prov.p.DATA_HASH[config["dataset"]], init_hash=prov.p.expected_init(native_key),
                    test_access_count=0, saved_weights=0, attempt=str(attempt))
    manifest = identity | {"config": config, "sources": prov.package_sources(),
                           "data_receipt": prov.p.DATA_PINS[config["dataset"]],
                           "runtime": prov.REFERENCE["python_runtime"]}
    a.write_json(attempt / "run_manifest.json", manifest)
    counts = [8000, 16000, 16960]
    domain_rows = prov.p.r7.TRAIN_COUNTS[config["dataset"]]
    score = [[0.] * 5, [1.] * 5, [-1.] * 5]
    self_score = [[0.] * 5, [-1., 1., 1., 1., -1.], [-1.] * 5]
    # HIST prefers candidate 1 throughout, other transfer-based rules prefer VAT.
    # SELF shares the HIST matrix and is allowed to select the same candidate.
    hist = [[score[0], [1., 1., 1., 1., 1.], [2., -1., -1., -1., -1.]]] * 3
    scored = {"HIST": hist, "CURRENT": [self_score] * 3, "SHUFFLE": [self_score] * 3}
    actions = {"HIST": [1] * 3, "SELF": [2] * 3, "CURRENT": [0] * 3,
               "SHUFFLE": [0] * 3, "RANDOM": [0] * 3, "ACTUAL": [0] * 3}
    zeros = {arm: [0] * 3 for arm in actions}
    rows, logs = [], []
    observed, last = 0, None
    for epoch in range(1, 51):
        active = epoch >= 4
        train = {name: int(reference[epoch][name]) for name in (
            "updates", "optimizer_steps", "backward_calls", "ema_updates", "ema_fast_updates", "ema_teacher_updates",
            "exposure_rows", "covered_rows", "embedding_forwards", "embedding_rows", "natural_forwards", "natural_rows",
            "perturbed_forwards", "perturbed_rows", "probe_forwards", "probe_rows", "teacher_forwards", "teacher_rows",
            "student_clean_forwards", "student_clean_rows", "teacher_base_forwards", "teacher_base_rows",
            "autograd_grad_calls", "forward_calls")}
        train.update(row_order_hash=reference[epoch]["row_order_hash"], train_seconds=2., timing={})
        lag_events, events, possible = [], [], 0
        for step in range((epoch - 1) * 20 + 1, epoch * 20 + 1, 4) if active else ():
            eligible = observed >= 2
            choices = actions if eligible else zeros
            history = dict(age=[None if last is None else 4] * 6, q=[observed] * 6,
                           w=[observed * 32] * 6, norm=[float(observed > 0)] * 6)
            if last is not None:
                possible += 1
            paired = observed >= 3
            status = "evaluated" if paired else "missing_support" if last is not None else "no_preceding_schedule"
            event = dict(step=step, epoch=epoch, counts=counts, panel_counts=[32] * 3,
                         radius_support=[32] * 3, degeneracy=[0] * 3, clean_norm=[1.] * 6,
                         candidate_norm=[[1.] * 6] * 3, shuffle_ids=[0] * 6,
                         variants={v: dict(eligible=eligible, reason=[] if eligible else ["history_not_ready"],
                                           history=history, scores=scored if eligible else None,
                                           actions=choices, lag_status=status) for v in a.VARIANTS})
            events.append(event)
            if paired:
                lag_events.append(dict(source_step=last, target_step=step, counts=counts, actions=actions))
            observed += 1
            last = step
        eligible = sum(e["variants"]["A0.5"]["eligible"] for e in events)
        stats = []
        domains = []
        for d in range(3):
            stat = domain_summary(d)
            stat.update(eligible_decisions=eligible, eligible_rows=eligible * counts[d], vat_decisions=eligible,
                        hist_switch=eligible, hist_vs_self=eligible, hist_vs_current=eligible,
                        hist_vs_shuffle=eligible, hist_vs_random=eligible)
            stats.append(stat)
            n = domain_rows[d] if active else 0
            domains.append(dict(domain=d, active_rows=n, scheduled_rows=len(events) * counts[d],
                                actual_vat_rows=n, actual_nonvat_rows=0, changed_radius_rows=0, degenerate_rows=0))
        selection = dict(active_steps=20 if active else 0, scheduled_steps=len(events),
                         panel_forwards=4 * len(events), panel_vjps=8 * len(events), decisions=events, domains=domains,
                         variants={v: dict(eligible_steps=eligible, domains=stats,
                                           lag=dict(events=lag_events, possible_pairs=possible,
                                                    eligible_pairs=len(lag_events), missing_pairs=possible-len(lag_events)))
                                   for v in a.VARIANTS})
        if active:
            train.update(panel_forwards=selection["panel_forwards"], panel_vjps=selection["panel_vjps"])
            train["timing"] = {label: dict(steps=steps, rows=n, seconds=.1 * steps, wall_ms_per_1000_steps=100000.)
                               for label, steps, n in (("scheduled_full", 5, 5 * config["batch_size"]),
                                                       ("native_full", 14, 14 * config["batch_size"]),
                                                       ("native_tail", 1, config["tail_rows"]))}
            train["timing"].update(scheduled_increment_ms_per_1000_steps=0., mixed_full_ms_per_1000_steps=100000.)
        m = a.strict_metrics(reference[epoch]) | {"model_hash": reference[epoch]["model_hash"]}
        row = dict(epoch=epoch, train=train, evaluation_kernel=reference[epoch]["evaluation_kernel"],
                   saved_weights=0, test_access_count=0, evaluations={"ema_fast": m},
                   wall_seconds=3., resources={}, selection=selection)
        logs.append(row)
        rows.append(m | {"epoch": epoch, "evaluation_kernel": row["evaluation_kernel"],
                         "row_order_hash": train["row_order_hash"], "init_hash": identity["init_hash"]})
        a.write_json(attempt / f"epoch_{epoch:03d}.json", row)
    best = a.select_epoch(rows)
    receipt = identity | dict(complete=True, epochs=50, optimizer_steps=1000, exit_code=0,
                              wall_seconds=151.,
                              selected_epoch=best["epoch"], selected_model_hash=best["model_hash"],
                              evaluation_kernel=best["evaluation_kernel"], metrics=a.strict_metrics(best),
                              manifest_sha256=a.sha_file(attempt / "run_manifest.json"),
                              epoch_sha256={str(e): a.sha_file(attempt / f"epoch_{e:03d}.json") for e in range(1, 51)},
                              row_order_hashes=[r["row_order_hash"] for r in rows],
                              row_order_digest=prov.p.expected_order(native_key))
    receipt_path = attempt / "validation_frozen.json"
    a.write_json(receipt_path, receipt)
    return receipt_path, receipt, rows, logs


def check_screening_geometry(folder):
    path, receipt, rows, logs = screening_fixture(folder)
    assert a.load_attempt(path)[0]["optimizer_steps"] == 1000
    ref_key = ("ML_A00", a.A2["ML_A00"], 2022)
    best = a.select_epoch(rows)
    with patch.object(a, "references", return_value=({ref_key: best}, {ref_key: rows}, [], {})):
        gate = a.gate(folder)
        assert gate["profiles"]["ML_A00"]["complete"] and gate["profiles"]["ML_A00"]["parity_passed"]
        assert gate["profiles"]["ML_A00"]["variants"]["A0.5"]["action_gate"]
        assert not gate["profiles"]["KR_R5"]["complete"] and not gate["parity_passed"]
        assert gate["action_gate_variant"] is None
        log_path = path.parent / "epoch_004.json"
        for mutate in (
            lambda row: row["selection"]["decisions"].pop(),
            lambda row: row["selection"]["decisions"][2]["variants"]["A0.5"]["actions"].update(ACTUAL=[1] * 3),
            lambda row: row["selection"]["decisions"][2]["variants"]["B0.5"].update(eligible=False),
            lambda row: row["selection"]["decisions"][0]["counts"].__setitem__(0, 1),
            lambda row: row["train"]["timing"]["scheduled_full"].update(steps=1),
        ):
            malformed = copy.deepcopy(logs[3])
            mutate(malformed)
            a.write_json(log_path, malformed)
            updated = copy.deepcopy(receipt)
            updated["epoch_sha256"]["4"] = a.sha_file(log_path)
            a.write_json(path, updated)
            rejects(lambda: a.gate(folder))
        a.write_json(log_path, logs[3])
        a.write_json(path, receipt)
        for changed in ({"optimizer_steps": 1}, {"source_hash": "wrong"}, {"seed": 2023}, {"arm": "HIST"}):
            a.write_json(path, receipt | changed)
            rejects(lambda: a.gate(folder))


def check_freeze_and_historical_alias(folder):
    sources = {"synthetic": "source"}
    source_hash = a.digest(sources)
    gate_path = folder / "synthetic_gate"
    summary_path = folder / "synthetic_summary"
    gate = dict(study_id=a.STUDY, track_id="T3", source_hash=source_hash, parity_passed=True,
                action_gate_variant="A0.5", formal_launch_authorized=True,
                profiles={p: {"complete": True, "parity_passed": True,
                              "variants": {"A0.5": {"action_gate": True}}} for p in a.PROFILES})
    a.write_json(gate_path, gate)
    roster = [list(k) for k in a.expected_keys()]
    failures = [{"key": roster[0], "attempt": f"retry{i}", "complete": False} for i in range(50)]
    summary = dict(study_id=a.STUDY, track_id="T3", protocol_version=a.PROTOCOL, source_hash=source_hash,
                   gate_sha256=a.sha_file(gate_path), variant="A0.5", reference={}, completed_trajectories=[],
                   failures=failures, pending_roster=roster, expected_roster=roster)
    a.write_json(summary_path, summary)
    def freeze(reason):
        return a.create_freeze(summary, summary_path, a.TRACK / "FREEZE.json", reason, sources, {}, gate_path)
    with patch.object(a, "write_json") as fake_publish:
        rejects(lambda: freeze("budget_exhausted"))
        assert not fake_publish.called
        result = freeze("supervisor_stop")
        assert result["accounted_formal_keys"] == [roster[0]]
        summary["variant"] = "B0.5"
        rejects(lambda: freeze("supervisor_stop"))
    pin = {"validation_per_seed_model_hash": {"2022": "state"}, "validation_per_seed_epoch": {"2022": 4}}
    row = dict(seed="2022", split="test", endpoint_rule="selected", readout="ema_fast", arm_variant="A5_BASE",
               source="historical_r10", inference_passes="0", test_access_count="0", freeze_hash="freeze",
               model_hash="state", selected_model_hash="state", selected_epoch="4", epoch="4")
    ev.validate_historical_test_identity(row, pin, "freeze")
    rejects(lambda: ev.validate_historical_test_identity(row | {"test_access_count": "1"}, pin, "freeze"))
    ev.validate_historical_test_identity(row | {"arm_variant": "A2_LAM_UP", "source": "new_test",
                                               "inference_passes": "1", "test_access_count": "1"}, pin, "freeze")
    rejects(lambda: ev.validate_historical_test_identity(row | {"selected_model_hash": "wrong"}, pin, "freeze"))


def run():
    report = {"cpu_only": True, "synthetic_only": True, "saved_weights": 0, "test_access_count": 0}
    assert len(a.expected_keys()) == len(set(a.expected_keys())) == 50
    report["roster"] = True
    epochs = [metrics(.5 if e not in (3, 9) else .75, e / 100) | {"epoch": e} for e in range(1, 51)]
    best = a.select_epoch(epochs)
    assert best["epoch"] == 3 and best["macro_logloss"] == .03
    rejects(lambda: a.select_epoch(epochs[:-1]))
    rejects(lambda: a.select_epoch(epochs[:-1] + [epochs[0]]))
    broken = copy.deepcopy(epochs)
    del broken[0]["d0t1_auc"]
    rejects(lambda: a.select_epoch(broken), KeyError)
    report["early_tie_same_state_missing"] = True
    reference = dict.fromkeys(a.SEEDS, 0.0)
    candidate = dict(zip(a.SEEDS, (1, 2, 3, 4, 5), strict=True))
    stat = a.paired(candidate, reference)
    expected_sd = math.sqrt(2.5)
    margin = 2.7764451052 * expected_sd / math.sqrt(5)
    assert stat["delta_mean"] == 3 and stat["delta_sd"] == expected_sd
    assert stat["ci95"] == [3 - margin, 3 + margin] and stat["wins"] == 5
    assert a.paired(candidate, reference, higher=False)["losses"] == 5
    assert a.paired({2022: 1}, reference)["complete"] is False
    assert a.paired(reference, reference)["ties"] == 5
    report["paired"] = True
    selected = {("ML_A00", arm, seed): metrics(.7, ll) for arm, ll in (
        ("RANDOM", .6), ("SELF", .5), ("CURRENT", .5)) for seed in a.SEEDS}
    assert a.rank(selected, "ML_A00", ("RANDOM", "SELF", "CURRENT")) == "SELF"
    del selected["ML_A00", "SELF", 2026]
    assert a.rank(selected, "ML_A00", ("RANDOM", "SELF", "CURRENT")) is None
    report["ranking"] = True
    scores = [[[0] * 5, [0.125] * 5, [-0.125] * 5] for _ in range(3)]
    actions = {"HIST": [1, 0, 0], "SELF": [0] * 3, "CURRENT": [0] * 3,
               "SHUFFLE": [0] * 3, "RANDOM": [0] * 3, "ACTUAL": [0] * 3}
    selection = {"domains": [{"active_rows": n, "actual_nonvat_rows": 0} for n in (10, 20, 30)],
                 "decisions": [{"counts": [10, 20, 30],
                                "variants": {"A0.5": {"eligible": True, "actions": actions, "scores": {"HIST": scores}}}}]}
    result = a.decision_summary([{"selection": selection}], "A0.5")
    assert result["eligible_domain_decisions"] == 3 and result["switched_domain_decisions"] == 1
    assert result["hist_switch_rate"] == 1 / 3 and result["hist_simulated_nonvat_active_row_fraction"] == 1 / 6
    assert result["actual_nonvat_active_row_fraction"] == 0 and result["action_gate"]
    assert result["score_distributions"]["all/k1/Q"]["positive"] == 3
    assert result["score_distributions"]["all/k2/Q"]["quantiles"]["0.5"] == -.125
    no_eligible = copy.deepcopy(selection)
    no_eligible["decisions"][0]["variants"]["A0.5"]["eligible"] = False
    assert not a.decision_summary([{"selection": no_eligible}], "A0.5")["action_gate"]
    report["gate_opportunity_and_distributions"] = True
    event = {"source_step": 4, "target_step": 8, "counts": [10, 20, 30], "actions": actions,
             "scores": {rule: [[.125] * 5, [0.] * 5, [0.] * 5] if rule == "HIST" else [[0.] * 5] * 3
                        for rule in actions}}
    event["immediate"] = copy.deepcopy(event["scores"])
    row = {"selection": {"variants": {"A0.5": {"lag": {"events": [event]}}}}}
    lag = a.lag_summary([row], "A0.5")
    assert lag["paired_hist_minus_rule"]["SELF/cross"]["n"] == 3
    assert lag["lag"]["HIST/cross"]["mean"] == .125 / 3
    assert lag["nonvat_lag"]["HIST/cross"]["n"] == 1
    assert lag["paired_hist_minus_rule_hist_switched"]["SELF/cross"]["n"] == 1
    assert lag["nonzero_same_sign_fraction"]["HIST/cross"] == 1.
    event["target_step"] = 12
    rejects(lambda: a.lag_summary([row], "A0.5"))
    report["lag_exact_hop_and_pairs"] = True

    with tempfile.TemporaryDirectory(dir=a.TRACK / "tmp") as folder:
        folder = Path(folder)
        check_screening_geometry(folder / "gate")
        report["complete_force_vat_receipt_and_malformed_gate"] = True
        check_freeze_and_historical_alias(folder)
        report["unique_budget_and_historical_source_identity"] = True
        f, r, claim, done, fail = (folder / n for n in ("freeze", "release", "claim", "done", "failed"))
        endpoint = {"profile": "ML_A00", "arm": "HIST", "seed": 2022, "variant": "A0.5",
                    "mode": "formal", "complete": True, "selected_epoch": 3, "selected_model_hash": "good",
                    "saved_weights": 0, "test_access_count": 0}
        frozen = {"study_id": a.STUDY, "track_id": "T3", "protocol_version": a.PROTOCOL,
                  "main_sha": a.LOCKED_SHA, "split": "validation", "saved_weights": 0,
                  "test_access_count": 0, "trajectories": [endpoint]}
        frozen["freeze_hash"] = a.digest(frozen)
        a.write_json(f, frozen)
        release = {"study_id": a.STUDY, "track_id": "T3", "protocol_version": a.PROTOCOL,
                   "freeze_hash": frozen["freeze_hash"], "freeze_sha256": a.sha_file(f), "executor": "T3",
                   "max_executions": 1, "test_access_count": 0, "consumed": False, "split": "test",
                   "endpoints": [ev.endpoint_id(endpoint)]}
        def permit():
            return ev.authorize(f, r, claim, done, verifier=lambda _: True)
        rejects(permit)
        for changes in ({"freeze_hash": "wrong"}, {"freeze_sha256": "wrong"}, {"executor": "Antigravity"},
                        {"max_executions": 2}, {"consumed": True}, {"endpoints": []},
                        {"endpoints": [ev.endpoint_id(endpoint)] * 2}):
            a.write_json(r, release | changes)
            rejects(permit)
        a.write_json(r, release)
        rejects(lambda: ev.authorize(f, r, claim, done, verifier=lambda _: False))
        assert permit()[2] == [endpoint]
        opens = []
        def opened(dataset):
            opens.append(dataset)
            return "synthetic"
        published = []
        inferred = []
        def fake_infer(*args):
            inferred.append(1)
            return {"metric": 1, "test_access_count": 1, "inference_seconds": 2.}
        def fake_publish(rows):
            published.extend(rows)
            return {"synthetic": str(len(rows))}
        def execute(model, endpoints=(endpoint,)):
            return ev.run_once(frozen, release, endpoints, claim, done, fail, lambda: False,
                               lambda _: model, lambda m: m, opened, fake_infer, fake_publish)
        rejects(lambda: execute("bad"))
        assert opens == [] and claim.exists() and fail.exists() and not done.exists()
        rejects(permit)
        rejects(lambda: execute("good"))
        assert opens == []
        # Independent synthetic claim paths exercise successful publication.
        claim = folder / "synthetic_good_claim"
        fail = folder / "synthetic_good_fail"
        alias = endpoint | {"arm": "SELF"}
        execute("good", (endpoint, alias))
        assert opens == ["movielens"] and done.exists()
        assert len(inferred) == 1 and len(published) == 2
        assert published[0]["test_access_count"] == 1 and published[1]["test_access_count"] == 0
        assert published[1]["inference_seconds"] == 0 and published[1]["inference_passes"] == 0
        assert published[1]["inference_source"] == "same_verified_state"
        rejects(lambda: execute("good"))
        assert opens == ["movielens"]
    report["authorization_wrong_digest_executor_repetition"] = True
    report["replay_mismatch_pre_open"] = True
    report["one_shot_synthetic_success"] = True
    return report


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))

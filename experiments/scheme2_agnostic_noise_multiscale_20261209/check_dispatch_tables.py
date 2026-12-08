"""Small CPU fixtures for the Scheme 2 scheduling and inferential boundaries."""
from decimal import Decimal as D
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import build_tables as t
import dispatch as d


def check_dispatch():
    card = dict(used_mib=6000, total_mib=10000, free_mib=4000, cuda_usable_mib=9940, power_w=50, limit_w=100)
    arm = d.HG0
    def decision(card, workers=(), ram=.2, retry=0):
        return d.admission(card, ram, workers, {}, arm, retry)["reason"]
    assert decision(card) == "admit"
    assert decision(dict(card, power_w=85)) == decision(dict(card, used_mib=8500)) == "current_resource_gate"
    assert decision(card, ram=.9) == "current_resource_gate"
    def worker(used):
        return SimpleNamespace(arm=arm, current=used, retry_mib=0)
    assert decision(card,[worker(0)]) == "pending_driver_allocation"
    assert decision(card,[worker(620)]) == "admit"
    assert decision(card,[worker(7900)]) == "session_residency_fit"
    assert decision(dict(card,free_mib=80)) == "physical_residency_fit"
    assert decision(dict(card,cuda_usable_mib=6050)) == "physical_residency_fit"
    assert decision(card,[worker(8192-d.estimate(arm,{}))]) == "admit"
    assert decision(card,retry=9000) == "session_residency_fit"
    assert len({(arm, seed) for arm in d.ARMS for seed in d.SEEDS}) == 15
    for arm in d.ARMS:
        cmd = d.command(arm,2024,Path("/tmp/example"))
        args = dict(zip(cmd[3::2],cmd[4::2]))
        assert args["--weight-decay"] == ("0" if arm == d.HG0 else "0.00001")
        assert args["--alpha"] == "0.5" and args["--eval-batch-size"] == ("40960" if arm == d.M3 else "512")


def check_diagnostics(directory):
    attempts = {}
    fixed = [{"row_digest": "batch1"}, {"row_digest": "batch2"}]
    for seed in t.SEEDS:
        attempt = attempts[t.M3,seed] = directory / str(seed)
        attempt.mkdir()
        t.publish_json(attempt / "epoch_001.json", {"fixed_e1_batches": fixed})
        t.publish_json(attempt / "_SUCCESS.json", {"diagnostics": {str(e): "COMPLETE" for e in t.ANCHORS}})
    def emit(seed, e, s1_status="PASS", negative_g=False):
        path = attempts[t.M3,seed] / "diagnostics" / f"e{e}"
        path.mkdir(parents=True, exist_ok=True)
        n = 256 if s1_status == "S1_UNRESOLVED" else 64
        counts = {act: (1 if act in ("CLEAN","V-EXACT") else n) for act in t.ACTS}
        base = D(".60") + D(e)/1000
        gains = {"TRUE": D("-.0001") if negative_g else D(".001"),
                 "V-EXACT": D(0) if s1_status == "DEGENERATE" else D(".00070")}
        actions = {act: dict(macro_auc=str(base+gains.get(act, 0)), macro_logloss=".4",
                             d1t0_auc=str(base), d1t1_auc=str(base+(D(".002") if gains.get(act) == D(".00070") else 0)))
                   for act in t.ACTS}
        t.publish_json(path / "receipt.json", dict(status="COMPLETE", s1_status=s1_status, test_access_count=0,
                       anchor=dict(seed=seed, epoch=e, global_step=e*1960, row_digest="batch1", row_digest_b2="batch2"),
                       before={"live":"unchanged"}, after={"live":"unchanged"}, state_equal=True, counts=dict(s2_steps=counts)))
        t.publish_json(path / "s1.json", dict(status=s1_status, fit_draws=n, looks=[{"status":s1_status}],
                       fit={"groups":{"shared_embedding":{"positive_variance_support":int(s1_status != "DEGENERATE")}}}))
        t.publish_json(path / "s2.json", dict(status="COMPLETE", K=n, actions=actions, draws={a: [0]*k for a,k in counts.items()}))

    def measure(s1_status, negative_g=False):
        for seed in t.SEEDS:
            for epoch in t.ANCHORS:
                emit(seed, epoch, s1_status, negative_g)
        anchors, raw, audit = t.load_diagnostics(attempts)
        rows, deltas, stats, gate = t.s2_statistics(anchors, audit)
        assert len(raw) == 75 and len(rows) == 5 and len(deltas) == 25
        assert all(r["n_anchors"] == 3 for r in rows)
        return gate, stats, audit

    gate, stats, _ = measure("PASS")
    assert gate == "PASS" and stats["P_minus_70G"]["mean"] == 0 and stats["J"]["ci95_lo"] == D(".001")
    assert measure("PASS", negative_g=True)[0] == "FAIL"
    gate, stats, audit = measure("S1_UNRESOLVED")
    assert gate == "PRECISION_PENDING" and stats["J"]["ci95_lo"] > 0
    assert all(row["evidence"] == gate and row["K"] == 256 for row in audit)
    gate, stats, audit = measure("DEGENERATE")
    assert gate == "FAIL" and stats["P"]["mean"] == 0
    assert all(row["evidence"] == "DEGENERATE" and row["shared_fit"]["positive_variance_support"] == 0 for row in audit)
    path = attempts[t.M3,2026] / "diagnostics" / "e30"
    (path / "s1.json").unlink()
    anchors, raw, audit = t.load_diagnostics(attempts)
    rows, _, stats, gate = t.s2_statistics(anchors, audit)
    assert len(raw) == 75 and len(rows) == 5 and stats["G"]["n"] == 5
    assert gate == "MISSING_RESPONSE" and audit[-1]["evidence"] == gate
    # Keep both observed action means and their contrast from a partially recovered anchor.
    partial = t.read_json(path / "s2.json")
    partial.update(status="INCOMPLETE", actions={a:partial["actions"][a] for a in ("CLEAN","TRUE")},
                   draws={"CLEAN":[0], "TRUE":[0,0]})
    t.publish_json(path / "s2.json", partial)
    (path / "receipt.json").unlink()
    anchors, raw, audit = t.load_diagnostics(attempts)
    rows, deltas, stats, gate = t.s2_statistics(anchors, audit)
    assert len(raw) == 72 and len(rows) == 5 and len(deltas) == 25 and len(anchors) == 14
    assert raw[-1]["seed"] == 2026 and raw[-1]["action"] == "TRUE" and raw[-1]["measured_draws"] == 2
    assert audit[-1]["G"] == D(".001") and "P" not in audit[-1]
    assert rows[-1]["epochs"] == [5,15] and rows[-1]["n_anchors"] == 2
    assert not stats and gate == "MISSING_RESPONSE" and audit[-1]["evidence"] == gate
    for e in (5,15):
        (attempts[t.M3,2026] / "diagnostics" / f"e{e}" / "s2.json").unlink()
    anchors, _, audit = t.load_diagnostics(attempts)
    rows, _, stats, gate = t.s2_statistics(anchors, audit)
    assert len(rows) == 4 and not stats and gate == "MISSING_RESPONSE"


def check_tables():
    values = [D(x) for x in ["-.001","0",".001",".002",".003"]]
    out = t.summary(values)
    assert out["mean"] == D(".001") and out["wins"] == 3 and out["without_2022"] == D(".0015")
    assert abs(out["ci95_hi"]-(out["mean"]+D("2.7764451052")*out["sd"]/D(5).sqrt())) < D("1e-24")
    assert t.summary(values,loss=True)["wins"] == 1
    assert t.peak([dict(epoch=2,macro_auc=".700000000001"),dict(epoch=1,macro_auc=".7")])["epoch"] == 2
    assert t.peak([dict(epoch=2,macro_auc=".7"),dict(epoch=1,macro_auc=".7")])["epoch"] == 1

    def five(v):
        return t.summary([D(v)]*5)
    index = {}
    for arm in t.ARMS:
        index["selected",arm+"/ms_fast","macro_auc"] = five(".0002")
        index["selected",arm+"/ms_fast","macro_logloss"] = five("0")
        index["selected",arm+"/ms_param","macro_auc"] = five(".00001")
    index["selected",t.HG1+"/ms_historical_hg_online","macro_auc"] = five(".00299")
    primary = {(arm,mode): D(".7") for arm in t.ARMS for mode in (t.MS,t.FAST)}
    for pending in ("MISSING_RESPONSE","PRECISION_PENDING"):
        decision = t.routing(index,primary,pending)
        assert decision["status"] == "TECHNICAL_PENDING" and decision["S2"] is None and not decision["proposed_ML_arms"]
    assert t.routing(index,primary,"FAIL")["status"] == "STOP"
    index["selected",t.M3+"/ms_fast","macro_auc"] = five(".0008")
    assert t.routing(index,primary,"FAIL")["status"] == "NO_PROMOTION"
    assert t.routing(index,primary,"PASS")["frozen_readout"] == t.FAST
    index["selected",t.M3+"/ms_fast","macro_auc"] = five(".001")
    for s2_status in ("FAIL","PRECISION_PENDING","MISSING_RESPONSE"):
        route = t.routing(index,primary,s2_status)
        assert route["any_A"] and route["frozen_readout"] == t.MS and route["selected_hg_control"] == t.HG0
        assert len(route["proposed_ML_arms"]) == 3 and route["expected_additional_trajectories"] == 15
        assert not route["proposed_KR_preconditioned_controls"] and route["ML_optimizer"] == "ordinary_adam"
        assert route["status"] == "PROMOTE_PENDING_BRANCH_FREEZE_AND_REVIEW"
    assert t.routing(index,primary,"PASS")["expected_additional_trajectories"] == 25
    index["selected",t.M3+"/ms_param","macro_auc"] = five("0")
    assert not t.routing(index,primary,"FAIL")["any_A"]
    index["selected",t.M3+"/ms_param","macro_auc"] = five(".00001")
    index["selected",t.M3+"/ms_fast","macro_auc"] = five(".0005")
    index["selected",t.M3+"/ms_fast","macro_logloss"] = t.summary([D("-.0015")]*5,loss=True)
    assert t.routing(index,primary,"FAIL")["A"][t.M3]["joint_entry"]


def check_pairing():
    terms = dict(t.contrast_terms())
    required = {(a,m) for spec in terms.values() for a,m,_ in spec}
    groups = {}
    for arm, mode in required:
        best_epoch = 3 if mode == t.MS else 12
        for seed in t.SEEDS:
            groups[arm,mode,seed] = [
                dict(arm=arm, readout=mode, epoch=e,
                     **{k: (".65" if mode == t.MS else ".60") if e == best_epoch else ".50"
                        for k in t.METRICS}) for e in t.EPOCHS]
    stages, raw, stats, index = t.paired(groups)
    assert len(raw) == 51*len(terms)*5 and len(stats) == 3*len(terms)*len(t.METRICS)
    assert stages["selected"][t.M3,t.MS,2022]["epoch"] == 3
    assert index["selected",t.M3+"/ms_fast","macro_auc"]["mean"] == D(".05")
    assert index["E10",t.M3+"/ms_fast","macro_auc"]["mean"] == 0
    assert index["selected","hg_wd/ms_fast_interaction","macro_auc"]["mean"] == 0


def check_replay():
    seed = 2022
    groups, manifests = {}, {}
    for arm, historical in ((t.M3,t.OLD_M3), (t.HG0,t.OLD_HG)):
        history = t.source.historical_run(arm,seed)
        manifests[historical,seed] = history.manifest
        manifests[arm,seed] = dict(history.manifest, initial_rng_hash="fixture")
        for mode in (t.ONLINE,t.FAST):
            rows = [history.epochs[e][mode] for e in t.EPOCHS]
            groups[historical,mode,seed] = rows
            groups[arm,mode,seed] = [dict(row) for row in rows]
    hg = manifests[t.HG0,seed]
    manifests[t.HG1,seed] = dict(hg, config=dict(hg["config"], weight_decay=1e-5, sensitivity=False))
    for mode in (t.ONLINE,t.FAST):
        groups[t.HG1,mode,seed] = groups[t.HG0,mode,seed]

    def reject(message):
        try:
            t.replay_audit(groups,manifests)
        except ValueError as exc:
            assert message in str(exc), exc
        else:
            raise AssertionError(f"Expected replay rejection: {message}")

    with patch.object(t,"SEEDS",(seed,)):
        current = manifests[t.M3,seed]
        historical = manifests[t.OLD_M3,seed]
        assert t.replay_audit(groups,manifests)[0]["status"] == "EXACT_REPLAY"
        current["device_uuid"] = "other-3090-uuid"
        changed = groups[t.M3,t.ONLINE,seed][0]
        changed["model_hash"] = "0"*64
        row = t.replay_audit(groups,manifests)[0]
        assert row["status"] == "NUMERIC_REPLAY" and row["max_abs_metric_delta"] == 0
        assert json.loads(row["hardware_library_difference"]) == {
            "device_uuid": {"historical":historical["device_uuid"], "current":current["device_uuid"]}}
        with patch.dict(current, device_uuid=historical["device_uuid"]):
            reject("matching runtime")
        with patch.dict(changed, macro_logloss=changed["macro_logloss"]+.000002):
            reject("metric tolerance")
        with patch.dict(changed, ema_updates=0):
            reject("update budget")
        with patch.dict(changed, train_objective={k:v+.000002 for k,v in changed["train_objective"].items()}):
            reject("training objective")
        with patch.dict(changed, macro_auc=1.0):
            reject("peak replay")


def check_export_closure(directory):
    runs = directory / "runs" / t.M3 / "s2022" / "attempt1"
    runs.mkdir(parents=True)
    for receipt in ({"run_closure_sha256":"previous"}, {}):
        t.publish_json(runs / "_SUCCESS.json", receipt)
        with (patch.object(t,"REPORT",directory), patch.object(t.source,"verified_run_closure",return_value="approved") as verify,
              patch.object(t,"load_references",return_value=({}, {}, {}))):
            try:
                t.build()
            except ValueError as exc:
                assert "completion run closure differs" in str(exc), exc
            else:
                raise AssertionError("Expected export rejection for stale completion")
            verify.assert_called_once_with()


if __name__ == "__main__":
    check_dispatch()
    check_tables()
    check_pairing()
    check_replay()
    with TemporaryDirectory() as directory:
        check_diagnostics(Path(directory))
        check_export_closure(Path(directory))
    print("PASS dispatcher, paired statistics, diagnostic coverage, stage gates, historical replay and export closure")


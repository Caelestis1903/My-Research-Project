"""Exercise table arithmetic, receipt checks and the sealed Test gate with invented data."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_tables as t


def scores(auc, domain=None):
    values = {}
    for d in range(3) if domain is None else (domain,):
        for task in range(2):
            cell = f"d{d}t{task}"
            values.update({cell+"_auc": auc, cell+"_logloss": 1-auc,
                           cell+"_count": 10*(d+1), cell+"_positive": d+1})
    if domain is None:
        values.update(macro_auc=auc, macro_logloss=1-auc,
                      pooled_task_mean_auc=auc+.01, pooled_logloss=1-auc,
                      task0_pooled_auc=auc+.01, task1_pooled_auc=auc+.01,
                      task0_pooled_logloss=1-auc, task1_pooled_logloss=1-auc)
    return values


def test_normalization():
    values = t.normalize(scores(.6), full=True)
    assert values["domain2_macro_count"] == 60 and values["domain2_macro_positive_rate"] == .1
    assert math.isclose(values["sample_weighted_cell_auc"], .6)
    assert values["pooled_task_mean_auc"] == .61
    domain = t.normalize(scores(.6, 2), 2, full=True)
    assert domain["domain2_macro_auc"] == .6 and "macro_auc" not in domain
    assert "pooled_task_mean_auc" not in domain
    sparse = t.normalize({"d0t0_n": 10, "d0t0_positives": 3})
    assert sparse["d0t0_positive_rate"] == .3
    assert "pooled_task_mean_auc" not in sparse


def test_statistics():
    base = dict(source="EXP088", scope="formal", role="primary", dataset="kuairand", model="MPT-Rec",
                config=".001", readout="selected", split="validation", stage="historical")
    pairs = []
    endpoints = []
    for seed, d in zip(t.SEEDS, (-.02, -.01, 0., .01, .02)):
        old = base | dict(key=f"old-{seed}", seed=seed, endpoint_id=f"old-{seed}", **t.normalize(scores(.6)))
        new = old | dict(stage="extended", endpoint_id=f"new-{seed}") | t.normalize(scores(.6+d))
        endpoints.extend((old, new))
        pairs.extend(t.differences(new, old, "extended_minus_historical"))
    summary = next(r for r in t.paired_summary(pairs) if r["measure"] == "macro_auc")
    assert summary["n"] == 5 and summary["wins"] == summary["losses"] == 2 and summary["ties"] == 1
    assert math.isclose(summary["sample_sd"], math.sqrt(.001/4))
    assert math.isclose(summary["t95_high"], t.T95*summary["sample_sd"]/math.sqrt(5))
    ll = next(r for r in t.paired_summary(pairs) if r["measure"] == "macro_logloss")
    assert ll["wins"] == ll["losses"] == 2
    assert not t.paired_summary([r for r in pairs if r["seed"] != 2026])
    assert len(t.score_summary(endpoints)) > 0
    assert not t.score_summary(endpoints[:2])


def write(path, value):
    path.write_text(json.dumps(value))


def test_attempt_loop(root):
    job = dict(key="synthetic", kind="baseline", role="primary", source="EXP088",
               dataset="kuairand", model="MPT-Rec", seed=2022, original_cap=2, selected_epoch=2,
               original_config={"min_epochs": 1, "patience": 3}, last_epoch=2, reuse=False)
    rows = []
    for cap, last, peak in ((52,52,52),(102,56,53)):
        path = root / "runs" / job["key"] / f"attempt_{cap}"
        path.mkdir(parents=True)
        curve = []
        for epoch in range(1,last+1):
            auc = .5+min(epoch,peak)/1000
            curve.append(dict(event="validation", epoch=epoch, metrics=scores(auc),
                              best_epoch=min(epoch,peak), strict_nonimprovements=max(0,epoch-peak),
                              state_sha256=[f"state{epoch}"],
                              training=[{"route":"mdmt","optimizer_calls":1,"effective_lr":.001,
                                         "native_stages":[{"stage":"warmup","route":"mdmt",
                                                           "optimizer_calls":2}]}]))
        log=path/"events.jsonl"
        log.write_text("".join(json.dumps(e)+"\n" for e in curve))
        parity = {"exact":True,"covered_epochs":2}
        write(path/"prefix_parity.json",parity)
        receipt=job | dict(status="COMPLETE",cap=cap,last_epoch=last,selected_epoch=peak,
            schedule_horizon=2,config=job["original_config"],validation=curve[peak-1]["metrics"],
            last_validation=curve[-1]["metrics"], prefix_verified=True,
            state_sha256=curve[peak-1]["state_sha256"],
            prefix_selected={"epoch":2,"validation":curve[1]["metrics"]},
            stop_reason="max_budget" if cap==last else "patience", events_sha256=t.sha(log),
            prefix_parity_sha256=t.sha(path/"prefix_parity.json"))
        file=path/"FIT_COMPLETE.json"
        write(file,receipt)
        rows.append(dict(key=job["key"],path=str(path),cap=cap,receipt_sha256=t.sha(file),status="complete",
                         selected_epoch=peak,last_epoch=last,stop_reason=receipt["stop_reason"],
                         accepted_final=peak<last,
                         prefix_disposition={"disposition":"exact","prefix_verified":True}))
        if peak==last:
            rows[-1]["next_cap"]=cap+50
    write(root/"runs/extension_path.json",rows)
    tables,accepted=t.load_attempts(root,{job["key"]:job})
    assert accepted[job["key"]]["receipt"]["cap"]==102
    assert len(tables["validation_epochs"])==108
    assert len(tables["native_stages"])==108
    assert tables["extension_path"][1]["b_before_H"]
    rows[1]["cap"]=152
    write(root/"runs/extension_path.json",rows)
    try:
        t.load_attempts(root,{job["key"]:job})
    except ValueError as e:
        assert "+50" in str(e)
    else:
        raise AssertionError("Skipped cap accepted")


def test_sealed_gate(root):
    manifest=root/"manifest.json"
    write(manifest,{})
    try:
        t.verify_test_gate(root,manifest,None)
    except ValueError:
        pass
    else:
        raise AssertionError("Missing freeze accepted")
    selections={}
    ram={}
    for seed in range(13):
        key=f"synthetic-{seed}"
        item=dict(payload_sha256=f"payload{seed}",state_sha256=[f"state{seed}"],selected_epoch=2)
        selections[key]={"receipt":item|dict(role="primary"),"receipt_sha256":f"receipt{seed}"}
        ram[key]=item|dict(receipt_sha256=f"receipt{seed}",verified=True)
    freeze=dict(session="synthetic",selections=selections,manifest_sha256=t.sha(manifest))
    fp=root/"VALIDATION_SELECTION_FROZEN.json"
    write(fp,freeze)
    rp=root/"RAM_READBACK.json"
    write(rp,dict(session="synthetic",selections=ram,verified=True,freeze_sha256=t.sha(fp)))
    claim=dict(status="TEST_ACCESS_CLAIMED",session="synthetic",freeze_sha256=t.sha(fp),
               ram_readback_sha256=t.sha(rp),manifest_sha256=t.sha(manifest),
               actual_selected_ram_get_hash_verified=True,split="test")
    cp=root/"TEST_ACCESS.json"
    write(cp,claim)
    assert t.verify_test_gate(root,manifest,freeze)==claim
    write(rp,{})
    try:
        t.verify_test_gate(root,manifest,freeze)
    except ValueError:
        pass
    else:
        raise AssertionError("Tampered readback accepted")


def test_numbered_failures(root):
    claim=dict(freeze_sha256="freeze",session="session")
    indexed={"one":{}}
    write(root/"one.json",dict(source="new_test"))
    write(root/"one.claim.json",{})
    failure=dict(key="one",error="synthetic pre-inference failure",**claim,
                 inference_claimed=False,result_published=False)
    write(root/"one.failure_1.json",failure)
    write(root/"one.failure_2.json",failure)
    assert set(t.test_result_files(root,indexed,claim))=={"one"}
    write(root/"one.failure_2.json",failure | dict(inference_claimed=True))
    try:
        t.test_result_files(root,indexed,claim)
    except ValueError:
        pass
    else:
        raise AssertionError("Unresolved claimed endpoint accepted")
    write(root/"one.failure_2.json",failure | dict(inference_claimed=True,result_published=True))
    assert set(t.test_result_files(root,indexed,claim))=={"one"}
    (root/"one.json").unlink()
    try:
        t.test_result_files(root,indexed,claim)
    except ValueError:
        pass
    else:
        raise AssertionError("Missing successful endpoint accepted")


def test_registered_pairing():
    rows=[]
    for dataset in t.inventory.DATASETS:
        for seed in t.SEEDS:
            for stage in ("historical","extended"):
                base=dict(dataset=dataset,seed=seed,stage=stage,split="test",scope="formal",
                          role="primary",**t.normalize(scores(.6),full=True))
                for model in t.inventory.BASELINES:
                    key=f"{model}/{dataset}/{seed}/{stage}"
                    rows.append(base|dict(source="EXP088",model=model,config=".001",readout="selected",
                                          key=key,endpoint_id=key))
                for arm,readout in t.HISTORICAL:
                    key=f"{arm}/{readout}/{dataset}/{seed}/{stage}"
                    rows.append(base|dict(source="EXP068",model=arm,config=arm,readout=readout,
                                          key=key,endpoint_id=key))
    assert len(t.formal_panel(rows,"test"))==360
    pairs=t.registered_pairs(rows)
    registered=[p for p in pairs if p["comparison"]=="registered" and p["region"] in ("macro",*t.CELLS)]
    variants=[p for p in pairs if p["comparison"]=="registered_mgoe_variant"
              and p["region"] in ("macro",*t.CELLS)]
    assert len(registered)==2940*2 and len(variants)==1120*2
    assert len(t.paired_summary(registered))==588*2
    try:
        t.formal_panel(rows[1:],"test")
    except ValueError:
        pass
    else:
        raise AssertionError("Incomplete panel accepted")


if __name__=="__main__":
    test_normalization()
    test_statistics()
    with TemporaryDirectory() as directory:
        test_attempt_loop(Path(directory))
    with TemporaryDirectory() as directory:
        test_sealed_gate(Path(directory))
    with TemporaryDirectory() as directory:
        test_numbered_failures(Path(directory))
    test_registered_pairing()
    print("PASS: scalar normalization, paired statistics, complete five-seed roster, +50 retry path, synthetic authorization gate")

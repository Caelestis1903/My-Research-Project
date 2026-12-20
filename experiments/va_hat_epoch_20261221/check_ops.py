"""Small CPU-only checks of supervisor receipts, custody, admission and Test gates."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import json
import os

import numpy as np
import torch

from . import baseline_worker as b, dispatch as d, selection as s, test_evaluation as t


def rejects(call):
    try:
        call()
    except (ValueError, PermissionError, FileExistsError, RuntimeError):
        return
    raise AssertionError("Invalid input accepted")


def check_caps_and_admission():
    assert s.next_cap(dict(selected_epoch=50, last_epoch=50, cap=50)) == 100
    assert s.next_cap(dict(selected_epoch=75, last_epoch=75, cap=75)) == 125
    assert s.next_cap(dict(selected_epoch=100, last_epoch=100, cap=100)) == 150
    assert s.next_cap(dict(selected_epoch=48, last_epoch=50, cap=50)) is None
    rejects(lambda: s.next_cap(dict(selected_epoch=40, last_epoch=40, cap=50)))
    job = dict(key="synthetic", kind="baseline", model="MPT-Rec", dataset="movielens",
               seed=2022, original_config={"batch_size": 2}, reuse=False)
    other = job | {"key": "second", "model": "SDSP"}
    cls = d.mem_class(job)
    capacity = d.Capacity({"gpu0": 9500, "gpu1": 9500}, {cls: 1000})
    card = dict(index=0, used_mib=8499, total_mib=10000, power_w=84.99, limit_w=100, pids={})
    assert d.current_ok(card, .8999)
    assert not d.current_ok(card | {"used_mib": 8500}, .89)
    assert not d.current_ok(card | {"power_w": 85}, .89)
    assert not d.current_ok(card, .90)
    assert capacity.fit("gpu0", card, [], job)
    assert not capacity.fit("gpu0", card | {"used_mib": 8501}, [], job)
    # Physical fit uses usable capacity, without another projected 85% gate.
    card = card | {"used_mib": 8100}
    assert capacity.fit("gpu0", card, [], job)
    worker = d.Lease(job, 60, "gpu0", Path("."), SimpleNamespace(pid=123), None,
                     ready=True, resident_mib=800, peak_mib=1000)
    card = card | {"used_mib": 8200, "pids": {123: 800}}
    assert capacity.fit("gpu0", card, [worker], job)
    worker.ready = False
    assert not capacity.fit("gpu0", card, [worker], job)
    worker.ready = True
    assert not capacity.fit("gpu0", card, [worker], other)
    assert capacity.fit("gpu1", card | {"pids": {}, "used_mib": 10}, [], other)
    cards = {"gpu0": card | {"power_w": 90}, "gpu1": card | {"pids": {}, "used_mib": 500}}
    assert d.choose(cards, .4, [worker], capacity, {"synthetic": 60}, {"synthetic": job}) == ("synthetic", "gpu1")


def check_custody_and_prefix(root):
    job = dict(key="synthetic", kind="baseline", role="primary", model="MPT-Rec",
               dataset="movielens", seed=2022, lr=.001, original_cap=1,
               original_config=dict(max_epochs=1, min_epochs=1, patience=1),
               data_identity={"synthetic": True}, source_sha256="synthetic_source",
               validation_events_sha256="synthetic_events")
    state = {"weight": torch.tensor([1., 2.])}
    hashes = [b.exp068.state_digest(state)]
    routes = [{"route": 0, "domain": None, "task": None, "route_seed": 2022}]
    metrics = {"macro_auc": .7}
    static = ({},)
    payload = dict(key=job["key"], cap=51, epoch=1, model=job["model"], dataset=job["dataset"],
                   seed=job["seed"], lr=job["lr"], config=job["original_config"],
                   state_sha256=hashes, data_identity=job["data_identity"],
                   source_sha256=job["source_sha256"], routes=routes, validation=metrics,
                   selected_masks=None, selected_states=({"model":state,"steps":1,
                   "rng":(np.array([1,2], dtype=np.int32), torch.tensor([2]))},),
                   nonpersistent=static)
    receipt = dict(key=job["key"], kind="baseline", role="primary", status="COMPLETE",
                   dataset=job["dataset"], model=job["model"], seed=2022, lr=.001,
                   original_cap=1, cap=51, schedule_horizon=1, selected_epoch=1, last_epoch=2,
                   validation=metrics, last_validation=metrics, stop_reason="patience",
                   prefix_verified=False, config=job["original_config"],
                   source_sha256=job["source_sha256"], data_identity=job["data_identity"],
                   historical_events_sha256=job["validation_events_sha256"], state_sha256=hashes,
                   selected_masks=None, selected_steps=[1], routes=routes,
                   nonpersistent_sha256=[b.payload_digest(x) for x in static],
                   payload_sha256=b.payload_digest(payload))
    # Pipe round trip must preserve typed arrays, tuples, and CPU tensors.
    read_fd, write_fd = os.pipe()
    with ThreadPoolExecutor(max_workers=1) as pool:
        received = pool.submit(s.receive, read_fd)
        s.deposit(write_fd, payload)
        actual = received.result(timeout=10)
    assert type(actual["selected_states"]) is tuple
    assert isinstance(actual["selected_states"][0]["rng"][0], np.ndarray)
    assert b.verify_payload(receipt, actual)
    actual["selected_states"][0]["model"]["weight"][0] = 7
    rejects(lambda: b.verify_payload(receipt, actual))
    with (root / "events.jsonl").open("w") as stream:
        for epoch in (1,2):
            stream.write(json.dumps(dict(event="validation", epoch=epoch, metrics=metrics,
                         best_epoch=1, strict_nonimprovements=epoch-1, state_sha256=hashes))+"\n")
    s.write(root / "prefix_parity.json", {"exact":False})
    receipt.update(events_sha256=s.sha(root/"events.jsonl"),
                   prefix_parity_sha256=s.sha(root/"prefix_parity.json"))
    s.write(root/"FIT_COMPLETE.json", receipt)
    assert s.verify_attempt(job,51,root,payload) == receipt
    assert s.prefix_disposition(job,root,receipt) is None
    s.write(root/"PREFIX_REVIEW.json", dict(verdict="PASS", reviewer="synthetic-independent",
            blocking_issues_resolved=True, receipt_sha256=s.sha(root/"FIT_COMPLETE.json"),
            prefix_parity_sha256=s.sha(root/"prefix_parity.json"),
            disposition="accepted_same_protocol_nondeterminism", reason="synthetic fixture"))
    assert s.prefix_disposition(job,root,receipt)["disposition"] == "accepted_same_protocol_nondeterminism"
    # A changed prefix invalidates the independent review.
    s.write(root/"prefix_parity.json", {"exact":False,"changed":True})
    rejects(lambda: s.prefix_disposition(job,root,receipt))


def check_gate(root):
    freeze_path = root/"VALIDATION_SELECTION_FROZEN.json"
    readback_path = root/"RAM_READBACK.json"
    claim_path = root/"TEST_ACCESS.json"
    manifest_path = root/"trigger_manifest.json"
    review = root/"inventory_review.json"
    manifest = {"schema_version":1}
    s.write(manifest_path,manifest)
    s.write(review,{})
    g_start = str(s.P / "g_start.md")
    frozen = dict(status="VALIDATION_SELECTION_FROZEN", session="synthetic", policy="P",
                  test_access_count=0, main_release={}, sources={g_start:"synthetic"},
                  manifest_path=str(manifest_path), manifest_sha256=s.sha(manifest_path),
                  review_path=str(review), review_sha256=s.sha(review), selections={})
    stopped = lambda: None
    with (patch.object(t,"REPORT",root), patch.object(s,"verify_pins"),
          patch.object(t,"main_release",return_value={}),
          patch.object(s,"certify_inventory",return_value=(manifest,{}))):
        rejects(lambda: t.require_claim({},stopped))
        s.write(freeze_path,frozen)
        # Incomplete RAM readback leaves Test sealed.
        s.write(readback_path,dict(session="synthetic",freeze_sha256=s.sha(freeze_path),
                                   selections={"missing":{}},verified=True))
        rejects(lambda: t.authorize(frozen,manifest,{}, {},stopped))
        assert not claim_path.exists()
        s.write(readback_path,dict(session="synthetic",freeze_sha256=s.sha(freeze_path),
                                   selections={},verified=True))
        rejects(lambda: t.authorize(frozen,manifest,{}, {},lambda:"stop"))
        assert not claim_path.exists()
        claim = t.authorize(frozen,manifest,{}, {},stopped)
        t.require_claim(claim,stopped)
        rejects(lambda: t.require_claim(dict(claim),stopped))
        rejects(lambda: t.authorize(frozen,manifest,{}, {},stopped))
        rejects(lambda: t.require_claim(claim,lambda:"stop"))
        s.write(readback_path,{"changed":True})
        rejects(lambda: t.require_claim(claim,stopped))
    t._live_claim = None


def check_inference_claim_boundary(root):
    """Exercise the actual worker preparation/claim boundary with invented state."""
    identity = {"split_row_fingerprints":{"test":"synthetic"}}
    receipt=dict(key="one",source_sha256="source",data_identity=identity,state_sha256=["new"],
                 validation={},selected_epoch=2)
    payload=dict(model="MPT-Rec",dataset="movielens",seed=2022,epoch=2,features=[],data_identity=identity,
                 config={"batch_size":2})
    old=dict(model="MPT-Rec",dataset="movielens",seed=2022,lr=.001,epoch=1,metrics={},
             receipt_path="old",receipt_sha256="old-receipt",selection_sha256="old-selection",
             authorization_sha256="old-auth",state_sha256=["old"])
    original=dict(source={"sha256":"source"},data_identity=identity,backend={},population={"features":[]},
                  dataset="movielens")
    states={"one":payload}
    claim=dict(freeze_sha256="freeze",session="session")
    frozen={"selections":{"one":{"receipt":receipt}}}
    job={"one":{"key":"one"}}
    directory=root/"test_results"
    def execute():
        return t.evaluate_all({},frozen,job,states,claim,lambda:None,
                              lambda *args:"cpu",lambda *args,**kwargs:None)
    def score(*args,**kwargs):
        assert (directory/"one.claim.json").is_file()
        return {},{}
    with (patch.object(t,"REPORT",root),patch.object(t,"require_claim"),
          patch.object(t,"historical_pool",return_value={"one":old}),
          patch.object(t,"scoring_identity",side_effect=lambda row:tuple(row["state_sha256"])),
          patch.object(t,"load_arrays",return_value=()),
          patch.object(b,"verify_payload"),patch.object(b,"archive",return_value=original),
          patch.object(b,"verify_backend",return_value={}),patch.object(b,"verify_arrays"),
          patch.object(b,"FitPopulation",return_value=SimpleNamespace(_arrays=lambda split:())),
          patch.object(b,"Packed",return_value=object()),
          patch.object(b,"restore_scoring_members",side_effect=RuntimeError("synthetic restoration failure")) as restore,
          patch.object(b,"model_hashes",return_value=["new"]),
          patch.object(b.r,"evaluate",side_effect=score) as evaluator):
        assert execute()["errors"]
        assert "one" in states and not (directory/"one.claim.json").exists() and evaluator.call_count==0
        failure=s.read(directory/"one.failure_1.json")
        assert failure["inference_claimed"] is False and failure["result_published"] is False
        restore.side_effect=None
        restore.return_value=[]
        # The resumed endpoint reaches exactly one evaluator call.
        assert execute()["inference_count"]==1 and evaluator.call_count==1
        assert (directory/"one.json").exists() and not states
        assert execute()["inference_count"]==1 and evaluator.call_count==1


def main():
    check_caps_and_admission()
    with TemporaryDirectory() as directory:
        check_custody_and_prefix(Path(directory))
    with TemporaryDirectory() as directory:
        check_gate(Path(directory))
    with TemporaryDirectory() as directory:
        check_inference_claim_boundary(Path(directory))
    print("PASS: cap repetition, independent GPU admission and physical fit, typed RAM pipe, receipt/prefix checks, one-shot Test gate")


if __name__ == "__main__":
    main()

"""Constructed-number and synthetic-module checks of diagnostic and aggregation contracts."""

import csv
import gzip
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from . import build_tables as tables, diagnostics, models, provenance as p
from .worker import BIN_EDGES


def synthetic_dose():
    return [dict(d=d, n=n, raw_grad_norm_mean=.5, zero_count=0, zero_frac=0.,
                 clamped_count=0, clamped_frac=0., radius_mean=.1, relative_radius_mean=1.,
                 mean_abs_adv_difference=.1,
                 relative_radius_bins=[dict(lower=lo, upper=hi, count=n if i == 8 else 0)
                                       for i, (lo, hi) in enumerate(zip(BIN_EDGES, (*BIN_EDGES[1:], None)))])
            for d, n in (("all", 4), (0, 2), (1, 1), (2, 1))]


def geometry_check():
    class Toy(torch.nn.Module):
        def __init__(self, offset):
            super().__init__()
            self.linear = torch.nn.Linear(3, 2)
            self.dropout = torch.nn.Dropout(.3)
            with torch.no_grad():
                self.linear.weight.copy_(torch.tensor([[.1,.3,.2],[-.3,.2,.4]]))
                self.linear.bias.fill_(offset)

        def forward(self, e):
            return self.linear(self.dropout(e))

    student, teacher = Toy(.1), Toy(.2)
    teacher.requires_grad_(False).eval()
    x = np.array([[1+.01*i, 2+.03*i, i%3] for i in range(21)], dtype=np.float32)
    y = np.array([[i%2, (i//2)%2] for i in range(21)], dtype=np.float32)
    bundle = SimpleNamespace(val_x=x, val_y=y, val_row_ids=np.arange(100,121))
    config = dict(dataset="constructed", seed=2022, batch_size=32, non_domain_width=2,
                  eps_rel=.1, xi=.01)
    before = torch.get_rng_state().clone()
    snapshot = {id(net): {k:v.clone() for k,v in net.state_dict().items()} for net in (student,teacher)}
    with patch.object(models, "embed", lambda model,dataset,x: x), \
         patch.object(models, "forward_from_embedding", lambda model,dataset,e,masks: model(e)):
        measured = diagnostics.measure(student,teacher,config,bundle,4,torch.device("cpu"))
        again = diagnostics.measure(student,teacher,config,bundle,4,torch.device("cpu"))
    assert measured == again
    assert student.training and not teacher.training
    assert torch.equal(before,torch.get_rng_state())
    for net in (student,teacher):
        assert all(torch.equal(v,snapshot[id(net)][k]) for k,v in net.state_dict().items())
        assert all(param.grad is None for param in net.parameters())
    assert all(item["relative_l2"] < 1e-4 for item in measured["decomposition"].values())
    support = tables.validate_diagnostics(measured, {}, "constructed")
    assert all(row["common_n"] == 7 for row in support.values())
    for row in measured["quality"]:
        if row["dose_kind"] == "equal_radius":
            assert math.isclose(row["metrics"]["relative_radius"]["mean"],1.,rel_tol=2e-6)
    assert diagnostics.summary([float("nan"), 1., 0.]) == {
        "n": 2, "undefined": 1, "zeros": 1, "mean": .5, "sd": math.sqrt(.5),
        "p05": .05,"p50": .5,"p95": .95}
    assert diagnostics.summary([])["mean"] is None
    broken = measured | {"quality": measured["quality"][:-1]}
    try:
        tables.validate_diagnostics(broken, {}, "constructed")
    except (ValueError, AssertionError, RuntimeError):
        pass
    else:
        raise AssertionError("Incomplete diagnostic grid accepted")
    json.dumps(measured, allow_nan=False)
    return measured


def number_checks():
    stats = tables.paired_stats([-2,-1,0,1,2],"macro_auc")
    assert stats["mean"] == 0 and stats["sd"] == math.sqrt(2.5)
    assert (stats["positive"],stats["negative"],stats["ties"]) == (2,2,1)
    assert math.isclose(stats["ci95_high"], tables.T5*math.sqrt(.5))
    assert tables.paired_stats([-5,-4,-3,0,1],"macro_logloss")["wins"] == 3
    assert tables.factorial_effects(2,4,9,3) == {"direction":3,"target":4,"interaction":4}
    idx = {}
    for profile,arm,seed in p.roster():
        mechanism, setting = arm.split("_", 1)
        val = float(int(mechanism[1]))
        ll = 1.0 if mechanism != "A2" or setting=="LAM_UP" else 2.0
        for name in p.READOUTS:
            idx[profile,arm,seed,name] = {key:(val if key.endswith("auc") else ll) for key in tables.METRICS}
            idx[profile,arm,seed,name].update(epoch=4,model_hash="constructed")
    ranking,winners = tables.hpo_ranking(idx)
    assert winners["KR_R5"]["A5"]["arm_variant"] == "A5_BASE"
    assert winners["ML_A00"]["A2"]["arm_variant"] == "A2_LAM_UP"
    assert "ML_7R" not in ranking
    pairseed, pairs = tables.paired_tables(idx,"validation",winners,idx)
    for profile in p.PROFILES:
        fixed = [r for r in pairs if r["profile"]==profile and r["arm_variant"]=="A5_BASE"
                 and r["reference_arm_variant"]=="A2_BASE" and r["metric"]=="macro_auc"
                 and r["readout"]==tables.FAST and r["comparison_kind"]=="fixed_BASE"]
        assert len(fixed)==1 and fixed[0]["mean"]==3 and fixed[0]["wins"]==5
    assert any(row["endpoint_rule"]=="fast_selected_common_epoch" for row in pairseed)
    fseed, fstats = tables.factorial_tables(idx,"validation")
    assert len(fstats)==len(p.PROFILES)*len(p.READOUTS)*len(tables.METRICS)*3
    assert len(fseed)==5*len(fstats)
    assert all(row["mean"]==(-2 if row["metric"].endswith("auc") else 1) for row in fstats if row["effect"]=="interaction")
    assert tables.stage_fields(1,1)["near_selected"]
    assert tables.stage_fields(50,49)["relative_epoch"]==1
    assert tables.stage_fields(12,9)["absolute_stage"] == "mid_E10_25"
    with TemporaryDirectory(dir=p.REPORT) as temp:
        output=Path(temp)
        manifest=[]
        tables.write_table(output,"check.csv.gz",[dict(a=1,b=None),dict(a=2,b=.1)],manifest)
        assert manifest[0]["rows"]==2 and manifest[0]["sha256"]==p.sha_file(output/"check.csv.gz")
        with gzip.open(output/"check.csv.gz","rt") as f:
            assert list(csv.DictReader(f)) == [{"a":"1","b":""},{"a":"2","b":"0.1"}]


def aggregation_smoke(measured):
    """Exercise the real streaming Validation builder against a temporary synthetic receipt."""
    key = ("KR_R5", "A5_BASE", 2022)
    config = dict(profile=key[0], dataset="constructed", arm_variant=key[1], mechanism="A5",
                  parameter_setting="BASE", seed=key[2], diagnostics=True, batch_size=2,
                  steps_per_epoch=2, train_rows=4, expected_updates=8)
    metrics = dict.fromkeys(tables.METRICS, .5)
    for cell in tables.CELLS:
        metrics.update({cell+"_n": 2, cell+"_positives": 1, cell+"_negative": 1})
    with TemporaryDirectory(dir=p.REPORT) as temp:
        report = Path(temp)
        path = report/"runs"/"attempt1"
        path.mkdir(parents=True)
        manifest = dict(config=config)
        p.write_json(path/"run_manifest.json",manifest)
        endpoints, hashes, orders = {}, {}, []
        for epoch in (1,2,3,4):
            estimates={}
            for readout in p.READOUTS:
                model_hash = f"constructed-{readout}-{epoch}"
                estimates[readout] = dict(**metrics,model_hash=model_hash)
                if epoch == 1:
                    endpoints[readout] = dict(readout=readout,selected_epoch=epoch,selected_model_hash=model_hash,
                                             component_hashes=[model_hash],component_roles=[readout], metrics=metrics)
            orders.append(str(epoch))
            train = dict(optimizer_steps=epoch*2, exposure_rows=4, row_order_hash=str(epoch),
                         train_seconds=1., backward_calls=2, forward_calls=2, updates=2)
            if epoch==4:
                train["dose"] = synthetic_dose()
            epoch_path=path/f"epoch_{epoch:03}.json"
            p.write_json(epoch_path,dict(epoch=epoch, train=train,evaluations=estimates,
                                         diagnostics=measured,resources={"rss_bytes":1000},
                                         evaluation_kernel="constructed",validation_seconds=1.,
                                         diagnostic_seconds=1.,wall_seconds=3.,test_access_count=0))
            hashes[str(epoch)] = p.sha_file(epoch_path)
        receipt=dict(key=list(key),split="validation",complete=True,epochs=4,saved_weights=0,test_access_count=0,
                     manifest_sha256=p.sha_file(path/"run_manifest.json"),config_hash=p.digest(config),
                     init_hash="constructed", row_order_digest=p.digest(orders),optimizer_steps=8,
                     epoch_sha256=hashes,selected=endpoints, data_hash="constructed", trajectory_id="constructed",
                     source_hash="constructed", gpu_uuid="constructed", wall_seconds=12.)
        p.write_json(path/"validation_frozen.json",receipt)
        with patch.object(p,"REPORT",report), patch.object(p,"GLOBAL_FREEZE",report/"freeze.json"), \
             patch.object(p,"roster",lambda:(key,)), patch.object(p,"config",lambda k:config), \
             patch.object(p,"run_root",lambda k:path.parent), patch.object(p,"EPOCHS",(1,2,3,4)), \
             patch.object(p,"expected_init",lambda k:"constructed"), \
             patch.object(p,"expected_order",lambda k:p.digest(orders)), \
             patch.object(models,"eval_kernel",lambda *a:"constructed"), \
             patch.object(tables,"domain_attributes",lambda *a,**kw:[]):
            availability=tables.build(validation_only=True)
        assert availability["validation_epochs"]==4 and availability["test_logical_rows"]==0
        out=report/"tables"/"validation_only"
        with (out/"validation_selected.csv").open() as stream:
            assert all(r["epoch"]=="1" for r in csv.DictReader(stream))
        with (out/"trajectory_costs.csv").open() as stream:
            row=next(csv.DictReader(stream))
            assert float(row["backward_calls"])==8 and float(row["forward_calls"])==8
        assert not (out/"test_selected.csv").exists()


def completion_check():
    frozen = dict(session="constructed", freeze_hash="constructed")
    tests = {}
    for dataset in p.DATASETS:
        for name in ("new_test", "historical_r10", "same_state_alias"):
            tests[dataset, name] = dict(dataset=dataset, source=name, inference_passes=int(name == "new_test"))
    counts = dict(logical=3, new_inference=1, historical_reuse=1, same_state_alias=1, failed=0, new_claims=1)
    with TemporaryDirectory() as temp, patch.object(p, "REPORT", Path(temp)):
        for dataset in p.DATASETS:
            p.write_json(p.REPORT / f"test_cache_{dataset}_claim.json",
                         dict(status="TEST_CACHE_OPEN_CLAIMED", dataset=dataset, **frozen))
        path = p.REPORT / "TEST_COMPLETION.json"
        completion = dict(**frozen, datasets={d: dict(counts) for d in p.DATASETS},
                          saved_weights=0, remaining_states=[])
        p.write_json(path, completion)
        assert tables.validate_test_completion(frozen, tests) == len(p.DATASETS)
        completion["datasets"][p.ML]["new_claims"] = 2
        p.write_json(path, completion)
        try:
            tables.validate_test_completion(frozen, tests)
        except ValueError:
            pass
        else:
            raise AssertionError("Incorrect completion count accepted")
        completion["datasets"][p.ML]["new_claims"] = 1
        p.write_json(path, completion)
        marker = p.REPORT / f"test_cache_{p.ML}_claim.json"
        p.write_json(marker, dict(status="TEST_CACHE_OPEN_CLAIMED", dataset=p.ML,
                                  session="different", freeze_hash=frozen["freeze_hash"]))
        try:
            tables.validate_test_completion(frozen, tests)
        except ValueError:
            pass
        else:
            raise AssertionError("Incorrect cache claim accepted")
        marker.unlink()
        try:
            tables.validate_test_completion(frozen, tests)
        except ValueError:
            pass
        else:
            raise AssertionError("Missing cache claim accepted")


def main():
    assert not p.stop_marker(), "Stop requested"
    torch.manual_seed(123)
    torch.set_num_threads(1)
    measured = geometry_check()
    number_checks()
    aggregation_smoke(measured)
    completion_check()
    print("Synthetic panel, decomposition, dose, coverage, five-seed statistics, HPO and serialization checks PASS")


if __name__ == "__main__":
    main()

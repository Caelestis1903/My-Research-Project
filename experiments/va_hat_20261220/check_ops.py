"""CPU-only RAM selection, resource and mocked Test authorization checks."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import os

import torch

from . import dispatch, provenance as p, selection, test_evaluation as test


def rejects(call):
    try:
        call()
    except (ValueError, PermissionError, OSError):
        return
    raise AssertionError("Expected refusal")


def check_pipe():
    model = torch.nn.Linear(2, 1)
    models = {name: model for name in p.READOUTS}
    best = selection.BestStates()
    values = {name: dict(macro_auc=.625, macro_logloss=.5) for name in p.READOUTS}
    first = best.update(1, values, models)
    with torch.no_grad():
        model.weight.add_(1.)
    second = best.update(2, values, models)
    assert all(first[name] != second[name] for name in p.READOUTS)
    assert all(entry.endpoint["selected_epoch"] == 1 for entry in best.entries.values())
    values[p.FAST] = dict(macro_auc=.75, macro_logloss=.48)
    best.update(3, values, models)
    assert best.entries[p.FAST].endpoint["selected_epoch"] == 3
    assert best.entries[p.TEACHER].endpoint["selected_epoch"] == 1
    read_fd, write_fd = os.pipe()
    with ThreadPoolExecutor(max_workers=1) as pool:
        received = pool.submit(selection.receive, read_fd, 3)
        selection.deposit(write_fd, best.entries)
        entries = received.result()
    assert all(entries[name].verify().endpoint == best.entries[name].endpoint for name in p.READOUTS)
    read_fd, write_fd = os.pipe()
    os.close(write_fd)
    try:
        selection.receive(read_fd, 3)
    except EOFError:
        pass
    else:
        raise AssertionError("Truncated pipe accepted")
    wrong = selection.Selection(entries[p.FAST].endpoint | dict(selected_model_hash="corrupt"), entries[p.FAST].states)
    rejects(wrong.verify)


def check_admission():
    cards = {
        "gpu0": dict(index=0, used_mib=20000, total_mib=24576, power_w=250., limit_w=350., pids={}),
        "gpu1": dict(index=1, used_mib=22000, total_mib=24576, power_w=200., limit_w=350., pids={}),
    }
    key = "KR_R5", "A5_BASE", 2022
    capacity = dispatch.Capacity()
    assert dispatch.choose(cards, .60, [], capacity, [key], {}) == (key, "gpu0")
    assert dispatch.choose(cards, .90, [], capacity, [key], {}) is None
    neighbor = SimpleNamespace(gpu="gpu0", ready=True, resident_mib=900, peak_mib=1000,
                               release_reason=None, memory_class=dispatch.memory_class(key), key=key, last_epoch=4)
    leases = [neighbor] * 18
    assert dispatch.choose(cards, .65, leases, capacity, [key], {}) == (key, "gpu0")
    neighbor.ready = False
    assert dispatch.choose(cards, .65, leases, capacity, [key], {}) is None
    neighbor.ready = True
    capacity.after_oom = True
    capacity.usable["gpu0"] = 24200
    capacity.measured["gpu0", dispatch.memory_class(key)] = 3000
    assert dispatch.choose(cards, .65, leases, capacity, [key], {}) is None
    capacity.measured["gpu0", dispatch.memory_class(key)] = 950
    assert dispatch.choose(cards, .65, leases, capacity, [key], {}) == (key, "gpu0")
    # Current eligibility does not impose an extra projected 85% cap.
    assert capacity.fit("gpu0", cards["gpu0"], [], key)
    variant = "KR_R5", "A5_LAM_UP", 2022
    assert capacity.peak("gpu0", variant) == 950
    assert dispatch.pending_order([key, ("ML_A00", "A5_BASE", 2022)], {})[0] == key


def check_freeze():
    sources, runtime = {"synthetic": "source"}, {"synthetic": "runtime"}
    keys = p.roster()
    assert len(keys) == 195
    session = "synthetic-ops-check"
    with TemporaryDirectory() as directory:
        root = Path(directory)
        report = root / "report"
        report.mkdir()
        (report / "DESIGN.md").write_text("synthetic check")
        (root / "g_start.md").write_text("synthetic check")
        paths, receipts, states = {}, {}, {}
        for key in keys:
            profile, arm, seed = key
            path = report / profile / arm / str(seed)
            path.mkdir(parents=True)
            paths[key] = path
            auc = .5 if "EPS_UP" not in arm else .625
            endpoints = {name: dict(metrics=dict(macro_auc=auc, macro_logloss=.5)) for name in p.READOUTS}
            receipt = dict(selected=endpoints, session=session, source_hash=p.digest(sources),
                           incumbent_parity=None, config_hash="synthetic", data_hash="synthetic",
                           init_hash="synthetic", row_order_digest="synthetic")
            receipts[key] = receipt
            states[key] = object()
            p.write_json(path / "validation_frozen.json", receipt)
        with (
            patch.object(p, "REPORT", report),
            patch.object(p, "GLOBAL_FREEZE", report / "VALIDATION_SELECTION_FROZEN.json"),
            patch.object(p, "HISTORICAL_ROOT", root),
            patch.object(p, "runtime_identity", return_value=runtime),
            patch.object(p, "verify_sources", return_value=sources),
            patch.object(selection, "verify_trajectory", return_value=True),
            patch.object(selection, "verify_clean_warmup"),
            patch.object(selection, "verify_deposit", return_value=True),
            patch.object(test, "_live_authorization", None),
            patch.object(test, "_load_cache", return_value=("mock cache", {"mock": "receipt"})) as load,
        ):
            rejects(lambda: test.authorize(p.GLOBAL_FREEZE, {}, paths, receipts, states, lambda: None))
            incomplete = dict(states)
            del incomplete[keys[0]]
            rejects(lambda: selection.freeze(sources, session, paths, receipts, incomplete, lambda: None))
            rejects(lambda: selection.freeze(sources, session, paths, receipts, states, lambda: "STOP"))
            frozen = selection.freeze(sources, session, paths, receipts, states, lambda: None)
            assert all(row["arm_variant"].endswith("_EPS_UP")
                       for profile in frozen["winners"].values() for row in profile.values())
            for receipt in receipts.values():
                receipt["selected"][p.FAST]["metrics"] = dict(macro_auc=.5, macro_logloss=.5)
            _, winners = selection.validation_ranking(receipts)
            assert all(row["arm_variant"].endswith("_BASE") for profile in winners.values() for row in profile.values())
            for key in keys:
                receipts[key] = p.read_json(paths[key] / "validation_frozen.json")
            frozen = p.read_json(p.GLOBAL_FREEZE)
            rejects(lambda: selection.freeze(sources, session, paths, receipts, states, lambda: None))
            rejects(lambda: test.authorize(p.GLOBAL_FREEZE, frozen, paths, receipts, incomplete, lambda: None))
            rejects(lambda: test.authorize(p.GLOBAL_FREEZE, frozen, paths, receipts, states, lambda: "STOP"))
            fake = test.TestAuthorization(session, frozen["freeze_hash"], frozen["source_hash"])
            rejects(lambda: test.claim_test(fake, frozen, lambda: None))
            auth = test.authorize(p.GLOBAL_FREEZE, frozen, paths, receipts, states, lambda: None)
            rejects(lambda: test.load_verified_cache(p.ML, auth, {}, lambda: None))
            rejects(lambda: test.claim_test(auth, frozen, lambda: "STOP"))
            claim = test.claim_test(auth, frozen, lambda: None)
            rejects(lambda: test.claim_test(auth, frozen, lambda: None))
            rejects(lambda: test.load_verified_cache(p.ML, auth, claim, lambda: "STOP"))
            load.assert_not_called()
            assert test.load_verified_cache(p.ML, auth, claim, lambda: None)[0] == "mock cache"
            rejects(lambda: test.load_verified_cache(p.ML, auth, claim, lambda: None))
            load.assert_called_once()


def check_trajectory():
    from . import build_tables, diagnostics, models
    from .check_tables import geometry_check, synthetic_dose

    measured = geometry_check()
    key = ("KR_R5", "A8_BASE", 2022)
    config = dict(dataset="constructed", mechanism="A8", diagnostics=True,
                  steps_per_epoch=2, train_rows=4)
    metrics = dict.fromkeys(build_tables.METRICS, .5)
    for cell in build_tables.CELLS:
        metrics.update({cell+"_n": 2, cell+"_positives": 1, cell+"_negative": 1})
    sources = {"synthetic": "source"}
    with TemporaryDirectory() as directory:
        path = Path(directory) / "attempt1"
        path.mkdir()
        manifest = dict(config=config, key=list(key), session="constructed", source_hash=p.digest(sources),
                        data_hash="constructed", config_hash=p.digest(config), init_hash="constructed",
                        pid=123, gpu_uuid="constructed", test_access_count=0, saved_weights=0)
        p.write_json(path / "run_manifest.json", manifest)
        rows = []
        for epoch in range(1, 5):
            diag = deepcopy(measured)
            diag["probe_key"] = f"va_hat_20261220|constructed|2022|{epoch}|diagnostic_probe"
            estimates = {name: dict(metrics, model_hash=f"model-{epoch}") for name in p.READOUTS}
            rows.append(dict(epoch=epoch, test_access_count=0, evaluation_kernel="constructed",
                             train=dict(optimizer_steps=epoch*2, exposure_rows=4, row_order_hash=str(epoch),
                                        dose=synthetic_dose() if epoch == 4 else []),
                             evaluations=estimates, diagnostics=diag))
        receipt = {k: v for k, v in manifest.items() if k != "config"} | dict(
            manifest_sha256=p.sha_file(path / "run_manifest.json"),
            row_order_digest=p.digest([str(e) for e in range(1, 5)]),
            selected={name: dict(readout=name, selected_epoch=1, selected_model_hash="model-1",
                                 component_hashes=["model-1"], component_roles=[name], metrics=metrics)
                      for name in p.READOUTS})

        def verify(candidate_rows, candidate_receipt=receipt, panels=None):
            for row in candidate_rows:
                p.write_json(path / f"epoch_{row['epoch']:03d}.json", row)
            result = dict(candidate_receipt, epoch_sha256={str(e): p.sha_file(path / f"epoch_{e:03d}.json")
                                                          for e in range(1, 5)})
            p.write_json(path / "validation_frozen.json", result)
            return selection.verify_trajectory(key, path, result, {}, "constructed", sources, panels)

        with (patch.object(selection, "verify_deposit", return_value=True),
              patch.object(p, "config", return_value=config),
              patch.object(p, "run_root", return_value=path.parent),
              patch.object(p, "load_inputs", return_value=object()),
              patch.object(diagnostics, "panel", return_value=(None, measured["panel"])),
              patch.object(p, "EPOCHS", range(1, 5)),
              patch.object(models, "eval_kernel", return_value="constructed")):
            assert verify(rows)
            # The shared registry is populated by the first trajectory and reused at freeze.
            panels = {}
            assert verify(rows, panels=panels)
            assert panels == {"constructed": measured["panel"]}
            broken = deepcopy(rows)
            broken[1]["diagnostics"]["quality"].pop()
            rejects(lambda: verify(broken))
            broken = deepcopy(rows)
            broken[1]["diagnostics"]["quality"][0]["metrics"]["native_zero"]["undefined"] += 1
            rejects(lambda: verify(broken))
            broken = deepcopy(rows)
            broken[1]["diagnostics"]["quality"][0]["metrics"].pop("actual_radius")
            rejects(lambda: verify(broken))
            broken = deepcopy(rows)
            broken[3]["train"]["dose"][0]["relative_radius_bins"][0]["count"] += 1
            rejects(lambda: verify(broken))
            broken = deepcopy(rows)
            broken[3]["evaluations"][p.ONLINE]["d0t0_positives"] += 1
            rejects(lambda: verify(broken))
            broken = deepcopy(rows)
            broken[3]["evaluations"][p.TEACHER]["model_hash"] = "different"
            rejects(lambda: verify(broken))
            broken = deepcopy(rows)
            broken[3]["evaluations"][p.TEACHER]["macro_logloss"] = .4
            rejects(lambda: verify(broken))
            broken_receipt = deepcopy(receipt)
            broken_receipt["selected"][p.TEACHER]["selected_epoch"] = 2
            rejects(lambda: verify(rows, broken_receipt))
            broken = deepcopy(rows)
            for row in broken:
                row["diagnostics"]["panel"]["validation_row_id_hash"] = "different"
            rejects(lambda: verify(broken, panels=panels))


def check_warmup():
    with TemporaryDirectory() as directory:
        paths = {}
        values = dict(model_hash="clean", macro_auc=.5)
        independent = dict(model_hash="teacher-clean", macro_auc=.6)
        for arm in ("A0_BASE", "A8_BASE", "A5_BASE"):
            key = ("KR_R5", arm, 2022)
            path = Path(directory) / arm
            path.mkdir()
            paths[key] = path
            for epoch in (1, 2, 3):
                p.write_json(path / f"epoch_{epoch:03d}.json",
                             dict(evaluations={p.ONLINE: values, p.FAST: values,
                                               p.TEACHER: values if arm == "A8_BASE" else independent}))
        with patch.object(p, "roster", return_value=tuple(paths)):
            selection.verify_clean_warmup(paths)
            path = paths["KR_R5", "A5_BASE", 2022] / "epoch_002.json"
            row = p.read_json(path)
            row["evaluations"][p.TEACHER]["model_hash"] = "different"
            p.write_json(path, row)
            rejects(lambda: selection.verify_clean_warmup(paths))


def main():
    torch.set_num_threads(1)
    check_pipe()
    check_admission()
    check_trajectory()
    check_warmup()
    check_freeze()
    print("PASS: CPU RAM selection, strict tie, current admission, post-OOM physical fit, "
          "trajectory diagnostics/dose/six-cell coverage, warmup and A8 alias, complete roster/HPO freeze, "
          "stop/authorization and exclusive mock cache access")


if __name__ == "__main__":
    main()

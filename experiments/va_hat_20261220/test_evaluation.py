"""Independent once-only Test authorization and frozen selected evaluation."""
from dataclasses import dataclass
from pathlib import Path
import csv
import json
import math
import time

from . import provenance as p, selection

HISTORICAL_TEST_SHA = "b77dc6b0c23e586a116aa7d9106a17d86631d2326e891f3ea5ab2c4c58d421f0"
RAW_PATHS = {
    "kuairand": Path("/home_new/xzf/datasets/kuairand/processed/kuai_rand.csv"),
    "movielens": Path("/home_new/xzf/datasets/ml-1m/ml-1m.csv"),
}
ROWS = {"kuairand": 250767, "movielens": 100021}
_live_authorization = None


@dataclass(frozen=True)
class TestAuthorization:
    session: str
    freeze_hash: str
    source_hash: str


def assert_unstopped(stopped):
    if reason := stopped():
        raise PermissionError(f"Test stopped by {reason}")


def authorize(freeze_path, frozen, paths, receipts, states, stopped):
    """Verify every frozen selection against its live RAM state before release."""
    assert_unstopped(stopped)
    try:
        document = selection.verified_freeze(freeze_path, frozen)
        p.require(p.verify_sources() == document["sources"]
                  and p.digest(document["sources"]) == document["source_hash"]
                  and p.runtime_identity() == document["runtime"]
                  and p.sha_file(p.HISTORICAL_ROOT / "g_start.md") == document["authorization_sha256"],
                  "Frozen source, runtime or user authorization differs")
        p.require(set(paths) == set(receipts) == set(states) == set(p.roster()), "Incomplete RAM custody")
        for item in document["trajectories"]:
            key = tuple(item["key"])
            validation = paths[key] / "validation_frozen.json"
            receipt = receipts[key]
            p.require(item["path"] == str(paths[key]) and item["selected"] == receipt["selected"]
                      and item["receipt_sha256"] == p.sha_file(validation)
                      and receipt["session"] == document["session"]
                      and receipt["source_hash"] == document["source_hash"]
                      and item["replay_disposition"] == selection.check_parity(key, receipt),
                      f"Frozen selection identity differs: {key}")
            selection.verify_deposit(key, receipt, states[key])
    except (OSError, KeyError, ValueError, RuntimeError, TypeError, AttributeError) as exc:
        raise PermissionError("Test requires complete verified Validation freeze and live RAM custody") from exc
    assert_unstopped(stopped)
    global _live_authorization
    _live_authorization = TestAuthorization(document["session"], document["freeze_hash"], document["source_hash"])
    return _live_authorization


def claim_test(auth, frozen, stopped):
    assert_unstopped(stopped)
    selection.verified_freeze(p.GLOBAL_FREEZE, frozen)
    if auth is not _live_authorization or auth != TestAuthorization(frozen["session"], frozen["freeze_hash"], frozen["source_hash"]):
        raise PermissionError("Test authorization disagrees with Validation freeze")
    claim = dict(status="TEST_ACCESS_CLAIMED", session=auth.session, freeze_hash=auth.freeze_hash,
                 source_hash=auth.source_hash, split="test", endpoint_rule="selected",
                 authorization=frozen["authorization"], authorization_sha256=frozen["authorization_sha256"],
                 actual_selected_ram_get_hash_verified=True, adaptive_changes_after_test=False,
                 claimed_at=time.time())
    try:
        selection.exclusive_json(p.REPORT / "TEST_ACCESS.json", claim)
    except FileExistsError as exc:
        raise PermissionError("Global Test release already claimed") from exc
    return claim


def require_claim(auth, claim, stopped):
    assert_unstopped(stopped)
    try:
        stored = p.read_json(p.REPORT / "TEST_ACCESS.json")
        freeze = p.read_json(p.GLOBAL_FREEZE)
        selection.verified_freeze(p.GLOBAL_FREEZE, freeze)
        p.require(isinstance(auth, TestAuthorization) and auth is _live_authorization and claim == stored
                  and claim["status"] == "TEST_ACCESS_CLAIMED" and claim["split"] == "test"
                  and claim["session"] == auth.session == freeze["session"]
                  and claim["freeze_hash"] == auth.freeze_hash == freeze["freeze_hash"]
                  and claim["source_hash"] == auth.source_hash == freeze["source_hash"]
                  and claim["authorization"] == freeze["authorization"]
                  and claim["authorization_sha256"] == freeze["authorization_sha256"]
                  and claim["endpoint_rule"] == "selected"
                  and claim["actual_selected_ram_get_hash_verified"] is True
                  and claim["adaptive_changes_after_test"] is False,
                  "Invalid Test release claim")
    except (OSError, KeyError, ValueError, RuntimeError, TypeError, AttributeError) as exc:
        raise PermissionError("Verified committed Test claim required") from exc
    return freeze


def load_verified_cache(dataset, auth, claim, stopped):
    """Only this entry point acquires Test arrays, after durable global and cache claims."""
    require_claim(auth, claim, stopped)
    if dataset not in RAW_PATHS:
        raise ValueError(f"Unknown dataset {dataset}")
    target = p.REPORT / f"test_cache_{dataset}.json"
    marker = p.REPORT / f"test_cache_{dataset}_claim.json"
    assert_unstopped(stopped)
    selection.exclusive_json(marker, dict(status="TEST_CACHE_OPEN_CLAIMED", dataset=dataset,
                                          session=auth.session, freeze_hash=auth.freeze_hash))
    try:
        split, receipt = _load_cache(dataset, auth, claim, stopped)
        selection.exclusive_json(target, receipt)
    except Exception as exc:
        p.write_json(p.REPORT / f"test_cache_{dataset}_failure.json",
                     dict(dataset=dataset, session=auth.session, freeze_hash=auth.freeze_hash, error=str(exc)))
        raise
    return split, receipt


def _load_cache(dataset, auth, claim, stopped):
    require_claim(auth, claim, stopped)
    marker = p.read_json(p.REPORT / f"test_cache_{dataset}_claim.json")
    p.require(marker == dict(status="TEST_CACHE_OPEN_CLAIMED", dataset=dataset,
                             session=auth.session, freeze_hash=auth.freeze_hash),
              "Logical population cache claim differs")
    assert_unstopped(stopped)
    started = time.perf_counter()
    # Import the Test encoder only after the new study's exclusive claim.
    from experiments.history_information_20261124 import sources
    from experiments.conditional_information_momentum_20261102_v3 import protocol as v3

    contract = p.r10.plan()["test_data_contract"]
    for field in ("sources_py", "data_manifest", "source_manifest", "v3_resolved_protocol"):
        p.r10.file_ref(contract[field])
    p.require(Path(sources.__file__).resolve() == Path(contract["sources_py"]["path"]),
              "Unexpected Test encoder module location")
    for filename, expected in sources._SHARED_GA31_BLOBS.items():
        for root in (sources._MAIN_GA31, sources._PUBLISHED_GA31):
            sources._verified_contents(sources.ROOT / root / filename, expected)

    canonical = v3.load_protocol()["datasets"][dataset]
    expected = canonical["source"]
    planned = sources.manifest()["datasets"][dataset]
    manifest = p.read_json(Path(contract["data_manifest"]["path"]))[dataset]
    path = RAW_PATHS[dataset]
    # All pinned current manifests use the relocated raw paths. Retain explicit
    # path/SHA binding; a legacy alias must be identified by the protocol SHA.
    aliases = {str(path), str(Path("/home/xzf/data") / path.relative_to("/home_new/xzf/datasets"))}
    p.require({str(canonical["csv"]), str(planned["csv"]), manifest["raw_path"]} <= aliases
              and planned["raw_sha256"] == expected["raw_sha256"]
              and manifest["include_test"] is False and manifest["preprocessing_fit"] == "train_only"
              and all(expected[field] == manifest[field]
                      for field in ("raw_sha256", "encoder_hash", "scaler_hash")),
              f"Test/Train manifest identity differs: {dataset}")
    for group in ("array_hashes", "split_row_fingerprints", "split_row_id_hashes", "split_rows"):
        p.require(all(expected[group][key] == value for key, value in manifest[group].items()),
                  f"Population identities differ: {dataset}/{group}")
    assert_unstopped(stopped)
    if all(str(path) == name for name in (canonical["csv"], planned["csv"], manifest["raw_path"])):
        actual_path, actual_expected, bounds = sources._population(dataset)
        p.require(actual_path == path and actual_expected == expected, "Raw population identity differs")
    else:
        # Exact relocated-path equivalent of _population, with pinned SHA and boundaries.
        p.require(p.sha_file(path) == expected["raw_sha256"], "Relocated raw CSV SHA differs")
        t, v, h = (expected["split_rows"][name] for name in ("train", "validation", "test"))
        length = t + v + h
        p.require(t == int(length * .8) and t + v == int(length * .9), "Pinned raw boundaries differ")
        bounds = {"train": (0, t), "validation": (t, t + v), "test": (t + v, length)}
    assert_unstopped(stopped)
    features, splits = sources._encode(dataset, path, bounds, ("test",))
    verified = sources._verified(dataset, path, expected, features, splits)
    split = splits["test"]
    p.require(set(splits) == {"test"} and verified["include_test"] is True
              and len(split.y) == ROWS[dataset]
              and all(not array.flags.writeable for array in (split.x, split.y, split.row_ids)),
              "Authorized Test cache must be the read-only natural population")
    receipt = dict(dataset=dataset, study=p.VERSION, session=auth.session, freeze_hash=auth.freeze_hash,
                   source_hash=auth.source_hash, split="test", verification=verified,
                   source_openings=1, test_access_count=1, encoder="history_information_20261124.sources",
                   cache_seconds=time.perf_counter() - started)
    receipt["cache_hash"] = p.digest(receipt)
    return split, receipt


def historical_rows(auth, claim, stopped):
    """Open the scalar historical Test table only after this study's release."""
    require_claim(auth, claim, stopped)
    assert_unstopped(stopped)
    path = p.HISTORICAL_REPORT / "tables/test_selected.csv"
    p.require(p.sha_file(path) == HISTORICAL_TEST_SHA, "R10 Test table hash differs")
    old_freeze = p.historical_freeze()
    historical_claim = p.read_json(p.HISTORICAL_REPORT / "TEST_ACCESS.json")
    p.require(historical_claim["freeze_hash"] == old_freeze["freeze_hash"]
              and historical_claim["session"] == old_freeze["session"]
              and historical_claim["source_hash"] == old_freeze["source_hash"]
              and historical_claim["status"] == "TEST_ACCESS_CLAIMED",
              "R10 historical Test authorization identity differs")
    rows = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (row["dataset"], row["arm"], int(row["seed"]), row["readout"])
            p.require(key not in rows and row["split"] == "test"
                      and row["freeze_hash"] == old_freeze["freeze_hash"]
                      and row["test_access_count"] == "1" and row["endpoint_rule"] == "selected",
                      f"Historical frozen Test row identity differs: {key}")
            rows[key] = row
    p.require(len(rows) == 175, "Incomplete R10 historical endpoint table")
    return rows


def endpoint_identity(entry):
    return {field: entry.endpoint[field] for field in
            ("readout", "selected_epoch", "selected_model_hash", "component_hashes", "component_roles")}


def historical_endpoint(key, entry, cache, rows, parity, auth, claim, stopped):
    require_claim(auth, claim, stopped)
    from . import models

    name = entry.endpoint["readout"]
    hk = p.historical_key(key)
    dataset = hk[0]
    selected = endpoint_identity(entry.verify())
    historical = rows[(*hk, name)]
    historical_freeze = p.historical_freeze()
    old = next(item for item in historical_freeze["trajectories"] if tuple(item["key"]) == hk)
    old_path = Path(old["path"])
    old_result = p.read_json(old_path / "test_selected.json")
    old_success = p.read_json(old_path / "_SUCCESS.json")
    old_cache_path = p.HISTORICAL_REPORT / f"test_cache_{dataset}.json"
    old_cache = p.read_json(old_cache_path)
    old_cache_core = {field: value for field, value in old_cache.items() if field != "cache_hash"}
    p.require(old_success["complete"] is True and old_result["session"] == historical_freeze["session"]
              and old_result["key"] == list(hk) == old_success["key"]
              and old_result["saved_weights"] == old_success["saved_weights"] == 0
              and old_result["test_access_count"] == 1
              and old_result["validation_freeze_hash"] == historical_freeze["freeze_hash"]
              and old_success["test_receipt_sha256"] == p.sha_file(old_path / "test_selected.json")
              and old_success["validation_receipt_sha256"] == old["receipt_sha256"]
              and old_result["cache_receipt_sha256"] == p.sha_file(old_cache_path)
              and old_cache["cache_hash"] == p.digest(old_cache_core)
              and old_result["cache_hash"] == historical["cache_hash"] == old_cache["cache_hash"]
              and old_cache["session"] == historical_freeze["session"]
              and old_cache["freeze_hash"] == historical_freeze["freeze_hash"]
              and old_cache["source_hash"] == historical_freeze["source_hash"]
              and old_cache["source_openings"] == old_cache["test_access_count"] == 1,
              "R10 Test receipt and cache identities differ")
    for field in ("array_hashes", "split_row_fingerprints", "split_row_id_hashes", "split_rows",
                  "raw_sha256", "encoder_hash", "scaler_hash"):
        p.require(old_cache["verification"][field] == cache["verification"][field],
                  f"R10 historical Test population differs: {field}")
    prior = old_result["selected"][name]
    kernel = models.eval_kernel(dataset, selected["selected_epoch"])
    p.require(parity["passed"] is True and parity["readouts"][name]["passed"] is True
              and entry.endpoint == old["selected"][name]
              and all(prior[field] == value for field, value in selected.items())
              and int(historical["selected_epoch"]) == selected["selected_epoch"]
              and historical["model_hash"] == historical["selected_model_hash"] == selected["selected_model_hash"]
              and json.loads(historical["component_hashes"]) == selected["component_hashes"]
              and prior["evaluation_kernel"] == historical["evaluation_kernel"] == kernel
              and prior["inference_passes"] == 1 and prior["evaluation_rows"] == ROWS[dataset]
              and all(float(historical[metric]) == value for metric, value in prior["metrics"].items())
              and set(prior["metrics"]) == set(entry.endpoint["metrics"]),
              f"Historical endpoint mismatch: {key}/{name}")
    evidence = dict(reference_path=str(p.HISTORICAL_REPORT / "tables/test_selected.csv"),
                    reference_sha256=HISTORICAL_TEST_SHA, row=historical, row_hash=p.digest(historical),
                    freeze_hash=historical_freeze["freeze_hash"], original_cache_hash=old_cache["cache_hash"],
                    test_receipt_path=str(old_path / "test_selected.json"),
                    test_receipt_sha256=old_success["test_receipt_sha256"],
                    validation_replay_hash=p.digest(parity))
    return dict(**selected, evaluation_kernel=kernel, metrics=prior["metrics"], evaluation_rows=ROWS[dataset],
                source="historical_r10", inference_passes=0, historical=evidence)


def _infer_once(bundle, config, entry, split, device):
    from . import models

    selected = endpoint_identity(entry.verify())
    model = models.build_model(bundle, config)
    model.load_state_dict(entry.states[0], strict=True)
    p.require(selection.state_digest(model.state_dict()) == selected["selected_model_hash"],
              "Test model digest differs from selected RAM state")
    model = model.to(device).requires_grad_(False)
    name, epoch = selected["readout"], selected["selected_epoch"]
    metrics = models.evaluate({name: model}, config["dataset"], epoch, split.x, split.y,
                              config["eval_batch_size"], device, readouts=(name,))[name]
    p.require(set(metrics) == set(entry.endpoint["metrics"])
              and all(math.isfinite(value) for value in metrics.values()),
              "Invalid selected Test metrics")
    return dict(**selected, evaluation_kernel=models.eval_kernel(config["dataset"], epoch),
                metrics=metrics, evaluation_rows=len(split.y), source="new_test", inference_passes=1)


def evaluate_dataset(dataset, auth, claim, frozen, paths, receipts, states, device, stopped, historical):
    require_claim(auth, claim, stopped)
    split, cache = load_verified_cache(dataset, auth, claim, stopped)
    bundle = p.load_inputs(dataset)
    counts = dict(logical=0, new_inference=0, historical_reuse=0, same_state_alias=0, failed=0, new_claims=0)
    by_key = {tuple(item["key"]): item for item in frozen["trajectories"]}
    for key in p.roster():
        config = p.config(key)
        if config["dataset"] != dataset:
            continue
        assert_unstopped(stopped)
        output = paths[key]
        entries = states[key]
        receipt = receipts[key]
        selection.verify_deposit(key, receipt, entries)
        p.require(receipt["selected"] == by_key[key]["selected"], "Test selection freeze mismatch")
        parity = receipt["incumbent_parity"]
        started = time.perf_counter()
        evaluations = {}
        errors = {}
        for name in p.READOUTS:
            assert_unstopped(stopped)
            entry = entries[name]
            identity = endpoint_identity(entry.verify())
            marker = output / f"test_access_{name}.json"
            reuse = parity is not None and parity["passed"] is True
            alias = config["mechanism"] == "A8" and name == p.TEACHER
            source = "historical_r10" if reuse else "same_state_alias" if alias else "new_test"
            selection.exclusive_json(marker, dict(**identity, key=list(key), source=source, session=auth.session,
                                                  freeze_hash=auth.freeze_hash, cache_hash=cache["cache_hash"],
                                                  status="TEST_ENDPOINT_CLAIMED",
                                                  inference_passes=int(source == "new_test")))
            counts["new_claims"] += int(source == "new_test")
            try:
                if reuse:
                    result = historical_endpoint(key, entry, cache, historical, parity, auth, claim, stopped)
                elif alias:
                    fast = receipt["selected"][p.FAST]
                    p.require(name == p.TEACHER and p.FAST in evaluations
                              and entry.endpoint["selected_epoch"] == fast["selected_epoch"]
                              and entry.endpoint["selected_model_hash"] == fast["selected_model_hash"],
                              "A8 shared Fast/Teacher selected identity differs")
                    result = dict(evaluations[p.FAST]) | identity | dict(source="same_state_alias", inference_passes=0,
                                                                        alias_of=p.FAST)
                else:
                    result = _infer_once(bundle, config, entry, split, device)
                selection.exclusive_json(output / f"test_result_{name}.json", result)
            except Exception as exc:
                errors[name] = f"{type(exc).__name__}: {exc}"
                p.write_json(output / f"test_failure_{name}.json",
                             dict(key=list(key), readout=name, freeze_hash=auth.freeze_hash,
                                  source=source, error=errors[name]))
                counts["failed"] += 1
                continue
            evaluations[name] = result
            del entries[name]
            counts["logical"] += 1
            counts[{"new_test": "new_inference", "historical_r10": "historical_reuse",
                    "same_state_alias": "same_state_alias"}[source]] += 1
        result = dict(dataset=dataset, key=list(key), session=auth.session, split="test", endpoint_rule="selected",
                      freeze_hash=auth.freeze_hash, validation_freeze_hash=auth.freeze_hash,
                      cache_hash=cache["cache_hash"], cache_receipt_sha256=p.sha_file(p.REPORT / f"test_cache_{dataset}.json"),
                      selected=evaluations, test_access_count=sum(row["inference_passes"] for row in evaluations.values()),
                      historical_reuse_count=sum(row["source"] == "historical_r10" for row in evaluations.values()),
                      same_state_alias_count=sum(row["source"] == "same_state_alias" for row in evaluations.values()),
                      saved_weights=0, test_seconds=time.perf_counter() - started)
        if errors:
            p.write_json(output / "TEST_FAILED.json", result | dict(errors=errors))
            continue
        selection.exclusive_json(output / "test_selected.json", result)
        selection.exclusive_json(output / "_SUCCESS.json", {field: value for field, value in result.items()
                                                             if field != "selected"} | dict(
            complete=True, selected_readouts=len(evaluations),
            validation_receipt_sha256=p.sha_file(output / "validation_frozen.json"),
            test_receipt_sha256=p.sha_file(output / "test_selected.json")))
        del states[key]
    return counts

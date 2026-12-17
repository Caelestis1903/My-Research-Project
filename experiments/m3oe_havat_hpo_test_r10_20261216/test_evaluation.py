"""Authorized R10 selected Test inference after the complete global Validation freeze."""

from dataclasses import dataclass
from pathlib import Path
import time

import torch

from . import models, provenance as p, selection


@dataclass(frozen=True)
class TestAuthorization:
    session: str
    freeze_hash: str
    source_hash: str


def assert_unstopped(stopped):
    if reason := stopped():
        raise PermissionError(f"R10 Test stopped by {reason}")


def authorize(freeze_path, frozen, paths, receipts, states, stopped):
    """Authenticate the live complete Validation freeze and selected CPU states."""
    assert_unstopped(stopped)
    p.require(Path(freeze_path) == p.GLOBAL_FREEZE and p.GLOBAL_FREEZE.is_file(),
              "Selected Test requires the committed global Validation freeze")
    try:
        document = selection.verified_freeze(freeze_path, frozen)
        sources = p.verify_sources()
        if sources != document["sources"] or p.digest(sources) != document["source_hash"]:
            raise ValueError("Frozen Validation source identity changed")
        for item in document["trajectories"]:
            key = tuple(item["key"])
            validation = paths[key] / "validation_frozen.json"
            if (item["path"] != str(paths[key]) or item["selected"] != receipts[key]["selected"]
                    or item["receipt_sha256"] != p.sha_file(validation)
                    or receipts[key]["session"] != document["session"]
                    or receipts[key]["source_hash"] != document["source_hash"]):
                raise ValueError(f"Selected Validation freeze identity differs: {p.key_id(key)}")
            selection.verify_deposit(key, receipts[key], states[key])
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        raise PermissionError("Selected Test requires all frozen Validation and RAM custody proofs") from exc
    assert_unstopped(stopped)
    return TestAuthorization(document["session"], document["freeze_hash"], document["source_hash"])


def claim_test(auth, frozen, stopped):
    """Create an exclusive one-shot claim tied to the live supervision session."""
    assert_unstopped(stopped)
    if auth != TestAuthorization(frozen["session"], frozen["freeze_hash"], frozen["source_hash"]):
        raise PermissionError("Selected Test claim disagrees with the Validation freeze")
    target = p.REPORT / "TEST_ACCESS.json"
    payload = dict(status="TEST_ACCESS_CLAIMED", session=auth.session, freeze_hash=auth.freeze_hash,
                   source_hash=auth.source_hash, split="test", endpoint_rule="selected",
                   authorization=list(p.APPROVALS), actual_selected_ram_get_hash_verified=True,
                   adaptive_changes_after_test=False, claimed_at=time.time())
    if target.exists():
        raise PermissionError(f"R10 Test has already been claimed: {target}")
    # The dispatch lock excludes another valid claimant. Atomic publication prevents partial receipts.
    p.write_json(target, payload)
    return payload


def _require_claim(auth, claim, stopped):
    assert_unstopped(stopped)
    if (not isinstance(auth, TestAuthorization) or not isinstance(claim, dict)
            or claim.get("status") != "TEST_ACCESS_CLAIMED"
            or claim.get("freeze_hash") != auth.freeze_hash or claim.get("session") != auth.session
            or claim.get("source_hash") != auth.source_hash or claim.get("authorization") != list(p.APPROVALS)
            or claim.get("split") != "test" or claim.get("endpoint_rule") != "selected"
            or claim.get("actual_selected_ram_get_hash_verified") is not True
            or claim.get("adaptive_changes_after_test") is not False
            or claim != p.read_json(p.REPORT / "TEST_ACCESS.json")):
        raise PermissionError("Selected Test cache requires a valid committed R10 claim")
    disk = p.read_json(p.GLOBAL_FREEZE)
    if disk.get("freeze_hash") != auth.freeze_hash:
        raise PermissionError("Selected Test claim does not point to the committed Validation freeze")
    selection.verified_freeze(p.GLOBAL_FREEZE, disk)


def load_verified_cache(dataset, auth, claim, stopped):
    """Populate one read-only Test cache with the pinned Train-only preprocessing."""
    _require_claim(auth, claim, stopped)
    started = time.perf_counter()
    # Deliberately defer all source encoder imports/calls until the R10 authorization gate.
    from experiments.history_information_20261124 import sources
    from experiments.conditional_information_momentum_20261102_v3 import protocol as v3

    contract = p.plan()["test_data_contract"]
    for key in ("sources_py", "source_manifest", "data_manifest", "v3_resolved_protocol"):
        p.file_ref(contract[key])
    if Path(sources.__file__).resolve() != Path(contract["sources_py"]["path"]):
        raise ValueError("Unexpected Test encoder module origin")
    # _population includes shared-source recovery. Verify each local source read-only first.
    for filename, expected_blob in sources._SHARED_GA31_BLOBS.items():
        for root in (sources._MAIN_GA31, sources._PUBLISHED_GA31):
            sources._verified_contents(p.ROOT / root / filename, expected_blob)
    assert_unstopped(stopped)
    path, expected, bounds = sources._population(dataset)
    canonical = v3.load_protocol()["datasets"][dataset]
    manifest = p.read_json(Path(contract["data_manifest"]["path"]))[dataset]
    p.require(expected == canonical["source"] and path == Path(canonical["csv"])
              and manifest["include_test"] is False and manifest["preprocessing_fit"] == "train_only"
              and manifest["raw_path"] == str(path)
              and all(expected[key] == manifest[key] for key in ("raw_sha256", "encoder_hash", "scaler_hash")),
              f"Frozen Test/Train source manifest identity differs: {dataset}")
    for group in ("array_hashes", "split_row_fingerprints", "split_row_id_hashes", "split_rows"):
        p.require(all(expected[group][k] == value for k, value in manifest[group].items()),
                  f"Frozen Train/Validation versus Test protocol identity differs: {dataset}/{group}")
    assert_unstopped(stopped)
    features, splits = sources._encode(dataset, path, bounds, ("test",))
    receipt = sources._verified(dataset, path, expected, features, splits)
    split = splits["test"]
    p.require(set(splits) == {"test"} and receipt["include_test"] is True
              and all(not array.flags.writeable for array in (split.x, split.y, split.row_ids)),
              "Authorized Test cache must be read-only")
    raw = dict(
        dataset=dataset, study=p.VERSION, session=auth.session, freeze_hash=auth.freeze_hash,
        source_hash=auth.source_hash, split="test", verification=receipt,
        source_openings=1, test_access_count=1, encoder="history_information_20261124.sources",
        cache_seconds=time.perf_counter() - started,
    )
    raw["cache_hash"] = p.digest(raw)
    return split, raw


def _infer_once(bundle, config, selected, split, device):
    name = selected.endpoint["readout"]
    roles = selection.STATE_ROLES[name]
    evaluators = {}
    for role, state in zip(roles, selected.verify().states, strict=True):
        model = models.build_model(bundle, config)
        model.load_state_dict(state, strict=True)
        if models.baseline.state_digest(model.state_dict()) != models.baseline.state_digest(state):
            raise ValueError("Test inference model state differs from the in-RAM checkpoint")
        evaluators[role] = model.to(device).requires_grad_(False)
    epoch = selected.endpoint["selected_epoch"]
    values = models.evaluate(evaluators, config["dataset"], epoch, split.x, split.y,
                             config["eval_batch_size"], device, readouts=(name,))[name]
    return dict(
        readout=name, selected_epoch=epoch, selected_model_hash=selected.endpoint["selected_model_hash"],
        component_hashes=selected.endpoint["component_hashes"], component_roles=list(roles),
        evaluation_kernel=models.eval_kernel(config["dataset"], epoch), metrics=values,
        evaluation_rows=len(split.y), inference_passes=1,
    )


def evaluate_dataset(dataset, auth, claim, frozen, paths, receipts, states, device, stopped):
    _require_claim(auth, claim, stopped)
    dataset_keys = [key for key in p.roster() if key[0] == dataset]
    for key in dataset_keys:
        selection.verify_deposit(key, receipts[key], states[key])
    cache_file = p.REPORT / f"test_cache_{dataset}.json"
    p.require(not cache_file.exists(), f"Refusing to open previously accessed Test population: {dataset}")
    # Bind the cache attempt before parsing, so failed verification cannot allow a repeat open.
    p.write_json(cache_file, dict(status="TEST_CACHE_OPEN_CLAIMED", dataset=dataset,
                                 freeze_hash=auth.freeze_hash, session=auth.session))
    try:
        split, cache_receipt = load_verified_cache(dataset, auth, claim, stopped)
    except Exception as exc:
        p.write_json(p.REPORT / f"test_cache_{dataset}_failure.json",
                     dict(dataset=dataset, error=str(exc), freeze_hash=auth.freeze_hash, session=auth.session))
        raise
    p.write_json(cache_file, cache_receipt)
    bundle = p.load_inputs(dataset)
    complete = 0
    for key in dataset_keys:
        assert_unstopped(stopped)
        output = paths[key]
        marker = output / "test_access.json"
        p.require(not marker.exists() and not (output / "test_selected.json").exists()
                  and not (output / "_SUCCESS.json").exists(), f"Repeated Test inference: {p.key_id(key)}")
        p.write_json(marker, dict(dataset=dataset, key=list(key), session=auth.session,
                                  freeze_hash=auth.freeze_hash, cache_hash=cache_receipt["cache_hash"],
                                  test_access_count=1, status="TEST_INFERENCE_CLAIMED"))
        started = time.perf_counter()
        evaluations = {}
        try:
            expected = receipts[key]["selected"]
            entries = states.pop(key)
            config = p.config(key)
            for name in p.READOUTS:
                assert_unstopped(stopped)
                entry = entries.pop(name)
                p.require(entry.verify().endpoint == expected[name], f"Frozen Test state identity differs: {key}/{name}")
                evaluations[name] = _infer_once(bundle, config, entry, split, device)
                del entry
            result = dict(
                dataset=dataset, key=list(key), session=auth.session, split="test", endpoint_rule="selected",
                validation_freeze_hash=frozen["freeze_hash"], cache_hash=cache_receipt["cache_hash"],
                cache_receipt_sha256=p.sha_file(cache_file), selected=evaluations,
                test_access_count=1, saved_weights=0, test_seconds=time.perf_counter() - started,
            )
            p.write_json(output / "test_selected.json", result)
            p.write_json(output / "_SUCCESS.json", dict(
                **{key: value for key, value in result.items() if key != "selected"}, complete=True,
                selected_readouts=len(evaluations), validation_receipt_sha256=p.sha_file(output / "validation_frozen.json"),
                test_receipt_sha256=p.sha_file(output / "test_selected.json"),
            ))
            complete += len(evaluations)
        except Exception as exc:
            p.write_json(output / "TEST_FAILED.json", dict(key=list(key), error=str(exc),
                         completed_readouts=list(evaluations), freeze_hash=auth.freeze_hash, test_access_count=1))
            raise
    return complete

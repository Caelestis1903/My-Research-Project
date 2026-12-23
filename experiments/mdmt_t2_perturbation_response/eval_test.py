"""Track-2 signed release, replay verification and one-shot Test inference."""
from __future__ import annotations

import argparse
import base64
import gc
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "experiments.mdmt_t2_perturbation_response"

from . import summarize as s

RELEASE_PATH = s.CONTROL / "TEST_RELEASES/TEST_RELEASE_T2.json"
# The supervisor alone provisions this trust material in the shared read-only control tree.
TRUST_PATH = s.CONTROL / "TEST_RELEASES/T2_ED25519_PUBLIC.pem"
EXECUTOR = "T2"
CLAIM_NAME = "TEST_CLAIM.json"
COMPLETE_NAME = "TEST_COMPLETE.json"
RELEASE_FIELDS = frozenset(("study_id", "track_id", "protocol_version", "freeze_hash", "executor",
                            "endpoints", "one_shot", "issued_utc", "expires_utc", "release_id", "signature"))


def permit(condition, message):
    if not condition:
        raise PermissionError(message)


def utc(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    permit(result.tzinfo is not None and result.utcoffset().total_seconds() == 0, "Timestamp must be UTC")
    return result


def validate_freeze(freeze):
    permit(freeze["study_id"] == s.STUDY and freeze["track_id"] == s.TRACK
           and freeze["protocol_version"] == s.PROTOCOL and freeze["main_sha"] == s.MAIN_SHA
           and freeze["split"] == "validation" and freeze["endpoint_rule"] == "earliest_strict_max_fast_ema_macro_auc"
           and freeze["test_access_count"] == freeze["saved_weights"] == 0,
           "Freeze identity or endpoint differs")
    permit(freeze["freeze_hash"] == s.canonical_hash({key: value for key, value in freeze.items() if key != "freeze_hash"}),
           "Freeze hash differs")
    endpoints = [s.endpoint_id(item) for item in freeze["trajectories"]]
    permit(bool(endpoints) and len(set(endpoints)) == len(endpoints)
           and endpoints == freeze["eligible_endpoint_ids"], "Frozen endpoint allow-list differs")
    for item in freeze["trajectories"]:
        permit(item["selected"]["readout"] == s.FAST and type(item["selected"]["selected_epoch"]) is int
               and 1 <= item["selected"]["selected_epoch"] <= 50, "Invalid frozen Fast endpoint")
    utc(freeze["created_utc"])
    return endpoints


def validate_release(freeze, release, verify_signature, *, now=None, executor=EXECUTOR):
    """Pure authentication contract used by the CLI and the synthetic CPU rejection tests."""
    endpoints = validate_freeze(freeze)
    permit(set(release) == RELEASE_FIELDS, "Unexpected or incomplete supervisor release schema")
    permit(release["study_id"] == s.STUDY and release["track_id"] == s.TRACK
           and release["protocol_version"] == s.PROTOCOL and release["freeze_hash"] == freeze["freeze_hash"]
           and release["executor"] == executor and release["one_shot"] is True
           and isinstance(release["release_id"], str) and bool(release["release_id"].strip()),
           "Release identity, executor or one-shot permission differs")
    allowed = release["endpoints"]
    permit(isinstance(allowed, list) and bool(allowed) and all(isinstance(item, str) for item in allowed)
           and len(set(allowed)) == len(allowed) and set(allowed) <= set(endpoints), "Unauthorized endpoint allow-list")
    now = now or datetime.now(timezone.utc)
    created, issued, expires = (utc(freeze["created_utc"]), utc(release["issued_utc"]), utc(release["expires_utc"]))
    permit(created <= issued <= now < expires, "Release is stale, premature or expired")
    signed = s.canonical_bytes({key: value for key, value in release.items() if key != "signature"})
    permit(verify_signature(signed, release["signature"]) is True, "Invalid supervisor signature")
    return [item for item in freeze["trajectories"] if s.endpoint_id(item) in allowed]


def supervisor_signature(message, signature):
    """Ed25519 detached signature; no caller-controlled key or verification bypass."""
    if not TRUST_PATH.is_file() or TRUST_PATH.resolve() != TRUST_PATH:
        return False
    try:
        decoded = base64.b64decode(signature, validate=True)
    except (ValueError, TypeError):
        return False
    if len(decoded) != 64:
        return False
    key_type = subprocess.run(["openssl", "pkey", "-pubin", "-in", str(TRUST_PATH), "-text_pub", "-noout"],
                              capture_output=True, check=False, text=True)
    if key_type.returncode != 0 or not key_type.stdout.startswith("ED25519 Public-Key:"):
        return False
    # OpenSSL's Ed25519 interface requires files for the raw message/signature.
    # These temporary files contain only public authorization metadata.
    with tempfile.TemporaryDirectory(prefix="test-signature-", dir=s.TRACK_ROOT / "tmp") as directory:
        source = Path(directory) / "message"
        detached = Path(directory) / "signature"
        source.write_bytes(message)
        detached.write_bytes(decoded)
        result = subprocess.run(["openssl", "pkeyutl", "-verify", "-pubin", "-inkey", str(TRUST_PATH),
                                 "-rawin", "-sigfile", str(detached), "-in", str(source)],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    return result.returncode == 0


def _claim_path(track_root):
    return Path(track_root) / "state" / CLAIM_NAME


def _completion_path(track_root):
    return Path(track_root) / "state" / COMPLETE_NAME


def require_unclaimed(track_root, output):
    output = Path(output)
    state = Path(track_root) / "state"
    related = (output, output.with_name("RESULTS_paired_seed.csv"), output.with_name("RESULTS_paired_summary.csv"),
               output.with_name("RESULTS_published.csv"), _claim_path(track_root), _completion_path(track_root),
               state / "TEST_FAILED.json")
    # A claim from any freeze also blocks the track's one-shot endpoint.
    permit(all(not os.path.lexists(path) for path in related), "An old claim or existing result blocks Test")
    permit(not any(state.glob("TEST_ENDPOINT_*.json")) and not any(state.glob("TEST_CACHE_*.json")),
           "Incomplete or old Test consumption receipt blocks Test")


def claim_test(track_root, output, freeze, release, *, authorize_again, stopped, lease_guard):
    """Durably reserve Test access once, immediately after all replay verifications."""
    permit(not stopped(), "Stop requested before Test claim")
    authorized = authorize_again()
    permit(authorized is True, "Release verification changed before claim")
    lease_guard()
    require_unclaimed(track_root, output)
    claim = dict(status="TEST_ACCESS_CLAIMED", study_id=s.STUDY, track_id=s.TRACK,
                 protocol_version=s.PROTOCOL, executor=release["executor"], freeze_hash=freeze["freeze_hash"],
                 release_id=release["release_id"], release_hash=s.canonical_hash(release),
                 endpoints=release["endpoints"], claimed_utc=datetime.now(timezone.utc).isoformat())
    permit(not stopped(), "Stop requested before Test claim publication")
    try:
        s.write_json(_claim_path(track_root), claim, exclusive=True, readonly=True)
    except FileExistsError as exc:
        raise PermissionError("Test release already claimed") from exc
    return claim


def _require_live_claim(track_root, claim, stopped, lease_guard):
    permit(not stopped(), "Stop requested after Test claim")
    lease_guard()
    permit(s.read_json(_claim_path(track_root)) == claim and claim["status"] == "TEST_ACCESS_CLAIMED"
           and not _completion_path(track_root).exists(), "Durable Test claim differs or has completed")


def orchestrate_one_shot(freeze, release, items, track_root, output, *, replay, authorize_again, stopped,
                         lease_guard, load_dataset, infer, cache_key, result_writer):
    """Replay and verify every admitted state before atomically claiming and loading any Test row.

    Dependencies are explicit so synthetic tests can prove that rejected grants never call a loader.
    The production CLI supplies the only real loader and signature verifier.
    """
    require_unclaimed(track_root, output)
    permit(not stopped(), "Stop requested before replay")
    permit(len(items) == len(release["endpoints"]) and
           {s.endpoint_id(item) for item in items} == set(release["endpoints"]),
           "Replay endpoint set differs from release")
    permit(authorize_again() is True, "Authorization rejected before replay")
    lease_guard()
    states = {}
    rows = []
    try:
        for item in items:
            permit(not stopped(), "Stop requested during replay")
            lease_guard()
            state_id = s.endpoint_id(item)
            states[state_id] = replay(item)
        permit(len(states) == len(items), "Replay did not return every authorized state")
        claim = claim_test(track_root, output, freeze, release, authorize_again=authorize_again,
                           stopped=stopped, lease_guard=lease_guard)
        state_dir = Path(track_root) / "state"
        try:
            # A cache lives once per authorized dataset. An endpoint state lives until its single use.
            for dataset in sorted({item["config"]["dataset"] for item in items}):
                _require_live_claim(track_root, claim, stopped, lease_guard)
                cache_marker = state_dir / f"TEST_CACHE_{dataset}_CLAIM.json"
                permit(dataset in s.DATASETS.values(), "Unknown Test dataset")
                s.write_json(cache_marker, dict(dataset=dataset, freeze_hash=claim["freeze_hash"],
                                               release_id=claim["release_id"], status="TEST_CACHE_OPEN_CLAIMED"),
                             exclusive=True, readonly=True)
                split, verification = load_dataset(dataset, claim)
                s.write_json(state_dir / f"TEST_CACHE_{dataset}_VERIFIED.json", verification, exclusive=True, readonly=True)
                used = {}
                dataset_items = [item for item in items if item["config"]["dataset"] == dataset]
                for item in dataset_items:
                    _require_live_claim(track_root, claim, stopped, lease_guard)
                    state_id = s.endpoint_id(item)
                    identity = dict(profile=item["key"][0], arm=item["key"][1], seed=item["key"][2],
                                    endpoint_id=state_id, split="test", source="new_t2", readout=s.FAST,
                                    selected_epoch=item["selected"]["selected_epoch"],
                                    selected_model_hash=item["selected"]["selected_model_hash"],
                                    evaluation_kernel=item["selected"]["evaluation_kernel"], data_hash=item["data_hash"],
                                    config_hash=item["config_hash"], freeze_hash=freeze["freeze_hash"])
                    marker = state_dir / f"TEST_ENDPOINT_{state_id}_CLAIM.json"
                    unique = cache_key(item)
                    reuse = unique in used
                    s.write_json(marker, identity | dict(status="TEST_ENDPOINT_CLAIMED", inference_passes=0 if reuse else 1),
                                 exclusive=True, readonly=True)
                    if reuse:
                        first_id, metrics = used[unique]
                        result = identity | metrics | dict(inference_passes=0, test_seconds=0., alias_of=first_id)
                    else:
                        metrics = infer(item, states[state_id], split)
                        s.validate_metrics({field: metrics[field] for field in s.METRICS + s.COUNTS})
                        used[unique] = (state_id, metrics)
                        result = identity | metrics | dict(inference_passes=1, alias_of=None)
                    del states[state_id]
                    rows.append(result)
                    s.write_json(state_dir / f"TEST_ENDPOINT_{state_id}_COMPLETE.json", result,
                                 exclusive=True, readonly=True)
                del split, used
                gc.collect()
            _require_live_claim(track_root, claim, stopped, lease_guard)
            result_hashes = result_writer(rows, claim)
            result = dict(status="TEST_COMPLETE", freeze_hash=freeze["freeze_hash"], release_id=claim["release_id"],
                          claim_hash=s.canonical_hash(claim), logical_endpoints=len(rows),
                          inference_passes=sum(row["inference_passes"] for row in rows),
                          test_access_count=sum(row["inference_passes"] for row in rows),
                          result_hashes=result_hashes, completed_utc=datetime.now(timezone.utc).isoformat(), saved_weights=0)
            s.write_json(_completion_path(track_root), result, exclusive=True, readonly=True)
            return result
        except BaseException as exc:
            # A failed claimed attempt remains permanently consumed until the supervisor handles it.
            s.write_json(state_dir / "TEST_FAILED.json", dict(freeze_hash=freeze["freeze_hash"],
                         release_id=release["release_id"], status="TEST_FAILED_AFTER_CLAIM",
                         error=f"{type(exc).__name__}: {exc}", completed_endpoint_ids=[row["endpoint_id"] for row in rows]),
                         exclusive=True, readonly=True)
            raise
    finally:
        states.clear()
        gc.collect()


def _frozen_run_records(freeze, track_root):
    from . import provenance as p
    sources = p.verify_sources(track_root)
    permit(freeze["sources"] == sources and freeze["source_hash"] == p.digest(sources)
           and freeze["stage2b_approval_sha256"] == s.stage2b_approval(track_root)
           and freeze["runtime"] == p.runtime_identity() and freeze["design_sha256"] == p.sha_file(track_root / "DESIGN.md"),
           "Source, design or runtime differs from freeze")
    refs = s.historical_refs(track_root)
    permit(freeze["reference_sources"] == refs["source_hashes"]
           and freeze["data_hashes"] == refs["reference"]["read_only_data"]["data_hash"], "Frozen reference/data pins differ")
    runs, attempts, failures = s.gather_runs(track_root, refs, sources)
    decision = s.stage2a_decision(runs, refs)
    # Summary may append strongest-simple ranking, but core selection/gates must reproduce.
    frozen_decision = freeze["decision"]
    permit(all(frozen_decision[name] == decision[name] for name in ("roster", "C_trigger", "formal_complete", "formal_total"))
           and all(frozen_decision["profiles"][profile][name] == decision["profiles"][profile][name]
                   for profile in s.PROFILES for name in ("screen_arm", "sign", "P_gate", "H_family", "H_ranking", "H_gate")),
           "Frozen decision no longer reproduces")
    permit(attempts == freeze["attempts"] and failures == freeze["failures"], "Attempt roster changed since freeze")
    keys = {("formal", *item["key"]) for item in freeze["trajectories"]}
    permit(keys == {key for key in runs if key[0] == "formal"}, "Frozen formal roster differs")
    for item in freeze["trajectories"]:
        record = runs[("formal", *item["key"])]
        permit(Path(item["path"]) == record.path and item["config"] == record.manifest["config"]
               and item["complete_sha256"] == s.sha_file(record.path / "complete.json")
               and item["manifest_sha256"] == s.sha_file(record.path / "run_manifest.json")
               and item["epochs_sha256"] == s.sha_file(record.path / "epochs.jsonl")
               and item["selected"] == record.endpoint
               and all(item[field] == record.complete[field] for field in ("config_hash", "init_hash", "data_hash", "source_hash", "row_order_digest")),
               "Frozen trajectory receipt differs")
    return runs, refs


def _load_verified_dataset(dataset, claim, track_root, stopped, lease_guard):
    """Native EXP094 Test population adapter, entered only after the durable T2 claim."""
    _require_live_claim(track_root, claim, stopped, lease_guard)
    from . import provenance as p
    from experiments.history_information_20261124 import sources
    from experiments.conditional_information_momentum_20261102_v3 import protocol as v3

    contract = p.native.r10.plan()["test_data_contract"]
    for field in ("sources_py", "data_manifest", "source_manifest", "v3_resolved_protocol"):
        p.native.r10.file_ref(contract[field])
    permit(Path(sources.__file__).resolve() == Path(contract["sources_py"]["path"]), "Test encoder source differs")
    for filename, expected in sources._SHARED_GA31_BLOBS.items():
        for root in (sources._MAIN_GA31, sources._PUBLISHED_GA31):
            sources._verified_contents(sources.ROOT / root / filename, expected)

    canonical = v3.load_protocol()["datasets"][dataset]
    expected = canonical["source"]
    planned = sources.manifest()["datasets"][dataset]
    manifest = s.read_json(Path(contract["data_manifest"]["path"]))[dataset]
    shared_ref = s.CONTROL / "reference_manifest.json"
    permit(s.sha_file(shared_ref) == p.preflight()["inputs_sha256"][str(shared_ref)], "Shared raw identity pin changed")
    reference = s.read_json(shared_ref)["read_only_data"]["raw_csv_sealed_until_test_release"][dataset]
    path = Path(reference["path"])
    aliases = {str(path), str(Path("/home/xzf/data") / path.relative_to("/home_new/xzf/datasets"))}
    permit({str(canonical["csv"]), str(planned["csv"]), manifest["raw_path"]} <= aliases
           and reference["sha256"] == expected["raw_sha256"] == planned["raw_sha256"]
           and manifest["include_test"] is False and manifest["preprocessing_fit"] == "train_only"
           and all(expected[field] == manifest[field] for field in ("raw_sha256", "encoder_hash", "scaler_hash")),
           "Test/Train population identity differs")
    for group in ("array_hashes", "split_row_fingerprints", "split_row_id_hashes", "split_rows"):
        permit(all(expected[group][key] == value for key, value in manifest[group].items()), "Split identities differ")
    _require_live_claim(track_root, claim, stopped, lease_guard)
    # This is the first raw file opening, strictly after release claim and exact replay.
    permit(s.sha_file(path) == expected["raw_sha256"], "Raw CSV SHA differs")
    t, v, h = (expected["split_rows"][name] for name in ("train", "validation", "test"))
    length = t + v + h
    permit(t == int(length * .8) and t + v == int(length * .9), "Raw split boundaries differ")
    bounds = {"train": (0, t), "validation": (t, t+v), "test": (t+v, length)}
    _require_live_claim(track_root, claim, stopped, lease_guard)
    features, splits = sources._encode(dataset, path, bounds, ("test",))
    verified = sources._verified(dataset, path, expected, features, splits)
    split = splits["test"]
    permit(set(splits) == {"test"} and verified["include_test"] is True
           and verified["preprocessing_fit"] == "train_only" and len(split.y) == h
           and all(not array.flags.writeable for array in (split.x, split.y, split.row_ids)),
           "Authorized cache differs from frozen read-only natural population")
    return split, dict(dataset=dataset, split="test", freeze_hash=claim["freeze_hash"],
                       release_id=claim["release_id"], verification=verified, source_openings=1, saved_weights=0)


def _native_infer(item, model, split, track_root):
    from . import provenance as p, train
    from experiments.va_hat_20261220 import models
    import torch
    endpoint, config = item["selected"], item["config"]
    device = p.device_for_lease("EVAL")
    permit(train.baseline.state_digest(model.state_dict()) == endpoint["selected_model_hash"], "Test model digest differs")
    permit(models.eval_kernel(config["dataset"], endpoint["selected_epoch"]) == endpoint["evaluation_kernel"],
           "Selected evaluation kernel differs")
    lease = p.guard_lease("EVAL")
    started = time.perf_counter()
    try:
        with train.ProcessMemory(lease) as sampler:
            model.to(device).requires_grad_(False)
            torch.cuda.reset_peak_memory_stats(device)
            values = models.evaluate({s.FAST: model}, config["dataset"], endpoint["selected_epoch"], split.x, split.y,
                                     config["eval_batch_size"], device, readouts=(s.FAST,))[s.FAST]
            resources = train.resources(device, sampler)
        return s.validate_metrics(values) | dict(test_seconds=time.perf_counter()-started, evaluation_rows=len(split.y), **resources)
    finally:
        model.cpu()
        torch.cuda.empty_cache()
        gc.collect()


def _historical_test_rows(freeze, claim, track_root, stopped, lease_guard):
    """Historical EXP094 scalar rows, referenced only after authorization and never replayed."""
    _require_live_claim(track_root, claim, stopped, lease_guard)
    path = s.TABLES / "test_selected.csv"
    table_manifest = s.read_json(s.TABLES / "TABLE_MANIFEST.json")
    expected_sha = next(item["sha256"] for item in table_manifest["tables"] if item["filename"] == path.name)
    permit(s.sha_file(path) == expected_sha, "Historical Test reference table changed")
    references = {(row["profile"], row["arm"], row["seed"], row["readout"]): row
                  for row in freeze["validation_references"] if row["readout"] == s.FAST}
    results = []
    for row in s._read_csv(path):
        key = (row["profile"], row["arm_variant"], int(row["seed"]), row["readout"])
        if key not in references:
            continue
        ref = references[key]
        permit(row["split"] == "test" and row["freeze_hash"] == ref["freeze_hash"]
               and row["selected_model_hash"] == row["model_hash"] == ref["selected_model_hash"]
               and int(row["selected_epoch"]) == ref["selected_epoch"]
               and all(row[field] == ref[field] for field in ("config_hash", "data_hash", "init_hash", "evaluation_kernel")),
               "Historical Test endpoint identity differs")
        results.append(dict(profile=key[0], arm=key[1], seed=key[2], readout=key[3], phase="historical", split="test",
                            source="EXP094_historical_reuse", selected_epoch=ref["selected_epoch"],
                            selected_model_hash=ref["selected_model_hash"], reference_sha256=expected_sha)
                       | s._csv_metrics(row))
    permit(len(results) == len(references), "Historical Test references incomplete")
    return results


def _publish_results(rows, freeze, claim, track_root, output, stopped, lease_guard):
    historical = _historical_test_rows(freeze, claim, track_root, stopped, lease_guard)
    index = s._index_selected([dict(row, phase="formal") for row in rows] + historical)
    paired_seed, paired_summary = [], []
    specs = set(s._pair_specs(freeze["decision"]))
    for profile, status in freeze["decision"]["profiles"].items():
        if status.get("H_family") and status.get("strongest_simple"):
            specs.add((profile, status["H_family"], status["strongest_simple"]))
    for profile, cand, ref in sorted(specs):
        seed, summary = s._pair_comparison(index, profile, cand, ref)
        paired_seed.extend(seed)
        paired_summary.extend(summary)
    published = []
    references = s.read_json(s.CONTROL / "reference_manifest.json")["published_baselines"]
    for profile in s.PROFILES:
        for arm in s.FORMAL_ARMS:
            if not all((profile, arm, seed, s.FAST) in index for seed in s.SEEDS):
                continue
            for model, ref in references[s.DATASETS[profile]].items():
                if "test_macro_auc_mean" not in ref:
                    continue
                auc = sum(index[profile, arm, seed, s.FAST]["macro_auc"] for seed in s.SEEDS)/5
                published.append(dict(profile=profile, arm=arm, reference=model, reference_source=ref["source"],
                                      candidate_macro_auc=auc, reference_macro_auc=ref["test_macro_auc_mean"],
                                      mean_delta=auc-ref["test_macro_auc_mean"], split="test", comparison_scope="mean_only"))
    paths = {output: rows, output.with_name("RESULTS_paired_seed.csv"): paired_seed,
             output.with_name("RESULTS_paired_summary.csv"): paired_summary, output.with_name("RESULTS_published.csv"): published}
    for path, data in paths.items():
        _require_live_claim(track_root, claim, stopped, lease_guard)
        s.write_csv(path, data, exclusive=True)
    return {str(path): s.sha_file(path) for path in paths}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", required=True, type=Path)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    track_root = s.TRACK_ROOT
    # All user-provided file names must be the exact registered locations.
    permit(args.freeze == track_root / "FREEZE.json" and args.release == RELEASE_PATH
           and args.output == track_root / "RESULTS.csv", "Unexpected freeze, release or output location")
    permit(args.freeze.is_file() and args.freeze.resolve() == args.freeze and args.freeze.stat().st_mode & 0o222 == 0,
           "A read-only Validation freeze is required")
    permit(args.release.is_file() and args.release.resolve() == args.release, "Supervisor Test release is required")
    freeze, release = s.read_json(args.freeze), s.read_json(args.release)
    items = validate_release(freeze, release, supervisor_signature)
    require_unclaimed(track_root, args.output)
    from . import provenance as p, train
    stop_control = train.StopControl(track_root)
    stop_control.install()
    stop_control.check(force=True)
    p.guard_lease("EVAL")
    runs, _ = _frozen_run_records(freeze, track_root)
    permit(bool(items), "No authorized new endpoints")

    def authorize_again():
        if s.read_json(args.freeze) != freeze or s.read_json(args.release) != release:
            return False
        validate_release(freeze, release, supervisor_signature)
        return p.verify_sources(track_root) == freeze["sources"]

    def replay(item):
        record = runs[("formal", *item["key"])]
        endpoint = item["selected"]
        model = train.replay(track_root, item["config"], record.epochs[:endpoint["selected_epoch"]], endpoint)
        permit(train.baseline.state_digest(model.state_dict()) == endpoint["selected_model_hash"]
               and all(tensor.device.type == "cpu" for tensor in model.state_dict().values()),
               "Exact selected state must be verified in CPU RAM before claim")
        return model

    def stopped():
        return stop_control(force=True)

    def guard():
        return p.guard_lease("EVAL")

    def load_dataset(dataset, claim):
        return _load_verified_dataset(dataset, claim, track_root, stopped, guard)

    try:
        orchestrate_one_shot(freeze, release, items, track_root, args.output, replay=replay,
                            authorize_again=authorize_again, stopped=stopped, lease_guard=guard,
                            load_dataset=load_dataset, infer=lambda item, model, split: _native_infer(item, model, split, track_root),
                            cache_key=lambda item: (item["config"]["dataset"], item["data_hash"],
                                item["selected"]["selected_model_hash"], item["selected"]["evaluation_kernel"]),
                            result_writer=lambda rows, claim: _publish_results(rows, freeze, claim, track_root,
                                args.output, stopped, guard))
    finally:
        import torch
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Future, issuer-authorized one-shot T4 Test replay and inference.

The supervisor must provide the independently trusted release verification
contract before this entry point can run. Importing this module is CPU-only
and has no dataset, research runtime, or Test loader side effects.
"""
import argparse
import base64
import csv
import io
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from experiments.mdmt_t4_embedding_subspace import freeze as f

RELEASE = f.C / "TEST_RELEASES/TEST_RELEASE_T4.json"
ISSUER_CONTRACT = f.C / "TEST_RELEASES/T4_ISSUER_VERIFICATION.json"
ISSUER_KEY = f.C / "TEST_RELEASES/T4_ISSUER_PUBLIC_KEY.pem"
OPENSSL = Path(f.PYTHON).with_name("openssl")
STATE = f.T / "state"
TMP = f.T / "tmp"
PAIRED_SEED = f.T / "RESULTS_PAIRED_SEED.csv"
PAIRED_SUMMARY = f.T / "RESULTS_PAIRED_SUMMARY.csv"
OUTPUT_PATHS = dict(results=str(f.RESULTS), paired_seed=str(PAIRED_SEED), paired_summary=str(PAIRED_SUMMARY))
ISSUER = "Antigravity"
SCHEMA = "mdmt-t4-ed25519-v1"
CELLS = tuple(f"d{d}t{t}" for d in range(3) for t in range(2))
REQUIRED_METRICS = {"macro_auc", "macro_logloss"} | {
    f"{cell}_{name}" for cell in CELLS for name in ("auc", "logloss", "n", "negative", "positives")
}


def require(condition, message):
    if not condition:
        raise PermissionError(message)


def sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def path_slot(freeze_hash, state_directory=STATE):
    require(sha256(freeze_hash), "Invalid freeze digest")
    return state_directory / f"TEST_CLAIM_{freeze_hash}.json"


def completion_slot(freeze_hash, state_directory=STATE):
    return state_directory / f"TEST_COMPLETE_{freeze_hash}.json"


def unused(freeze_hash, paths, state_directory):
    markers = [path_slot(freeze_hash, state_directory), completion_slot(freeze_hash, state_directory)]
    require(not any(os.path.lexists(path) for path in (*markers, *paths.values())),
            "Test release already consumed or an output exists")


def verify_signature(envelope, contract, key, tmpdir):
    """Verify Ed25519 over canonical payload bytes using issuer-owned material."""
    require(set(envelope) == {"payload", "signature"} and isinstance(envelope["payload"], dict),
            "Malformed signed release envelope")
    require(contract.get("schema") == SCHEMA and contract.get("issuer") == ISSUER
            and contract.get("study_id") == f.STUDY_ID and contract.get("track_id") == f.TRACK_ID
            and contract.get("protocol_version") == f.PROTOCOL_VERSION
            and contract.get("algorithm") == "Ed25519"
            and contract.get("key_sha256") == f.sha_file(key) and sha256(contract["key_sha256"])
            and isinstance(contract.get("key_id"), str) and contract["key_id"],
            "Missing or inconsistent Antigravity verification material")
    payload = envelope["payload"]
    require(payload.get("key_id") == contract["key_id"], "Wrong signing key identity")
    try:
        signature = base64.b64decode(envelope["signature"], validate=True)
    except (ValueError, TypeError) as exc:
        raise PermissionError("Malformed signature") from exc
    require(len(signature) == 64, "Wrong Ed25519 signature length")
    with tempfile.TemporaryDirectory(dir=tmpdir, prefix="release-verify-") as directory:
        root = Path(directory)
        key_copy = root / "issuer.pem"
        key_copy.write_bytes(key.read_bytes())
        require(f.sha_file(key_copy) == contract["key_sha256"], "Issuer key changed during verification")
        # Verify the exact Ed25519 SubjectPublicKeyInfo structure, not merely a
        # successful signature with some other key type supported by OpenSSL.
        der = subprocess.run([str(OPENSSL), "pkey", "-pubin", "-in", str(key_copy), "-outform", "DER"],
                             capture_output=True, check=False)
        require(der.returncode == 0 and len(der.stdout) == 44
                and der.stdout.startswith(bytes.fromhex("302a300506032b6570032100")),
                "Issuer key is not Ed25519")
        data, sig = root / "payload", root / "signature"
        data.write_bytes(f.canonical(payload))
        sig.write_bytes(signature)
        result = subprocess.run([str(OPENSSL), "pkeyutl", "-verify", "-pubin", "-inkey", str(key_copy),
                                 "-rawin", "-in", str(data), "-sigfile", str(sig)],
                                capture_output=True, check=False)
        require(result.returncode == 0, "Invalid Antigravity signature")
    return payload


def endpoint_map(frozen):
    records = {}
    for row in frozen["endpoints"]:
        key = tuple(row["key"])
        require(len(key) == 3 and key[0] in ("ML_A00", "KR_R5") and key[2] in range(2022, 2027)
                and key not in records and row["mode"] in ("replay", "reference")
                and sha256(row["raw_sha256"]) and sha256(row["test_population_fingerprint"])
                and sha256(row["selected"]["selected_model_hash"]), "Invalid or duplicate frozen endpoint")
        records[key] = row
    require(set(records) == {tuple(key) for key in frozen["allowed_keys"]}
            and len(records) == len(frozen["allowed_keys"]), "Frozen endpoint roster differs")
    return records


def check_metrics(metrics, rows=None):
    require(REQUIRED_METRICS <= set(metrics)
            and all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                    for value in metrics.values()), "Invalid Test metric vector")
    for cell in CELLS:
        n, pos, neg = (metrics[f"{cell}_{name}"] for name in ("n", "positives", "negative"))
        require(all(value == int(value) and value > 0 for value in (n, pos, neg))
                and n == pos + neg and 0 <= metrics[f"{cell}_auc"] <= 1
                and metrics[f"{cell}_logloss"] >= 0, "Invalid six-cell Test metric/support")
    for metric in ("auc", "logloss"):
        mean = math.fsum(metrics[f"{cell}_{metric}"] for cell in CELLS) / 6
        require(math.isclose(metrics[f"macro_{metric}"], mean, rel_tol=0, abs_tol=2e-15),
                "Test Macro metric differs from six-cell average")
    require(all(metrics[f"d{d}t0_n"] == metrics[f"d{d}t1_n"] for d in range(3)),
            "Test tasks have different domain populations")
    if rows is not None:
        require(sum(metrics[f"d{d}t0_n"] for d in range(3)) == rows, "Test row count differs")


def reference_result(record, reference):
    """Validate an issuer-attested exact historical endpoint without opening Test."""
    require(isinstance(reference, dict), "Missing issuer-attested historical endpoint")
    selected = record["selected"]
    require(reference.get("key") == record["key"] and reference.get("split") == "test"
            and reference.get("data_hash") == record["data_hash"]
            and reference.get("raw_sha256") == record["raw_sha256"]
            and reference.get("test_population_fingerprint") == record["test_population_fingerprint"]
            and all(reference.get(name) == selected[name]
                    for name in ("readout", "selected_epoch", "selected_model_hash"))
            and reference.get("evaluation_kernel") == selected["evaluation_kernel"]
            and isinstance(reference.get("source"), str) and reference["source"]
            and sha256(reference.get("source_sha256")), "Historical Test endpoint identity differs")
    rows = 100021 if record["key"][0] == "ML_A00" else 250767
    check_metrics(reference["metrics"], rows)
    return dict(reference["metrics"]), dict(source="historical_reference",
                                             reference_source=reference["source"],
                                             reference_sha256=reference["source_sha256"],
                                             test_population_fingerprint=reference["test_population_fingerprint"],
                                             inference_passes=0, wall_seconds=0)


def verify_authorization(frozen, envelope, contract, public_key, paths, state_directory, tmpdir):
    # Signature verification precedes all model/code/data checks or imports.
    payload = verify_signature(envelope, contract, public_key, tmpdir)
    f.verify_freeze(frozen)
    require(payload.get("schema") == SCHEMA and payload.get("issuer") == ISSUER
            and payload.get("executor") == "T4"
            and all(payload.get(name) == value for name, value in f.identity_fields().items())
            and payload.get("freeze_hash") == frozen["freeze_hash"]
            and payload.get("source_hash") == frozen["source_hash"]
            and payload.get("code_patch_sha256") == frozen["code"]["patch_sha256"]
            and payload.get("data_hash") == frozen["data_hash"]
            and payload.get("output_paths") == {name: str(path) for name, path in paths.items()}
            and payload.get("claim_path") == str(path_slot(frozen["freeze_hash"], state_directory))
            and payload.get("split") == "test" and payload.get("one_shot") is True,
            "Release identity, executor, or path disagrees with freeze")
    records = endpoint_map(frozen)
    allowed, seen = [], set()
    for entry in payload["allowed_endpoints"]:
        key = tuple(entry["key"])
        require(key in records and key not in seen and entry.get("endpoint_sha256") == f.digest(records[key]),
                "Unknown, repeated, or changed approved endpoint")
        record = records[key]
        require(entry.get("mode") == record["mode"], "Endpoint replay/reference mode differs")
        if record["mode"] == "reference":
            reference_result(record, entry.get("reference"))
        else:
            require("reference" not in entry, "Replay endpoint has substituted reference")
        allowed.append((record, entry))
        seen.add(key)
    require(bool(allowed), "Release has no authorized endpoints")
    return payload, allowed


def authorize(frozen, envelope, contract, public_key, paths, state_directory, tmpdir):
    payload, allowed = verify_authorization(frozen, envelope, contract, public_key, paths, state_directory, tmpdir)
    unused(frozen["freeze_hash"], paths, state_directory)
    return payload, allowed


def claim(frozen, payload, state_directory):
    """The same freeze-scoped exclusive marker must be used by both executors."""
    marker = path_slot(frozen["freeze_hash"], state_directory)
    value = dict(status="TEST_ACCESS_CLAIMED", study_id=f.STUDY_ID, track_id=f.TRACK_ID,
                 freeze_hash=frozen["freeze_hash"], release_sha256=f.digest(payload),
                 executor=payload["executor"], claimed_at=time.time(), pid=os.getpid())
    f.publish_json(marker, value)
    return marker, value


def assert_claim(marker, value, stopped):
    require(not stopped(), "Execution interrupted")
    require(marker.is_file() and marker.resolve() == marker
            and value.get("pid") == os.getpid()
            and f.canonical(f.read_json(marker)) == f.canonical(value),
            "Exclusive Test claim changed")


def unique_state(record):
    selected = record["selected"]
    return (record["key"][0], record["data_hash"], selected["selected_model_hash"],
            record["raw_sha256"], record["test_population_fingerprint"],
            selected["evaluation_kernel"], selected["readout"])


def run_once(frozen, payload, allowed, paths, state_directory, stopped, replay,
             verify_state, load_cache, infer, pair_tables, release_state):
    """Own the claimed operation. Test cache is unreachable until all replays verify."""
    unused(frozen["freeze_hash"], paths, state_directory)
    require(not stopped(), "Execution interrupted before claim")
    marker, claim_value = claim(frozen, payload, state_directory)
    models, results, evaluated = {}, [], {}
    try:
        # Even identical states from distinct training keys must reproduce
        # their own selected Validation endpoints and row-order prefix.
        for record, entry in allowed:
            assert_claim(marker, claim_value, stopped)
            if record["mode"] == "reference":
                metrics, resources = reference_result(record, entry["reference"])
                identity = unique_state(record)
                if identity in evaluated:
                    require(evaluated[identity][0] == metrics, "Conflicting historical result for one state")
                evaluated[identity] = metrics, resources
                continue
            model = replay(record, stopped)
            key = tuple(record["key"])
            models[key] = model
            require(model is not None and verify_state(model, record), "Selected replay state hash differs")
            del model
        assert_claim(marker, claim_value, stopped)
        require(set(models) == {tuple(record["key"]) for record, _ in allowed if record["mode"] == "replay"},
                "Incomplete selected RAM custody")
        require(all(verify_state(models[tuple(record["key"])], record) for record, _ in allowed
                    if record["mode"] == "replay"), "Selected RAM state changed before Test access")
        # One read-only population per dataset. Access only when a fresh
        # inference is necessary; authenticated historical duplicates reuse.
        for profile in ("ML_A00", "KR_R5"):
            cache = None
            try:
                for record, entry in allowed:
                    if record["key"][0] != profile:
                        continue
                    assert_claim(marker, claim_value, stopped)
                    identity = unique_state(record)
                    key = tuple(record["key"])
                    if record["mode"] == "reference":
                        metrics, resources = reference_result(record, entry["reference"])
                    elif identity in evaluated:
                        metrics, prior = evaluated[identity]
                        resources = dict(source="same_state_alias", inference_passes=0, wall_seconds=0,
                                         alias_source=prior.get("source_key", prior.get("reference_source")))
                    else:
                        if cache is None:
                            cache = load_cache(profile, marker, claim_value, models,
                                               {(row["profile"], row["arm_variant"], row["seed"]) for row in results})
                            assert_claim(marker, claim_value, stopped)
                        metrics, resources = infer(models[key], record, cache)
                        check_metrics(metrics, 100021 if profile == "ML_A00" else 250767)
                        resources = dict(resources, source="new_test", source_key=list(key), inference_passes=1)
                        evaluated[identity] = metrics, resources
                    results.append(dict(profile=profile, arm_variant=key[1], seed=key[2],
                                        split="test", freeze_hash=frozen["freeze_hash"],
                                        endpoint_sha256=f.digest(record), data_hash=record["data_hash"],
                                        raw_sha256=record["raw_sha256"],
                                        test_population_fingerprint=record["test_population_fingerprint"],
                                        **{name: record["selected"][name] for name in
                                           ("readout", "selected_epoch", "selected_model_hash", "evaluation_kernel")},
                                        **metrics, **{name: value for name, value in resources.items()
                                                       if name != "test_population_fingerprint"}))
                    if key in models:
                        release_state(models.pop(key))
            finally:
                cache = None
        assert_claim(marker, claim_value, stopped)
        require(len(results) == len(allowed), "Incomplete authorized Test result set")
        for profile in ("ML_A00", "KR_R5"):
            supports = {tuple(row[f"{cell}_{name}"] for cell in CELLS for name in
                              ("n", "negative", "positives")) for row in results if row["profile"] == profile}
            require(len(supports) <= 1, "Authorized results disagree on Test population support")
        paired_seed, paired_summary = pair_tables(frozen, results)
        tables = dict(results=results, paired_seed=paired_seed, paired_summary=paired_summary)
        committed = {}
        for name, rows in tables.items():
            assert_claim(marker, claim_value, stopped)
            stream = io.StringIO(newline="")
            fields = list(dict.fromkeys(field for row in rows for field in row)) or ["profile", "seed"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            f.publish(paths[name], stream.getvalue().encode("utf-8"))
            committed[name] = dict(path=str(paths[name]), sha256=f.sha_file(paths[name]), rows=len(rows))
        assert_claim(marker, claim_value, stopped)
        f.publish_json(completion_slot(frozen["freeze_hash"], state_directory),
                       dict(status="TEST_COMPLETE", freeze_hash=frozen["freeze_hash"],
                            release_sha256=f.digest(payload), files=committed, saved_weights=0))
    finally:
        for model in models.values():
            release_state(model)
        models.clear()


def live_inputs(frozen, allowed):
    """Authenticate current implementation, immutable receipts and Train/Val pins."""
    from experiments.mdmt_t4_embedding_subspace import provenance as q, train

    require(not q.stop_marker(), "Track stopped")
    require(f.package_identity() == frozen["code"]
            and f.sha_file(f.T / "DESIGN.md") == frozen["design_sha256"]
            and q.verify_sources() == frozen["sources"]
            and f.digest(frozen["sources"]) == frozen["source_hash"]
            and json.loads(f.canonical(q.runtime_identity())) == frozen["runtime"]
            and f.digest(frozen["runtime"]) == frozen["runtime_hash"]
            and f.sha_file(f.C / "reference_manifest.json") == frozen["reference_manifest_sha256"],
            "Current code, dependencies, runtime or design differ from freeze")
    reference = f.read_json(f.C / "reference_manifest.json")
    protocol_ref = train.p.r10.plan()["test_data_contract"]["v3_resolved_protocol"]
    protocol = f.read_json(train.p.r10.file_ref(protocol_ref))["datasets"]
    require(reference["read_only_data"] == frozen["data"] and f.digest(frozen["data"]) == frozen["data_hash"]
            and json.loads(f.canonical(train.p.DATA_PINS)) == frozen["data_pins"]
            and protocol_ref["sha256"] == frozen["test_protocol_metadata_sha256"],
            "Frozen data identity differs")
    datasets = set()
    for record, _ in allowed:
        profile = record["key"][0]
        dataset = "movielens" if profile == "ML_A00" else "kuairand"
        require(record["data_hash"] == train.p.DATA_HASH[dataset] and
                record["raw_sha256"] == frozen["data"]["raw_csv_sealed_until_test_release"][dataset]["sha256"]
                == protocol[dataset]["raw_sha256"]
                and record["test_population_fingerprint"] == protocol[dataset]["split_row_fingerprints"]["test"],
                "Endpoint data identity differs")
        datasets.add(dataset)
        if record["mode"] == "replay":
            receipt = record["receipt"]
            attempt = Path(receipt["attempt"])
            require(attempt.is_relative_to(f.OUTPUT) and attempt.resolve() == attempt
                    and f.sha_file(attempt / "validation_frozen.json") == record["receipt_sha256"]
                    and f.read_json(attempt / "validation_frozen.json") == receipt
                    and receipt["key"] == record["key"] and receipt["config"] == record["config"]
                    and receipt["selected"][train.p.FAST] == record["selected"]
                    and receipt["row_order_digest"] == record["row_order_digest"]
                    and receipt["init_hash"] == record["init_hash"], "Frozen trajectory receipt differs")
            train.verify_complete(attempt, receipt, verify_lengths=False)
    for dataset in datasets:
        require(train.p.load_inputs(dataset).data_hash == train.p.DATA_HASH[dataset],
                "Train/Validation cache identity differs")
    return q, train


def evaluate_production(frozen, envelope, payload, allowed, paths):
    # Authenticate even when this function is called directly. No dependency
    # injection of a lease, loader, fake verifier, or replay state is allowed.
    require(paths == {name: Path(path) for name, path in OUTPUT_PATHS.items()},
            "Use the registered absolute output paths")
    require(isinstance(envelope, dict) and isinstance(payload, dict)
            and envelope.get("payload") == payload and payload.get("executor") == "T4",
            "Absent or inconsistent T4 authorization")

    def authenticate():
        for path in (f.FREEZE, RELEASE, ISSUER_CONTRACT, ISSUER_KEY):
            require(path.is_file() and path.resolve() == path, "Required control material absent or linked")
        current_freeze, current_release = f.read_json(f.FREEZE), f.read_json(RELEASE)
        require(f.canonical(current_freeze) == f.canonical(frozen)
                and f.canonical(current_release) == f.canonical(envelope),
                "Release or freeze changed")
        fresh_payload, fresh_allowed = verify_authorization(
            current_freeze, current_release, f.read_json(ISSUER_CONTRACT), ISSUER_KEY, paths, STATE, TMP)
        require(f.canonical(fresh_payload) == f.canonical(payload)
                and f.canonical(fresh_allowed) == f.canonical(allowed),
                "Authorization changed during execution")

    authenticate()
    unused(frozen["freeze_hash"], paths, STATE)
    q, train = live_inputs(frozen, allowed)
    lease = q.require_lease("EVAL")
    authenticate()
    require(not q.stop_marker(), "Track stopped")
    import torch
    from experiments.mdmt_t4_embedding_subspace import summarize

    device = q.verify_device(lease)
    interrupted = False

    def interrupt(_signum, _frame):
        nonlocal interrupted
        interrupted = True
        raise InterruptedError("Authorized operation interrupted")

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupt)

    def stopped():
        return interrupted or q.stop_marker()

    def replay(record, stopped):
        return train.replay(f.OUTPUT, record["receipt"], stopped=stopped)

    def verify_state(model, record):
        return all(tensor.device.type == "cpu" and tensor.is_contiguous() and
                   tensor.dtype == torch.float32 and not tensor.requires_grad
                   for tensor in model.state_dict().values()) \
            and train.state_hash(model) == record["selected"]["selected_model_hash"]

    def load_test_population(profile, marker, claim_value, models, completed_keys):
        """Acquire Test only inside the authenticated production closure."""
        def guard():
            assert_claim(marker, claim_value, stopped)
            require(marker == path_slot(frozen["freeze_hash"]) and claim_value.get("status") == "TEST_ACCESS_CLAIMED"
                    and claim_value.get("study_id") == f.STUDY_ID and claim_value.get("track_id") == f.TRACK_ID
                    and claim_value.get("freeze_hash") == frozen["freeze_hash"]
                    and claim_value.get("release_sha256") == f.digest(payload)
                    and claim_value.get("executor") == "T4", "Claim identity differs from signed release")
            require(not any(os.path.lexists(path) for path in
                            (completion_slot(frozen["freeze_hash"]), *paths.values())),
                    "Test execution has already published a completion or output")
            authenticate()
            remaining = {tuple(record["key"]): record for record, _ in allowed
                         if record["mode"] == "replay" and tuple(record["key"]) not in completed_keys}
            require(set(models) == set(remaining) and any(key[0] == profile for key in remaining)
                    and all(verify_state(models[key], record) for key, record in remaining.items()),
                    "Authorized replay state custody or requested profile differs")
            current = q.require_lease("EVAL")
            require(all(current[name] == lease[name] for name in
                        ("lease_id", "gpu_uuid", "gpu_idx", "child_pid", "child_start_ticks",
                         "broker_pid", "broker_start_ticks")), "EVAL lease identity changed")
            assert_claim(marker, claim_value, stopped)

        p = train.p
        require(f.package_identity() == frozen["code"] and q.verify_sources() == frozen["sources"],
                "Code or source identity changed before Test import")
        guard()
        from experiments.history_information_20261124 import sources
        guard()
        from experiments.conditional_information_momentum_20261102_v3 import protocol as v3

        dataset = "movielens" if profile == "ML_A00" else "kuairand"
        contract = p.r10.plan()["test_data_contract"]
        for field in ("sources_py", "data_manifest", "source_manifest", "v3_resolved_protocol"):
            p.r10.file_ref(contract[field])
        require(Path(sources.__file__).resolve() == Path(contract["sources_py"]["path"]).resolve(),
                "Unexpected Test encoder module origin")
        for filename, expected in sources._SHARED_GA31_BLOBS.items():
            for root in (sources._MAIN_GA31, sources._PUBLISHED_GA31):
                sources._verified_contents(sources.ROOT / root / filename, expected)

        raw = frozen["data"]["raw_csv_sealed_until_test_release"][dataset]
        path = Path(raw["path"])
        canonical = v3.load_protocol()["datasets"][dataset]
        expected = canonical["source"]
        planned = sources.manifest()["datasets"][dataset]
        manifest = f.read_json(Path(contract["data_manifest"]["path"]))[dataset]
        aliases = {str(path), str(Path("/home/xzf/data") / path.relative_to("/home_new/xzf/datasets"))}
        require({str(canonical["csv"]), str(planned["csv"]), manifest["raw_path"]} <= aliases
                and expected["raw_sha256"] == raw["sha256"] == planned["raw_sha256"]
                and manifest["include_test"] is False and manifest["preprocessing_fit"] == "train_only"
                and all(expected[field] == manifest[field] for field in ("raw_sha256", "encoder_hash", "scaler_hash")),
                "Raw population or Train encoder identity differs")
        for group in ("array_hashes", "split_row_fingerprints", "split_row_id_hashes", "split_rows"):
            require(all(expected[group][key] == value for key, value in manifest[group].items()),
                    f"Population identity differs: {dataset}/{group}")
        guard()
        require(f.sha_file(path) == raw["sha256"], "Authorized raw population bytes differ")
        t, v, h = (expected["split_rows"][split] for split in ("train", "validation", "test"))
        total = t + v + h
        require(t == int(total * .8) and t + v == int(total * .9), "Natural split boundaries differ")
        bounds = {"train": (0, t), "validation": (t, t + v), "test": (t + v, total)}
        guard()
        features, splits = sources._encode(dataset, path, bounds, ("test",))
        guard()
        verified = sources._verified(dataset, path, expected, features, splits)
        guard()
        split = splits["test"]
        require(set(splits) == {"test"} and verified["include_test"] is True
                and verified["preprocessing_fit"] == "train_only" and len(split.y) == h
                and all(not array.flags.writeable for array in (split.x, split.y, split.row_ids)),
                "Authorized Test cache identity differs")
        return split, verified

    def infer(model, record, cache):
        split, identity = cache
        started = time.perf_counter()
        require(verify_state(model, record), "Selected state changed before inference")
        selected, config = record["selected"], record["config"]
        require(train.native.eval_kernel(config["dataset"], selected["selected_epoch"]) ==
                selected["evaluation_kernel"] and identity["split_row_fingerprints"]["test"] ==
                record["test_population_fingerprint"], "Selected evaluation kernel or population differs")
        torch.cuda.reset_peak_memory_stats(device)
        model.to(device).requires_grad_(False)
        try:
            readout = selected["readout"]
            values = train.native.evaluate({readout: model}, config["dataset"], selected["selected_epoch"],
                                           split.x, split.y, config["eval_batch_size"], device,
                                           readouts=(readout,))[readout]
            metrics = {name: value.item() if hasattr(value, "item") else value for name, value in values.items()}
            require(set(metrics) == set(selected["metrics"]), "Test metric schema differs from Validation")
            resources = dict(train.worker.resources(device), gpu_uuid=lease["gpu_uuid"],
                             gpu_lease_id=lease["lease_id"], wall_seconds=time.perf_counter()-started,
                             test_population_hash=identity["data_hash"],
                             test_population_fingerprint=identity["split_row_fingerprints"]["test"])
            return metrics, resources
        finally:
            model.cpu()
            torch.cuda.empty_cache()

    def pair_tables(frozen, results):
        endpoints = {(row["profile"], row["arm_variant"], row["seed"]): row for row in results}
        seed_rows, summary_rows = summarize.paired_tables(summarize.comparison_specs(frozen["formal_plan"]),
                                                          endpoints, {})
        for row in seed_rows:
            for field in ("candidate_missing", "reference_missing"):
                if row[field] == "missing_attempt":
                    row[field] = "not_authorized"
        return seed_rows, summary_rows

    def release_state(model):
        if model is not None:
            model.cpu()
        torch.cuda.empty_cache()

    run_once(frozen, payload, allowed, paths, STATE, stopped, replay, verify_state,
             load_test_population, infer, pair_tables, release_state)


def production(args):
    require(args.freeze == f.FREEZE and args.release == RELEASE and args.output == f.RESULTS,
            "Use the registered absolute freeze, release and output paths")
    for path in (f.FREEZE, RELEASE, ISSUER_CONTRACT, ISSUER_KEY):
        require(path.is_file() and path.resolve() == path, "Required control material absent or linked")
    paths = {name: Path(path) for name, path in OUTPUT_PATHS.items()}
    frozen, envelope = f.read_json(f.FREEZE), f.read_json(RELEASE)
    payload, allowed = authorize(frozen, envelope, f.read_json(ISSUER_CONTRACT), ISSUER_KEY, paths, STATE, TMP)
    if not os.environ.get("MDMT_GPU_LEASE_ID"):
        live_inputs(frozen, allowed)
        # The broker child repeats all authorization and identity checks.
        command = [f.PYTHON, "-B", str(f.C / "gpu_broker.py"), "run", "--track", "T4",
                   "--profile", "EVAL", "--est-mib", "3328", "--", f.PYTHON, "-B",
                   str(Path(__file__).resolve()), "--freeze", str(f.FREEZE),
                   "--release", str(RELEASE), "--output", str(f.RESULTS)]
        os.execv(f.PYTHON, command)
    evaluate_production(frozen, envelope, payload, allowed, paths)
    return 0


def mock_check():
    """Exercise the authorization and one-shot orchestration with synthetic CPU data."""
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Mock check requires hidden CUDA")
    cases = []
    with tempfile.TemporaryDirectory(dir=TMP, prefix="mock-release-") as directory:
        root = Path(directory)
        private, public = root / "mock-private.pem", root / "mock-public.pem"
        subprocess.run([str(OPENSSL), "genpkey", "-algorithm", "ED25519", "-out", str(private)],
                       check=True, capture_output=True)
        subprocess.run([str(OPENSSL), "pkey", "-in", str(private), "-pubout", "-out", str(public)],
                       check=True, capture_output=True)
        contract = dict(schema=SCHEMA, issuer=ISSUER, study_id=f.STUDY_ID, track_id=f.TRACK_ID,
                        protocol_version=f.PROTOCOL_VERSION, algorithm="Ed25519", key_id="ephemeral-mock",
                        key_sha256=f.sha_file(public))
        selected = dict(selected_epoch=9, selected_model_hash="1"*64, readout="ema_fast",
                        evaluation_kernel="forward_clean_logits")
        records = [dict(key=["ML_A00", arm, 2022], mode="replay", data_hash="2"*64,
                        raw_sha256="6"*64, test_population_fingerprint="7"*64, selected=selected)
                   for arm in ("G_PAR", "P_PAR")]
        frozen = dict(**f.identity_fields(), schema_version=1, split="validation", test_access_count=0,
                      source_hash="3"*64, data_hash="4"*64, code=dict(patch_sha256="5"*64),
                      endpoints=records, allowed_keys=[row["key"] for row in records])
        frozen["freeze_hash"] = f.digest(frozen)
        allowed_endpoints = [dict(key=row["key"], endpoint_sha256=f.digest(row), mode="replay") for row in records]

        def make_paths(name):
            state = root / name
            state.mkdir()
            paths = {label: state / (label + ".csv") for label in OUTPUT_PATHS}
            return state, paths

        def payload_for(state, paths):
            return dict(**f.identity_fields(), issuer=ISSUER, executor="T4", schema=SCHEMA,
                        key_id=contract["key_id"], freeze_hash=frozen["freeze_hash"],
                        source_hash=frozen["source_hash"], data_hash=frozen["data_hash"],
                        code_patch_sha256=frozen["code"]["patch_sha256"], split="test", one_shot=True,
                        output_paths={name: str(path) for name, path in paths.items()},
                        claim_path=str(path_slot(frozen["freeze_hash"], state)),
                        allowed_endpoints=allowed_endpoints)

        def sign(payload):
            data, signature = root / "sign-input", root / "sign-output"
            data.write_bytes(f.canonical(payload))
            subprocess.run([str(OPENSSL), "pkeyutl", "-sign", "-inkey", str(private), "-rawin",
                            "-in", str(data), "-out", str(signature)], check=True, capture_output=True)
            return dict(payload=payload, signature=base64.b64encode(signature.read_bytes()).decode("ascii"))

        def reject(name, callback):
            try:
                callback()
            except (PermissionError, ValueError, OSError, KeyError, InterruptedError):
                cases.append(name)
            else:
                raise AssertionError(f"Mock {name} unexpectedly succeeded")

        # No direct raw-loader function exists at module scope. A direct call
        # of the production evaluator with scratch arguments must fail before
        # touching any registered control or dataset path or importing runtime.
        assert "load_test_population" not in globals()
        cases.append("no_direct_raw_loader_entry")
        state, paths = make_paths("direct_unauthorized")
        signed = sign(payload_for(state, paths))
        reject("direct_unauthorized_evaluator",
               lambda: evaluate_production(frozen, signed, signed["payload"], [], paths))
        assert not list(state.iterdir())
        # Even with registered output path strings, a direct invocation
        # lacking a T4 authorization cannot read the fixed issuer files.
        registered = {name: Path(value) for name, value in OUTPUT_PATHS.items()}
        reject("direct_missing_authorization",
               lambda: evaluate_production(frozen, {}, {}, [], registered))
        reject("direct_wrong_executor",
               lambda: evaluate_production(frozen, {"payload": {"executor": ISSUER}},
                                           {"executor": ISSUER}, [], registered))

        for name, changes in (
            ("wrong_track", dict(track_id="INVALID")),
            ("wrong_freeze_hash", dict(freeze_hash="0"*64)),
            ("wrong_executor", dict(executor=ISSUER)),
            ("wrong_code_hash", dict(code_patch_sha256="0"*64)),
            ("wrong_data_hash", dict(data_hash="0"*64)),
            ("wrong_source_hash", dict(source_hash="0"*64)),
            ("wrong_endpoint", dict(allowed_endpoints=[dict(allowed_endpoints[0], endpoint_sha256="0"*64)])),
            ("wrong_output", dict(output_paths={})),
        ):
            state, paths = make_paths(name)
            signed = sign(dict(payload_for(state, paths), **changes))
            reject(name, lambda: authorize(frozen, signed, contract, public, paths, state, root))
            assert not list(state.iterdir())

        state, paths = make_paths("wrong_signature")
        signed = sign(payload_for(state, paths))
        wrong = dict(signed, signature=base64.b64encode(bytes(64)).decode("ascii"))
        reject("wrong_signature", lambda: authorize(frozen, wrong, contract, public, paths, state, root))
        reject("missing_issuer_material", lambda: authorize(frozen, signed, contract, root / "absent",
                                                           paths, state, root))
        assert not list(state.iterdir())

        # Values here are synthetic; population sizes only exercise the
        # evaluator's documented six-cell support and aggregation checks.
        metrics = dict(macro_auc=0.75, macro_logloss=0.5)
        for d, n in enumerate((33340, 33340, 33341)):
            for task in range(2):
                cell = f"d{d}t{task}"
                metrics.update({f"{cell}_auc": .75, f"{cell}_logloss": .5,
                                f"{cell}_n": n,
                                f"{cell}_positives": n//2, f"{cell}_negative": n-n//2})

        for mode in ("missing_state", "wrong_state", "interrupted", "success"):
            state, paths = make_paths(mode)
            signed = sign(payload_for(state, paths))
            payload, allowed = authorize(frozen, signed, contract, public, paths, state, root)
            calls = dict(replay=0, cache=0, infer=0, release=0)

            def replay(record, stopped):
                calls["replay"] += 1
                if calls["replay"] == 2:
                    if mode == "missing_state":
                        return None
                    if mode == "wrong_state":
                        return {"state_hash": "0"*64}
                    if mode == "interrupted":
                        raise InterruptedError("Synthetic interruption")
                return {"state_hash": record["selected"]["selected_model_hash"]}

            def check(model, record):
                return model["state_hash"] == record["selected"]["selected_model_hash"]

            def cache(profile, marker, claim_value, live_models, completed_keys):
                assert_claim(marker, claim_value, lambda: False)
                assert profile == "ML_A00" and not completed_keys and set(live_models) == {
                    tuple(record["key"]) for record in records}
                calls["cache"] += 1
                return "synthetic-cache"

            def infer(model, record, value):
                assert value == "synthetic-cache" and check(model, record)
                calls["infer"] += 1
                return metrics, {"wall_seconds": 0}

            def release_state(model):
                if model is not None:
                    calls["release"] += 1

            def execute():
                run_once(frozen, payload, allowed, paths, state, lambda: False, replay, check, cache,
                         infer, lambda *_: ([], []), release_state)

            if mode == "success":
                execute()
                assert calls == dict(replay=2, cache=1, infer=1, release=2)
                assert completion_slot(frozen["freeze_hash"], state).is_file()
                assert all(path.is_file() for path in paths.values())
                cases.append("authorized_one_shot_and_alias")
            else:
                reject(mode, execute)
                assert calls["cache"] == calls["infer"] == 0
                assert not completion_slot(frozen["freeze_hash"], state).exists()
                assert not any(path.exists() for path in paths.values())
            assert path_slot(frozen["freeze_hash"], state).is_file()
            claim_hash = f.sha_file(path_slot(frozen["freeze_hash"], state))
            reject("duplicate_claim_after_" + mode,
                   lambda: authorize(frozen, signed, contract, public, paths, state, root))
            assert f.sha_file(path_slot(frozen["freeze_hash"], state)) == claim_hash

        # Check atomic publication refuses replacement even if two executors
        # have passed the pre-claim state check.
        state, paths = make_paths("claim_race")
        payload = payload_for(state, paths)
        marker, _ = claim(frozen, payload, state)
        original = f.sha_file(marker)
        reject("exclusive_claim_race", lambda: claim(frozen, payload, state))
        assert original == f.sha_file(marker)
    assert "torch" not in sys.modules
    assert "experiments.history_information_20261124.sources" not in sys.modules
    print(json.dumps(dict(status="PASS", cases=cases, mock_only=True, actual_test_access_count=0,
                          actual_claim_count=0, saved_weights=0, cuda_operations=0), sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--release", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mock-check", action="store_true")
    args = parser.parse_args()
    if args.mock_check:
        require(args.freeze is args.release is args.output is None, "Mock checks cannot accept production paths")
        mock_check()
        return 0
    require(all((args.freeze, args.release, args.output)), "Freeze, release and output are required")
    return production(args)


if __name__ == "__main__":
    sys.exit(main())

"""One-shot Test entrypoint for an independently authorized T1 delegate.

The supervisor supplies the trust contract and signed release. All Test data
and historical Test table access is delayed until the durable route-wide claim.
"""
from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import os
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.mdmt_t1_selective_history import aggregate as a, freeze as f
else:
    from . import aggregate as a, freeze as f

TRUST = a.CONTROL / "TEST_RELEASES/TEST_TRUST_T1.json"
STATE = a.PRIVATE / "state"
RESERVATION = STATE / "TEST_REPLAY_RESERVATION.json"
CLAIM = STATE / "TEST_CLAIM.json"
COMPLETED = STATE / "TEST_COMPLETED.json"
FAILURE = STATE / "TEST_FAILURE.json"
OPENSSL = Path("/home_new/xzf/envs/miniconda3/bin/openssl")
TRUST_SCHEMA = "mdmt-test-trust-ed25519-v1"
RELEASE_SCHEMA = "mdmt-test-release-ed25519-v1"
ISSUER = "Antigravity Gemini"
EXECUTOR = "T1"


@dataclass(frozen=True)
class Authorization:
    freeze_hash: str
    freeze_file_sha256: str
    release_sha256: str
    trust_sha256: str
    release_id: str
    keys: tuple[str, ...]
    historical_keys: tuple[str, ...]


def _check(condition, message):
    if not condition:
        raise PermissionError(message)


def _fixed_file(path, expected):
    path = Path(path)
    _check(path.is_absolute() and path == expected and path.resolve() == expected,
           f"Expected fixed supervisor path: {expected}")
    _check(stat.S_ISREG(path.lstat().st_mode), f"Expected regular file: {path}")
    return path


def verify_ed25519(public_key_pem, payload, signature):
    """The pinned OpenSSL executable verifies the detached Ed25519 signature."""
    if not OPENSSL.is_file():
        raise PermissionError("No supported Ed25519 verifier is installed")
    with tempfile.TemporaryDirectory(prefix="release-verification-", dir=a.PRIVATE / "tmp") as name:
        directory = Path(name)
        key = directory / "public.pem"
        message = directory / "payload"
        signed = directory / "signature"
        key.write_bytes(public_key_pem.encode("ascii"))
        message.write_bytes(a.canonical(payload))
        signed.write_bytes(signature)
        # Ensure the trust material is specifically Ed25519; reject other public key algorithms.
        inspect = subprocess.run([str(OPENSSL), "pkey", "-pubin", "-in", str(key), "-text_pub", "-noout"],
                                 capture_output=True, text=True, timeout=10, check=False)
        if inspect.returncode != 0 or not inspect.stdout.startswith("ED25519 Public-Key:"):
            return False
        result = subprocess.run([str(OPENSSL), "pkeyutl", "-verify", "-pubin", "-inkey", str(key), "-rawin",
                                 "-in", str(message), "-sigfile", str(signed)], capture_output=True, timeout=10, check=False)
        return result.returncode == 0


def validate_permission(trust, release, frozen, freeze_file_sha, *, signature_verifier=verify_ed25519):
    """Pure metadata gate, separately testable with synthetic mock contracts."""
    _check(set(trust) == {"schema", "issuer", "study_id", "track_id", "protocol_version", "executor", "contract_id",
                         "algorithm", "public_key_pem", "public_key_sha256"}, "Unknown trust contract fields")
    _check(trust["schema"] == TRUST_SCHEMA and trust["issuer"] == ISSUER and trust["algorithm"] == "Ed25519"
           and trust["study_id"] == a.STUDY and trust["track_id"] == a.TRACK and trust["protocol_version"] == a.PROTOCOL
           and trust["executor"] == EXECUTOR and isinstance(trust["contract_id"], str) and trust["contract_id"],
           "Untrusted or unsupported supervisor contract")
    key = trust["public_key_pem"]
    _check(isinstance(key, str) and key.startswith("-----BEGIN PUBLIC KEY-----\n")
           and hashlib.sha256(key.encode("ascii")).hexdigest() == trust["public_key_sha256"],
           "Trusted public key identity differs")
    _check(set(release) == {"payload", "signature"}, "Unknown release envelope")
    payload = release["payload"]
    _check(set(payload) == {"schema", "issuer", "study_id", "track_id", "protocol_version", "executor", "contract_id",
                            "algorithm", "freeze_hash", "freeze_file_sha256", "evaluation_keys", "historical_reuse_keys", "release_id"},
           "Unknown release fields")
    _check(payload["schema"] == RELEASE_SCHEMA and payload["issuer"] == ISSUER and payload["algorithm"] == "Ed25519"
           and payload["study_id"] == a.STUDY and payload["track_id"] == a.TRACK and payload["protocol_version"] == a.PROTOCOL
           and payload["executor"] == EXECUTOR and payload["contract_id"] == trust["contract_id"], "Wrong release identity or executor")
    _check(payload["freeze_hash"] == frozen["freeze_hash"] and payload["freeze_file_sha256"] == freeze_file_sha,
           "Release is bound to a different freeze")
    _check(isinstance(payload["release_id"], str) and 0 < len(payload["release_id"]) <= 256, "Missing nonce")
    for name in ("evaluation_keys", "historical_reuse_keys"):
        keys = payload[name]
        _check(isinstance(keys, list) and all(isinstance(key, str) for key in keys)
               and len(set(keys)) == len(keys) and sorted(keys) == frozen[name], f"Unauthorized exact key set: {name}")
    signature = base64.b64decode(release["signature"], validate=True)
    _check(len(signature) == 64 and signature_verifier(key, payload, signature), "Release signature verification failed")
    return payload


def authorize(freeze_path, release_path):
    try:
        freeze_path = _fixed_file(freeze_path, f.FREEZE)
        release_path = _fixed_file(release_path, f.RELEASE)
        trust_path = _fixed_file(TRUST, TRUST)
        file_sha = a.sha_file(freeze_path)
        release_sha = a.sha_file(release_path)
        trust_sha = a.sha_file(trust_path)
        frozen = f.verify_freeze(freeze_path)
        payload = validate_permission(a.read_json(trust_path), a.read_json(release_path), frozen, file_sha)
        _check(file_sha == a.sha_file(freeze_path) and release_sha == a.sha_file(release_path)
               and trust_sha == a.sha_file(trust_path), "Authorization material changed during verification")
        auth = Authorization(frozen["freeze_hash"], file_sha, release_sha, trust_sha, payload["release_id"],
                             tuple(frozen["evaluation_keys"]), tuple(frozen["historical_reuse_keys"]))
        return auth, frozen
    except (ValueError, KeyError, OSError, TypeError, RuntimeError, AttributeError, UnicodeError, subprocess.SubprocessError) as exc:
        raise PermissionError(f"No verified T1 delegated Test authorization: {exc}") from exc


def _identity(auth):
    return dict(study_id=a.STUDY, track_id=a.TRACK, protocol_version=a.PROTOCOL, executor=EXECUTOR,
                freeze_hash=auth.freeze_hash, freeze_file_sha256=auth.freeze_file_sha256, release_sha256=auth.release_sha256,
                trust_sha256=auth.trust_sha256, release_id=auth.release_id, evaluation_keys=list(auth.keys),
                historical_reuse_keys=list(auth.historical_keys), saved_weights=0)


def require_unused(output):
    _check(Path(output) == f.RESULTS and output.is_absolute() and output.resolve() == f.RESULTS,
           "Unexpected result output path")
    _check(not any(path.exists() or path.is_symlink() for path in (RESERVATION, CLAIM, COMPLETED, FAILURE, output)),
           "The route's one-shot Test has already been reserved, claimed or completed")


def reserve(auth):
    try:
        a.exclusive_write(RESERVATION, a.canonical(dict(**_identity(auth), status="REPLAY_RESERVED", reserved_at=time.time())))
    except FileExistsError as exc:
        raise PermissionError("The T1 replay has already been reserved") from exc


def commit_claim(auth, verified_keys):
    _check(set(verified_keys) == set(auth.keys) and len(verified_keys) == len(auth.keys), "Replay verification key set incomplete")
    reservation = a.read_json(RESERVATION)
    _check(all(reservation[key] == value for key, value in _identity(auth).items())
           and reservation["status"] == "REPLAY_RESERVED", "Replay reservation differs")
    claim = dict(**_identity(auth), status="TEST_ACCESS_CLAIMED", replay_verified=True, claimed_at=time.time())
    try:
        a.exclusive_write(CLAIM, a.canonical(claim))
    except FileExistsError as exc:
        raise PermissionError("The T1 Test has already been claimed") from exc
    return claim


def _require_claim(auth, claim):
    """No loader or inference is entered without the durable shared claim."""
    from experiments.mdmt_t1_selective_history import provenance as p

    p.assert_running(training=False)
    _check(claim == a.read_json(CLAIM) and all(claim[key] == value for key,value in _identity(auth).items())
           and claim["status"] == "TEST_ACCESS_CLAIMED" and claim["replay_verified"] is True
           and not COMPLETED.exists(), "No valid committed Test claim")
    _check(a.sha_file(f.FREEZE) == auth.freeze_file_sha256 and a.sha_file(f.RELEASE) == auth.release_sha256
           and a.sha_file(TRUST) == auth.trust_sha256, "Committed Test sources changed")


def _verify_shared_test_sources(sources):
    """Match the native VA read-only verification of both pinned blob copies."""
    for filename, expected in sources._SHARED_GA31_BLOBS.items():
        for root in (sources._MAIN_GA31, sources._PUBLISHED_GA31):
            sources._verified_contents(sources.ROOT / root / filename, expected)


def _load_verified_test(dataset, auth, claim):
    _require_claim(auth, claim)
    # The pinned VA source helpers are loaded only behind the new T1 claim.
    from experiments.mdmt_t1_selective_history import provenance as p
    from experiments.history_information_20261124 import sources
    from experiments.conditional_information_momentum_20261102_v3 import protocol as v3

    marker = STATE / f"TEST_DATA_OPEN_{dataset}.json"
    a.exclusive_write(marker, a.canonical(dict(dataset=dataset, freeze_hash=auth.freeze_hash, release_id=auth.release_id,
                                                  status="DATA_OPEN_CLAIMED")))
    start = time.perf_counter()
    contract = p.va.r10.plan()["test_data_contract"]
    for field in ("sources_py", "data_manifest", "source_manifest", "v3_resolved_protocol"):
        p.va.r10.file_ref(contract[field])
    _check(Path(sources.__file__).resolve() == Path(contract["sources_py"]["path"]), "Test encoder module origin differs")
    _verify_shared_test_sources(sources)
    canonical = v3.load_protocol()["datasets"][dataset]
    expected = canonical["source"]
    planned = sources.manifest()["datasets"][dataset]
    manifest = a.read_json(Path(contract["data_manifest"]["path"]))[dataset]
    reference = a.read_json(a.REFERENCE)["read_only_data"]["raw_csv_sealed_until_test_release"][dataset]
    path = Path(reference["path"])
    aliases = {str(path), str(Path("/home/xzf/data") / path.relative_to("/home_new/xzf/datasets"))}
    _check({str(canonical["csv"]), str(planned["csv"]), manifest["raw_path"]} <= aliases
           and planned["raw_sha256"] == expected["raw_sha256"] == reference["sha256"]
           and manifest["include_test"] is False and manifest["preprocessing_fit"] == "train_only"
           and all(expected[name] == manifest[name] for name in ("raw_sha256", "encoder_hash", "scaler_hash")),
           "Train/Test population identity differs")
    for family in ("array_hashes", "split_row_fingerprints", "split_row_id_hashes", "split_rows"):
        _check(all(expected[family][key] == value for key, value in manifest[family].items()), f"Population signature differs: {family}")
    train, val, test = (expected["split_rows"][name] for name in ("train", "validation", "test"))
    total = train + val + test
    _check(train == int(total*.8) and train + val == int(total*.9), "Natural split boundaries changed")
    _require_claim(auth, claim)
    _check(a.sha_file(path) == expected["raw_sha256"], "Raw CSV differs from authorized population")
    bounds = {"train": (0, train), "validation": (train, train+val), "test": (train+val, total)}
    features, splits = sources._encode(dataset, path, bounds, ("test",))
    verified = sources._verified(dataset, path, expected, features, splits)
    split = splits["test"]
    _check(set(splits) == {"test"} and verified["include_test"] is True and len(split.y) == test
           and all(not array.flags.writeable for array in (split.x, split.y, split.row_ids)), "Test inputs are not the frozen read-only population")
    receipt = dict(dataset=dataset, freeze_hash=auth.freeze_hash, release_id=auth.release_id,
                   verified=verified, test_access_count=1, logical_data_openings=1, encode_seconds=time.perf_counter()-start)
    a.exclusive_write(STATE / f"TEST_DATA_VERIFIED_{dataset}.json", a.canonical(receipt))
    return split


def _historical_results(frozen, auth, claim):
    """Read only explicitly authorized historic scalar endpoint references after claim."""
    _require_claim(auth, claim)
    table_root = a.VA_REPORT / "tables"
    manifest = {r["filename"]: r for r in a.read_json(table_root / "TABLE_MANIFEST.json")["tables"]}
    source = table_root / "test_selected.csv"
    _check(a.sha_file(table_root / "TABLE_MANIFEST.json") == a.read_json(a.REFERENCE)["read_only_dependencies"]["exp094_table_manifest_sha256"]
           and a.sha_file(source) == manifest["test_selected.csv"]["sha256"], "Historical endpoint provenance differs")
    wanted = {key: frozen["historical_references"][key] for key in auth.historical_keys}
    results = {}
    for row in a._csv_rows(source):
        key = f"EXP094/{row['profile']}/{row['arm_variant']}/s{row['seed']}"
        if key not in wanted or row["readout"] != "ema_fast":
            continue
        ref = wanted[key]
        endpoint = ref["selected"]
        _check(key not in results and row["split"] == "test" and row["endpoint_rule"] == "selected"
               and int(row["selected_epoch"]) == endpoint["selected_epoch"]
               and row["selected_model_hash"] == endpoint["selected_model_hash"] and row["evaluation_kernel"] == endpoint["evaluation_kernel"]
               and all(row[field] == ref[field] for field in ("data_hash", "init_hash", "config_hash", "freeze_hash", "source_hash"))
               and row["validation_receipt_sha256"] == ref["validation_receipt_sha256"]
               and row["selected_model_hash"] == row["model_hash"], "Historical Test state differs")
        results[key] = _result(key, ref, a.metrics(row), "EXP094_REUSED_TEST", inference_passes=0)
        marker_name = hashlib.sha256(key.encode()).hexdigest()
        a.exclusive_write(STATE / f"TEST_ENDPOINT_{marker_name}_RESULT.json", a.canonical(results[key]))
    _check(a.sha_file(source) == manifest["test_selected.csv"]["sha256"], "Historical Test table changed during read")
    _check(set(results) == set(wanted), "Historical reference set incomplete")
    return results


def _result(key, row, metrics, origin, *, inference_passes, **extra):
    endpoint = row["selected"]
    return dict(key=key, profile=row["profile"], arm=row["arm"], seed=row["seed"], split="test", readout="ema_fast",
                selected_epoch=endpoint["selected_epoch"], selected_model_hash=endpoint["selected_model_hash"],
                evaluation_kernel=endpoint["evaluation_kernel"], origin=origin, inference_passes=inference_passes,
                metrics=metrics, **extra)


def _state_key(row):
    selected = row["selected"]
    return row["profile"], selected["evaluation_kernel"], selected["selected_model_hash"]


def verify_epoch_prefix(frozen_prefix, live_rows, receipt, key):
    _check(len(frozen_prefix) == len(live_rows) == 50, f"Frozen prefix incomplete: {key}")
    for index, (expected, row) in enumerate(zip(frozen_prefix, live_rows, strict=True)):
        train = row["train"]
        diag = train["diagnostics"]
        actual = dict(epoch=row["epoch"], row_order_hash=train["row_order_hash"],
                      action_prefix_digest=diag["action_prefix_digest"], source_prefix_digest=diag.get("source_prefix_digest"),
                      model_hashes={role: values["model_hash"] for role, values in row["evaluations"].items()},
                      evaluation_kernel=row["evaluation_kernel"])
        _check(expected == actual and actual["epoch"] == index+1
               and actual["row_order_hash"] == receipt["row_order_hashes"][index]
               and actual["action_prefix_digest"] == receipt["action_prefix_digests"][index],
               f"Frozen prefix identity changed: {key} E{index+1}")


def _replay_all(frozen, auth):
    from experiments.mdmt_t1_selective_history import provenance as p, selection, train
    from experiments.va_hat_20261220.selection import state_digest
    import torch

    models = {}
    elapsed = {}
    roster = selection.load_roster(Path(frozen["roster_path"]))
    _check(a.sha_file(frozen["roster_path"]) == frozen["roster_sha256"] and roster == frozen["roster"], "Frozen roster changed")
    _check(p.verify_sources() == frozen["sources"] and p.verify_environment() == frozen["runtime"], "Frozen implementation or runtime changed")
    for key in auth.keys:
        p.assert_running(training=False)
        row = frozen["trajectories"][key]
        p.require_lease("EVAL")
        entry = row["entry"]
        receipt = selection.validate_completed(entry, roster)
        _check(receipt == row["receipt"] and a.sha_file(Path(entry["output"]) / "validation_selected.json") == row["validation_receipt_sha256"],
               f"Frozen receipt changed: {key}")
        live_rows = selection.load_epochs(entry)
        verify_epoch_prefix(row["epoch_prefix"], live_rows, receipt, key)
        start = time.perf_counter()
        try:
            device = train.cuda_device(profile="EVAL")
            torch.cuda.reset_peak_memory_stats(device)
            with train.ProcessMemory() as monitor:
                model = train.replay(entry, receipt)
                replay_resources = train.resources(device, monitor)
            _check(all(tensor.device.type == "cpu" for tensor in model.state_dict().values())
                   and state_digest(model.state_dict()) == row["selected"]["selected_model_hash"], f"Final selected Fast differs: {key}")
        except Exception as exc:
            raise RuntimeError(f"Deterministic replay failed for {key}: {exc}") from exc
        elapsed[key] = dict(replay_seconds=time.perf_counter()-start, replay_resources=replay_resources)
        state = _state_key(row)
        if state in models:
            del model
        else:
            models[state] = model
            del model
    return models, elapsed


def _run_inference(frozen, auth, claim, models, replay_seconds):
    from experiments.mdmt_t1_selective_history import provenance as p, train
    from experiments.va_hat_20261220 import models as va_models
    from experiments.va_hat_20261220.selection import state_digest
    import torch

    results = _historical_results(frozen, auth, claim)
    historical_by_state = {_state_key(frozen["historical_references"][key]): key for key in results}
    evaluated = dict(historical_by_state)
    for profile in a.PROFILES:
        keys = [key for key in auth.keys if frozen["trajectories"][key]["profile"] == profile]
        new_states = {_state_key(frozen["trajectories"][key]) for key in keys} - set(evaluated)
        split = _load_verified_test(a.DATASETS[profile], auth, claim) if new_states else None
        for key in keys:
            _require_claim(auth, claim)
            row = frozen["trajectories"][key]
            state = _state_key(row)
            if state in evaluated:
                original = evaluated[state]
                results[key] = _result(key, row, results[original]["metrics"], "SAME_STATE_ALIAS", inference_passes=0,
                                       alias_of=original, **replay_seconds[key], inference_seconds=0.)
                marker_name = hashlib.sha256(key.encode()).hexdigest()
                a.exclusive_write(STATE / f"TEST_ENDPOINT_{marker_name}_RESULT.json", a.canonical(results[key]))
                models.pop(state, None)
                continue
            model = models.pop(state)
            _check(state_digest(model.state_dict()) == row["selected"]["selected_model_hash"], f"RAM state changed: {key}")
            marker_name = hashlib.sha256(key.encode()).hexdigest()
            a.exclusive_write(STATE / f"TEST_ENDPOINT_{marker_name}_CLAIM.json", a.canonical(dict(key=key, state=list(state),
                               freeze_hash=auth.freeze_hash, release_id=auth.release_id, status="INFERENCE_CLAIMED")))
            device = train.cuda_device(profile="EVAL")
            torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            try:
                with train.ProcessMemory() as monitor:
                    model = model.to(device).requires_grad_(False)
                    _require_claim(auth, claim)
                    evaluation = va_models.evaluate({"ema_fast": model}, a.DATASETS[profile], row["selected"]["selected_epoch"],
                                                   split.x, split.y, row["config"]["eval_batch_size"], device, readouts=("ema_fast",))["ema_fast"]
                    inference_resources = train.resources(device, monitor)
                _check(va_models.eval_kernel(a.DATASETS[profile], row["selected"]["selected_epoch"]) == row["selected"]["evaluation_kernel"],
                       f"Evaluation kernel differs: {key}")
                torch.cuda.synchronize(device)
                result = _result(key, row, a.metrics(evaluation), "NEW_TEST", inference_passes=1,
                    **replay_seconds[key], inference_seconds=time.perf_counter()-start, inference_resources=inference_resources,
                    peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device), peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device))
                a.exclusive_write(STATE / f"TEST_ENDPOINT_{marker_name}_RESULT.json", a.canonical(result))
                results[key] = result
                evaluated[state] = key
            finally:
                del model
                gc.collect()
                torch.cuda.empty_cache()
        del split
        gc.collect()
    _check(not models and set(results) == set(auth.keys) | set(auth.historical_keys), "Test result key count differs")
    return results


def _write_results(output, results, auth):
    rows = []
    paired_seed, paired_summary = [], []
    by_profile = {profile: {} for profile in a.PROFILES}
    for key in sorted(results):
        row = results[key]
        rows.append({**{name:value for name,value in row.items() if name != "metrics"}, **row["metrics"],
                     "study_id": a.STUDY, "track_id": a.TRACK, "freeze_hash": auth.freeze_hash,
                     "release_id": auth.release_id, "release_sha256": auth.release_sha256,
                     "saved_weights": 0, "test_access_count": row["inference_passes"]})
        by_profile[row["profile"]].setdefault(row["arm"], {})[row["seed"]] = row
    directory = a.PRIVATE / "output/tables/test"
    for profile, groups in by_profile.items():
        for arm in (*a.CORE, "B", "GB", "L", "T"):
            if arm not in groups:
                continue
            _check(set(groups[arm]) == set(a.SEEDS), "Incomplete Test candidate seed set")
            for ref, reference in groups.items():
                if ref == arm:
                    continue
                _check(set(reference) == set(a.SEEDS), "Incomplete Test reference seed set")
                for metric in a.METRICS:
                    values = [groups[arm][seed]["metrics"][metric]-reference[seed]["metrics"][metric] for seed in a.SEEDS]
                    summary = a.effect(values, metric.endswith("logloss"))
                    identity = dict(profile=profile, candidate=arm, reference=ref, metric=metric)
                    paired_seed.extend(dict(**identity, seed=seed, delta=value) for seed,value in zip(a.SEEDS, values, strict=True))
                    paired_summary.append({**identity, **{k:v for k,v in summary.items() if k != "by_seed"}})
    result_manifest = a.write_csv(output, rows)
    tables = [a.write_csv(directory / "paired_seed.csv", paired_seed), a.write_csv(directory / "paired_summary.csv", paired_summary)]
    a.exclusive_write(directory / "TABLE_MANIFEST.json", a.canonical(dict(result=result_manifest, tables=tables)))
    return result_manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    require_unused(args.output)
    auth, frozen = authorize(args.freeze, args.release)
    # Authorized metadata and broker identity both precede all device and data access.
    from experiments.mdmt_t1_selective_history import provenance as p

    p.assert_running(training=False)
    p.require_lease("EVAL")
    p.verify_environment(device=True)
    reserve(auth)
    models = {}
    claim = None
    try:
        models, replay_seconds = _replay_all(frozen, auth)
        p.assert_running(training=False)
        second_auth, second_freeze = authorize(args.freeze, args.release)
        _check(second_auth == auth and second_freeze == frozen and not args.output.exists(), "Release or output changed after replay")
        claim = commit_claim(auth, replay_seconds)
        results = _run_inference(frozen, auth, claim, models, replay_seconds)
        manifest = _write_results(args.output, results, auth)
        _check(manifest["rows"] == len(auth.keys)+len(auth.historical_keys) and manifest["sha256"] == a.sha_file(args.output),
               "Output row count or digest differs")
        models.clear()
        gc.collect()
        import torch
        torch.cuda.empty_cache()
        a.exclusive_write(COMPLETED, a.canonical(dict(**_identity(auth), status="TEST_COMPLETED", output_sha256=manifest["sha256"],
            rows=manifest["rows"], unique_inference_count=sum(row["inference_passes"] for row in results.values()),
            historical_reuse_count=len(auth.historical_keys), alias_count=sum(row["origin"] == "SAME_STATE_ALIAS" for row in results.values()),
            ram_models_released=True, finished_at=time.time())))
    except BaseException as exc:
        models.clear()
        gc.collect()
        a.exclusive_write(FAILURE, a.canonical(dict(**_identity(auth), status="CLAIMED_FAILURE" if claim else "REPLAY_FAILURE_TEST_CLOSED",
                                                   error=str(exc), failed_at=time.time())))
        raise
    print(args.output)


if __name__ == "__main__":
    main()

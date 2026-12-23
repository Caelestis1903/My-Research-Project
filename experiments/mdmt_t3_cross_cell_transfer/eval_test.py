"""Authorized, exclusive Test replay. All real data access follows the replay gate."""
import argparse
import base64
import csv
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

# Permit the exact direct-script invocation in START.md.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.mdmt_t3_cross_cell_transfer import aggregate as a
else:
    from . import aggregate as a

FREEZE = a.TRACK / "FREEZE.json"
RELEASE = a.CONTROL / "TEST_RELEASES/TEST_RELEASE_T3.json"
OUTPUT = a.TRACK / "RESULTS.csv"
STATE = a.TRACK / "state"
CLAIM = STATE / "TEST_CLAIM_T3.json"
COMPLETE = STATE / "TEST_COMPLETE_T3.json"
FAILURE = STATE / "TEST_FAILURE_T3.json"
# The supervisor exclusively controls this path. Until a trusted key is
# installed and the signature format confirmed, the CLI rejects all releases.
PUBLIC_KEY = a.CONTROL / "TEST_RELEASES/TEST_RELEASE_SIGNING_PUBLIC_KEY.pem"
PYTHON = "/home_new/xzf/envs/va_hat_20261220/phase0-3-env/bin/python"


def demand(condition, message):
    if not condition:
        raise PermissionError(message)


def verify_release_signature(release):
    """Require supervisor-controlled Ed25519 trust material and a detached signature.

    The current common protocol does not publish a key or signature encoding.
    This adapter fails closed unless the supervisor installs its verified public
    key and provides a matching signature over canonical JSON excluding signature.
    """
    demand(PUBLIC_KEY.is_file() and not PUBLIC_KEY.is_symlink(), "No trusted supervisor signing key")
    demand(release.get("signature_algorithm") == "Ed25519", "Unsupported release signature algorithm")
    try:
        signature = base64.b64decode(release["signature"], validate=True)
    except (KeyError, ValueError, TypeError) as exc:
        raise PermissionError("Malformed release signature") from exc
    payload = json.dumps({k: v for k, v in release.items() if k != "signature"},
                         sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    demand(len(signature) == 64, "Invalid Ed25519 signature length")
    with tempfile.TemporaryDirectory(dir=a.TRACK / "tmp") as tmp:
        message = Path(tmp) / "message"
        sig = Path(tmp) / "signature"
        message.write_bytes(payload)
        sig.write_bytes(signature)
        result = subprocess.run(["openssl", "pkeyutl", "-verify", "-pubin", "-inkey", str(PUBLIC_KEY),
                                 "-rawin", "-in", str(message), "-sigfile", str(sig)],
                                capture_output=True, check=False)
    demand(result.returncode == 0, "Supervisor signature failed")
    return True


def endpoint_id(endpoint):
    return {field: endpoint[field] for field in
            ("profile", "arm", "seed", "variant", "selected_epoch", "selected_model_hash")}


def authorize(freeze_path, release_path, claim_path, complete_path, verifier=verify_release_signature):
    """Pure metadata authorization. No import of training or data APIs."""
    try:
        frozen = a.read_json(freeze_path)
        released = a.read_json(release_path)
        demand(frozen["freeze_hash"] == a.digest({k: v for k, v in frozen.items() if k != "freeze_hash"}),
               "Freeze canonical digest differs")
        demand(frozen["study_id"] == released["study_id"] == a.STUDY and frozen["track_id"] == released["track_id"] == "T3"
               and frozen["protocol_version"] == released["protocol_version"] == a.PROTOCOL
               and frozen["main_sha"] == a.LOCKED_SHA and frozen["split"] == "validation"
               and frozen["saved_weights"] == frozen["test_access_count"] == 0, "Wrong study, track or freeze identity")
        demand(released["freeze_hash"] == frozen["freeze_hash"]
               and released["freeze_sha256"] == a.sha_file(freeze_path), "Release freeze digest differs")
        demand(released["executor"] == "T3" and released["max_executions"] == 1
               and released["test_access_count"] == 0 and released["consumed"] is False
               and released["split"] == "test", "Release does not name T3 as sole one-shot executor")
        demand(not Path(claim_path).exists() and not Path(complete_path).exists(), "Test already claimed or completed")
        demand(verifier(released) is True, "No verified supervisor authorization")
        available = {a.key(e): e for e in frozen["trajectories"]}
        demand(len(available) == len(frozen["trajectories"]) and set(available) <= set(a.expected_keys()),
               "Invalid frozen endpoint roster")
        endpoints = []
        used = set()
        for approved in released["endpoints"]:
            k = a.key(approved)
            demand(k in available and k not in used and approved == endpoint_id(available[k]),
                   "Unapproved, duplicate or changed endpoint")
            endpoint = available[k]
            demand(endpoint["complete"] is True and endpoint["saved_weights"] == endpoint["test_access_count"] == 0
                   and endpoint["mode"] == "formal" and 1 <= endpoint["selected_epoch"] <= 50,
                   "Endpoint ineligible")
            used.add(k)
            endpoints.append(endpoint)
        demand(bool(endpoints), "Release has no approved endpoints")
        return frozen, released, endpoints
    except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        if isinstance(exc, PermissionError):
            raise
        raise PermissionError("Unreadable or invalid frozen release") from exc


def run_once(frozen, released, endpoints, claim_path, complete_path, failure_path,
             stopped, replay, model_hash, open_data, infer, publish):
    """Atomic sole claim, verify all replayed states, then open authorized data.

    All callbacks are supplied by the production CLI or synthetic unit fixtures.
    A replay error or partial Test error leaves the claim consumed.
    """
    demand(not stopped(), "Stop requested before Test claim")
    demand(not Path(complete_path).exists(), "Test already completed")
    claim = dict(study_id=a.STUDY, track_id="T3", freeze_hash=frozen["freeze_hash"],
                 release_hash=a.digest(released), executor="T3", status="TEST_ACCESS_CLAIMED",
                 endpoints=[endpoint_id(e) for e in endpoints], claimed_at=time.time())
    try:
        a.write_json(claim_path, claim, exclusive=True)
    except FileExistsError as exc:
        raise PermissionError("Test already claimed") from exc
    models, rows, caches, accesses, consumed = {}, [], {}, {}, []
    started = time.perf_counter()
    try:
        for e in endpoints:
            demand(not stopped(), "Stop requested during replay")
            identity = (e["profile"], e["selected_model_hash"])
            model = replay(e)
            demand(model_hash(model) == e["selected_model_hash"], "Selected model hash differs")
            if identity not in models:
                models[identity] = model
            del model
        # No Test callback can be reached until every requested state hash matches.
        demand(not stopped(), "Stop requested before Test acquisition")
        by_state = {}
        for e in endpoints:
            demand(not stopped(), "Stop requested during Test")
            profile = e["profile"]
            dataset = a.DATASETS[profile]
            if dataset not in caches:
                accesses[dataset] = 1   # Count acquisition attempts, including failed acquisition.
                caches[dataset] = open_data(dataset)
            identity = (profile, e["selected_model_hash"])
            alias = identity in by_state
            if not alias:
                consumed.append(endpoint_id(e))
                by_state[identity] = infer(e, models.pop(identity), caches[dataset])
            accounting = {"test_access_count": 0, "inference_seconds": 0.0, "inference_passes": 0} if alias else {
                "inference_passes": 1}
            rows.append(endpoint_id(e) | by_state[identity] | accounting | {
                "split": "test", "inference_source": "same_verified_state" if alias else "replay"})
        demand(not stopped(), "Stop requested before publishing Test")
        outputs = publish(rows)
        a.write_json(complete_path, claim | {"status": "TEST_COMPLETE", "access_count": accesses,
                     "consumed_endpoints": consumed, "outputs": outputs,
                     "wall_seconds": time.perf_counter() - started}, exclusive=True)
    except BaseException as exc:
        a.write_json(failure_path, claim | {"status": "TEST_FAILED", "exception": type(exc).__name__,
                     "reason": str(exc), "access_count": accesses, "consumed_endpoints": consumed})
        raise
    finally:
        models.clear()
        caches.clear()
        gc.collect()


def open_verified_test(dataset):
    """After claim and replay only, use the pinned historical population encoder."""
    from experiments.mdmt_t3_cross_cell_transfer import provenance as prov
    from experiments.history_information_20261124 import sources
    from experiments.conditional_information_momentum_20261102_v3 import protocol as v3

    prov.require_lease("EVAL")
    demand(not prov.stop_requested() and CLAIM.exists() and not COMPLETE.exists(), "No live Test claim")
    contract = prov.p.r10.plan()["test_data_contract"]
    for field in ("sources_py", "data_manifest", "source_manifest", "v3_resolved_protocol"):
        prov.p.r10.file_ref(contract[field])
    demand(Path(sources.__file__).resolve() == Path(contract["sources_py"]["path"]).resolve(),
           "Unexpected Test encoder source")
    for filename, expected in sources._SHARED_GA31_BLOBS.items():
        for root in (sources._MAIN_GA31, sources._PUBLISHED_GA31):
            sources._verified_contents(sources.ROOT / root / filename, expected)
    canonical = v3.load_protocol()["datasets"][dataset]
    expected = canonical["source"]
    planned = sources.manifest()["datasets"][dataset]
    manifest = prov.p.read_json(Path(contract["data_manifest"]["path"]))[dataset]
    raw = prov.REFERENCE["read_only_data"]["raw_csv_sealed_until_test_release"][dataset]
    path = Path(raw["path"])
    aliases = {str(path), str(Path("/home/xzf/data") / path.relative_to("/home_new/xzf/datasets"))}
    demand({str(canonical["csv"]), str(planned["csv"]), manifest["raw_path"]} <= aliases
           and planned["raw_sha256"] == raw["sha256"] == expected["raw_sha256"]
           and manifest["include_test"] is False and manifest["preprocessing_fit"] == "train_only"
           and all(expected[field] == manifest[field] for field in ("raw_sha256", "encoder_hash", "scaler_hash")),
           "Raw and frozen Train/Validation population identities differ")
    for group in ("array_hashes", "split_row_fingerprints", "split_row_id_hashes", "split_rows"):
        demand(all(expected[group][key] == val for key, val in manifest[group].items()), "Frozen array identities differ")
    demand(not prov.stop_requested() and a.sha_file(path) == expected["raw_sha256"], "Raw file fingerprint differs")
    t, v, h = (expected["split_rows"][part] for part in ("train", "validation", "test"))
    length = t + v + h
    demand(t == int(length * .8) and t + v == int(length * .9), "Natural split identities differ")
    bounds = {"train": (0, t), "validation": (t, t + v), "test": (t + v, length)}
    features, splits = sources._encode(dataset, path, bounds, ("test",))
    verified = sources._verified(dataset, path, expected, features, splits)
    demand(set(splits) == {"test"} and verified["include_test"] is True and len(splits["test"].y) == h,
           "Authorized Test population differs")
    return splits["test"]


def write_csv(path, rows):
    require_fields = sorted({field for row in rows for field in row})
    if not rows:
        raise ValueError("No rows to publish")
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=require_fields)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def validate_historical_test_identity(row, pin, reference_freeze):
    """Check the pinned EXP094 Fast row against its own registered source schema."""
    seed = str(row["seed"])
    # EXP094 build_tables.test_rows records historical_r10 A5_BASE reuse
    # with zero new inference passes/accesses; new_test endpoints have one.
    source, count = ("historical_r10", 0) if row["arm_variant"] == "A5_BASE" else ("new_test", 1)
    demand(row["split"] == "test" and row["endpoint_rule"] == "selected"
           and row["readout"] == "ema_fast" and row["source"] == source
           and int(row["inference_passes"]) == int(row["test_access_count"]) == count
           and row["freeze_hash"] == reference_freeze, "Historical Test identity differs")
    demand(row["model_hash"] == row["selected_model_hash"] == pin["validation_per_seed_model_hash"][seed]
           and int(row["selected_epoch"]) == pin["validation_per_seed_epoch"][seed] == int(row["epoch"]),
           "Historical Test endpoint does not match frozen Validation selection")


def publish_results(rows, frozen, released):
    """Publish per-endpoint evaluation and paired comparison against fixed references.

    Read historical scalar Test rows only inside the authorized publication path
    and only for references explicitly approved for reuse.
    """
    selected = {(r["profile"], r["arm"], r["seed"]): r for r in rows}
    if released.get("reuse_exp094_references") is True:
        manifest_path = a.TABLES / "TABLE_MANIFEST.json"
        demand(a.sha_file(manifest_path) == frozen["reference"]["table_manifest_sha256"], "Historical manifest differs")
        manifest = a.read_json(manifest_path)
        validation_reference = a.read_json(a.CONTROL / "reference_manifest.json")["reusable_exp094_baselines"]
        for r in a.table_rows("test_selected.csv", manifest):
            p, arm, seed = r["profile"], r["arm_variant"], int(r["seed"])
            if p not in a.PROFILES or arm not in ("A0_BASE", a.A2[p], a.A5[p], "A5_BASE") or r["readout"] != "ema_fast":
                continue
            k = p, arm, seed
            pin = validation_reference[p][arm]
            validate_historical_test_identity(r, pin, frozen["reference"]["freeze_hash"])
            demand(k not in selected, "Duplicate historical Test endpoint")
            selected[k] = a.strict_metrics(r)
    paired = []
    for p in a.PROFILES:
        comparisons = list(dict.fromkeys([("HIST", ref) for ref in (*a.ARMS[1:], a.A2[p], "A0_BASE", a.A5[p], "A5_BASE")]
                                         + [(arm, a.A2[p]) for arm in a.ARMS]))
        for c, r in comparisons:
            for metric, stat in a.compare(selected, p, c, r).items():
                if metric == "protected_cells" or not stat["paired_n"]:
                    continue
                summary = {k: v for k, v in stat.items() if k != "seeds"}
                paired.append({"profile": p, "candidate": c, "reference": r, "metric": metric,
                               **summary, "seed_pairs": json.dumps(stat["seeds"])})
    write_csv(OUTPUT, rows)
    pair_path = a.TRACK / "TEST_PAIRED_T3.csv"
    if paired:
        write_csv(pair_path, paired)
    return {str(path): a.sha_file(path) for path in (OUTPUT, pair_path) if path.exists()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    demand(args.freeze.resolve() == FREEZE and args.release.resolve() == RELEASE and args.output.resolve() == OUTPUT,
           "Only the registered T3 freeze, release and result paths are accepted")
    demand(not OUTPUT.exists(), "Existing Test result")
    frozen, released, endpoints = authorize(FREEZE, RELEASE, CLAIM, COMPLETE)
    from experiments.mdmt_t3_cross_cell_transfer import provenance as prov, train
    prov.assert_runtime_environment()
    demand(not prov.stop_requested(), "Stop requested")
    prov.verify_sources()
    demand(prov.source_hash() == frozen["source_hash"], "Replay source identity differs")
    demand(a.sha_file(Path(frozen["summary"])) == frozen["summary_sha256"], "Frozen Validation summary differs")
    for e in endpoints:
        attempt = Path(e["attempt"])
        demand(attempt.resolve() == attempt and attempt.is_relative_to(a.TRACK / "output"),
               "Frozen replay path outside Track 3")
        demand(a.sha_file(attempt / "validation_frozen.json") == e["receipt_sha256"], "Frozen receipt altered")
    lease_fields = ("MDMT_GPU_LEASE_ID", "MDMT_ASSIGNED_GPU_INDEX", "MDMT_STUDY_ID", "MDMT_TRACK_ID")
    if not any(os.environ.get(k) for k in lease_fields):
        cmd = [PYTHON, str(a.CONTROL / "gpu_broker.py"), "run", "--track", "T3", "--profile", "EVAL",
               "--est-mib", "4096", "--", PYTHON, str(Path(__file__).resolve()), *sys.argv[1:]]
        raise SystemExit(subprocess.run(cmd, check=False).returncode)
    device, lease = prov.device_for_lease("EVAL")
    demand(prov.p.runtime_identity() == frozen["runtime"], "Replay runtime differs")
    # Reauthorize on the leased child immediately before exclusively claiming.
    frozen, released, endpoints = authorize(FREEZE, RELEASE, CLAIM, COMPLETE)

    def infer(e, model, split):
        import torch
        config = prov.config(e["profile"], e["seed"])
        demand(prov.V.eval_kernel(config["dataset"], e["selected_epoch"]) == e["evaluation_kernel"], "Kernel differs")
        started = time.perf_counter()
        try:
            m = model.to(device)
            result = prov.V.evaluate({"ema_fast": m}, config["dataset"], e["selected_epoch"],
                                     split.x, split.y, config["eval_batch_size"], device,
                                     readouts=("ema_fast",))["ema_fast"]
            return a.strict_metrics(result) | {"evaluation_kernel": e["evaluation_kernel"],
                       "inference_seconds": time.perf_counter() - started,
                       "lease_id": lease["lease_id"], "saved_weights": 0, "test_access_count": 1}
        finally:
            model.cpu()
            torch.cuda.empty_cache()

    try:
        run_once(frozen, released, endpoints, CLAIM, COMPLETE, FAILURE, prov.stop_requested, train.replay,
                 lambda model: train.baseline.state_digest(model.state_dict()), open_verified_test, infer,
                 lambda rows: publish_results(rows, frozen, released))
    finally:
        prov.torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

"""Stage 3: exclusively publish a complete, Validation-only T4 freeze."""
import argparse
import csv
import difflib
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile

W = Path(__file__).resolve().parents[2]
T = W.parents[1] / "tracks/track4"
C = W.parents[1] / "control"
OUTPUT = T / "output"
FREEZE = T / "FREEZE.json"
RESULTS = T / "RESULTS.csv"
STUDY_ID = "mdmt_4track_20261221"
TRACK_ID = "T4"
PROTOCOL_VERSION = "v1.0-20261221"
MAIN_SHA = "804739550a309f84c825854ece26a265cfe4e613"
PYTHON = "/home_new/xzf/envs/va_hat_20261220/phase0-3-env/bin/python"
PACKAGE = W / "experiments/mdmt_t4_embedding_subspace"
PACKAGE_FILES = (
    "__init__.py", "configs.json", "provenance.py", "history.py", "directions.py",
    "models.py", "train.py", "diagnostics.py", "summarize.py", "check.py",
    "freeze.py", "eval_test.py",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    def unique_fields(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"Duplicate JSON field: {key}")
            result[key] = value
        return result

    with Path(path).open(encoding="utf-8") as stream:
        value = json.load(stream, object_pairs_hook=unique_fields)
    canonical(value)  # Reject non-finite JSON values.
    return value


def sync_directory(directory):
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(path, payload):
    """Atomically publish bytes without ever replacing an existing record."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".",
                                         delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        sync_directory(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def publish_json(path, payload):
    publish(path, canonical(payload) + b"\n")


def package_identity():
    inventory, patches = {}, []
    for name in PACKAGE_FILES:
        path = PACKAGE / name
        require(path.is_file() and path.resolve() == path, f"Missing or linked package file: {name}")
        relative = str(path.relative_to(W))
        inventory[relative] = sha_file(path)
        patches.extend(difflib.unified_diff([], path.read_text(encoding="utf-8").splitlines(keepends=True),
                                            fromfile="/dev/null", tofile="b/" + relative))
    patch = "".join(patches)
    return dict(files=inventory, patch=patch, patch_sha256=hashlib.sha256(patch.encode()).hexdigest())


def identity_fields():
    return dict(study_id=STUDY_ID, track_id=TRACK_ID, protocol_version=PROTOCOL_VERSION,
                locked_main_sha=MAIN_SHA, saved_weights=0)


def verify_freeze(document):
    require(all(document.get(key) == value for key, value in identity_fields().items())
            and document.get("schema_version") == 1
            and document["split"] == "validation" and document["test_access_count"] == 0
            and document["freeze_hash"] == digest({k: v for k, v in document.items() if k != "freeze_hash"}),
            "Freeze content or identity differs")
    return document


def verify_summary(progress):
    require(progress["study_id"] == STUDY_ID and progress["track_id"] == TRACK_ID
            and progress["protocol_version"] == PROTOCOL_VERSION and progress["split"] == "validation"
            and progress["saved_weights"] == progress["test_access_count"] == 0
            and progress["formal"]["freeze_ready"], "Complete Validation summary required")
    required_tables = {"roster.csv", "validation_epochs.csv", "validation_selected.csv", "paired_seed.csv",
                       "paired_summary.csv", "cells.csv", "stages.csv", "costs.csv",
                       "geometry.csv.gz", "dose.csv.gz"}
    require(required_tables <= set(progress["tables"]), "Missing required Validation summary tables")
    for name, record in progress["tables"].items():
        path = OUTPUT / name
        require(path.parent == OUTPUT and path.resolve() == path and
                sha_file(path) == record["sha256"], f"Validation table differs: {name}")
        opener = gzip.open if name.endswith(".gz") else open
        with opener(path, "rt", newline="", encoding="utf-8") as stream:
            require(sum(1 for _ in csv.DictReader(stream)) == record["rows"],
                    f"Validation table row count differs: {name}")


def trajectory_record(key, item, train):
    receipt = item["receipt"]
    attempt = Path(receipt["attempt"])
    train.verify_complete(attempt, receipt, verify_lengths=True)
    endpoint = receipt["selected"][train.p.FAST]
    orders = []
    for epoch in range(1, 51):
        row = train.read_epoch(attempt, receipt, epoch)
        orders.append(dict(epoch=epoch, order_hash=row["train"]["row_order_hash"],
                           order_prefix_digest=row["row_order_prefix_digest"],
                           state_hash=row["evaluations"][train.p.FAST]["model_hash"],
                           history_hash=row["history_hash"],
                           evaluation_kernel=row["evaluation_kernel"]))
    return dict(key=list(key), evidence="new_training", mode="replay",
                receipt=receipt, receipt_sha256=sha_file(attempt / "validation_frozen.json"),
                orders=orders, config=receipt["config"], data_hash=receipt["data_hash"],
                init_hash=receipt["init_hash"], row_order_digest=receipt["row_order_digest"],
                selected=endpoint,
                replay_command=dict(function="experiments.mdmt_t4_embedding_subspace.train.replay",
                                    output=str(OUTPUT), receipt=receipt["attempt"] + "/validation_frozen.json",
                                    broker_profile="EVAL"))


def historical_record(key, row, epochs, p):
    orders = []
    order_hashes = []
    for epoch, current in sorted(epochs.items()):
        order_hashes.append(current["row_order_hash"])
        orders.append(dict(epoch=epoch, order_hash=current["row_order_hash"],
                           order_prefix_digest=p.digest(order_hashes), state_hash=current["state_hash"],
                           evaluation_kernel=current["evaluation_kernel"]))
    epoch = row["selected_epoch"]
    return dict(key=list(key), evidence="historical_reuse", mode="reference", config=p.config(key),
                reference_identity=row, orders=orders, init_hash=row["init_hash"],
                data_hash=row["data_hash"], row_order_digest=row["row_order_digest"],
                selected=dict(selected_epoch=epoch, selected_model_hash=row["selected_model_hash"],
                              readout=row["readout"], evaluation_kernel=row["evaluation_kernel"],
                              row_order_prefix_digest=orders[epoch-1]["order_prefix_digest"],
                              metrics={k: row[k] for k in (*p.METRICS, *p.COUNTS) if k in row}))


def build_freeze(formal_budget):
    from experiments.mdmt_t4_embedding_subspace import provenance as q, summarize as s, train

    require(not q.stop_marker(), "Track stopped")
    require(not FREEZE.exists(), "Freeze already exists")
    source_inventory = q.verify_sources()
    runtime = q.runtime_identity()
    progress_path = OUTPUT / "validation_progress.json"
    progress = read_json(progress_path)
    verify_summary(progress)
    require(progress["formal"]["authorization"] == formal_budget,
            "Formal budget differs from Validation reconciliation")
    reference, orders, support, historical, h_epochs, external, _, _ = s.load_references()
    # The pinned encoder's protocol records scalar population fingerprints.
    # Reading these metadata does not acquire or encode any Test rows.
    protocol_ref = train.p.r10.plan()["test_data_contract"]["v3_resolved_protocol"]
    protocol = read_json(train.p.r10.file_ref(protocol_ref))["datasets"]
    attempts, canonical_runs = s.scan_runs(OUTPUT, orders, support)
    screens, plan, _ = s.build_plan(canonical_runs, historical, formal_budget)
    require(json.loads(canonical(screens)) == progress["stage2a"]
            and json.loads(canonical(plan)) == progress["formal"] and plan["freeze_ready"],
            "Current roster or preregistered decision differs from the summary")
    required = {tuple(key) for key in plan["required_keys"]}
    for key, runs in attempts.items():
        for run in runs:
            roster = run["roster"]
            covered = run is canonical_runs.get(key) and key in required
            scope = ("formal" if covered else "screen" if roster["phase"] == "screen"
                     and not roster["promotion"] else "other_attempt")
            roster.update(formal_covered=covered, evidence_scope=scope)
    attempt_states = [run["roster"] for runs in attempts.values() for run in runs]
    require(json.loads(canonical(attempt_states)) == progress["attempt_states"],
            "Attempt disposition differs from Validation summary")
    required_screens = {tuple(key) for entry in (*screens.values(), *plan["backup"].values())
                        for key in entry["required_screen_keys"]}
    require(set(canonical_runs) == required | required_screens, "Unexpected or incomplete screening roster")
    all_runs = []
    endpoints = []
    for key, item in sorted(canonical_runs.items()):
        record = trajectory_record(key, item, train)
        dataset = record["config"]["dataset"]
        record["raw_sha256"] = reference["read_only_data"]["raw_csv_sealed_until_test_release"][dataset]["sha256"]
        record["test_population_fingerprint"] = protocol[dataset]["split_row_fingerprints"]["test"]
        all_runs.append(record)
        if key in required:
            endpoints.append(record)
    require({tuple(row["key"]) for row in endpoints} == required,
            "Incomplete formal roster")
    for key, row in sorted(historical.items()):
        record = historical_record(key, row, h_epochs[key], train.p)
        record["raw_sha256"] = reference["read_only_data"]["raw_csv_sealed_until_test_release"][row["dataset"]]["sha256"]
        record["test_population_fingerprint"] = protocol[row["dataset"]]["split_row_fingerprints"]["test"]
        endpoints.append(record)
    for key, row in sorted(external.items()):
        # External models use the frozen published Online endpoint; issuer
        # must attest the exact historical result and its evaluation kernel.
        endpoints.append(dict(key=list(key), evidence="historical_published", mode="reference",
                              data_hash=reference["read_only_data"]["data_hash"][row["dataset"]],
                              raw_sha256=reference["read_only_data"]["raw_csv_sealed_until_test_release"][row["dataset"]]["sha256"],
                              test_population_fingerprint=protocol[row["dataset"]]["split_row_fingerprints"]["test"],
                              reference_identity=row,
                              selected=dict(selected_epoch=row["selected_epoch"],
                                            selected_model_hash=row["selected_model_hash"],
                                            readout=row["readout"],
                                            evaluation_kernel=row["reference_protocol"],
                                            metrics={k: row[k] for k in (*s.METRICS, *s.COUNTS) if k in row})))
    code = package_identity()
    document = dict(**identity_fields(), schema_version=1, split="validation", test_access_count=0,
                    design_sha256=sha_file(T / "DESIGN.md"), code=code, sources=source_inventory,
                    source_hash=digest(source_inventory), runtime=runtime, runtime_hash=digest(runtime),
                    registry=q.REGISTRY, data=reference["read_only_data"], data_pins=train.p.DATA_PINS,
                    test_protocol_metadata_sha256=protocol_ref["sha256"],
                    data_hash=digest(reference["read_only_data"]),
                    reference_manifest_sha256=sha_file(C / "reference_manifest.json"),
                    progress_sha256=sha_file(progress_path), progress=progress,
                    formal_budget=formal_budget, formal_plan=plan, attempt_states=attempt_states,
                    trajectories=all_runs, endpoints=endpoints,
                    allowed_keys=[row["key"] for row in endpoints],
                    replay_cli=[PYTHON, "-B", str(PACKAGE / "eval_test.py"), "--freeze", str(FREEZE),
                                "--release", str(C / "TEST_RELEASES/TEST_RELEASE_T4.json"),
                                "--output", str(RESULTS)])
    document = json.loads(canonical(document))
    document["freeze_hash"] = digest(document)
    return verify_freeze(document)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-budget", type=int, required=True, choices=(30, 35, 40, 45, 50))
    args = parser.parse_args()
    document = build_freeze(args.formal_budget)
    publish_json(FREEZE, document)
    print(json.dumps(dict(freeze_hash=document["freeze_hash"], formal_count=len(document["formal_plan"]["required_keys"]),
                          saved_weights=0, test_access_count=0)))


if __name__ == "__main__":
    main()

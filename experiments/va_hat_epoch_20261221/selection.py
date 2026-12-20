"""Validation receipt verification and in-process selected CPU RAM custody."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import os
import pickle
import tempfile

from . import baseline_worker, domain_worker

W = Path("/home_new/xzf/va_hat_20261220")
P = Path("/home/xzf/Code/phase0-3")
B = Path("/home/xzf/Code/othermodels/baselines_20261217")
REPORT = W / "research_report/26-12-20/epoch_extension"
MAIN = REPORT.parent
HERE = Path(__file__).resolve().parent
PYTHON = Path("/home_new/xzf/envs/va_hat_epoch_20261221/phase0-3-env/bin/python")
DESIGN_SHA256 = "93b21756385927940337d13d345e580d89566444ef0f6c8f5034b00817363dd6"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def write(path, value, *, exclusive=False):
    """Publish a complete scalar JSON receipt atomically, optionally one-shot."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        if exclusive:
            os.link(tmp, path)
        else:
            os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def verify_review(review, **bindings):
    require(review["verdict"] in ("PASS", "PASS WITH FIXES")
            and isinstance(review["reviewer"], str) and review["reviewer"].strip()
            and review["blocking_issues_resolved"] is True
            and all(review.get(k) == v for k, v in bindings.items()),
            "Independent review receipt missing or differs from reviewed evidence")


def source_pins():
    paths = [REPORT / "DESIGN.md", P / "g_start.md"]
    paths.extend(HERE.glob("*.py"))
    paths.append(HERE / "examples/run.py")
    return {str(path): sha(path) for path in sorted(paths)}


def verify_pins(pins):
    for path, hash_value in pins.items():
        require(sha(path) == hash_value, f"Frozen source/evidence changed: {path}")


def certify_inventory(manifest_path, review_path):
    """Accept only a complete reviewed P-scope roster and all source evidence."""
    manifest = read(manifest_path)
    verify_review(read(review_path), manifest_sha256=sha(manifest_path))
    require(sha(REPORT / "DESIGN.md") == DESIGN_SHA256, "Approved design hash differs")
    require(manifest["policy"] == "P" and manifest["certified"] and manifest["complete"]
            and manifest["current_complete"] and not manifest["errors"] and not manifest["pending"]
            and manifest["require_current"] is True and manifest["test_access_count"] == 0,
            "Final reviewed inventory required")
    jobs = {j["key"]: j for j in manifest["jobs"]}
    rows = manifest["rows"]
    triggered = {r["key"] for r in rows if r["trigger"]}
    require(len(jobs) == len(manifest["jobs"]) and set(jobs) == triggered,
            "Incomplete or duplicated trigger roster")
    require(Counter((j["kind"], j["role"]) for j in jobs.values())
            == {("baseline", "primary"): 13, ("baseline", "screen"): 3, ("domain", "domain"): 8}
            and sum(j["reuse"] for j in jobs.values()) == 1, "Unexpected P roster")
    require(all(r["policy"] == "P" and r["selected_epoch"] == r["last_epoch"] == r["original_cap"]
                for r in rows if r["trigger"]), "Ineligible trigger in inventory")
    require(len([r for r in rows if r["source"] == "VA-HAT"]) == 585,
            "Final VA-HAT inventory incomplete")
    primary = [r for r in rows if r["source"] == "EXP088" and r["role"] == "primary"]
    require(len(primary) == 70 and len({r["key"] for r in primary}) == 70
            and len({(r["dataset"], r["model"], r["seed"]) for r in primary}) == 70,
            "Incomplete formal EXP088 roster")
    verify_pins(manifest["source_sha256"])
    return manifest, jobs


def receive(fd):
    """Read a trusted local worker's typed payload through an anonymous pipe."""
    with os.fdopen(fd, "rb") as channel:
        payload = pickle.load(channel)
        require(channel.read(1) == b"", "Unexpected trailing RAM data")
        return payload


def deposit(fd, payload):
    with os.fdopen(fd, "wb") as channel:
        pickle.dump(payload, channel, protocol=pickle.HIGHEST_PROTOCOL)


def next_cap(receipt):
    b, last, cap = (receipt[k] for k in ("selected_epoch", "last_epoch", "cap"))
    require(type(b) is type(last) is type(cap) is int and 1 <= b <= last <= cap,
            "Invalid best/last/cap evidence")
    if b == last:
        require(last == cap, "Completed selected-last run lacks cap evidence")
        return cap + 50
    return None


def receipt_path(job, path):
    return Path(path) / ("FIT_COMPLETE.json" if job["kind"] == "baseline" else "RESULT.json")


def verify_attempt(job, cap, path, payload):
    """Authenticate a complete attempt against the planned identity and its full curve."""
    path = Path(path)
    receipt = read(receipt_path(job, path))
    require(all(receipt[k] == job[k] for k in ("key", "kind", "role", "dataset", "model", "seed",
                                              "original_cap"))
            and receipt["cap"] == cap and cap >= job["original_cap"] + 50
            and (cap - job["original_cap"]) % 50 == 0, "Attempt identity mismatch")
    b, last = receipt["selected_epoch"], receipt["last_epoch"]
    next_cap(receipt)
    if job["kind"] == "baseline":
        require(receipt["status"] == "COMPLETE" and receipt["lr"] == job["lr"]
                and receipt["schedule_horizon"] == job["original_cap"]
                and receipt["config"] == job["original_config"]
                and receipt["data_identity"] == job["data_identity"]
                and receipt["source_sha256"] == job["source_sha256"]
                and receipt["historical_events_sha256"] == job["validation_events_sha256"]
                and sha(path / "events.jsonl") == receipt["events_sha256"]
                and sha(path / "prefix_parity.json") == receipt["prefix_parity_sha256"],
                "Baseline completed receipt differs from source or event identity")
        with (path / "events.jsonl").open() as handle:
            curve = [e for line in handle if (e := json.loads(line))["event"] == "validation"]
        require([e["epoch"] for e in curve] == list(range(1, last + 1)),
                "Incomplete baseline Validation curve")
        best, bad = None, 0
        for e in curve:
            auc = e["metrics"]["macro_auc"]
            require(math.isfinite(auc), "Invalid Validation AUC")
            if best is None or auc > best["metrics"]["macro_auc"]:
                best, bad = e, 0
            else:
                bad += 1
            require(e["best_epoch"] == best["epoch"] and e["strict_nonimprovements"] == bad,
                    "Validation selector trace differs")
            patience = (e["epoch"] >= receipt["config"]["min_epochs"]
                        and bad >= receipt["config"]["patience"])
            require(not patience or e["epoch"] == last, "Run continued past patience stop")
        require(best["epoch"] == b and best["metrics"] == receipt["validation"]
                and best["state_sha256"] == receipt["state_sha256"]
                and curve[-1]["metrics"] == receipt["last_validation"]
                and receipt["stop_reason"] == ("max_budget" if last == cap else "patience")
                and (last == cap or patience), "Baseline selection/stop does not match full curve")
        if job["role"] == "primary":
            baseline_worker.verify_payload(receipt, payload)
        else:
            require(payload is None, "Unexpected screening model state")
    else:
        require(receipt["status"] == "complete" and payload is None
                and receipt["seed_sha256"] == job["seed_sha256"]
                and receipt["freeze_sha256"] == job["freeze_sha256"]
                and receipt["population_sha256"] == job["data_identity"]
                and receipt["physical_domain"] == job["physical_domain"]
                and receipt["test_access_count"] == receipt["saved_weights"] == 0
                and receipt["initial_verified"] and receipt["prefix_verified"],
                "Invalid domain completion")
        curve = receipt["curve"]
        with (path / "events.jsonl").open() as stream:
            events = [json.loads(line) for line in stream]
        epoch_events = [{k:v for k,v in entry.items() if k != "event"}
                        for entry in events if entry["event"] == "epoch"]
        completed = [entry for entry in events if entry["event"] == "fit_complete"]
        parity_fields = ("initial_verified", "prefix_verified", "prefix_verified_epochs",
                         "initial_identity", "first_mismatch", "original_last_epoch",
                         "original_validation_events_sha256", "reuse")
        require(epoch_events == curve and len(completed) == 1
                and all(completed[0][k] == receipt[k] for k in
                        ("key", "cap", "status", "selected_epoch", "last_epoch", "decision", "validation"))
                and read(path / "prefix_parity.json") == {k:receipt.get(k) for k in parity_fields},
                "Domain receipt differs from epoch events/prefix evidence")
        decision = domain_worker.inspect(curve, job["physical_domain"], cap)
        require(len(curve) == last and decision == receipt["decision"]
                and decision["status"] == "covered"
                and (decision["b"], decision["H"], decision["r"], decision["branch"])
                == (b, last, receipt["returned_epoch"], receipt["stop_reason"])
                and curve[b-1]["validation"] == receipt["validation"]
                and curve[-1]["validation"] == receipt["last_validation"]
                and curve[decision["r"]-1]["validation"] == receipt["returned_validation"]
                and receipt["reuse"] == job["reuse"], "Domain stopping evidence differs")
    return receipt


def prefix_disposition(job, path, receipt):
    if receipt["prefix_verified"]:
        return {"disposition": "exact", "prefix_verified": True}
    review_path = Path(path) / "PREFIX_REVIEW.json"
    if not review_path.is_file():
        return None
    review = read(review_path)
    verify_review(review, receipt_sha256=sha(receipt_path(job, path)),
                  prefix_parity_sha256=sha(Path(path) / "prefix_parity.json"))
    require(review["disposition"] == "accepted_same_protocol_nondeterminism"
            and str(review["reason"]).strip(), "Unresolved replay difference")
    return review | {"review_sha256": sha(review_path)}


def frozen_selection(session, manifest_path, review_path, jobs, accepted, states, pins, main_release):
    """Publish the complete selection and freshly verified live RAM hashes."""
    require(set(accepted) == set(jobs), "Missing final Validation selections")
    primary = {key for key, job in jobs.items() if job["role"] == "primary"}
    require(set(states) == primary, "Incomplete selected RAM custody")
    verify_pins(pins)
    require(sha(manifest_path) == pins[str(manifest_path)]
            and sha(review_path) == pins[str(review_path)], "Inventory changed after dispatch")
    readback = {}
    selections = {}
    for key, final in sorted(accepted.items()):
        job, path = jobs[key], Path(final["path"])
        receipt = verify_attempt(job, final["receipt"]["cap"], path, states.get(key))
        hash_value = sha(receipt_path(job, path))
        require(receipt == final["receipt"] and hash_value == final["receipt_sha256"]
                and next_cap(receipt) is None
                and final["events_sha256"] == sha(path / "events.jsonl")
                and final["prefix_parity_sha256"] == sha(path / "prefix_parity.json"),
                f"Invalid final selection: {key}")
        disposition = prefix_disposition(job, path, receipt)
        require(disposition is not None and disposition == final["prefix_disposition"],
                f"Unresolved prefix difference: {key}")
        selections[key] = final
        if key in primary:
            baseline_worker.verify_payload(receipt, states[key])
            readback[key] = {"payload_sha256": receipt["payload_sha256"],
                             "state_sha256": receipt["state_sha256"], "receipt_sha256": hash_value,
                             "selected_epoch": receipt["selected_epoch"], "verified": True}
    frozen = dict(status="VALIDATION_SELECTION_FROZEN", session=session, policy="P",
                  manifest_path=str(manifest_path), manifest_sha256=sha(manifest_path),
                  review_path=str(review_path), review_sha256=sha(review_path),
                  sources=pins, design_sha256=DESIGN_SHA256, main_release=main_release,
                  selections=selections, test_access_count=0)
    freeze_path = REPORT / "VALIDATION_SELECTION_FROZEN.json"
    if freeze_path.exists():
        require(read(freeze_path) == frozen, "Existing freeze differs from live selection")
    else:
        write(freeze_path, frozen, exclusive=True)
    readback_path = REPORT / "RAM_READBACK.json"
    readback_receipt = dict(session=session, freeze_sha256=sha(freeze_path),
                            selections=readback, verified=True)
    if readback_path.exists():
        require(read(readback_path) == readback_receipt, "Existing readback differs from live RAM")
    else:
        write(readback_path, readback_receipt, exclusive=True)
    return frozen

"""One-shot Test release and authenticated historical scalar access."""
from collections import Counter
from pathlib import Path
import time

from . import baseline_worker, data_adapter, selection as s

REPORT = s.REPORT
RAW = s.B / "research_report/published_models_20261215/raw"
PUBLICATION = RAW / "resources/gpu_replay_publication.json"
_live_claim = None


def main_release():
    """Verify primary completion metadata, while the caller holds its released lock."""
    freeze_path = s.MAIN / "VALIDATION_SELECTION_FROZEN.json"
    claim_path = s.MAIN / "TEST_ACCESS.json"
    complete_path = s.MAIN / "TEST_COMPLETION.json"
    frozen, claim, done = (s.read(p) for p in (freeze_path, claim_path, complete_path))
    s.require(len(frozen["trajectories"]) == 195
              and frozen["freeze_hash"] == s.digest({k:v for k,v in frozen.items() if k != "freeze_hash"})
              and frozen["session"] == claim["session"] == done["session"]
              and frozen["freeze_hash"] == claim["freeze_hash"] == done["freeze_hash"]
              and claim["status"] == "TEST_ACCESS_CLAIMED"
              and done["saved_weights"] == 0 and done["remaining_states"] == []
              and set(done["datasets"]) == {"movielens", "kuairand"}
              and sum(x["logical"] for x in done["datasets"].values()) == 585
              and all(x["failed"] == 0 for x in done["datasets"].values()),
              "Primary 195 freeze/Test and RAM release have not completed")
    return {str(p): s.sha(p) for p in (freeze_path, claim_path, complete_path)}


def unstopped(stopped):
    if reason := stopped():
        raise PermissionError(f"Stopped before Test access: {reason}")


def authorize(frozen, manifest, jobs, states, stopped):
    """Commit the supplement's independent one-shot authorization for live RAM."""
    unstopped(stopped)
    freeze_path, readback_path = REPORT / "VALIDATION_SELECTION_FROZEN.json", REPORT / "RAM_READBACK.json"
    s.require(s.read(freeze_path) == frozen
              and frozen["status"] == "VALIDATION_SELECTION_FROZEN"
              and frozen["policy"] == "P" and frozen["test_access_count"] == 0
              and frozen["main_release"] == main_release(), "Freeze/main release identity differs")
    s.verify_pins(frozen["sources"])
    s.require(s.sha(frozen["manifest_path"]) == frozen["manifest_sha256"]
              and s.read(frozen["manifest_path"]) == manifest
              and s.sha(frozen["review_path"]) == frozen["review_sha256"],
              "Reviewed final inventory changed")
    certified, reviewed_jobs = s.certify_inventory(frozen["manifest_path"], frozen["review_path"])
    s.require(certified == manifest and reviewed_jobs == jobs, "Final reviewed roster differs")
    readback = s.read(readback_path)
    primary = {key for key, job in jobs.items() if job["role"] == "primary"}
    s.require(set(frozen["selections"]) == set(jobs)
              and set(states) == set(readback["selections"]) == primary
              and readback["verified"] is True and readback["session"] == frozen["session"]
              and readback["freeze_sha256"] == s.sha(freeze_path),
              "Incomplete selected RAM readback")
    for key, item in frozen["selections"].items():
        receipt = s.verify_attempt(jobs[key], item["receipt"]["cap"], item["path"], states.get(key))
        s.require(receipt == item["receipt"] and s.next_cap(receipt) is None
                  and s.sha(s.receipt_path(jobs[key], item["path"])) == item["receipt_sha256"]
                  and s.sha(Path(item["path"]) / "events.jsonl") == item["events_sha256"]
                  and s.sha(Path(item["path"]) / "prefix_parity.json") == item["prefix_parity_sha256"]
                  and s.prefix_disposition(jobs[key], item["path"], receipt) == item["prefix_disposition"],
                  "Final selection differs from reviewed receipt")
        if key in primary:
            baseline_worker.verify_payload(receipt, states[key])
            actual = readback["selections"][key]
            s.require(actual == dict(payload_sha256=receipt["payload_sha256"],
                                     state_sha256=receipt["state_sha256"],
                                     receipt_sha256=item["receipt_sha256"],
                                     selected_epoch=receipt["selected_epoch"], verified=True),
                      "Readback digest differs from live selected state")
    unstopped(stopped)
    claim = dict(status="TEST_ACCESS_CLAIMED", session=frozen["session"],
                 freeze_sha256=s.sha(freeze_path), ram_readback_sha256=s.sha(readback_path),
                 manifest_sha256=frozen["manifest_sha256"], authorization="g_start.md / epoch extension DESIGN §7.2",
                 authorization_sha256=frozen["sources"][str(s.P / "g_start.md")],
                 actual_selected_ram_get_hash_verified=True, endpoint_rule="selected", split="test",
                 adaptive_changes_after_test=False, claimed_at=time.time())
    s.write(REPORT / "TEST_ACCESS.json", claim, exclusive=True)
    global _live_claim
    _live_claim = claim
    return claim


def require_claim(claim, stopped):
    unstopped(stopped)
    s.require(claim is _live_claim and claim == s.read(REPORT / "TEST_ACCESS.json")
              and claim["status"] == "TEST_ACCESS_CLAIMED" and claim["split"] == "test"
              and claim["actual_selected_ram_get_hash_verified"] is True
              and claim["adaptive_changes_after_test"] is False
              and claim["freeze_sha256"] == s.sha(REPORT / "VALIDATION_SELECTION_FROZEN.json")
              and claim["ram_readback_sha256"] == s.sha(REPORT / "RAM_READBACK.json"),
              "Verified live one-shot Test claim required")
    frozen = s.read(REPORT / "VALIDATION_SELECTION_FROZEN.json")
    s.require(frozen["manifest_sha256"] == claim["manifest_sha256"]
              and frozen["session"] == claim["session"]
              and frozen["sources"][str(s.P / "g_start.md")] == claim["authorization_sha256"],
              "Claim and frozen inventory differ")


def historical_endpoint(row, publication, claim, stopped):
    """Read a single official CUDA scalar receipt after the committed Test claim."""
    require_claim(claim, stopped)
    model, dataset, seed = row["model"], row["dataset"], row["seed"]
    root = RAW / model / dataset
    completed_path = root / f"seed_{seed}.json"
    pins = publication["official_receipts"][str(completed_path.relative_to(RAW))]["files"]

    def pinned(path):
        expected = pins[str(path.relative_to(RAW))]
        s.require(s.sha(path) == expected, f"Canonical historical endpoint changed: {path}")
        return expected

    completed_sha = pinned(completed_path)
    completed = s.read(completed_path)
    attempt = root / f"seed_{seed}_attempts" / Path(completed["attempt"]).name
    seal_path, authorization_path = attempt / "SELECTION_FROZEN.json", attempt / "TEST_AUTHORIZED.json"
    seal_sha, auth_sha = pinned(seal_path), pinned(authorization_path)
    pinned(attempt / "events.jsonl")
    seal, authorization = s.read(seal_path), s.read(authorization_path)
    entry, endpoint = seal["matrix_entry"], completed["test"]
    identity = entry["data_identity"]
    s.require(row["source"] == "EXP088" and row["role"] == "primary"
              and str(attempt) == row["attempt_path"]
              and completed["status"] == "COMPLETE" and completed["backend"] == row["backend"]
              and all(completed[k] == entry[k] == row[k] for k in ("model", "dataset", "seed"))
              and entry["lr"] == row["lr"] == completed["fit"]["lr"]
              and entry["config"] == row["original_config"]
              and entry["source_sha256"] == row["source_hash"]
              and s.digest(identity) == row["data_hash"]
              and row["selected_epoch"] == seal["epoch"] == completed["fit"]["best_epoch"]
              and row["validation"] == seal["validation"] == completed["fit"]["validation"]
              and seal_sha == row["selection_sha256"]
              and seal["state_sha256"] == row["selected_state_sha256"]
              and seal["matrix_sha256"] == row["freeze_sha256"]
              and not seal["test_opened"]
              and endpoint["selection"] == seal and endpoint["role"] == "test"
              and endpoint["test_receipt_sha256"] == auth_sha
              and authorization["seed"] == seed
              and authorization["selection_sha256"] == seal_sha
              and authorization["configuration_sha256"] == seal["matrix_sha256"]
              and authorization["state_sha256"] == seal["state_sha256"]
              and authorization["test_split_row_fingerprint"] == identity["split_row_fingerprints"]["test"]
              and authorization["test_split_row_id_hash"] == identity["split_row_id_hashes"]["test"],
              f"Historical endpoint provenance differs: {row['key']}")
    return dict(metrics=endpoint["metrics"], receipt_path=str(completed_path),
                receipt_sha256=completed_sha, selection_sha256=seal_sha,
                authorization_sha256=auth_sha, epoch=seal["epoch"], data_identity=identity,
                state_sha256=seal["state_sha256"], selected_masks=completed["fit"].get("selected_masks"),
                source_sha256=entry["source_sha256"], config=entry["config"],
                model=model, dataset=dataset, seed=seed, lr=entry["lr"])


def scoring_identity(result):
    """Scoring identity across original and new natural selected endpoints."""
    return s.digest({key: result[key] for key in ("model", "dataset", "data_identity", "source_sha256",
                                                   "config", "epoch", "state_sha256", "selected_masks")})


def historical_pool(manifest, claim, stopped):
    require_claim(claim, stopped)
    s.require(s.sha(PUBLICATION) == manifest["source_sha256"][str(PUBLICATION)],
              "Historical publication receipt hash changed")
    publication = s.read(PUBLICATION)
    rows = [r for r in manifest["rows"] if r["source"] == "EXP088" and r["role"] == "primary"]
    s.require(len(rows) == 70, "Canonical formal roster incomplete")
    return {row["key"]: historical_endpoint(row, publication, claim, stopped) for row in rows}


def load_arrays(payload, claim, stopped):
    require_claim(claim, stopped)
    import numpy as np
    cache = data_adapter.find_cache(payload["dataset"], payload["data_identity"], payload["features"])
    arrays = tuple(np.load(cache / f"test_{suffix}.npy", mmap_mode="c", allow_pickle=False)
                   for suffix in ("x", "y", "row_ids"))
    data_adapter.verify_arrays("test", arrays, payload["data_identity"], payload["features"])
    return arrays


def evaluate_all(manifest, frozen, jobs, states, claim, stopped, choose_device, event):
    """Evaluate every eligible selected state once, retaining evidence and RAM on failure."""
    historical = historical_pool(manifest, claim, stopped)
    old_by_identity = {scoring_identity(old): (key, old) for key, old in historical.items()}
    new_by_identity = {}
    results_dir = REPORT / "test_results"
    results_dir.mkdir(exist_ok=True)
    counts = Counter()
    errors = {}
    for key, old in historical.items():
        if stopped():
            break
        base = dict(key=key, model=old["model"], dataset=old["dataset"], seed=old["seed"], lr=old["lr"],
                    original_epoch=old["epoch"], original_metrics=old["metrics"],
                    historical_receipt_path=old["receipt_path"], historical_receipt_sha256=old["receipt_sha256"],
                    historical_selection_sha256=old["selection_sha256"],
                    historical_authorization_sha256=old["authorization_sha256"],
                    freeze_sha256=claim["freeze_sha256"], session=claim["session"], split="test")
        try:
            require_claim(claim, stopped)
            result_path = results_dir / f"{key}.json"
            if result_path.exists():
                row = s.read(result_path)
                s.require(all(row[k] == v for k,v in base.items()), "Existing endpoint receipt differs")
                if key in jobs:
                    receipt = frozen["selections"][key]["receipt"]
                    s.require(row["selected_epoch"] == receipt["selected_epoch"]
                              and row["state_sha256"] == receipt["state_sha256"],
                              "Existing result differs from frozen state")
                    if row["source"] == "new_test":
                        marker = s.read(results_dir / f"{key}.claim.json")
                        s.require(marker["freeze_sha256"] == claim["freeze_sha256"]
                                  and marker["state_sha256"] == receipt["state_sha256"]
                                  and marker["inference_count"] == row["inference_count"] == 1,
                                  "Existing inference claim differs")
                        identity = scoring_identity(receipt | {"epoch": receipt["selected_epoch"]})
                        new_by_identity[identity] = row
                    states.pop(key, None)
                else:
                    s.require(row["source"] == "untouched" and row["metrics"] == old["metrics"]
                              and row["inference_count"] == 0, "Existing historical endpoint differs")
                counts[row["source"]] += 1
                continue
            if key not in jobs:
                row = base | dict(metrics=old["metrics"], selected_epoch=old["epoch"],
                                  source="untouched", inference_count=0, state_sha256=old["state_sha256"])
            else:
                final = frozen["selections"][key]
                receipt, payload = final["receipt"], states[key]
                baseline_worker.verify_payload(receipt, payload)
                identity = scoring_identity(receipt | {"epoch": receipt["selected_epoch"]})
                row = base | dict(selected_epoch=receipt["selected_epoch"], state_sha256=receipt["state_sha256"])
                if identity in old_by_identity:
                    source_key, exact = old_by_identity[identity]
                    if source_key == key:
                        s.require(baseline_worker.historical_reuse(receipt) is not None,
                                  "Historical evaluator state identity could not be authenticated")
                    row.update(metrics=exact["metrics"], source="historical_reuse", inference_count=0,
                               reuse_of=source_key, reused_receipt_sha256=exact["receipt_sha256"])
                elif identity in new_by_identity:
                    aliased = new_by_identity[identity]
                    row.update(metrics=aliased["metrics"], source="same_state_alias", inference_count=0,
                               alias_of=aliased["key"])
                else:
                    s.require(not (results_dir / f"{key}.claim.json").exists(),
                              "Once-only inference was already claimed; independent disposition required")
                    arrays = load_arrays(payload, claim, stopped)
                    device = choose_device(jobs[key], stopped)
                    def claim_inference():
                        require_claim(claim, stopped)
                        s.write(results_dir / f"{key}.claim.json", dict(key=key, freeze_sha256=claim["freeze_sha256"],
                                selected_epoch=receipt["selected_epoch"], state_sha256=receipt["state_sha256"],
                                scoring_identity=identity, status="TEST_ENDPOINT_CLAIMED", inference_count=1),
                                exclusive=True)

                    result = baseline_worker.evaluate_test(jobs[key], receipt, payload, arrays, device, claim_inference)
                    del arrays
                    s.require(result["inference_count"] == 1 and result["epoch"] == receipt["selected_epoch"]
                              and result["state_sha256"] == receipt["state_sha256"],
                              "New Test receipt differs from selected state")
                    row.update(metrics=result["metrics"], source="new_test", inference_count=1,
                               evaluation=result)
                s.write(results_dir / f"{key}.json", row, exclusive=True)
                if row["source"] == "new_test":
                    new_by_identity[identity] = row
                del states[key]
                del payload
            if row["source"] == "untouched":
                s.write(results_dir / f"{key}.json", row, exclusive=True)
            counts[row["source"]] += 1
            event("test_endpoint_complete", key=key, source=row["source"], inference_count=row["inference_count"])
        except Exception as exc:
            errors[key] = f"{type(exc).__name__}: {exc}"
            attempt = 1
            while (failure_path := results_dir / f"{key}.failure_{attempt}.json").exists():
                attempt += 1
            s.write(failure_path, dict(key=key, error=errors[key],
                    freeze_sha256=claim["freeze_sha256"], session=claim["session"],
                    inference_claimed=(results_dir / f"{key}.claim.json").exists(),
                    result_published=(results_dir / f"{key}.json").exists()), exclusive=True)
            event("test_endpoint_failed", key=key, error=errors[key])
            # Preserve the once-only marker and live RAM state for disposition.
            break
        finally:
            import torch
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
    complete = sum(counts.values()) == 70 and not states and not errors
    result = dict(status="COMPLETE" if complete else "INCOMPLETE", session=claim["session"],
                  freeze_sha256=claim["freeze_sha256"], counts=dict(counts), errors=errors,
                  logical=sum(counts.values()), inference_count=counts["new_test"],
                  new_endpoint_claims=len(list(results_dir.glob("*.claim.json"))),
                  remaining_states=sorted(states), saved_weights=0)
    s.write(REPORT / "TEST_COMPLETION.json", result)
    return result

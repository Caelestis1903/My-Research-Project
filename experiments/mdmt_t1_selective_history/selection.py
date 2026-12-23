"""Validation endpoints and atomic, pre-registered screening/formal roster management."""
from __future__ import annotations

import argparse
import fcntl
import math
import os
from contextlib import contextmanager
from pathlib import Path

from . import provenance as p

METRIC_FIELDS = p.va.METRICS + p.va.COUNTS


def validate_metrics(values, dataset=None):
    p.require(all(field in values and type(values[field]) in (int, float)
                  and math.isfinite(values[field]) for field in METRIC_FIELDS),
              "Missing or nonfinite Validation metric")
    for cell_index, cell in enumerate(p.va.CELLS):
        n, pos, neg = (values[f"{cell}_{suffix}"] for suffix in ("n", "positives", "negative"))
        p.require(type(n) is int and type(pos) is int and type(neg) is int and 0 < pos < n and n == pos + neg,
                  f"Missing class or inconsistent support: {cell}")
        if dataset is not None:
            d, t = divmod(cell_index, 2)
            p.require(n == p.va.r7.VAL_COUNTS[dataset][d] and pos == p.va.r7.VAL_POSITIVES[dataset][d][t],
                      f"Validation support differs: {cell}")
        p.require(0 <= values[f"{cell}_auc"] <= 1 and values[f"{cell}_logloss"] >= 0,
                  f"Invalid metrics: {cell}")


def select_endpoint(rows, role=p.FAST, *, require_complete=True):
    """Strict maximum AUC, retaining the first state and its complete metrics."""
    epochs = [row["epoch"] for row in rows]
    p.require(epochs == list(p.EPOCHS if require_complete else range(1, len(rows) + 1)) and bool(rows),
              "Missing, duplicate or out-of-order Validation epoch")
    best = None
    for row in rows:
        values = row["evaluations"][role]
        validate_metrics(values)
        if best is None or values["macro_auc"] > best["metrics"]["macro_auc"]:
            best = dict(readout=role, selected_epoch=row["epoch"], selected_model_hash=values["model_hash"],
                        evaluation_kernel=row["evaluation_kernel"],
                        metrics={key: values[key] for key in METRIC_FIELDS})
    return best


def screen_winner(receipts):
    p.require(set(receipts) == {.25, 1.}, "Both screening points must complete")
    return min(receipts, key=lambda h: (-receipts[h]["metrics"]["macro_auc"],
                                        receipts[h]["metrics"]["macro_logloss"], h))


def configuration_score(receipts):
    p.require(set(receipts) == set(p.SEEDS), "Five distinct formal seeds required")
    return (math.fsum(receipts[s]["metrics"]["macro_auc"] for s in p.SEEDS) / 5,
            math.fsum(receipts[s]["metrics"]["macro_logloss"] for s in p.SEEDS) / 5)


def key_id(phase, profile, arm, h, signal, seed, attempt):
    return f"{phase}/{profile}/{arm}/h{h:g}/{signal}/s{seed}/attempt_{attempt}"


def attempt_root(phase, profile, arm, seed):
    return p.OUTPUT / phase / profile / arm / str(seed)


def active_entries(roster):
    return {key: entry for key, entry in roster["entries"].items() if not entry.get("superseded_by")}


def validate_entry(entry):
    p.check_config(entry["config"])
    cfg = entry["config"]
    p.require(all(entry[field] == cfg[field] for field in ("profile", "arm", "h", "signal", "seed")),
              "Entry/config identity differs")
    p.require(entry["phase"] in ("screen", "formal") and type(entry["attempt"]) is int and entry["attempt"] > 0,
              "Invalid attempt identity")
    p.require(entry["key"] == key_id(entry["phase"], entry["profile"], entry["arm"], entry["h"],
                                    entry["signal"], entry["seed"], entry["attempt"]), "Roster key differs")
    if entry["phase"] == "screen":
        p.require(entry["arm"] == "P" and entry["seed"] == 2022, "Invalid screening key")
    phase = "screen" if entry.get("promoted_from") else entry["phase"]
    output = attempt_root(phase, entry["profile"], entry["arm"], entry["seed"]) / f"attempt_{entry['attempt']}"
    p.require(Path(entry["output"]) == output and output.resolve() == output, "Unregistered attempt output")


def _read_roster(path, *, verify_sources=True):
    path = Path(path)
    p.require(path.is_absolute() and path.resolve().is_relative_to(p.OUTPUT), "Roster outside track output")
    roster = p.read_json(path)
    p.require(roster["study_id"] == p.STUDY_ID and roster["track_id"] == p.TRACK_ID
              and roster["protocol_version"] == p.PROTOCOL_VERSION and roster["design_sha256"] == p.DESIGN_SHA256
              and roster["main_sha"] == p.MAIN_SHA, "Roster identity differs")
    p.require(roster["roster_hash"] == p.canonical_hash({k: v for k, v in roster.items() if k != "roster_hash"}),
              "Roster digest differs")
    if verify_sources:
        p.require(roster["source_hash"] == p.canonical_hash(p.verify_sources()), "Implementation sources changed")
    for key, entry in roster["entries"].items():
        p.require(key == entry["key"], "Roster mapping key differs")
        validate_entry(entry)
        if entry.get("source_key"):
            source = roster["entries"][entry["source_key"]]
            p.require(source["phase"] == "formal" and source["arm"] == p.DEPENDENT[entry["arm"]]
                      and all(source[field] == entry[field] for field in ("profile", "h", "signal", "seed"))
                      and entry["config"]["source_config_hash"] == source["config"]["config_hash"]
                      and Path(entry["source_path"]) == Path(source["output"]) / "actions.jsonl.gz",
                      "Dependent roster source mismatch")
        else:
            p.require(entry["arm"] not in p.DEPENDENT, "Dependent roster key lacks source")
        if entry.get("promoted_from"):
            source = roster["entries"][entry["promoted_from"]]
            p.require(entry["phase"] == "formal" and source["phase"] == "screen"
                      and source["output"] == entry["output"] and source["config"] == entry["config"],
                      "Screen promotion identity mismatch")
    p.require(roster["formal_budget"] in (30, 40, 50), "Invalid roster budget")
    for entry in roster["entries"].values():
        if entry["phase"] == "formal":
            p.require(entry["profile"] in roster["screening"]
                      and entry["h"] == roster["screening"][entry["profile"]]["h"], "Formal half-life differs from screen")
            if entry["arm"] not in ("P", "G", "D"):
                branch = roster["branch"]
                p.require(branch is not None and branch["status"] == "READY"
                          and entry["arm"] in branch["arms"] and entry["signal"] == branch["signal"],
                          "Unregistered formal branch")
    logical = {(entry["phase"], entry["profile"], entry["arm"], entry["h"], entry["signal"], entry["seed"])
               for entry in active_entries(roster).values()}
    p.require(len(logical) == len(active_entries(roster)), "Duplicate active trajectory")
    p.require(sum(phase == "formal" for phase, *_ in logical) <= roster["formal_budget"] <= 50,
              "Formal roster budget exceeded")
    for profile in p.PROFILES:
        p.require(sum(row[:2] == ("screen", profile) for row in logical) == 2, "Screening roster differs")
    return roster


def prior_rosters(roster):
    """Authenticate the complete pre-result recovery chain and its reservations."""
    seen = set()
    current = roster
    keys = set(roster.get("entries", {}))
    outputs = {entry["output"] for entry in roster.get("entries", {}).values()}
    while (recovery := current.get("recovery")) is not None:
        path = Path(recovery["prior_roster"])
        p.require(path.is_absolute() and path.resolve().is_relative_to(p.OUTPUT), "Prior roster outside track output")
        path = path.resolve()
        p.require(path not in seen and p.sha_file(path) == recovery["prior_roster_sha256"],
                  "Prior roster source identity differs")
        seen.add(path)
        prior = _read_roster(path, verify_sources=False)
        p.require(prior["source_hash"] == recovery["prior_source_hash"] != current["source_hash"]
                  and prior["formal_budget"] == current["formal_budget"], "Prior roster recovery identity differs")
        prior_keys = set(prior["entries"])
        prior_outputs = {entry["output"] for entry in prior["entries"].values()}
        p.require(keys.isdisjoint(prior_keys) and outputs.isdisjoint(prior_outputs),
                  "Prior roster attempt reservation reused")
        p.require(not any((Path(output) / "COMPLETE.json").exists() for output in prior_outputs),
                  "Pre-result source repair has a completed predecessor")
        keys.update(prior_keys)
        outputs.update(prior_outputs)
        yield path, prior, recovery
        current = prior


def load_roster(path, *, verify_sources=True):
    roster = _read_roster(path, verify_sources=verify_sources)
    # Ensure predecessor reservations remain authentic even before aggregation.
    for _ in prior_rosters(roster):
        pass
    return roster


def load_epochs(entry, *, epochs=50):
    path = Path(entry["output"])
    return [p.read_json(path / f"epoch_{epoch:03d}.json") for epoch in range(1, epochs + 1)]


def validate_source(entry):
    if entry["arm"] in p.DEPENDENT:
        source_path = Path(entry["source_path"])
        p.require(source_path.resolve().is_relative_to(p.OUTPUT) and source_path.name == "actions.jsonl.gz",
                  "Unexpected source action path")
        source_output = source_path.parent
        source_receipt = p.read_json(source_output / "validation_selected.json")
        source_complete = p.read_json(source_output / "COMPLETE.json")
        p.require(source_complete["receipt_sha256"] == p.sha_file(source_output / "validation_selected.json")
                  == entry["source_receipt_sha256"]
                  and source_receipt["action_sha256"] == p.sha_file(source_path) == entry["source_sha256"]
                  and source_receipt["config_hash"] == entry["config"]["source_config_hash"],
                  "Dependent action receipt hash differs")
        return source_receipt
    return None


def validate_completed(entry, roster=None):
    """Reconstruct the endpoint from a complete attempt and authenticate all receipts."""
    validate_entry(entry)
    output = Path(entry["output"])
    p.require((output / "COMPLETE.json").is_file() and not (output / "FAILED.json").exists(),
              f"Trajectory incomplete: {entry['key']}")
    complete = p.read_json(output / "COMPLETE.json")
    receipt = p.read_json(output / "validation_selected.json")
    manifest = p.read_json(output / "manifest.json")
    cfg = entry["config"]
    source_key = entry.get("promoted_from", entry["key"])
    p.require(manifest["key"] == receipt["key"] == source_key
              and manifest["config"] == receipt["config"] == cfg
              and manifest["config_hash"] == receipt["config_hash"] == cfg["config_hash"]
              and manifest["source_hash"] == receipt["source_hash"] == p.canonical_hash(manifest["sources"])
              and manifest["data_hash"] == receipt["data_hash"] == p.DATA_HASH[cfg["dataset"]]
              and p.canonical_bytes(manifest["data_receipt"]) == p.canonical_bytes(p.DATA_PINS[cfg["dataset"]])
              and manifest["init_hash"] == receipt["init_hash"] == p.va.expected_init(p.native_key(cfg))
              and manifest.get("source_sha256") == receipt.get("source_sha256") == entry.get("source_sha256")
              and manifest.get("source_receipt_sha256") == receipt.get("source_receipt_sha256") == entry.get("source_receipt_sha256")
              and receipt["epochs"] == 50 and receipt["complete"] is True
              and receipt["split"] == "validation" and receipt["readout"] == p.FAST
              and receipt["test_access_count"] == manifest["test_access_count"] == 0
              and receipt["saved_weights"] == manifest["saved_weights"] == 0,
              f"Attempt identity differs: {entry['key']}")
    if roster is not None:
        p.require(receipt["source_hash"] == roster["source_hash"], "Receipt implementation differs from roster")
        if entry.get("promoted_from"):
            p.require(receipt["config"] == roster["entries"][entry["promoted_from"]]["config"],
                      "Screen-to-formal promotion configuration changed")
    p.require(complete["key"] == source_key
              and complete["receipt_sha256"] == p.sha_file(output / "validation_selected.json")
              and complete["costs_sha256"] == p.sha_file(output / "costs.json")
              and receipt["manifest_sha256"] == p.sha_file(output / "manifest.json")
              and receipt["action_sha256"] == p.sha_file(output / "actions.jsonl.gz"),
              "Completion file hash differs")
    costs = p.read_json(output / "costs.json")
    p.require(costs["exit_code"] == 0 and costs["saved_weights"] == costs["test_access_count"] == 0
              and costs["peak_process_gpu_mib"] > 0 and costs["process_gpu_resident_samples"] > 0,
              "Attempt cost receipt differs")
    if entry.get("promoted_from"):
        p.require(entry["promotion_receipt_sha256"] == complete["receipt_sha256"], "Promoted screen receipt changed")
    source_receipt = validate_source(entry)
    rows = load_epochs(entry)
    order_hashes, action_digests = [], []
    no_actions = True
    for epoch, row in zip(p.EPOCHS, rows, strict=True):
        train = row["train"]
        diag = train["diagnostics"]
        p.require(row["epoch"] == epoch and receipt["epoch_sha256"][str(epoch)] ==
                  p.sha_file(output / f"epoch_{epoch:03d}.json") and row["test_access_count"] == 0,
                  f"Epoch receipt identity differs: E{epoch}")
        p.require(train["updates"] == train["backward_calls"] == train["ema_fast_updates"]
                  == train["ema_teacher_updates"] == cfg["steps_per_epoch"]
                  and train["optimizer_steps"] == epoch * cfg["steps_per_epoch"]
                  and train["exposure_rows"] == cfg["train_rows"], f"Epoch budget differs: E{epoch}")
        slots = 2 * cfg["train_rows"] if epoch > 3 else 0
        p.require(diag["total_slots"] == slots and type(diag["action_slots"]) is int
                  and 0 <= diag["action_slots"] <= slots, f"Action slot coverage differs: E{epoch}")
        if source_receipt is not None and epoch > 3:
            p.require(diag["source_prefix_digest"] == source_receipt["action_prefix_digests"][epoch - 1],
                      f"Source action prefix differs: E{epoch}")
        p.require(row["selected_to_date"] == select_endpoint(rows[:epoch], require_complete=False),
                  f"Running selection differs: E{epoch}")
        no_actions = no_actions and diag["action_slots"] == 0
        p.assert_order(cfg, epoch, train["row_order_hash"])
        order_hashes.append(train["row_order_hash"])
        action_digests.append(diag["action_prefix_digest"])
        for role in p.va.READOUTS:
            metrics = row["evaluations"][role]
            validate_metrics(metrics, cfg["dataset"])
            p.require(len(metrics["model_hash"]) == 64, "Missing epoch model digest")
        if no_actions:
            reference = p.reference_epoch(cfg, epoch)
            values = row["evaluations"][p.FAST]
            p.require(row["evaluation_kernel"] == reference["evaluation_kernel"]
                      and values["model_hash"] == reference["model_hash"]
                      and all(values[field] == float(reference[field]) for field in METRIC_FIELDS),
                      f"Zero-action A2 recovery differs: E{epoch}")
    p.require(order_hashes == receipt["row_order_hashes"]
              and p.digest(order_hashes) == receipt["row_order_digest"] == p.va.expected_order(p.native_key(cfg))
              and action_digests == receipt["action_prefix_digests"]
              and receipt["optimizer_steps"] == cfg["expected_updates"], "Full trajectory identity differs")
    endpoint = select_endpoint(rows)
    p.require(all(receipt[key] == value for key, value in endpoint.items()), "Earliest peak or same-state metrics differ")
    return receipt


def _new_entry(roster, phase, profile, arm, h, signal, seed, *, source=None, promote=None):
    entries = roster["entries"]
    root = attempt_root(phase, profile, arm, seed)
    reserved = list(entries.values())
    for _, prior, _ in prior_rosters(roster):
        reserved.extend(prior["entries"].values())
    attempts = [entry["attempt"] for entry in reserved
                if entry["phase"] == phase and entry["profile"] == profile and entry["arm"] == arm and entry["seed"] == seed]
    attempts.extend(int(path.name.removeprefix("attempt_")) for path in root.glob("attempt_*")
                    if path.name.removeprefix("attempt_").isdigit() and path.is_dir())
    attempt = promote["attempt"] if promote is not None else max(attempts, default=0) + 1
    key = key_id(phase, profile, arm, h, signal, seed, attempt)
    p.require(not any(entry["key"] == key for entry in reserved), "Attempt already registered")
    cfg = p.config(profile, arm, h, seed, signal, source["config"]["config_hash"] if source else None)
    entry = dict(key=key, phase=phase, profile=profile, arm=arm, h=h, signal=signal, seed=seed,
                 attempt=attempt, config=cfg, output=str(root / f"attempt_{attempt}"))
    if source is not None:
        receipt = validate_completed(source, roster)
        entry.update(source_key=source["key"], source_path=str(Path(source["output"]) / "actions.jsonl.gz"),
                     source_sha256=receipt["action_sha256"],
                     source_receipt_sha256=p.sha_file(Path(source["output"]) / "validation_selected.json"))
    if promote is not None:
        receipt = validate_completed(promote, roster)
        p.require(cfg == receipt["config"], "Screen configuration cannot be promoted")
        entry.update(output=promote["output"], promoted_from=promote["key"],
                     promotion_receipt_sha256=p.sha_file(Path(promote["output"]) / "validation_selected.json"))
    else:
        p.require(not any(existing["output"] == entry["output"] for existing in reserved),
                  "Attempt output already reserved")
    entries[key] = entry
    return entry


@contextmanager
def roster_lock(path):
    path = Path(path)
    p.require(path.is_absolute() and path.resolve().is_relative_to(p.OUTPUT), "Roster outside track output")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def _save(path, roster):
    path = Path(path)
    roster["revision"] += 1
    roster["roster_hash"] = p.canonical_hash({k: v for k, v in roster.items() if k != "roster_hash"})
    revision = path.parent / "roster_revisions" / f"{path.stem}-{roster['revision']:03d}-{roster['roster_hash']}.json"
    if revision.exists():
        p.require(p.read_json(revision) == roster, "Existing roster revision differs")
    else:
        p.atomic_json(revision, roster)
    p.atomic_json(path, roster, replace=path.exists())


def create_screen(path, formal_budget, *, prior=None):
    p.require(formal_budget in (30, 40, 50), "Formal budget must register complete matrices")
    p.assert_running()
    p.verify_environment()
    with roster_lock(path):
        p.require(not Path(path).exists(), "Roster already exists")
        roster = dict(study_id=p.STUDY_ID, track_id=p.TRACK_ID, protocol_version=p.PROTOCOL_VERSION,
                      design_sha256=p.DESIGN_SHA256, main_sha=p.MAIN_SHA,
                      source_hash=p.canonical_hash(p.verify_sources()), revision=0,
                      formal_budget=formal_budget, entries={}, screening={}, branch=None)
        if prior is not None:
            prior = Path(prior)
            predecessor = load_roster(prior, verify_sources=False)
            p.require(predecessor["source_hash"] != roster["source_hash"] and predecessor["formal_budget"] == formal_budget,
                      "Recovery requires a changed reviewed source and the same budget")
            attempts = [Path(entry["output"]) for entry in predecessor["entries"].values()]
            p.require(any(attempt.is_dir() for attempt in attempts)
                      and not any((attempt / "COMPLETE.json").exists() for attempt in attempts),
                      "Source recovery only supports a pre-result technical failure")
            for attempt in attempts:
                for owner_file in ("ATTEMPT.json", "manifest.json"):
                    if (attempt / owner_file).exists():
                        owner = p.read_json(attempt / owner_file)
                        p.require(p._start_ticks(owner["pid"]) != owner["pid_start_ticks"], "Prior attempt still live")
            roster["recovery"] = dict(prior_roster=str(prior), prior_roster_sha256=p.sha_file(prior),
                                      prior_source_hash=predecessor["source_hash"],
                                      reason="reviewed technical source repair before complete result")
        for profile in p.PROFILES:
            for h in (.25, 1.):
                _new_entry(roster, "screen", profile, "P", h, "bce", 2022)
        _save(path, roster)
    return roster


def promote_screens(path):
    p.assert_running()
    with roster_lock(path):
        roster = load_roster(path)
        changed = False
        for profile in p.PROFILES:
            if profile in roster["screening"]:
                continue
            entries = {entry["h"]: entry for entry in active_entries(roster).values()
                       if entry["phase"] == "screen" and entry["profile"] == profile}
            if not all((Path(entry["output"]) / "COMPLETE.json").exists() for entry in entries.values()):
                continue
            receipts = {h: validate_completed(entry, roster) for h, entry in entries.items()}
            h = screen_winner(receipts)
            roster["screening"][profile] = dict(h=h, winning_key=entries[h]["key"],
                candidates={str(hh): dict(key=ent["key"], receipt_sha256=p.sha_file(Path(ent["output"]) / "validation_selected.json"))
                            for hh, ent in entries.items()})
            for seed in p.SEEDS:
                _new_entry(roster, "formal", profile, "P", h, "bce", seed,
                           promote=entries[h] if seed == 2022 else None)
            changed = True
        if changed:
            _save(path, roster)
    return roster


def register_controls(path):
    p.assert_running()
    with roster_lock(path):
        roster = load_roster(path)
        entries = list(active_entries(roster).values())
        registered = {(e["profile"], e["arm"], e["seed"]) for e in entries if e["phase"] == "formal"}
        changed = False
        for source in entries:
            if source["phase"] != "formal" or source["arm"] not in ("P", "B"):
                continue
            if not (Path(source["output"]) / "COMPLETE.json").exists():
                continue
            if source["arm"] == "P":
                arms = ["G", "D"]
                branch = roster["branch"]
                if branch and branch["choice"] == "PASS":
                    if roster["formal_budget"] >= 40:
                        arms.append("L")
                    # L is prioritized globally before T is registered.
                    l_done = [e for e in entries if e["phase"] == "formal" and e["arm"] == "L"
                              and (Path(e["output"]) / "COMPLETE.json").exists()]
                    if roster["formal_budget"] == 50 and len(l_done) == 10:
                        arms.append("T")
            else:
                arms = ["GB"] if roster["formal_budget"] == 50 else []
            for arm in arms:
                identity = source["profile"], arm, source["seed"]
                if identity not in registered:
                    _new_entry(roster, "formal", source["profile"], arm, source["h"], source["signal"],
                               source["seed"], source=source)
                    registered.add(identity)
                    changed = True
        if changed:
            _save(path, roster)
    return roster



def register_branch(path, decision_path):
    from .aggregate import build_summary

    p.assert_running()
    with roster_lock(path):
        roster = load_roster(path)
        p.require(roster["branch"] is None, "Formal branch already registered")
        p.require(Path(decision_path).resolve().is_relative_to(p.OUTPUT), "Branch decision outside track output")
        submitted = p.read_json(decision_path)
        decision = submitted.get("branch", submitted)
        expected = build_summary(path, roster["formal_budget"])["branch"]
        p.require(decision == expected and decision["status"] == "READY" and decision["core_completed"] == 30,
                  "Branch decision does not match complete registered core evidence")
        roster["branch"] = decision
        if decision["choice"] == "PIVOT" and "B" in decision["arms"]:
            for profile in p.PROFILES:
                for seed in p.SEEDS:
                    _new_entry(roster, "formal", profile, "B", decision["half_lives"][profile], decision["signal"], seed)
        _save(path, roster)
    return register_controls(path)

def retry_attempt(path, key):
    p.assert_running()
    with roster_lock(path):
        roster = load_roster(path)
        entry = active_entries(roster)[key]
        output = Path(entry["output"])
        p.require(not entry.get("promoted_from") and output.is_dir() and not (output / "COMPLETE.json").exists(),
                  "Retry requires an incomplete existing attempt")
        for owner_file in ("ATTEMPT.json", "manifest.json"):
            if (output / owner_file).exists():
                owner = p.read_json(output / owner_file)
                p.require(p._start_ticks(owner["pid"]) != owner["pid_start_ticks"], "Attempt process still live")
        p.require(not any(e.get("source_key") == key for e in roster["entries"].values()),
                  "Cannot retry a registered control source")
        source = roster["entries"].get(entry.get("source_key"))
        new = _new_entry(roster, entry["phase"], entry["profile"], entry["arm"], entry["h"],
                         entry["signal"], entry["seed"], source=source)
        new["supersedes"] = key
        entry["superseded_by"] = new["key"]
        _save(path, roster)
    return roster


def pending(roster):
    return [key for key, entry in active_entries(roster).items() if not Path(entry["output"]).exists()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("create-screen", "promote", "register-controls", "retry", "pending", "branch"))
    parser.add_argument("--roster", type=Path, default=p.OUTPUT / "roster.json")
    parser.add_argument("--formal-budget", type=int, default=50)
    parser.add_argument("--key")
    parser.add_argument("--decision", type=Path)
    parser.add_argument("--recover-from", type=Path)
    args = parser.parse_args(argv)
    if args.command == "create-screen":
        roster = create_screen(args.roster, args.formal_budget, prior=args.recover_from)
    elif args.command == "promote":
        roster = promote_screens(args.roster)
    elif args.command == "register-controls":
        roster = register_controls(args.roster)
    elif args.command == "retry":
        p.require(args.key is not None, "Retry requires --key")
        roster = retry_attempt(args.roster, args.key)
    elif args.command == "branch":
        p.require(args.decision is not None, "Branch requires --decision")
        roster = register_branch(args.roster, args.decision)
    else:
        roster = load_roster(args.roster)
    print("\n".join(pending(roster)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

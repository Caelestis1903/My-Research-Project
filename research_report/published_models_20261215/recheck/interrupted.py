"""Export preauthorization attempt costs from a completed EXP088 recheck stage."""

import argparse
import csv
from datetime import datetime
from itertools import product
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from ..tables import DATASETS, SEEDS, read_json, require


KEY = ("model", "dataset", "seed")
GROUPS = tuple(product(("MGOE", "MMFI", "MPT-Rec"), DATASETS, SEEDS))
SESSION = "EXP088_CUDA_REPLAY_STAGE"
MEMORY = ("accelerator_peak_allocated_bytes", "accelerator_peak_reserved_bytes", "host_peak_rss_bytes")
FIT_TOTALS = (
    "build_seconds", "train_seconds", "train_accelerator_seconds", "refresh_seconds",
    "refresh_accelerator_seconds", "validation_seconds", "validation_accelerator_seconds",
    "graph_coverage_seconds", "graph_coverage_accelerator_seconds", "optimizer_calls",
)
FIELDS = (
    *KEY, "attempt", "replacement_attempt", "replacement_result", "replacement_launch_pid",
    "events_path", "source_receipt", "recheck_source_receipt", "launches_path", "samples_path",
    "console_path", "launch_binding", "launch_pid", "launch_session", "gpu_uuid",
    "source_commit", "source_sha256", "recheck_source_sha256", "launch_utc", "exit_utc",
    "exit_returncode", "wall_seconds", "first_alive_sample_utc", "last_alive_sample_utc",
    "wall_lower_bound_seconds", "nvml_peak_process_mib", "nvml_process_samples",
    "test_authorized", "test_completed", "attempt_last_event", "last_observed_stage", "failure_type",
    "candidate_search_receipt", "selection_receipt", "candidate_progress",
    "candidates_started", "model_setups_completed", "validation_epochs_completed",
    "fits_completed", "candidates_completed", "preprocessing_cache_hit",
    "preprocessing_seconds", "preprocessing_total_seconds", "completed_fits_wall_seconds",
    "validation_diagnostics_seconds", "validation_diagnostics_accelerator_seconds",
    *FIT_TOTALS, "graph_cache_hits", "graph_cache_misses",
    "graph_access_seconds", "observed_graph_build_seconds", *MEMORY,
)


def events(path, *, optional=False):
    if optional and not path.exists():
        return []
    records = []
    with path.open() as stream:
        for line in stream:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                # An interrupted append may leave an unfinished final record.
                if line.endswith("\n"):
                    raise
    return records


def key(record):
    return tuple(record[field] for field in KEY)


def instant(record):
    return datetime.fromisoformat(record["utc"])


def link(stage, path):
    return f"../{path.relative_to(stage).as_posix()}" if path.exists() else ""


def local_attempt(storage, recorded):
    path = Path(recorded)
    require(path.name.startswith("run_") and
            (len(path.parts) == 1 or path.parts[-4:-1] == storage.parts[-3:]),
            f"{storage}: invalid recorded attempt path {recorded!r}")
    local = storage / path.name
    require(local.is_dir() and local.resolve() == local,
            f"{storage}: attempt directory missing or outside its recorded location: {local.name}")
    return local


def ledger_for_group(storage, launches, exits):
    bound = {}
    ended = set()
    for exit_record in exits:
        matches = [launch for launch in launches if launch["pid"] == exit_record["pid"]
                   and launch["gpu"]["uuid"] == exit_record["gpu_uuid"]
                   and instant(launch) <= instant(exit_record)]
        require(matches, f"{storage}: exit for PID {exit_record['pid']} has no matching launch")
        launch = max(matches, key=instant)
        ended.add(launch_id(launch))
        for path in exit_record["attempts"]:
            attempt = local_attempt(storage, path)
            require(attempt not in bound, f"{attempt}: multiple launcher exits")
            bound[attempt] = (launch, exit_record)
    return bound, ended


def launch_id(launch):
    return launch["pid"], instant(launch)


def compatible_launch(launch, start):
    if not start:
        return True
    python, *command = start["command"]
    return (python == launch["argv"][0] and command == launch["argv"][-len(command):]
            and start["cwd"] == launch["cwd"]
            and start["hardware"]["cuda_visible_devices"] == launch["gpu"]["uuid"]
            and start["source_sha256"] == launch["source_sha256"]
            and start["recheck_source_sha256"] == launch["recheck_source"]["sha256"])


def console_match(stage, group, attempt, launches):
    # The runner writes identical JSON lines to its attempt log and to stdout.
    model, dataset, seed = group
    console = sorted((stage / "console").glob(f"{model}-{dataset}-{seed}.*.log"))
    if not console:
        return None
    proof = set()
    for path in [attempt / "events.jsonl", *attempt.glob("candidates/*/events.jsonl")]:
        if path.exists():
            with path.open() as stream:
                proof.update(line.strip() for line in stream
                             if json_event(line) in {"data", "model_setup", "validation"})
    matches = []
    for path in console:
        with path.open() as stream:
            launch = next((row for line in stream if json_event(line) == "launch"
                           and (row := json.loads(line)) in launches), None)
            if launch and any(line.strip() in proof for line in stream):
                matches.append((launch, path))
    require(len({launch_id(launch) for launch, _ in matches}) <= 1,
            f"{attempt}: multiple launches echo the same retained events")
    return matches[0] if matches else None


def json_event(line):
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        return None
    return record.get("event") if isinstance(record, dict) else None


def resource_cost(launch, exit_record, launches, samples):
    start = instant(launch)
    end = instant(exit_record) if exit_record else None
    # A later same-seed launch or reuse of the PID ends this launch's sampling window.
    next_start = min((instant(row) for row in launches if instant(row) > start
                      and (key(row) == key(launch) or row["pid"] == launch["pid"])), default=None)
    pid = str(launch["pid"])
    device = launch["gpu"]["uuid"]
    alive, resident = [], []
    for row in samples:
        t = instant(row)
        if t < start or (end is not None and t > end) or (next_start is not None and t >= next_start):
            continue
        card = next((card for card in row.get("cards", []) if card["uuid"] == device), None)
        if card is None:
            continue
        memory = card["session_pids_mib"]
        if pid in card["session_reservations_mib"] or pid in memory:
            alive.append(row)
        if memory.get(pid) is not None:
            resident.append(memory[pid])
    first = min(alive, key=instant, default=None)
    last = max(alive, key=instant, default=None)
    return dict(
        launch_utc=launch["utc"], exit_utc=exit_record["utc"] if exit_record else None,
        exit_returncode=exit_record["returncode"] if exit_record else None,
        wall_seconds=exit_record["wall_seconds"] if exit_record else None,
        first_alive_sample_utc=first["utc"] if first else None,
        last_alive_sample_utc=last["utc"] if last else None,
        wall_lower_bound_seconds=(instant(last) - start).total_seconds() if last else None,
        nvml_peak_process_mib=max(resident, default=None), nvml_process_samples=len(resident),
    )


def sum_costs(records, field):
    return math.fsum(record[field] for record in records)


def candidate_record(stage, path):
    rows = events(path, optional=True)
    by_event = {row["event"]: row for row in rows}
    candidate_id = path.parent.name
    started = by_event.get("candidate_start")
    require(not started or started["candidate"]["id"] == candidate_id,
            f"{path}: candidate ID differs from its event directory")
    setup = by_event.get("model_setup", {})
    fitted = by_event.get("fit_complete", {}).get("cost", {})
    finished = by_event.get("candidate_complete", {})
    diagnostics = path.with_name("VALIDATION_DIAGNOSTICS.json")
    diagnostics_accelerator = (
        read_json(diagnostics)["cost"]["accelerator_seconds"] if diagnostics.is_file() else None
    )
    curve = [row for row in rows if row["event"] == "validation"]
    training = [member for row in curve for member in row["training"]]
    refresh = [member["refresh_cost"] for member in training if "refresh_cost" in member]
    coverage = [member["train_graph_coverage_cost"] for member in setup.get("members", [])
                if "train_graph_coverage_cost" in member]
    evaluation = [row["evaluation"] for row in curve]
    evaluated = [member for row in evaluation for member in row["members"]]
    cost = dict(build_seconds=setup.get("build_seconds", 0),
                validation_seconds=sum_costs(evaluation, "metrics_seconds") + sum_costs(evaluated, "seconds"),
                validation_accelerator_seconds=sum_costs(evaluated, "accelerator_seconds"),
                optimizer_calls=sum(member["optimizer_calls"] for member in training))
    for phase, records in (("train", training), ("refresh", refresh), ("graph_coverage", coverage)):
        for field in ("seconds", "accelerator_seconds"):
            cost[f"{phase}_{field}"] = sum_costs(records, field)
    cost.update({field: fitted[field] for field in FIT_TOTALS if field in fitted})
    progress = dict(candidate_id=candidate_id, events_path=link(stage, path), started=bool(started),
                    model_setup_completed=bool(setup), fit_completed=bool(fitted),
                    candidate_completed=bool(finished), validation_epochs_completed=len(curve),
                    last_validation_epoch=curve[-1]["epoch"] if curve else None,
                    last_event=rows[-1]["event"] if rows else None,
                    members=[{field: member[field] for field in ("route", "total_parameters", "trainable_parameters")}
                             for member in setup.get("members", [])],
                    completed_fit_wall_seconds=fitted.get("seconds"),
                    validation_diagnostics_seconds=finished.get("validation_diagnostics_seconds"),
                    validation_diagnostics_accelerator_seconds=diagnostics_accelerator,
                    **cost)
    graphs = [member["graph_receipt"] for member in setup.get("members", []) if member.get("graph_receipt")]
    return progress, fitted, graphs


def attempt_progress(stage, attempt, rows):
    by_event = {record["event"]: record for record in rows}
    specs = by_event.get("start", {}).get("candidates", [])
    order = {spec["id"]: index for index, spec in enumerate(specs)}
    candidates = sorted((path for path in (attempt / "candidates").glob("*") if path.is_dir()),
                        key=lambda path: (order.get(path.name, len(order)), path.name))
    receipts = [candidate_record(stage, path / "events.jsonl") for path in candidates]
    progress = [record for record, _, _ in receipts]
    fits = [fit for _, fit, _ in receipts if fit]
    preprocessing = by_event.get("data", {}).get("preprocessing", {})
    graphs = [receipt for _, _, graph_list in receipts for receipt in graph_list]
    if preprocessing.get("graph_source_receipt"):
        graphs.append(preprocessing["graph_source_receipt"])
    misses = [row for row in graphs if not row["cache_hit"]]
    last_event = rows[-1]["event"] if rows else None
    last_candidate_event = next((row["last_event"] for row in reversed(progress) if row["last_event"]), None)
    search = link(stage, attempt / "CANDIDATE_SEARCH.json")
    selection = link(stage, attempt / "SELECTION_FROZEN.json")
    stage_reached = last_candidate_event or last_event
    if last_event == "failed":
        stage_reached = last_event
    elif selection:
        stage_reached = "selection_frozen"
    elif search:
        stage_reached = "candidate_search"
    return dict(
        attempt_last_event=last_event, last_observed_stage=stage_reached,
        failure_type=by_event.get("failed", {}).get("error_type"), candidate_search_receipt=search,
        selection_receipt=selection,
        candidate_progress=json.dumps(progress),
        candidates_started=sum(row["started"] for row in progress),
        model_setups_completed=sum(row["model_setup_completed"] for row in progress),
        validation_epochs_completed=sum(row["validation_epochs_completed"] for row in progress),
        fits_completed=len(fits), candidates_completed=sum(row["candidate_completed"] for row in progress),
        preprocessing_cache_hit=preprocessing.get("cache_hit"),
        preprocessing_seconds=preprocessing.get("seconds"),
        preprocessing_total_seconds=preprocessing.get("total_seconds"),
        completed_fits_wall_seconds=sum_costs(fits, "seconds"),
        validation_diagnostics_seconds=math.fsum(row["validation_diagnostics_seconds"] for row in progress
                                                 if row["validation_diagnostics_seconds"] is not None),
        validation_diagnostics_accelerator_seconds=math.fsum(
            row["validation_diagnostics_accelerator_seconds"] for row in progress
            if row["validation_diagnostics_accelerator_seconds"] is not None),
        **{field: sum_costs(progress, field) for field in FIT_TOTALS},
        graph_cache_hits=len(graphs) - len(misses), graph_cache_misses=len(misses),
        graph_access_seconds=sum_costs(graphs, "access_seconds"),
        observed_graph_build_seconds=sum_costs(misses, "build_seconds"),
        **{field: max((fit[field] for fit in fits), default=None) for field in MEMORY},
    )


def collect(stage, groups=GROUPS):
    ledger_path = stage / "resources/launches.jsonl"
    samples_path = stage / "resources/samples.jsonl"
    ledger = events(ledger_path)
    launches = [row for row in ledger if row["event"] == "launch"]
    samples = events(samples_path)
    for group in groups:
        model, dataset, seed = group
        directory = stage / "raw" / model / dataset
        result_path = directory / f"seed_{seed}.json"
        require(result_path.is_file(), f"{result_path}: run the interrupted export after every official seed completes")
        result = read_json(result_path)
        require(key(result) == group and result["status"] == "COMPLETE" and result["event"] == "complete",
                f"{result_path}: missing official completion")
        storage = directory / f"seed_{seed}_attempts"
        official = local_attempt(storage, result["attempt"])
        group_launches = [row for row in launches if key(row) == group]
        bound, ended = ledger_for_group(
            storage, group_launches, [row for row in ledger if row["event"] == "exit" and key(row) == group])
        authorization = official / "TEST_AUTHORIZED.json"
        require(official in bound and bound[official][1]["returncode"] == 0 and authorization.is_file(),
                f"{official}: missing successful launcher exit or Test authorization")
        replacement = bound[official][0]
        remaining = [row for row in group_launches if launch_id(row) not in ended
                     and instant(row) < instant(replacement)]
        attempts = sorted(path for path in storage.glob("run_*") if path.is_dir() and path != official)
        validated = {}
        console_bindings = {}
        for attempt in attempts:
            attempt_log = attempt / "events.jsonl"
            rows = events(attempt_log, optional=True)
            require(not (attempt / "TEST_AUTHORIZED.json").exists()
                    and all(row["event"] not in {"test_authorized", "complete", "test"}
                            and not row.get("test_authorized") for row in rows),
                    f"{attempt}: noncanonical attempt has Test authorization or completion")
            start = next((row for row in rows if row["event"] == "start"), {})
            require(not start or key(start) == group, f"{attempt}: start event differs from its seed group")
            validated[attempt] = (attempt_log, rows, start)
            if attempt not in bound:
                matches = [row for row in remaining if compatible_launch(row, start)]
                matched_console = console_match(stage, group, attempt, matches) if matches else None
                if matched_console:
                    launch, path = matched_console
                    console_bindings[attempt] = (launch, path)
                    remaining.remove(launch)

        for attempt, (attempt_log, rows, start) in validated.items():
            console = ""
            if attempt in bound:
                launch, exit_record = bound[attempt]
                binding = "exit_ledger"
                require(not exit_record["test_authorizations"],
                        f"{attempt}: noncanonical exit records Test authorization")
            else:
                exit_record = None
                if attempt in console_bindings:
                    launch, path = console_bindings[attempt]
                    console = link(stage, path)
                    binding = "console_event"
                else:
                    matches = [row for row in remaining if compatible_launch(row, start)]
                    require(len(matches) == 1, f"{attempt}: expected one unmatched compatible launch")
                    launch, = matches
                    binding = "unmatched_launch"
                    remaining.remove(launch)
            require(compatible_launch(launch, start) and instant(launch) < instant(replacement),
                    f"{attempt}: attempt launch differs from its start or replacement")
            yield dict(
                **dict(zip(KEY, group)), attempt=link(stage, attempt),
                replacement_attempt=link(stage, official), replacement_result=link(stage, result_path),
                replacement_launch_pid=replacement["pid"], events_path=link(stage, attempt_log),
                source_receipt=link(stage, attempt / "SOURCE.json"),
                recheck_source_receipt=link(stage, attempt / "RECHECK_SOURCE.json"),
                launches_path=link(stage, ledger_path), samples_path=link(stage, samples_path),
                console_path=console, launch_binding=binding, launch_pid=launch["pid"],
                launch_session=launch["env"][SESSION], gpu_uuid=launch["gpu"]["uuid"],
                source_commit=launch["source_commit"], source_sha256=launch["source_sha256"],
                recheck_source_sha256=launch["recheck_source"]["sha256"],
                test_authorized=False, test_completed=False,
                **resource_cost(launch, exit_record, launches, samples),
                **attempt_progress(stage, attempt, rows),
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    stage = parser.parse_args(argv).stage.resolve()
    rows = list(collect(stage))
    target = stage / "tables/interrupted_attempts.csv"
    target.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temporary:
        pending = Path(temporary) / target.name
        with pending.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        pending.replace(target)


if __name__ == "__main__":
    main()

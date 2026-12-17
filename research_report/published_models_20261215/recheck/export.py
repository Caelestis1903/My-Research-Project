"""Verify frozen EXP088 recheck scalar records and export Validation and Test tables."""

import argparse
import csv
from functools import cache
import hashlib
import io
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
from tempfile import TemporaryDirectory

from .. import tables as legacy
from ..tables import (
    CELLS, DATASETS, FIT_COST, GROUP_ID, IDENTITY_FIELDS, METRICS, PROTOCOL,
    REGIONS, SEEDS, SUPPORT, check_support, digest, measures, read_json, require, sha,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EXPERIMENT = Path("experiments/published_models_20261215")
ARCHIVE = Path("research_report/published_models_20261215")
OLD_COMMIT = "f2ead52673d5932380d4936764f235858b08fc3d"
OLD_URL = f"https://github.com/Caelestis1903/My-Research-Project/blob/{OLD_COMMIT}"
NEW_SOURCE = "published_models_20261217_recheck"
ROUTING = {"MGOE": "mtl", "MMFI": "mdmt", "MPT-Rec": "mtl"}
ROUTES = {"mtl": [(0, None), (1, None), (2, None)], "mdmt": [(None, None)]}
RUNTIME = {"python": "3.13.5", "torch": "2.9.0+cu126", "cuda": "12.6"}
MEMORY = ("accelerator_peak_allocated_bytes", "accelerator_peak_reserved_bytes", "host_peak_rss_bytes")
SCORES = tuple(f"{region}_{metric}" for region in REGIONS for metric in METRICS)
LONG_CONTROL = "long-b4000-lr001"


def git_blob(revision, path=None):
    ref = f"{revision}:{path}" if path else revision
    return subprocess.check_output(["git", "cat-file", "blob", ref], cwd=REPO)


def events(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def link(path, stage):
    return f"../{path.relative_to(stage).as_posix()}"


def archive_path(original_link):
    path = Path(original_link)
    require(path.parts[:2] == ("..", "raw") and ".." not in path.parts[1:],
            f"Invalid historical receipt link {original_link}")
    return ARCHIVE.joinpath(*path.parts[1:])


def historical_selection(row, identity, populations):
    model, dataset, seed = (row[key] for key in ("model", "dataset", "seed"))
    seal_path = archive_path(row["selection_receipt"])
    receipt_path = archive_path(row["authorization_receipt"])
    matrix_path = archive_path(row["configuration_path"])
    if (model, dataset, seed) == legacy.ORIGINAL_2026_KEY:
        require(matrix_path.name == legacy.ORIGINAL_2026_CONFIGURATION
                and seal_path.parent.relative_to(matrix_path.parent) == legacy.ORIGINAL_2026_ATTEMPT
                and row["selection_id"] == legacy.ORIGINAL_2026_SHA256[
                    legacy.ORIGINAL_2026_ATTEMPT / seal_path.name],
                f"{seal_path}: expected the original MGOE KuaiRand 2026 selection")
    contents = []
    for path, expected in (
        (seal_path, row["selection_id"]), (receipt_path, row["test_receipt_sha256"]),
        (matrix_path, row["configuration_sha256"]),
    ):
        raw = git_blob(OLD_COMMIT, path)
        require(hashlib.sha256(raw).hexdigest() == expected, f"{path}: historical receipt digest differs")
        contents.append(json.loads(raw))
    seal, receipt, matrix = contents
    entry = matrix["matrix"][SEEDS.index(seed)]
    require(entry["data_identity"] == identity
            and (entry["model"], entry["dataset"], entry["seed"], entry["protocol"])
            == (model, dataset, seed, PROTOCOL)
            and seal["matrix_entry"] == entry and seal["matrix_sha256"] == row["configuration_sha256"]
            and seal["epoch"] == int(row["selected_epoch"]) and seal["test_opened"] is False
            and seal["state_sha256"] == json.loads(row["state_sha256"])
            and entry["source_sha256"] == row["source_sha256"]
            and receipt == authorization(entry, seal, row["selection_id"]),
            f"{seal_path}: historical population, matrix or selected state differs")
    return score(seal["validation"], populations, dataset, "validation", seal_path)


def historical_inputs(identities):
    populations = {}
    with TemporaryDirectory() as temporary:
        endpoints = Path(temporary) / "ENDPOINTS.csv"
        endpoints.write_bytes(git_blob(legacy.EXP068_BLOB))
        reference = legacy.read_historical(endpoints, populations)
    expanded = {row["endpoint_id"]: row for row in reference if row["role"] == "test"}
    content = git_blob(OLD_COMMIT, ARCHIVE / "final/test_seed_metrics.csv").decode()
    tests, validations = [], {}
    for row in csv.DictReader(io.StringIO(content)):
        row["seed"] = int(row["seed"])
        dataset, model = row["dataset"], row["model"]
        require(row["role"] == "test", "Historical final CSV contains a non-Test row")
        if row["source"] == legacy.PUBLISHED_SOURCE:
            if model in ROUTING:
                validations[model, dataset, row["seed"]] = dict(
                    **historical_selection(row, identities[dataset], populations),
                    selection_receipt=f"{OLD_URL}/{archive_path(row['selection_receipt'])}",
                    selected_epoch=int(row["selected_epoch"]),
                )
            for field in legacy.PUBLISHED_RECEIPTS:
                row[field] = f"{OLD_URL}/{archive_path(row[field])}"
        else:
            reference_row = expanded[row["endpoint_id"]]
            require(all(row[key] == reference_row[key] for key in GROUP_ID)
                    and row["seed"] == reference_row["seed"]
                    and all(float(row[key]) == reference_row[key] for key in row if key in SCORES),
                    f"{row['endpoint_id']}: EXP068 row differs from its pinned endpoint")
        values = {f"{cell}_{metric}": float(row[f"{cell}_{metric}"])
                  for cell in CELLS for metric in METRICS}
        for region, cells in REGIONS.items():
            if region not in CELLS:
                for metric in METRICS:
                    key = f"{region}_{metric}"
                    values[key] = float(row[key]) if key in row else (
                        math.fsum(values[f"{cell}_{metric}"] for cell in cells) / len(cells))
        values.update(zip(SUPPORT, populations[dataset, "test"], strict=True))
        tests.append({**row, **measures(values, row["endpoint_id"]), "historical_source_commit":
                      row["historical_source_commit"] or OLD_COMMIT})
    return tests, validations, populations


def merge(base, overrides):
    return {**base, **{key: merge(base[key], value)
                       if isinstance(value, dict) and isinstance(base.get(key), dict) else value
                       for key, value in overrides.items()}}


def approved_candidates(registry, model, dataset):
    base = json.loads(git_blob(OLD_COMMIT, ARCHIVE / f"raw/configs/{model}.json"))
    prefix = f"{EXPERIMENT.as_posix().replace('/', '.')}.recheck."
    return [
        dict(id=spec["id"], lr=spec["lr"], overrides=spec["overrides"], routing=ROUTING[model],
             model_module=spec["model_module"] if spec["model_module"].startswith(prefix)
             else prefix + spec["model_module"],
             config={**merge(base, spec["overrides"]), "learning_rates": [spec["lr"]]})
        for spec in registry[model][dataset]
    ]


@cache
def source_sha(path):
    return sha(REPO / path)


def verify_source_files(files, allowed, context):
    require(files and all(
        not Path(name).is_absolute() and ".." not in Path(name).parts
        and any(Path(name).is_relative_to(prefix) for prefix in allowed)
        and source_sha(name) == expected for name, expected in files.items()
    ), f"{context}: recorded executable sources differ")


def verify_matrix(frozen, model, dataset, identity, specs, context):
    require(len(specs) == 3 and len({spec["id"] for spec in specs}) == len(specs),
            f"{context}: expected three distinct approved candidates")
    require((frozen["model"], frozen["dataset"], frozen["protocol"], frozen["data_identity"],
             frozen["candidate_configs"], frozen["config_sha256"])
            == (model, dataset, PROTOCOL, identity, specs, digest(specs))
            and frozen["status"] == "FROZEN" and frozen["selection_seed"] == SEEDS[0]
            and frozen["validation_only_selection"] is True and frozen["test_opened"] is False,
            f"{context}: frozen group, approved configuration or population differs")
    searched = frozen["candidate_selection"]
    require([(row["id"], row["lr"]) for row in searched] == [(row["id"], row["lr"]) for row in specs],
            f"{context}: frozen search order differs")
    winner = max(searched, key=lambda row: row["validation"]["macro_auc"])
    require((frozen["selected_id"], frozen["selected_lr"]) == (winner["id"], winner["lr"]),
            f"{context}: winner differs from strict Validation selection")
    spec = next(spec for spec in specs if spec["id"] == winner["id"])
    common = {field: frozen[field] for field in (
        "model", "dataset", "protocol", "source_sha256", "recheck_source_sha256", "config_sha256",
        "data_identity", "graph_source_receipt")}
    common.update(candidate_id=spec["id"], **{key: spec[key] for key in ("lr", "routing", "model_module", "config")})
    require(frozen["matrix"] == [dict(seed=seed, **common) for seed in SEEDS],
            f"{context}: frozen seed entries differ")


def authorization(entry, seal, selection_sha):
    identity = entry["data_identity"]
    return dict(protocol=PROTOCOL, seed=entry["seed"], selection_sha256=selection_sha,
                configuration_sha256=seal["matrix_sha256"], state_sha256=seal["state_sha256"],
                test_split_row_fingerprint=identity["split_row_fingerprints"]["test"],
                test_split_row_id_hash=identity["split_row_id_hashes"]["test"])


def score(scores, populations, dataset, role, context):
    values = measures(scores, context)
    check_support(populations, dataset, role, values, context)
    require(scores["macro_auc"] == math.fsum(values[f"{cell}_auc"] for cell in CELLS) / len(CELLS),
            f"{context}: wrong full-precision Macro AUC")
    return values


def read_fit(attempt, fit, spec, populations, dataset, seed):
    candidate = spec["id"]
    candidate_dir = attempt / "candidates" / candidate
    log = candidate_dir / "events.jsonl"
    require(Path(fit["events"]).parts[-5:] == log.parts[-5:]
            and (fit["candidate_id"], fit["seed"], fit["lr"], fit["config"], fit["model_module"])
            == (candidate, seed, spec["lr"], spec["config"], spec["model_module"]),
            f"{log}: fit used a different candidate or seed")
    [(steps, _)] = legacy.verify_curves(log, [fit], populations, dataset)
    records = events(log)
    require(records[0] == dict(event="candidate_start", seed=seed, candidate=spec)
            and records[-1] == dict(event="candidate_complete", **fit)
            and records[1]["event"] == "model_setup" and records[1]["members"] == fit["members"],
            f"{log}: candidate setup or completion differs")
    members = fit["members"]
    require([(member["domain"], member["task"]) for member in members] == ROUTES[spec["routing"]]
            and [member["route_seed"] for member in members] == [seed + i * 100_000 for i in range(len(members))],
            f"{log}: model members differ from the approved routing or seeds")
    checkpoint = fit["checkpoint"]
    states = checkpoint["state_sha256"]
    require((checkpoint["candidate_id"], checkpoint["epoch"], checkpoint["validation"],
             checkpoint["optimizer_steps"], checkpoint["member_graph_cache_keys"])
            == (candidate, fit["best_epoch"], fit["validation"], steps,
                [member.get("graph_receipt", {}).get("cache_key") for member in members])
            and len(states) == len(members)
            and all(len(state) == 64 and all(c in "0123456789abcdef" for c in state) for state in states),
            f"{log}: selected route state differs")
    for key in ("trainable_parameters", "total_parameters"):
        require(fit["cost"][key] == sum(member[key] for member in members),
                f"{log}: wrong parameter total {key}")

    maximum = spec["config"]["max_epochs"]
    curve = [record for record in records if record["event"] == "validation"]
    last = curve[-1]
    require(fit["last_epoch"] <= maximum
            and ((fit["last_epoch"] == maximum and fit["stop_reason"] == "max_budget")
                 or (fit["stop_reason"] == "patience" and fit["last_epoch"] < maximum
                     and fit["last_epoch"] >= spec["config"]["min_epochs"]
                     and last["strict_nonimprovements"] >= spec["config"]["patience"])),
            f"{log}: fit stop differs from the approved budget")
    totals = {}
    seconds = fit["cost"]["build_seconds"]
    for record in curve:
        seconds += record["evaluation"]["metrics_seconds"]
        seconds += math.fsum(member["seconds"] for member in record["evaluation"]["members"])
        for route in record["training"]:
            key = route["route"]
            totals[key] = totals.get(key, 0) + route["optimizer_calls"]
            route["cumulative_optimizer_calls"] = totals[key]
            seconds += route["seconds"] + route.get("refresh_cost", {}).get("seconds", 0)
        record["cumulative_measured_seconds"] = seconds
    trajectory = candidate_dir / "TRAJECTORY.json"
    require(read_json(trajectory) == dict(candidate_id=candidate, max_epochs=maximum,
                                          selected_epoch=fit["best_epoch"], stop_reason=fit["stop_reason"],
                                          epochs=curve), f"{trajectory}: differs from the candidate events")
    return curve


def read_seed(stage, matrix_path, frozen, seed, populations):
    directory = matrix_path.parent
    path = directory / f"seed_{seed}.json"
    result = read_json(path)
    entry = frozen["matrix"][SEEDS.index(seed)]
    model, dataset = entry["model"], entry["dataset"]
    chosen = entry["candidate_id"]
    context = f"{model}/{dataset}/{seed}"
    require((result["status"], result["event"], result["model"], result["dataset"], result["seed"],
             result["candidate_id"]) == ("COMPLETE", "complete", model, dataset, seed, chosen),
            f"{context}: official completion differs from the frozen entry")
    backend = result["backend"]
    require(legacy.cuda_device(backend["device"]) and backend["precision"] == "float32"
            and all(backend[key] == value for key, value in RUNTIME.items()),
            f"{context}: expected the approved FP32 CUDA runtime")
    original_attempt = Path(result["attempt"])
    storage = directory / f"seed_{seed}_attempts"
    require(original_attempt.parts[-4:-1] == storage.parts[-3:] and original_attempt.name.startswith("run_"),
            f"{context}: invalid attempt path")
    attempt = storage / original_attempt.name
    seal_path = attempt / "SELECTION_FROZEN.json"
    receipt_path = attempt / "TEST_AUTHORIZED.json"
    require(list(storage.glob("*/TEST_AUTHORIZED.json")) == [receipt_path],
            f"{context}: expected one Test authorization in the official attempt")
    seal, receipt = read_json(seal_path), read_json(receipt_path)
    selection_sha, receipt_sha, matrix_sha = sha(seal_path), sha(receipt_path), sha(matrix_path)
    fit, test = result["fit"], result["test"]
    require(test["role"] == "test" and test["selection"] == seal
            and seal == dict(matrix_entry=entry, matrix_sha256=matrix_sha, test_opened=False, **fit["checkpoint"])
            and receipt == authorization(entry, seal, selection_sha)
            and test["test_receipt_sha256"] == receipt_sha,
            f"{context}: Test does not bind the frozen candidate, checkpoint and authorization")
    identity = entry["data_identity"]
    population_path = attempt / "POPULATION.json"
    population = read_json(population_path)
    require({key: population[key] for key in IDENTITY_FIELDS} == identity,
            f"{context}: population differs from the frozen entry")
    source_path, recheck_path = attempt / "SOURCE.json", attempt / "RECHECK_SOURCE.json"
    source, recheck = read_json(source_path), read_json(recheck_path)
    require(source["sha256"] == digest(source["files"]) == entry["source_sha256"]
            and recheck["sha256"] == digest({key: value for key, value in recheck.items() if key != "sha256"})
            == entry["recheck_source_sha256"] and recheck["source_sha256"] == source["sha256"]
            and recheck["config_sha256"] == entry["config_sha256"],
            f"{context}: original or recheck source/configuration identity differs")
    verify_source_files(source["files"], (EXPERIMENT, Path("experiments/mdmt_history_information_20261103"),
                                          Path("research_plans/26-11-03")), source_path)
    verify_source_files(recheck["files"], (EXPERIMENT / "recheck",), recheck_path)

    graph = entry["graph_source_receipt"]
    fit_graph = result["preprocessing"]["graph_source_receipt"]
    test_graph = test["graph_source_receipt"]
    if model == "MGOE":
        require(set(graph) == {"source", "roles", "source_sha256"}
                and {key: fit_graph[key] for key in graph} == graph
                and test_graph["source_sha256"] == graph["source_sha256"]
                and set(graph["roles"]) == {"train", "validation"} and set(test_graph["roles"]) == {"test"}
                and all(record["rows"] == identity["split_rows"][role]
                        for role, record in (graph["roles"] | test_graph["roles"]).items()),
                f"{context}: role-scoped graph input identity differs")
    else:
        require(not (graph or fit_graph or test_graph), f"{context}: unexpected graph input receipt")
    event_path = attempt / "events.jsonl"
    start, data, opened, complete = events(event_path)
    require(start["event"] == "start" and (start["model"], start["dataset"], start["seed"],
            start["protocol"], start["hardware"], start["source_sha256"], start["recheck_source_sha256"],
            start["candidates"], start["command"]) ==
            (model, dataset, seed, PROTOCOL, backend, source["sha256"], recheck["sha256"],
             frozen["candidate_configs"], result["command"])
            and data == dict(event="data", identity=identity, preprocessing=result["preprocessing"])
            and opened == dict(event="test_authorized", seed=seed, epoch=seal["epoch"],
                               state_sha256=seal["state_sha256"]) and complete == result,
            f"{context}: attempt events differ from the sealed official completion")

    search_path = attempt / "CANDIDATE_SEARCH.json"
    search = read_json(search_path)
    specs = frozen["candidate_configs"]
    if seed == SEEDS[0]:
        fits = search["candidates"]
        actual = [dict(id=item["candidate_id"], **{key: item[key] for key in ("lr", "best_epoch", "validation")})
                  for item in fits]
        require(actual == frozen["candidate_selection"]
                and next(item for item in fits if item["candidate_id"] == chosen) == fit
                and fit["checkpoint"] == frozen["promoted_selection"]
                and search["winner"] == chosen and search["seed"] == seed,
                f"{context}: seed 2022 promotion differs from its completed candidate search")
    else:
        require(search == dict(candidates=[], winner=chosen, seed=seed, reused_search_seed=SEEDS[0]),
                f"{context}: expected the frozen seed 2022 promotion")
        fits, specs = [fit], [spec for spec in specs if spec["id"] == chosen]
    require({item.name for item in (attempt / "candidates").iterdir()} == {spec["id"] for spec in specs},
            f"{context}: unexpected candidate fits in the official attempt")
    curves = [read_fit(attempt, candidate, spec, populations, dataset, seed)
              for candidate, spec in zip(fits, specs, strict=True)]
    result_sha = sha(path)
    common = dict(
        source=NEW_SOURCE, model=model, arm=model, estimator="online", dataset=dataset, seed=seed,
        candidate_id=chosen, routing=entry["routing"], selected_epoch=seal["epoch"], selected_lr=entry["lr"],
        selected_optimizer_calls=sum(seal["optimizer_steps"]), configuration_sha256=matrix_sha,
        source_sha256=source["sha256"], recheck_source_sha256=recheck["sha256"],
        state_sha256=json.dumps(seal["state_sha256"]), selection_id=selection_sha, endpoint_id=receipt_sha,
        trajectory_id=result_sha, independent_run_id=result_sha, result_sha256=result_sha,
        test_receipt_sha256=receipt_sha, raw_sha256=identity["raw_sha256"],
        result_path=link(path, stage), configuration_path=link(matrix_path, stage),
        selection_receipt=link(seal_path, stage), authorization_receipt=link(receipt_path, stage),
        population_receipt=link(population_path, stage), source_receipt=link(source_path, stage),
        recheck_source_receipt=link(recheck_path, stage), events_path=link(event_path, stage),
        candidate_search_receipt=link(search_path, stage),
    )
    validation = dict(**score(seal["validation"], populations, dataset, "validation", seal_path),
                      selected_epoch=seal["epoch"], selection_receipt=common["selection_receipt"])
    test_row = dict(**common, role="test", **score(test["metrics"], populations, dataset, "test", path),
                    split_row_fingerprint=receipt["test_split_row_fingerprint"],
                    split_row_id_hash=receipt["test_split_row_id_hash"])
    return test_row, validation, result, attempt, fits, curves, recheck


def launch_cost(stage, launches, samples, result, attempt, source):
    key = tuple(result[field] for field in ("model", "dataset", "seed"))
    ledger = [row for row in launches if tuple(row[field] for field in ("model", "dataset", "seed")) == key]
    exits = [row for row in ledger if row["event"] == "exit"
             and any(Path(path).parts[-4:] == attempt.parts[-4:] for path in row["attempts"])]
    require(len(exits) == 1, f"{attempt}: expected one matching foreground launcher exit")
    exit_record = exits[0]
    launches = [row for row in ledger if row["event"] == "launch" and row["pid"] == exit_record["pid"]
                and row["utc"] <= exit_record["utc"]]
    require(launches, f"{attempt}: missing foreground launch")
    launch = max(launches, key=lambda row: row["utc"])
    device = launch["gpu"]["uuid"]
    backend = result["backend"]
    require(exit_record["returncode"] == 0
            and [Path(path).parts[-5:] for path in exit_record["test_authorizations"]]
            == [(attempt / "TEST_AUTHORIZED.json").parts[-5:]]
            and launch["runtime"] == RUNTIME and launch["recheck_source"] == source
            and launch["source_sha256"] == source["source_sha256"]
            and device == exit_record["gpu_uuid"] == backend["cuda_visible_devices"]
            and device.casefold().removeprefix("gpu-") == backend["gpu_uuid"].casefold().removeprefix("gpu-"),
            f"{attempt}: launcher, source or CUDA device identity differs")
    pid = str(launch["pid"])
    resident, host = [], []
    for sample in samples:
        if launch["utc"] <= sample["utc"] <= exit_record["utc"]:
            card = next((card for card in sample.get("cards", []) if card["uuid"] == device), None)
            if card is None:
                continue
            mib = card["session_pids_mib"].get(pid)
            if mib is not None:
                resident.append(mib)
            host.append(sample["host_ram_fraction"])
    return dict(gpu_uuid=device, launch_pid=launch["pid"], nvml_peak_process_mib=max(resident, default=""),
                nvml_process_samples=len(resident), host_peak_ram_fraction=max(host, default=""),
                command=json.dumps(launch["argv"]), launcher_wall_seconds=exit_record["wall_seconds"],
                launches_path=link(stage / "resources/launches.jsonl", stage),
                samples_path=link(stage / "resources/samples.jsonl", stage))


def graph_cost(key, phase, receipt):
    return dict(**key, phase=phase, cache_key=receipt["cache_key"], domain=receipt.get("domain", ""),
                cache_hit=receipt["cache_hit"], cache_bytes=receipt["cache_bytes"],
                access_seconds=receipt["access_seconds"], artifact_build_seconds=receipt["build_seconds"],
                observed_build_seconds=0 if receipt["cache_hit"] else receipt["build_seconds"],
                artifact_process_peak_rss_bytes=receipt["process_peak_rss_bytes"])


def cost_rows(stage, result, attempt, fits, launch, common):
    key = {field: common[field] for field in ("model", "dataset", "seed", "result_path")}
    winner = result["candidate_id"]
    validation_diagnostics = math.fsum(fit.get("validation_diagnostics_seconds", 0) for fit in fits)
    extra = [fit for fit in fits if fit["candidate_id"] != winner]
    extra_seconds = validation_diagnostics + math.fsum(fit["cost"]["seconds"] for fit in extra)
    tuning = validation_diagnostics + math.fsum(fit["cost"]["seconds"] for fit in fits) if extra else 0
    require(math.isclose(extra_seconds, result["extra_search_seconds"])
            and math.isclose(tuning, result["tuning_seconds"])
            and math.isclose(validation_diagnostics, result["validation_diagnostics_seconds"]),
            f"{attempt}: search costs differ from the candidate records")
    fit_costs, graph_costs = [], []
    for fit in fits:
        candidate = fit["candidate_id"]
        candidate_path = attempt / "candidates" / candidate
        diagnostic = candidate_path / "VALIDATION_DIAGNOSTICS.json"
        details = dict(**key, candidate_id=candidate, accounting="formal" if candidate == winner else "search")
        for member in fit["members"]:
            if member.get("graph_receipt"):
                graph_costs.append(graph_cost(details, "train_graph", member["graph_receipt"]))
        fit_record = dict(
            **details, selected_epoch=fit["best_epoch"], last_epoch=fit["last_epoch"], stop_reason=fit["stop_reason"],
            routing=common["routing"], lr=fit["lr"], batch_size=fit["config"]["batch_size"],
            macro_auc=fit["validation"]["macro_auc"], macro_logloss=fit["validation"]["macro_logloss"],
            selected_optimizer_steps=json.dumps(fit["checkpoint"]["optimizer_steps"]),
            members=len(fit["members"]), member_parameters=json.dumps(
                [member["total_parameters"] for member in fit["members"]]),
            validation_diagnostics_seconds=fit.get("validation_diagnostics_seconds", 0),
            diagnostics_path=link(diagnostic, stage) if diagnostic.is_file() else "",
            events_path=link(candidate_path / "events.jsonl", stage),
            trajectory_path=link(candidate_path / "TRAJECTORY.json", stage),
            mask_counters_path=link(candidate_path / "TRAJECTORY.json", stage) if key["model"] == "MMFI" else "",
        )
        fit_costs.append({**fit_record, **fit["cost"]})
    preprocessing, test = result["preprocessing"], result["test"]
    for phase, receipt in (("fit_graph_keys", preprocessing["graph_source_receipt"]),
                           ("test_graph_keys", test["graph_source_receipt"])):
        if receipt:
            graph_costs.append(graph_cost(dict(**key, candidate_id=winner, accounting="formal"), phase, receipt))
    seed_row = dict(
        **key, **launch, candidate_id=winner, selected_epoch=common["selected_epoch"],
        events_path=common["events_path"], selection_receipt=common["selection_receipt"],
        candidate_search_receipt=common["candidate_search_receipt"], seed_wall_seconds=result["wall_seconds"],
        validation_diagnostics_seconds=validation_diagnostics, extra_search_seconds=extra_seconds,
        tuning_seconds_including_promoted_fit=tuning, population_cache_hit=preprocessing["cache_hit"],
        population_access_seconds=preprocessing["seconds"], population_cache_bytes=preprocessing["cache_bytes"],
        preprocessing_seconds=preprocessing["total_seconds"],
        observed_graph_build_seconds=math.fsum(row["observed_build_seconds"] for row in graph_costs),
        graph_access_seconds=math.fsum(row["access_seconds"] for row in graph_costs),
        test_forward_seconds=math.fsum(member["seconds"] for member in test["cost"]["members"]),
    )
    for field in (*FIT_COST, "total_parameters", "trainable_parameters"):
        seed_row[f"formal_{field}"] = result["fit"]["cost"][field]
        if field in MEMORY:
            seed_row[f"search_{field}"] = max((fit["cost"][field] for fit in extra), default=0)
        elif field not in {"total_parameters", "trainable_parameters"}:
            seed_row[f"search_{field}"] = math.fsum(fit["cost"][field] for fit in extra)
    for field in (*MEMORY, "accelerator_seconds", "preprocessing_seconds", "endpoint_wall_seconds",
                  "metrics_seconds"):
        seed_row[f"test_{field}"] = test["cost"][field]
    return seed_row, fit_costs, graph_costs


def milestones(fits, curves, costs, threshold=None):
    curves_by_id = {fit["candidate_id"]: curve for fit, curve in zip(fits, curves, strict=True)}
    if LONG_CONTROL in curves_by_id:
        threshold = max(row["metrics"]["macro_auc"] for row in curves_by_id[LONG_CONTROL][:10])
    for fit, cost in zip(fits, costs, strict=True):
        curve = curves_by_id[fit["candidate_id"]]
        last_eight = [row["metrics"]["macro_auc"] for row in curve[-9:]]
        if threshold is None:
            reached = None
        else:
            reached = next((row for row in curve if row["metrics"]["macro_auc"] >= threshold), None)
        positions = [("epoch", row["epoch"], row) for row in curve if row["epoch"] in (5, 10, 20, 30, 50, 60)]
        positions += [("best_through", limit, max(curve[:limit], key=lambda row: row["metrics"]["macro_auc"]))
                      for limit in (10, 50, 60)]
        if threshold is not None:
            positions.append(("first_at_control_auc", "", reached))
        for kind, cutoff, row in positions:
            yield dict(
                **{key: cost[key] for key in ("model", "dataset", "seed", "candidate_id", "trajectory_path")},
                milestone=kind, cutoff_epoch=cutoff, last_epoch=fit["last_epoch"],
                highest_epoch=fit["best_epoch"], stop_reason=fit["stop_reason"], control_auc=threshold,
                last_eight_macro_auc_delta=last_eight[-1] - last_eight[0],
                last_eight_epoch_deltas=json.dumps([right - left for left, right in zip(last_eight, last_eight[1:])]),
                budget_limited=fit["stop_reason"] == "max_budget" and fit["epochs_after_best"] < 8,
                **({} if row is None else dict(
                    epoch=row["epoch"], cumulative_measured_seconds=row["cumulative_measured_seconds"],
                    cumulative_optimizer_steps=json.dumps(
                        [route["cumulative_optimizer_calls"] for route in row["training"]]),
                    **{key: row["metrics"][key] for key in (*SCORES, *SUPPORT)},
                )),
            )


def validation_decision(model, dataset, cohort):
    require([row["seed"] for row in cohort] == list(SEEDS), f"{model}/{dataset}: need five Validation pairs")
    deltas = [row["delta_macro_auc"] for row in cohort]
    wins = sum(delta > 0 for delta in deltas)
    average = mean(deltas)
    sensitivity = deltas[1:]
    return dict(model=model, dataset=dataset, candidate_id=cohort[0]["candidate_id"], n=len(deltas),
                **{f"delta_{seed}": delta for seed, delta in zip(SEEDS, deltas, strict=True)},
                mean_delta=average, wins=wins, ties=deltas.count(0), losses=len(deltas)-wins-deltas.count(0),
                sensitivity_mean_delta=mean(sensitivity),
                sensitivity_wins=sum(delta > 0 for delta in sensitivity),
                sensitivity_ties=sensitivity.count(0), sensitivity_losses=sum(delta < 0 for delta in sensitivity),
                recommended_source=NEW_SOURCE if average > 0 and wins >= 4 else legacy.PUBLISHED_SOURCE)


def test_pairs(new, historical):
    references = legacy.group_by(historical, ("dataset", "seed"))
    for row in new:
        for ref in references[row["dataset"], row["seed"]]:
            if ref["source"] != "EXP068" and ref["model"] not in (row["model"], "STEM", "HiNet"):
                continue
            for region in REGIONS:
                for metric in METRICS:
                    value, baseline = (item[f"{region}_{metric}"] for item in (row, ref))
                    yield dict(
                        **{key: row[key] for key in (*GROUP_ID, "seed", "candidate_id", "endpoint_id")},
                        reference_source=ref["source"], reference_model=ref["model"], reference_arm=ref["arm"],
                        reference_estimator=ref["estimator"], reference_endpoint_id=ref["endpoint_id"],
                        region=region, metric=metric, value=value, reference_value=baseline, delta=value-baseline,
                    )


def export(stage):
    registry = read_json(REPO / EXPERIMENT / "recheck/configs.json")
    frozen_population = json.loads(git_blob(OLD_COMMIT, legacy.POPULATION_PATH.relative_to(REPO)))["datasets"]
    identities = {dataset: {key: frozen_population[dataset][key] for key in IDENTITY_FIELDS}
                  for dataset in DATASETS}
    historical, old_validation, populations = historical_inputs(identities)
    launches = events(stage / "resources/launches.jsonl")
    samples = events(stage / "resources/samples.jsonl")
    new, decisions, validation_pairs = [], [], []
    seed_costs, fit_costs, graph_costs, milestone_rows = [], [], [], []
    for model in ROUTING:
        for dataset in DATASETS:
            matrix_path = stage / "raw" / model / dataset / "CONFIGURATION_FROZEN.json"
            frozen = read_json(matrix_path)
            specs = approved_candidates(registry, model, dataset)
            verify_matrix(frozen, model, dataset, identities[dataset], specs, matrix_path)
            require({path.name for path in matrix_path.parent.glob("seed_*.json")}
                    == {f"seed_{seed}.json" for seed in SEEDS}, f"{matrix_path}: expected five official endpoints")
            cohort = []
            for seed in SEEDS:
                row, validation, result, attempt, fits, curves, source = read_seed(
                    stage, matrix_path, frozen, seed, populations)
                new.append(row)
                old = old_validation[model, dataset, seed]
                cohort.append(dict(
                    model=model, dataset=dataset, seed=seed, candidate_id=row["candidate_id"],
                    new_selection_receipt=validation["selection_receipt"],
                    old_selection_receipt=old["selection_receipt"],
                    new_selected_epoch=validation["selected_epoch"], old_selected_epoch=old["selected_epoch"],
                    **{f"{label}_{key}": values[key] for label, values in (("new", validation), ("old", old))
                       for key in SCORES},
                    **{f"delta_{key}": validation[key] - old[key] for key in SCORES},
                ))
                launch = launch_cost(stage, launches, samples, result, attempt, source)
                cost, candidate_costs, graphs = cost_rows(stage, result, attempt, fits, launch, row)
                seed_costs.append(cost)
                fit_costs.extend(candidate_costs)
                graph_costs.extend(graphs)
                if model == "MPT-Rec":
                    milestone_rows.extend(milestones(fits, curves, candidate_costs))
            decisions.append(validation_decision(model, dataset, cohort))
            validation_pairs.extend(cohort)
    require(len(new) == 30 and len(fit_costs) == 42, "Expected 30 CUDA endpoints and 42 fits")
    test = historical + new
    require(len({row["endpoint_id"] for row in test}) == len(test), "Duplicate frozen Test identity")
    decision_by_group = {(row["model"], row["dataset"]): row for row in decisions}
    candidate_by_group = {(row["model"], row["dataset"]): row["candidate_id"] for row in new}
    performance = [
        {**row, "candidate_id": candidate_by_group[row["model"], row["dataset"]]}
        if row["source"] == NEW_SOURCE else row for row in legacy.summary(test)
    ]
    paired = list(test_pairs(new, historical))
    references = {tuple(row[key] for key in legacy.PAIR_ID): row["reference_source"] for row in paired}
    pair_summary = [{**row, "candidate_id": candidate_by_group[row["model"], row["dataset"]],
                     "reference_source": references[tuple(row[key] for key in legacy.PAIR_ID)]}
                    for row in legacy.paired_summary(paired)]
    recommendation = [
        {**row, "recommended": row["source"] == decision["recommended_source"] if decision else ""}
        for row in performance if row["n"] == len(SEEDS)
        for decision in [decision_by_group.get((row["model"], row["dataset"]))]
    ]
    outputs = {
        "final": {
            "test_seed_metrics.csv": test,
            "test_performance.csv": performance,
            "test_paired_seed.csv": paired,
            "test_paired_summary.csv": pair_summary,
            "test_recommendation.csv": recommendation,
        },
        "tables": {
            "validation_pairs.csv": validation_pairs,
            "validation_decision.csv": decisions,
            "seed_cost.csv": seed_costs,
            "fit_cost.csv": fit_costs,
            "graph_cost.csv": graph_costs,
            "mpt_rec_milestones.csv": milestone_rows,
        },
    }
    with TemporaryDirectory(dir=stage) as temporary:
        for directory, files in outputs.items():
            for filename, rows in files.items():
                legacy.write_csv(Path(temporary) / filename, rows)
        for directory, files in outputs.items():
            target = stage / directory
            target.mkdir(exist_ok=True)
            for filename in files:
                os.replace(Path(temporary) / filename, target / filename)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=Path, help="Recheck directory containing raw/ and resources/")
    args = parser.parse_args(argv)
    try:
        export(args.stage.resolve())
    except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"EXP088 export failed: {error}\n")


if __name__ == "__main__":
    main()

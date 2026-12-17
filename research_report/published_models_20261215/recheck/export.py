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
from .launch import GPU_BUDGET_MIB, HOST_RAM_LIMIT, MIN_NON_ALLOCATOR_MIB, SESSION_ADMISSION_MIB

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
MMFI_PAIRS = {"movielens": 21, "kuairand": 528}
GRAPH_IDENTITY = ("source", "roles", "source_sha256")
CANDIDATE_FIELDS = {"candidate_id", "model_module", "config", "checkpoint", "events",
                    "validation_diagnostics", "validation_diagnostics_seconds"}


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


def group_sources(model, dataset, approved):
    from experiments.published_models_20261215.recheck import run

    original, candidates, modules = run.resolve_group(model, dataset)
    require(candidates == approved, f"{model}/{dataset}: runner differs from the approved candidates")
    return run.source_record(original, candidates, modules)


def graph_identity(receipt):
    return {key: receipt[key] for key in GRAPH_IDENTITY}


@cache
def historical_graph(dataset):
    archive = json.loads(git_blob(OLD_COMMIT, ARCHIVE / f"raw/MGOE/{dataset}/seed_{SEEDS[0]}.json"))
    return (archive["preprocessing"]["graph_source_receipt"], archive["test"]["graph_source_receipt"])


def verify_graph(matrix, fit, test, dataset, context):
    require(matrix == graph_identity(fit) and fit["source_sha256"] == test["source_sha256"],
            f"{context}: graph source differs between the frozen entry, fit and Test")
    for receipt, pinned in zip((fit, test), historical_graph(dataset), strict=True):
        # Source paths are launcher-local. Names and digests identify the fixed source files.
        files = sorted((Path(path).name, value) for path, value in receipt["source_sha256"].items())
        expected = sorted((Path(path).name, value) for path, value in pinned["source_sha256"].items())
        require(receipt["source"] == pinned["source"] and receipt["roles"] == pinned["roles"]
                and files == expected and receipt.get("raw_join_rows") == pinned.get("raw_join_rows"),
                f"{context}: role-scoped graph input identity differs from pinned EXP088")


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


def check_durations(record, fields, context):
    for key in fields:
        value = record[key]
        require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                f"{context}: invalid {key}")


def check_wall_time(wall, phases, context):
    require(wall >= phases or math.isclose(wall, phases, abs_tol=1e-9),
            f"{context}: wall time is shorter than measured phases")


def evaluation_members(evaluation, rows, batch, context):
    members = evaluation["members"]
    require([(member["route"], member["rows"], member["forwards"]) for member in members]
            == [(i, size, (size + batch - 1) // batch) for i, size in enumerate(rows)],
            f"{context}: evaluation route coverage differs")
    for member in members:
        check_durations(member, legacy.COST_TIMES, context)
    return members


def domain_rows(metrics):
    return [metrics[f"d{domain}t0_count"] for domain in range(3)]


def verify_masks(evaluation, dataset, rows, context):
    counters = evaluation["model_counters"]
    totals = [[count * MMFI_PAIRS[dataset]] * 2 for count in rows]
    require(counters.get("total_masks") == totals, f"{context}: wrong MMFI mask denominators")
    zeros = counters.get("zero_masks", [])
    require(len(zeros) == 3 and all(len(pair) == 2 for pair in zeros)
            and all(type(n) is int and 0 <= n <= total
                    for pair, sizes in zip(zeros, totals, strict=True) for n, total in zip(pair, sizes, strict=True)),
            f"{context}: wrong MMFI zero-mask counts")
    require(counters.get("zero_mask_fraction") == [[n / total for n, total in zip(pair, sizes, strict=True)]
            for pair, sizes in zip(zeros, totals, strict=True)], f"{context}: wrong MMFI zero-mask fractions")


def verify_fit_cost(fit, curve, training, setup, routing, train_counts, model, dataset, context):
    config, cost = fit["config"], fit["cost"]
    batch = config["batch_size"]
    route_rows = train_counts if routing == "mtl" else [sum(train_counts)]
    expected = [(rows, 2 * rows, (rows + batch - 1) // batch) for rows in route_rows]
    require(all([(route["rows"], route["labels"], route["optimizer_calls"])
                 for route in record["training"]] == expected for record in curve),
            f"{context}: training route exposure differs from the canonical Train population")
    for route in training:
        check_durations(route, legacy.COST_TIMES, context)
    refresh = [route["refresh_cost"] for route in training if model == "MPT-Rec" or "refresh_cost" in route]
    coverage = [member["train_graph_coverage_cost"] for member in fit["members"]
                if model == "MGOE" or "train_graph_coverage_cost" in member]
    for record in refresh + coverage:
        check_durations(record, legacy.COST_TIMES, context)

    best_epoch, best_auc = 0, -math.inf
    validation, validation_accelerator = [], []
    maximum = config["max_epochs"]
    for record in curve:
        epoch, auc = record["epoch"], record["metrics"]["macro_auc"]
        if auc > best_auc:
            best_epoch, best_auc = epoch, auc
        bad = epoch - best_epoch
        require((record["best_epoch"], record["strict_nonimprovements"]) == (best_epoch, bad),
                f"{context}: incorrect Validation patience state at epoch {epoch}")
        stop = epoch >= config["min_epochs"] and bad >= config["patience"]
        require((epoch == fit["last_epoch"]) == (epoch == maximum or stop),
                f"{context}: fit stop differs from the approved budget at epoch {epoch}")
        evaluation = record["evaluation"]
        rows = domain_rows(record["metrics"])
        members = evaluation_members(evaluation, rows if routing == "mtl" else [sum(rows)], batch, context)
        check_durations(evaluation, ("metrics_seconds",), context)
        if model == "MMFI":
            verify_masks(evaluation, dataset, rows, context)
        validation.append(evaluation["metrics_seconds"] + math.fsum(member["seconds"] for member in members))
        validation_accelerator.extend(member["accelerator_seconds"] for member in members)
    require(fit["stop_reason"] == ("max_budget" if fit["last_epoch"] == maximum else "patience")
            and fit["selected_evaluation"] == curve[best_epoch - 1]["evaluation"],
            f"{context}: fit stop or selected evaluation differs")

    check_durations(setup, ("build_seconds",), context)
    totals = dict(build_seconds=setup["build_seconds"], validation_seconds=math.fsum(validation),
                  validation_accelerator_seconds=math.fsum(validation_accelerator),
                  graph_coverage_accelerator_seconds=math.fsum(row["accelerator_seconds"] for row in coverage))
    for phase, records in (("train", training), ("refresh", refresh)):
        totals.update({f"{phase}_{field}": value for field, value in
                       legacy.sum_cost(records, legacy.COST_TIMES).items()})
    totals["accelerator_seconds"] = math.fsum(totals[field] for field in (
        "train_accelerator_seconds", "refresh_accelerator_seconds", "validation_accelerator_seconds",
        "graph_coverage_accelerator_seconds"))
    check_durations(cost, ("seconds", *totals), context)
    legacy.reconcile_cost(cost, totals, context)
    check_wall_time(cost["seconds"], math.fsum((totals["build_seconds"], totals["train_seconds"],
                    totals["refresh_seconds"], totals["validation_seconds"],
                    *(row["seconds"] for row in coverage))), context)


def verify_diagnostics(candidate_dir, fit, spec, model, seed):
    path = candidate_dir / "VALIDATION_DIAGNOSTICS.json"
    if (model, seed) != ("MGOE", SEEDS[0]):
        require(not (path.exists() or {"validation_diagnostics", "validation_diagnostics_seconds"} & fit.keys()),
                f"{path}: unexpected extra Validation diagnostics")
        return 0
    require(path.is_file() and Path(fit.get("validation_diagnostics", "")).parts[-5:] == path.parts[-5:],
            f"{path}: missing or mismatched MGOE Validation diagnostics receipt")
    diagnostic = read_json(path)
    domains, boundaries, cost = (diagnostic[key] for key in ("domains", "time_boundary", "cost"))
    validation = fit["validation"]
    rows = domain_rows(validation)
    require(domains.keys() == boundaries.keys() == {"d0", "d1", "d2"},
            f"{path}: incomplete MGOE Validation domains")
    for domain, member in enumerate(fit["members"]):
        name = f"d{domain}"
        boundary, tasks = boundaries[name], domains[name]
        counts = [boundary[key] for key in ("before", "tied", "after")]
        require(all(type(count) is int and count >= 0 for count in counts) and sum(counts) == rows[domain]
                and boundary["last_train_time"] == member["graph_receipt"]["versions"][-1]["last_event_time"]
                and tasks.keys() == {"task0", "task1"}, f"{path}: wrong MGOE Validation coverage for {name}")
        for task in range(2):
            entry = tasks[f"task{task}"]
            sections = [(entry["users"], {"seen", "cold"})]
            if task == 1:
                sections.append((entry["frequency"], {"zero", "positive"}))
            for section, names in sections:
                require(section.keys() == names and all(
                    all(type(row[key]) is int and row[key] >= 0 for key in ("n", "positive", "negative"))
                    and row["n"] == row["positive"] + row["negative"] for row in section.values())
                    and all(sum(row[key] for row in section.values()) == validation[f"{name}t{task}_{target}"]
                            for key, target in (("n", "count"), ("positive", "positive"), ("negative", "negative"))),
                    f"{path}: wrong MGOE Validation subgroup coverage for {name}t{task}")
            require(entry["uncorrected"].keys() == {"auc", "logloss"}
                    and math.isfinite(entry["train_positive_rate"]) and 0 <= entry["train_positive_rate"] <= 1,
                    f"{path}: missing MGOE Validation diagnostic readout for {name}t{task}")
            require(math.isfinite(entry["train_rate_logloss"]) and entry["train_rate_logloss"] >= 0,
                    f"{path}: wrong MGOE Train-rate LogLoss for {name}t{task}")
    members = evaluation_members(cost, rows, spec["config"]["batch_size"], path)
    check_durations(cost, legacy.COST_TIMES, path)
    check_durations(fit, ("validation_diagnostics_seconds",), path)
    legacy.reconcile_cost(cost, {"accelerator_seconds": sum(member["accelerator_seconds"] for member in members)}, path)
    check_wall_time(cost["seconds"], math.fsum(member["seconds"] for member in members), path)
    check_wall_time(fit["validation_diagnostics_seconds"], cost["seconds"], path)
    return cost["accelerator_seconds"]


def read_fit(attempt, fit, spec, populations, dataset, seed, model, train_counts):
    candidate = spec["id"]
    candidate_dir = attempt / "candidates" / candidate
    log = candidate_dir / "events.jsonl"
    require(Path(fit["events"]).parts[-5:] == log.parts[-5:]
            and (fit["candidate_id"], fit["seed"], fit["lr"], fit["config"], fit["model_module"])
            == (candidate, seed, spec["lr"], spec["config"], spec["model_module"]),
            f"{log}: fit used a different candidate or seed")
    records = events(log)
    require(1 <= fit["last_epoch"] <= spec["config"]["max_epochs"]
            and [record["event"] for record in records] == ["candidate_start", "model_setup",
                *(["validation"] * fit["last_epoch"]), "fit_complete", "candidate_complete"],
            f"{log}: unexpected candidate event sequence")
    [(steps, training)] = legacy.verify_curves(log, [fit], populations, dataset)
    members = fit["members"]
    setup = records[1]
    require(records[0] == dict(event="candidate_start", seed=seed, candidate=spec)
            and setup == dict(event="model_setup", seed=seed, lr=spec["lr"], routing=spec["routing"],
                              build_seconds=setup["build_seconds"], shuffle=spec["config"]["shuffle"], members=members)
            and records[-2] == dict(event="fit_complete", **{key: value for key, value in fit.items()
                                                              if key not in CANDIDATE_FIELDS})
            and records[-1] == dict(event="candidate_complete", **fit),
            f"{log}: candidate setup or fit completion differs")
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
    curve = records[2:-2]
    verify_fit_cost(fit, curve, training, setup, spec["routing"], train_counts, model, dataset, log)
    diagnostic_accelerator = verify_diagnostics(candidate_dir, fit, spec, model, seed)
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
    return curve, diagnostic_accelerator


def read_seed(stage, matrix_path, frozen, seed, populations, sources):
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
    require((source, recheck) == sources and source["sha256"] == entry["source_sha256"]
            and recheck["sha256"] == entry["recheck_source_sha256"]
            and recheck["config_sha256"] == entry["config_sha256"],
            f"{context}: original or recheck source/configuration identity differs")

    graph = entry["graph_source_receipt"]
    fit_graph = result["preprocessing"]["graph_source_receipt"]
    test_graph = test["graph_source_receipt"]
    if model == "MGOE":
        verify_graph(graph, fit_graph, test_graph, dataset, context)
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
    curves, verified_fits = [], []
    for candidate, spec in zip(fits, specs, strict=True):
        curve, diagnostic_accelerator = read_fit(attempt, candidate, spec, populations, dataset, seed, model,
                                                 identity["train_domain_counts"])
        curves.append(curve)
        verified_fits.append({**candidate, "validation_diagnostics_accelerator_seconds": diagnostic_accelerator})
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
    return test_row, validation, result, attempt, verified_fits, curves, recheck


def verify_admission(launch, samples, key, context):
    card = launch["gpu"]
    sample = next((row for row in reversed(samples) if row.get("event") == "admission"
                   and (row["model"], row["dataset"], row["seed"]) == key
                   and row["requested_uuid"] == card["uuid"] and row["utc"] <= launch["utc"]), None)
    require(sample is not None and card in sample["cards"], f"{context}: missing matching GPU admission sample")
    host = sample["host_ram_fraction"]
    require((sample["host_ram_limit"], sample["session_admission_mib"], sample["session_budget_mib"])
            == (HOST_RAM_LIMIT, SESSION_ADMISSION_MIB, GPU_BUDGET_MIB)
            and sample["power_gate"] is False and 0 <= host < HOST_RAM_LIMIT,
            f"{context}: GPU admission host RAM or policy differs")

    reservation, resident = card["session_reservations_mib"], card["session_pids_mib"]
    require(resident.keys() <= reservation.keys() and all(type(mib) is int and mib >= 0 for mib in resident.values())
            and all(type(mib) is int and mib > 0 for mib in reservation.values())
            and all(mib <= reservation[pid] for pid, mib in resident.items())
            and not (card["unknown_residency_pids"] or card["over_reservation_pids"]),
            f"{context}: GPU admission has unknown or over-reservation residency")
    actual = sum(resident.values())
    unallocated = sum(mib - resident.get(pid, 0) for pid, mib in reservation.items())
    reserve = launch["reserve_mib"]
    usable = launch["cuda_usable_mib"]
    require(launch["allocator_mib"] > 0 and reserve >= launch["allocator_mib"] + MIN_NON_ALLOCATOR_MIB
            and reserve == card["proposed_reserve_mib"] and actual < SESSION_ADMISSION_MIB
            and actual + unallocated + reserve <= GPU_BUDGET_MIB
            and (actual, unallocated, actual + unallocated, actual + unallocated + reserve) == (
                card["session_sum_mib"], card["session_unallocated_mib"], card["session_committed_mib"],
                card["session_projected_mib"]), f"{context}: GPU admission exceeds or contradicts the session budget")
    physical_used = card["physical_used_mib"]
    require(type(card["device_used_mib"]) is int and type(physical_used) is int
            and physical_used >= max(actual, card["device_used_mib"])
            and usable == card["cuda_usable_mib"]
            and (remaining := min(usable, card["device_total_mib"]) - physical_used - unallocated)
            == card["physical_unreserved_mib"] and remaining >= reserve
            and card["physical_fit"] is True and card["admit"] is True,
            f"{context}: GPU admission was rejected or lacks physical capacity")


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
    verify_admission(launch, samples, key, attempt)
    threads = 2 if key[1] == "kuairand" and key[0] in {"MGOE", "MMFI"} else 1
    argv = launch["argv"]
    require(backend["threads"] == threads and "--threads" in argv and argv[argv.index("--threads") + 1] == str(threads)
            and all(launch["env"][name] == str(threads) for name in (
                "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")),
            f"{attempt}: launcher and CUDA backend thread counts differ from the approved setting")
    check_durations(exit_record, ("wall_seconds",), attempt)
    check_wall_time(exit_record["wall_seconds"], result["wall_seconds"], attempt)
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
    check_durations(receipt, ("access_seconds", "build_seconds"), f"{key}: {phase}")
    return dict(**key, phase=phase, cache_key=receipt["cache_key"], domain=receipt.get("domain", ""),
                cache_hit=receipt["cache_hit"], cache_bytes=receipt["cache_bytes"],
                access_seconds=receipt["access_seconds"], artifact_build_seconds=receipt["build_seconds"],
                observed_build_seconds=0 if receipt["cache_hit"] else receipt["build_seconds"],
                artifact_process_peak_rss_bytes=receipt["process_peak_rss_bytes"])


def cost_rows(stage, result, attempt, fits, launch, common):
    key = {field: common[field] for field in ("model", "dataset", "seed", "result_path")}
    winner = result["candidate_id"]
    validation_diagnostics = math.fsum(fit.get("validation_diagnostics_seconds", 0) for fit in fits)
    diagnostic_accelerator = math.fsum(fit["validation_diagnostics_accelerator_seconds"] for fit in fits)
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
            diagnostics_path=link(candidate_path / "VALIDATION_DIAGNOSTICS.json", stage)
            if "validation_diagnostics" in fit else "",
            events_path=link(candidate_path / "events.jsonl", stage),
            trajectory_path=link(candidate_path / "TRAJECTORY.json", stage),
            mask_counters_path=link(candidate_path / "TRAJECTORY.json", stage) if key["model"] == "MMFI" else "",
        )
        fit_costs.append({**fit_record, **fit["cost"],
                          "validation_diagnostics_accelerator_seconds": fit["validation_diagnostics_accelerator_seconds"]})
    preprocessing, test = result["preprocessing"], result["test"]
    check_durations(preprocessing, ("seconds", "total_seconds"), attempt)
    check_wall_time(preprocessing["total_seconds"], preprocessing["seconds"], attempt)
    test_cost, rows = test["cost"], domain_rows(test["metrics"])
    forwards = evaluation_members(test_cost, rows if common["routing"] == "mtl" else [sum(rows)],
                                  result["fit"]["config"]["batch_size"], attempt)
    check_durations(test_cost, ("accelerator_seconds", "preprocessing_seconds", "endpoint_wall_seconds",
                                "metrics_seconds"), attempt)
    totals = legacy.sum_cost(forwards, ("accelerator_seconds", "seconds"))
    legacy.reconcile_cost(test_cost, {"accelerator_seconds": totals["accelerator_seconds"]}, attempt)
    check_wall_time(test_cost["endpoint_wall_seconds"], math.fsum((test_cost["preprocessing_seconds"],
                    totals["seconds"], test_cost["metrics_seconds"])), attempt)
    check_durations(result, ("wall_seconds", "extra_search_seconds", "tuning_seconds",
                             "validation_diagnostics_seconds"), attempt)
    check_wall_time(result["wall_seconds"], math.fsum((preprocessing["total_seconds"],
                    result["fit"]["cost"]["seconds"], extra_seconds, test_cost["endpoint_wall_seconds"])), attempt)
    for phase, receipt in (("fit_graph_keys", preprocessing["graph_source_receipt"]),
                           ("test_graph_keys", test["graph_source_receipt"])):
        if receipt:
            graph_costs.append(graph_cost(dict(**key, candidate_id=winner, accounting="formal"), phase, receipt))
    seed_row = dict(
        **key, **launch, candidate_id=winner, selected_epoch=common["selected_epoch"],
        events_path=common["events_path"], selection_receipt=common["selection_receipt"],
        candidate_search_receipt=common["candidate_search_receipt"], seed_wall_seconds=result["wall_seconds"],
        validation_diagnostics_seconds=validation_diagnostics, extra_search_seconds=extra_seconds,
        validation_diagnostics_accelerator_seconds=diagnostic_accelerator,
        tuning_seconds_including_promoted_fit=tuning, population_cache_hit=preprocessing["cache_hit"],
        population_access_seconds=preprocessing["seconds"], population_cache_bytes=preprocessing["cache_bytes"],
        preprocessing_seconds=preprocessing["total_seconds"],
        observed_graph_build_seconds=math.fsum(row["observed_build_seconds"] for row in graph_costs),
        graph_access_seconds=math.fsum(row["access_seconds"] for row in graph_costs),
        test_forward_seconds=totals["seconds"],
    )
    for field in (*FIT_COST, "total_parameters", "trainable_parameters"):
        seed_row[f"formal_{field}"] = result["fit"]["cost"][field]
        if field in MEMORY:
            seed_row[f"search_{field}"] = max((fit["cost"][field] for fit in extra), default=0)
        elif field not in {"total_parameters", "trainable_parameters"}:
            seed_row[f"search_{field}"] = math.fsum(fit["cost"][field] for fit in extra)
    seed_row["search_accelerator_seconds"] += diagnostic_accelerator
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
            sources = group_sources(model, dataset, specs)
            require({path.name for path in matrix_path.parent.glob("seed_*.json")}
                    == {f"seed_{seed}.json" for seed in SEEDS}, f"{matrix_path}: expected five official endpoints")
            cohort = []
            for seed in SEEDS:
                row, validation, result, attempt, fits, curves, source = read_seed(
                    stage, matrix_path, frozen, seed, populations, sources)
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

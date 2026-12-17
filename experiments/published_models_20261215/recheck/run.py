"""Select and evaluate one EXP088 recheck seed through the original Test gate."""

import argparse
from copy import deepcopy
import importlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import torch

from .. import runner
from ..data import Packed, Population, exp068, file_lock, read_json, write_json

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CONFIG_PATH = HERE / "configs.json"
MODELS = ("MGOE", "MMFI", "MPT-Rec")
SEEDS = runner.SEEDS


def merge_config(base, overrides):
    merged = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merged[key] = merge_config(base[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def resolve_group(model, dataset, config_path=CONFIG_PATH):
    specs = read_json(config_path)[model][dataset]
    if config_path != CONFIG_PATH and specs != read_json(CONFIG_PATH)[model][dataset]:
        raise ValueError("--config differs from the approved model and dataset candidates")
    if not isinstance(specs, list) or not 1 <= len(specs) <= 3:
        raise ValueError("Each group requires one to three approved candidates")
    original = importlib.import_module(f"..{model}", __package__)
    base = runner.resolved_config(original, None)
    candidates, modules = [], {}
    for spec in specs:
        key, lr, overrides = (spec[name] for name in ("id", "lr", "overrides"))
        if (not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", key) or key in modules
                or not math.isfinite(lr) or lr <= 0 or not isinstance(overrides, dict)):
            raise ValueError("Invalid candidate ID, learning rate, or overrides")
        name = spec.get("model_module", original.__name__)
        if name != original.__name__ and not name.startswith(f"{__package__}."):
            name = f"{__package__}.{name}"
        module = importlib.import_module(name)
        if module.ROUTING != original.ROUTING:
            raise ValueError(f"Candidate {key} changes the approved routing")
        config = merge_config(base, overrides)
        config["learning_rates"] = [lr]
        if (not 1 <= config["min_epochs"] <= config["max_epochs"]
                or min(config["batch_size"], config["patience"]) <= 0):
            raise ValueError(f"Invalid approved training budget for {key}")
        candidates.append(dict(id=key, lr=lr, overrides=overrides, model_module=name,
                               routing=module.ROUTING, config=config))
        modules[key] = module
    return original, candidates, modules


def source_record(original, candidates, modules):
    sources = runner.source_receipt(original.__name__.rsplit(".", 1)[1])
    files = {HERE / name for name in ("__init__.py", "run.py", "examples/train.py")}
    for module in modules.values():
        if module is original:
            continue
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(HERE):
            raise ValueError(f"Recheck module falls outside the approved directory: {path}")
        files.add(path)
        for parent in path.parents:
            if parent == HERE:
                break
            initializer = parent / "__init__.py"
            if initializer.is_file():
                files.add(initializer)
        files.update(HERE / name for name in getattr(module, "SOURCE_DEPENDENCIES", ()))
    record = dict(
        source_sha256=sources["sha256"], config_sha256=exp068.digest(candidates),
        files={str(path.relative_to(REPO)): runner.sha(path) for path in sorted(files)},
    )
    return sources, {**record, "sha256": exp068.digest(record)}


def recheck_source_receipt(model, dataset, config_path=CONFIG_PATH):
    """Return the per-group source receipt used by the CUDA launch plan."""
    return source_record(*resolve_group(model, runner.DATASETS[dataset], Path(config_path)))[1]


def matrix_record(identity, candidates, promoted):
    winner = max(candidates, key=lambda candidate: candidate["validation"]["macro_auc"])
    spec = next(spec for spec in identity["candidate_configs"] if spec["id"] == winner["id"])
    if (promoted["epoch"], promoted["validation"], promoted["candidate_id"]) != (
        winner["best_epoch"], winner["validation"], winner["id"]
    ):
        raise RuntimeError("Seed 2022 must promote the winning Validation state")
    entry = {key: value for key, value in identity.items() if key != "candidate_configs"}
    entry.update(candidate_id=spec["id"], lr=spec["lr"], config=spec["config"],
                 model_module=spec["model_module"], routing=spec["routing"])
    return dict(
        **identity, status="FROZEN", selection_seed=SEEDS[0], selected_id=spec["id"],
        selected_lr=spec["lr"], selection_rule="strict maximum validation macro AUC, candidate order wins exact tie",
        candidate_selection=candidates, promoted_selection=promoted,
        matrix=[dict(seed=seed, **entry) for seed in SEEDS],
        validation_only_selection=True, test_opened=False,
    )


def verify_matrix(frozen, identity):
    results = frozen["candidate_selection"]
    candidates = identity["candidate_configs"]
    if [(row["id"], row["lr"]) for row in results] != [(row["id"], row["lr"]) for row in candidates]:
        raise RuntimeError("Frozen candidates differ from the approved search")
    if any(not math.isfinite(row["validation"]["macro_auc"])
           or not 1 <= row["best_epoch"] <= spec["config"]["max_epochs"]
           for row, spec in zip(results, candidates, strict=True)):
        raise RuntimeError("Invalid frozen candidate Validation selection")
    if frozen != matrix_record(identity, results, frozen["promoted_selection"]):
        raise RuntimeError("Frozen experiment identity, winner, or seed matrix differs")


def verify_promotion(directory, matrix_path, frozen):
    result_path = directory / f"seed_{SEEDS[0]}.json"
    if not result_path.is_file():
        raise RuntimeError("Complete seed 2022 and promote its actual state before running later seeds")
    result = read_json(result_path)
    attempt = Path(result["attempt"])
    seal_path = attempt / "SELECTION_FROZEN.json"
    authorization_path = attempt / "TEST_AUTHORIZED.json"
    seal = read_json(seal_path)
    authorized = read_json(authorization_path)
    if (attempt.parent != directory / f"seed_{SEEDS[0]}_attempts"
            or result["status"] != "COMPLETE"
            or result["test"]["selection"] != seal
            or result["test"]["test_receipt_sha256"] != runner.sha(authorization_path)
            or seal["matrix_entry"] != frozen["matrix"][0]
            or seal["matrix_sha256"] != runner.sha(matrix_path)
            or any(seal[key] != value for key, value in frozen["promoted_selection"].items())
            or authorized["selection_sha256"] != runner.sha(seal_path)
            or authorized["configuration_sha256"] != seal["matrix_sha256"]
            or authorized["state_sha256"] != seal["state_sha256"]):
        raise RuntimeError("Seed 2022 promotion does not match the frozen matrix and authorization")


def checkpoint_record(candidate, selected, members, summary):
    weights = tuple(state["model"] for state in selected["state"])
    graph_cache_keys = [getattr(member.model, "graph_receipt", {}).get("cache_key")
                        for member in members]
    routes = [(member.domain, member.task) for member in members]
    if (routes != runner.route_keys(candidate["routing"])
            or [member.seed for member in members] != [
                summary["seed"] + 100_000 * index for index in range(len(routes))
            ]
            or graph_cache_keys != [member.get("graph_receipt", {}).get("cache_key")
                                    for member in summary["members"]]
            or not len(weights) == len(routes)
            or (selected["epoch"], selected["validation"]) !=
                (summary["best_epoch"], summary["validation"])):
        raise RuntimeError("Selected state is inconsistent with the fit summary")
    return weights, dict(
        candidate_id=candidate["id"], epoch=selected["epoch"], validation=selected["validation"],
        optimizer_steps=[state["steps"] for state in selected["state"]],
        state_sha256=[exp068.state_digest(state) for state in weights],
        member_graph_cache_keys=graph_cache_keys,
    )


def record_trajectory(log, candidate, summary):
    rows = []
    cumulative_steps = {}
    measured_seconds = summary["cost"]["build_seconds"]
    with log.open() as stream:
        for line in stream:
            record = json.loads(line)
            if record["event"] != "validation":
                continue
            measured_seconds += record["evaluation"]["metrics_seconds"]
            measured_seconds += math.fsum(item["seconds"] for item in record["evaluation"]["members"])
            for member in record["training"]:
                route = member["route"]
                cumulative_steps[route] = cumulative_steps.get(route, 0) + member["optimizer_calls"]
                member["cumulative_optimizer_calls"] = cumulative_steps[route]
                measured_seconds += member["seconds"] + member.get("refresh_cost", {}).get("seconds", 0)
            record["cumulative_measured_seconds"] = measured_seconds
            rows.append(record)
    return dict(candidate_id=candidate["id"], max_epochs=candidate["config"]["max_epochs"],
                selected_epoch=summary["best_epoch"], stop_reason=summary["stop_reason"],
                epochs=rows)


def fit_candidate(args, candidate, module, population, train, validation, cache_dir, run_dir):
    candidate_dir = run_dir / "candidates" / candidate["id"]
    candidate_dir.mkdir(parents=True)
    log = candidate_dir / "events.jsonl"
    runner.emit(log, dict(event="candidate_start", seed=args.seed, candidate=candidate))
    selected, members, summary = runner.fit(
        module, candidate["config"], population, train, validation, args.seed, candidate["lr"],
        args.device, cache_dir, log,
    )
    weights, checkpoint = checkpoint_record(candidate, selected, members, summary)
    del selected
    for member in members:
        member.optimizer = None
    if args.model == "MGOE" and args.seed == SEEDS[0]:
        tick = time.perf_counter()
        diagnostic = module.validation_diagnostics(
            members, weights, train, validation, batch_size=candidate["config"]["batch_size"],
            device=args.device,
        )
        diagnostic_path = candidate_dir / "VALIDATION_DIAGNOSTICS.json"
        write_json(diagnostic_path, diagnostic)
        summary.update(validation_diagnostics=str(diagnostic_path),
                       validation_diagnostics_seconds=time.perf_counter() - tick)
    for member in members:
        member.model.to("cpu")
    write_json(candidate_dir / "TRAJECTORY.json", record_trajectory(log, candidate, summary))
    summary.update(candidate_id=candidate["id"], model_module=candidate["model_module"],
                   config=candidate["config"], checkpoint=checkpoint, events=str(log))
    runner.emit(log, dict(event="candidate_complete", **summary))
    return weights, members, summary


def existing_result(directory, seed):
    if any((directory / f"seed_{seed}_attempts").glob("*/TEST_AUTHORIZED.json")):
        result = directory / f"seed_{seed}.json"
        if not result.is_file():
            raise RuntimeError("Test authorization already consumed for this seed")
        return read_json(result)
    if (directory / f"seed_{seed}.json").exists():
        raise RuntimeError("Official result is missing its Test authorization")
    return None


def verify_endpoint(args, population, identity, seal, matrix_path, run_dir, directory):
    # Bind the source and inputs again at the final preauthorization boundary.
    original, candidates, modules = resolve_group(args.model, args.dataset, args.config)
    sources, recheck = source_record(original, candidates, modules)
    if (sources["sha256"] != identity["source_sha256"]
            or recheck["sha256"] != identity["recheck_source_sha256"]
            or candidates != identity["candidate_configs"]
            or sources != read_json(run_dir / "SOURCE.json")
            or recheck != read_json(run_dir / "RECHECK_SOURCE.json")):
        raise RuntimeError("Source or approved configuration changed before Test")
    if (population.identity != identity["data_identity"]
            or population.manifest != read_json(population.path / "manifest.json")
            or population.manifest != read_json(run_dir / "POPULATION.json")
            or any(runner.sha(Path(path)) != digest for path, digest in
                   identity["graph_source_receipt"].get("source_sha256", {}).items())):
        raise RuntimeError("Population or graph identity changed before Test")
    frozen = read_json(matrix_path)
    verify_matrix(frozen, identity)
    if args.seed != SEEDS[0]:
        verify_promotion(directory, matrix_path, frozen)
    elif any(seal[key] != value for key, value in frozen["promoted_selection"].items()):
        raise RuntimeError("Seed 2022 selected checkpoint differs from the frozen promotion")
    if (seal["matrix_entry"] != frozen["matrix"][SEEDS.index(args.seed)]
            or seal["matrix_sha256"] != runner.sha(matrix_path)
            or existing_result(directory, args.seed) is not None):
        raise RuntimeError("Seed matrix entry changed or Test is already authorized")


def run_seed(args, original, candidates, modules, directory, cache_dir):
    if (finished := existing_result(directory, args.seed)) is not None:
        print(json.dumps(dict(event="already_complete", model=args.model, dataset=args.dataset,
                              seed=args.seed)), flush=True)
        return finished
    matrix_path = directory / "CONFIGURATION_FROZEN.json"
    if args.seed != SEEDS[0] and not (directory / f"seed_{SEEDS[0]}.json").is_file():
        raise RuntimeError("Complete seed 2022 before running later seeds")

    storage = directory / f"seed_{args.seed}_attempts"
    storage.mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run_", dir=storage))
    log = run_dir / "events.jsonl"
    try:
        return run_attempt(args, original, candidates, modules, directory, cache_dir,
                           matrix_path, run_dir, log)
    except (Exception, KeyboardInterrupt) as error:
        runner.emit(log, dict(event="failed", seed=args.seed, error_type=type(error).__name__,
                              error=str(error), test_authorized=(run_dir / "TEST_AUTHORIZED.json").exists()))
        raise


def run_attempt(args, original, candidates, modules, directory, cache_dir, matrix_path, run_dir, log):
    start = time.perf_counter()
    hardware = runner.backend(args.device, args.threads)
    if args.device.type == "cuda":
        properties = torch.cuda.get_device_properties(args.device)
        hardware.update(gpu_uuid=str(getattr(properties, "uuid", "")),
                        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    sources, recheck = source_record(original, candidates, modules)
    command = [sys.executable, *sys.argv]
    runner.emit(log, dict(event="start", model=args.model, dataset=args.dataset, seed=args.seed,
                          protocol=runner.PROTOCOL, data=str(args.data), config_path=str(args.config),
                          candidates=candidates, command=command, cwd=str(Path.cwd()), hardware=hardware,
                          source_sha256=sources["sha256"], recheck_source_sha256=recheck["sha256"]))
    write_json(run_dir / "SOURCE.json", sources)
    write_json(run_dir / "RECHECK_SOURCE.json", recheck)
    tick = time.perf_counter()
    population = Population(args.dataset, args.data, cache_dir)
    arrays = population.fit_arrays()
    keys, graph = runner.graph_keys(original, args.dataset, args.data, arrays, cache_dir, args.graph_source)
    train, validation = (Packed(population.features, arrays[role], keys.get(role))
                         for role in ("train", "validation"))
    del arrays, keys
    graph_identity = getattr(original, "graph_source_identity", lambda receipt: receipt)(graph)
    identity = dict(
        model=args.model, dataset=args.dataset, protocol=runner.PROTOCOL,
        source_sha256=sources["sha256"], recheck_source_sha256=recheck["sha256"],
        config_sha256=recheck["config_sha256"], candidate_configs=candidates,
        data_identity=population.identity, graph_source_receipt=graph_identity,
    )
    preprocessing = dict(population.cost, total_seconds=time.perf_counter() - tick,
                         graph_source_receipt=graph)
    write_json(run_dir / "POPULATION.json", population.manifest)
    runner.emit(log, dict(event="data", identity=population.identity, preprocessing=preprocessing))

    searched = []
    if args.seed == SEEDS[0]:
        best = None
        for candidate in candidates:
            fitted = fit_candidate(args, candidate, modules[candidate["id"]], population,
                                   train, validation, cache_dir, run_dir)
            summary = fitted[2]
            searched.append(summary)
            if best is None or summary["validation"]["macro_auc"] > best[2]["validation"]["macro_auc"]:
                best = fitted
            del fitted
            if args.device.type == "cuda":
                torch.cuda.empty_cache()
        weights, members, summary = best
        del best
        selections = [dict(id=row["candidate_id"], lr=row["lr"], best_epoch=row["best_epoch"],
                           validation=row["validation"]) for row in searched]
        frozen = matrix_record(identity, selections, summary["checkpoint"])
        verify_matrix(frozen, identity)
        write_json(run_dir / "CANDIDATE_SEARCH.json", dict(
            candidates=searched, winner=frozen["selected_id"], seed=args.seed,
        ))
        # A prior preauthorization failure leaves no usable in-memory 2022 state.
        if matrix_path.exists() and any(directory.glob("seed_*.json")):
            raise RuntimeError("An official seed result already depends on the frozen configuration")
        write_json(matrix_path, frozen)
    else:
        frozen = read_json(matrix_path)
        verify_matrix(frozen, identity)
        verify_promotion(directory, matrix_path, frozen)
        candidate = next(item for item in candidates if item["id"] == frozen["selected_id"])
        weights, members, summary = fit_candidate(
            args, candidate, modules[candidate["id"]], population, train, validation, cache_dir, run_dir,
        )
        write_json(run_dir / "CANDIDATE_SEARCH.json", dict(
            candidates=[], winner=frozen["selected_id"], seed=args.seed, reused_search_seed=SEEDS[0],
        ))
    del train, validation

    entry = frozen["matrix"][SEEDS.index(args.seed)]
    if (summary["seed"], summary["candidate_id"], summary["lr"], summary["config"], summary["model_module"]) != (
        entry["seed"], entry["candidate_id"], entry["lr"], entry["config"], entry["model_module"]
    ):
        raise RuntimeError("Selected trajectory differs from the frozen seed entry")
    seal = dict(matrix_entry=entry, matrix_sha256=runner.sha(matrix_path), test_opened=False,
                **summary["checkpoint"])
    write_json(run_dir / "SELECTION_FROZEN.json", seal)
    verify_endpoint(args, population, identity, seal, matrix_path, run_dir, directory)
    if args.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(args.device)
    endpoint = runner.final_evaluate(modules[entry["candidate_id"]], args, population, cache_dir,
                                     members, weights, seal, run_dir, matrix_path, log)
    diagnostic_seconds = math.fsum(row.get("validation_diagnostics_seconds", 0.0) for row in searched)
    result = dict(
        event="complete", status="COMPLETE", model=args.model, dataset=args.dataset, seed=args.seed,
        candidate_id=entry["candidate_id"], attempt=str(run_dir), fit=summary, test=endpoint,
        tuning_seconds=diagnostic_seconds + math.fsum(row["cost"]["seconds"] for row in searched),
        extra_search_seconds=diagnostic_seconds + math.fsum(
            row["cost"]["seconds"] for row in searched if row["candidate_id"] != entry["candidate_id"]),
        validation_diagnostics_seconds=diagnostic_seconds,
        preprocessing=preprocessing, backend=hardware, command=command,
        wall_seconds=time.perf_counter() - start,
    )
    write_json(directory / f"seed_{args.seed}.json", result)
    runner.emit(log, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--dataset", choices=runner.DATASETS, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--seed", choices=SEEDS, type=int)
    parser.add_argument("--device", type=torch.device)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--graph-source", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--threads", default=1, type=int)
    parser.add_argument("--print-config", action="store_true")
    args = parser.parse_args(argv)
    args.dataset = runner.DATASETS[args.dataset]
    args.config = args.config.resolve()
    original, candidates, modules = resolve_group(args.model, args.dataset, args.config)
    if args.print_config:
        print(json.dumps(candidates, indent=2, allow_nan=False))
        return
    for name in ("data", "seed", "device", "output"):
        if getattr(args, name) is None:
            parser.error(f"--{name} is required for a run")
    if not args.data.is_absolute() or (args.graph_source and not args.graph_source.is_absolute()):
        parser.error("--data and --graph-source require absolute paths")
    if args.device.type != "cuda" or args.threads < 1:
        parser.error("Use a CUDA device and at least one thread")
    directory = args.output.resolve() / args.model / args.dataset
    directory.mkdir(parents=True, exist_ok=True)
    cache_dir = (args.cache_dir or Path(tempfile.gettempdir()) /
                 f"exp088_recheck_20261217_{Path.home().name}").resolve()
    cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with file_lock(directory / f".seed_{args.seed}.lock"):
        return run_seed(args, original, candidates, modules, directory, cache_dir)

"""Train one PLE+SDSP seed with the published-model EXP068 Test gate."""

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

import torch

from .. import runner
from ..data import Packed, Population, exp068, file_lock, read_json, write_json
from . import model, native


NAME = "SDSP"
HERE = Path(__file__).resolve().parent


def config_for(dataset, path=None):
    presets = read_json(HERE / "presets.json")
    config = dict(presets["common"], **presets[dataset])
    return runner.resolved_config(SimpleNamespace(CONFIG=config), path)


def read_completed(finished, storage, matrix_path, args, config, sources):
    result = read_json(finished)
    fit, endpoint = result["fit"], result["test"]
    identity = endpoint["selection"]["matrix_entry"]["data_identity"]
    expected_identity = runner.identity_record(
        args, config, model.ROUTING, SimpleNamespace(identity=identity), sources, {})
    matrix = read_json(matrix_path)
    runner.verify_matrix(matrix, expected_identity)
    attempt_name = Path(result["attempt"]).name
    attempt = storage / attempt_name
    if (not attempt_name.startswith("run_") or Path(result["attempt"]).parent.name != storage.name
            or (result["event"], result["status"], result["model"], result["dataset"], result["seed"])
            != ("complete", "COMPLETE", NAME, args.dataset, args.seed)
            or endpoint["role"] != "test" or endpoint["graph_source_receipt"] != {}
            or runner.sha(args.data) != identity["raw_sha256"]):
        raise RuntimeError("Completed SDSP endpoint differs from this invocation")

    seal_path = attempt / "SELECTION_FROZEN.json"
    authorization = attempt / "TEST_AUTHORIZED.json"
    seal = read_json(seal_path)
    source = read_json(attempt / "SOURCE.json")
    population = read_json(attempt / "POPULATION.json")
    entry = matrix["matrix"][runner.SEEDS.index(args.seed)]
    if (source != sources or any(population[key] != value for key, value in identity.items())
            or seal != endpoint["selection"] or seal["matrix_entry"] != entry
            or seal["matrix_sha256"] != runner.sha(matrix_path) or seal["test_opened"]
            or seal["epoch"] != fit["best_epoch"] or seal["validation"] != fit["validation"]
            or fit["lr"] != entry["lr"] or fit["seed"] != args.seed
            or seal["state_sha256"] != fit["selected_state_sha256"]
            or len(seal["state_sha256"]) != 2 or seal["member_graph_cache_keys"] != [None, None]):
        raise RuntimeError("Completed SDSP endpoint differs from its selection receipt")
    expected = dict(
        protocol=runner.PROTOCOL, seed=args.seed, selection_sha256=runner.sha(seal_path),
        configuration_sha256=seal["matrix_sha256"], state_sha256=seal["state_sha256"],
        test_split_row_fingerprint=identity["split_row_fingerprints"]["test"],
        test_split_row_id_hash=identity["split_row_id_hashes"]["test"],
    )
    if (list(storage.glob("run_*/TEST_AUTHORIZED.json")) != [authorization]
            or read_json(authorization) != expected or runner.sha(authorization) != endpoint["test_receipt_sha256"]):
        raise RuntimeError("Completed SDSP endpoint differs from its Test authorization")

    fits = [fit]
    if args.seed == runner.SEEDS[0]:
        search = read_json(attempt / "LR_SEARCH.json")
        fits = search["candidates"]
        winner = max(range(len(fits)), key=lambda i: fits[i]["validation"]["macro_auc"])
        if (search["winner"] != winner or fits[winner] != fit
                or runner.matrix_record(expected_identity, fits, winner)["candidate_selection"]
                != matrix["candidate_selection"]):
            raise RuntimeError("Completed SDSP tuning endpoint differs from its promoted candidate")
    with (attempt / "events.jsonl").open() as handle:
        events = [json.loads(line) for line in handle]
    decisions = [event for event in events if event["event"] in {"test_authorized", "complete"}]
    expected_event = dict(event="test_authorized", seed=args.seed, epoch=seal["epoch"],
                          state_sha256=seal["state_sha256"])
    if decisions != [expected_event, result] or events[-1] != result:
        raise RuntimeError("Completed SDSP endpoint differs from its event receipts")
    validations = [event for event in events if event["event"] == "validation"]
    if validations != [event for candidate in fits for event in candidate["validation_curve"]]:
        raise RuntimeError("Completed SDSP endpoint differs from its validation curves")
    for candidate in fits:
        curve = candidate["validation_curve"]
        chosen = max(curve, key=lambda event: event["metrics"]["macro_auc"])
        if ([event["epoch"] for event in curve] != list(range(1, candidate["last_epoch"] + 1))
                or chosen["epoch"] != candidate["best_epoch"]
                or chosen["metrics"] != candidate["validation"]
                or curve[-1]["metrics"] != candidate["last_validation"]
                or [route["scored_mask"] for route in chosen["training"]] != candidate["selected_masks"]):
            raise RuntimeError("Completed SDSP endpoint has an invalid earliest checkpoint")
    selected_steps = [
        sum(event["training"][route]["optimizer_calls"]
            for event in fit["validation_curve"][:seal["epoch"]])
        for route in range(2)
    ]
    if selected_steps != seal["optimizer_steps"]:
        raise RuntimeError("Completed SDSP endpoint has inconsistent selected optimizer steps")
    return result


def release_training(members):
    for member in members:
        member.optimizer = None
        member.model.zero_grad(set_to_none=True)
        member.model.to("cpu")
        member.sampler = None
        member.selector = None
        member.prototypes = None
        member.geometry = None
        member.pending_mask = None


def run_seed(args, config, directory, cache_dir):
    """Execute under the common per-seed file lock."""
    finished = directory / f"seed_{args.seed}.json"
    matrix_path = directory / "CONFIGURATION_FROZEN.json"
    storage = directory / f"seed_{args.seed}_attempts"
    sources = runner.source_receipt(NAME)
    if finished.is_file():
        result = read_completed(finished, storage, matrix_path, args, config, sources)
        print(json.dumps({"event": "already_complete", "path": str(finished)}))
        return result
    authorized = sorted(storage.glob("run_*/TEST_AUTHORIZED.json"))
    if authorized:
        raise RuntimeError(f"Existing Test authorization has no finalized endpoint: {authorized[0]}")
    if args.seed != runner.SEEDS[0] and not matrix_path.is_file():
        raise RuntimeError("Complete the seed 2022 LR search and configuration freeze first")

    start = time.perf_counter()
    storage.mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run_", dir=storage))
    log = run_dir / "events.jsonl"
    hardware = runner.backend(args.device, args.threads)
    upstream = read_json(HERE / "UPSTREAM.json")
    command = [sys.executable, *sys.argv]
    runner.emit(log, dict(event="start", seed=args.seed, config=config, protocol=runner.PROTOCOL,
                          command=command, cwd=str(Path.cwd()), source_sha256=sources["sha256"],
                          hardware=hardware))
    write_json(run_dir / "SOURCE.json", sources)
    tick = time.perf_counter()
    population = Population(args.dataset, args.data, cache_dir)
    arrays = population.fit_arrays()
    train, validation = (Packed(population.features, arrays[role]) for role in ("train", "validation"))
    del arrays
    identity = runner.identity_record(args, config, model.ROUTING, population, sources, {})
    preprocessing = dict(population.cost, total_seconds=time.perf_counter() - tick, graph_source_receipt={})
    write_json(run_dir / "POPULATION.json", population.manifest)
    runner.emit(log, dict(event="data", identity=population.identity, preprocessing=preprocessing))
    frozen = read_json(matrix_path) if matrix_path.is_file() else None
    if frozen is not None:
        runner.verify_matrix(frozen, identity)

    candidates = []
    if args.seed == runner.SEEDS[0]:
        best = None
        winner = 0
        for index, lr in enumerate(config["learning_rates"]):
            selected, members, summary = native.fit(
                config, population, train, validation, args.seed, lr, args.device, cache_dir, log,
                sources, upstream)
            candidates.append(summary)
            if best is None or selected["validation"]["macro_auc"] > best[0]["validation"]["macro_auc"]:
                best, winner = (selected, members, summary), index
            release_training(members)
            del selected, members, summary
        selected, members, summary = best
        del best
        matrix = runner.matrix_record(identity, candidates, winner)
        matrix["selection_rule"] = "strict maximum validation macro AUC, first candidate wins exact tie"
        if frozen is None:
            write_json(matrix_path, dict(matrix, candidates=candidates))
        elif (frozen["candidate_selection"] != matrix["candidate_selection"]
              or [fit["selected_state_sha256"] for fit in frozen["candidates"]]
              != [fit["selected_state_sha256"] for fit in candidates]):
            raise RuntimeError("Seed 2022 replay differs from the existing configuration freeze")
        write_json(run_dir / "LR_SEARCH.json", {"candidates": candidates, "winner": winner})
    else:
        selected, members, summary = native.fit(
            config, population, train, validation, args.seed, frozen["selected_lr"], args.device,
            cache_dir, log, sources, upstream)
        release_training(members)
    del train, validation
    weights, seal = runner.seal_selection(run_dir, args, matrix_path, identity, selected, summary)
    del selected
    if seal["state_sha256"] != summary["selected_state_sha256"]:
        raise RuntimeError("SDSP seal differs from the validation-selected candidate state")
    for index, (member, state) in enumerate(zip(members, weights, strict=True)):
        member.model.load_state_dict(state)
        if (member.model.mask_sets() != summary["selected_masks"][index]
                or exp068.state_digest(member.model.state_dict()) != seal["state_sha256"][index]):
            raise RuntimeError("Restored SDSP scoring mask or weights differ from the selected state")
    endpoint = runner.final_evaluate(model, args, population, cache_dir, members, weights, seal,
                                     run_dir, matrix_path, log)
    del members, weights
    result = dict(event="complete", status="COMPLETE", model=NAME, dataset=args.dataset,
                  seed=args.seed, attempt=str(run_dir), fit=summary, test=endpoint,
                  tuning_seconds=math.fsum(record["cost"]["seconds"] for record in candidates),
                  extra_search_seconds=math.fsum(record["cost"]["seconds"] for record in candidates
                                                 if record["lr"] != summary["lr"]),
                  preprocessing=preprocessing, backend=hardware, command=command,
                  wall_seconds=time.perf_counter() - start)
    runner.emit(log, result)
    write_json(finished, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=runner.DATASETS)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--seed", choices=runner.SEEDS, type=int)
    parser.add_argument("--device", type=torch.device)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--threads", default=1, type=int)
    parser.add_argument("--print-config", action="store_true")
    args = parser.parse_args(argv)
    args.model = NAME
    args.graph_source = None
    if args.dataset is not None:
        args.dataset = runner.DATASETS[args.dataset]
    if args.print_config:
        if args.dataset is None:
            if args.config is not None:
                parser.error("--config requires --dataset")
            config = {name: config_for(name) for name in ("movielens", "kuairand")}
        else:
            config = config_for(args.dataset, args.config)
        print(json.dumps(config, indent=2, allow_nan=False))
        return
    for name in ("dataset", "data", "seed", "device", "output"):
        if getattr(args, name) is None:
            parser.error(f"--{name} is required for a run")
    if not args.data.is_absolute():
        parser.error("--data requires an absolute path")
    if args.device.type not in {"cpu", "cuda"} or args.threads < 1:
        parser.error("Use a CPU or CUDA device and at least one thread")
    config = config_for(args.dataset, args.config)
    directory = args.output.resolve() / NAME / args.dataset
    directory.mkdir(parents=True, exist_ok=True)
    cache_dir = (args.cache_dir or Path(tempfile.gettempdir()) /
                 f"published_models_20261215_{Path.home().name}").resolve()
    cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with file_lock(directory / f".seed_{args.seed}.lock"):
        return run_seed(args, config, directory, cache_dir)


if __name__ == "__main__":
    main()

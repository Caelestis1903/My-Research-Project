"""Scan, replay and export the fixed EXP093 Validation domain-stop supplement."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

from .history import GROUPS, SEEDS, NotFrozen, prepare_identity, read_group, require
from .replay import PrefixMismatch, replay_domain
from .tables import domain_directory, export_tables, read_attempts
from ..published_models_20261215.data import read_json, write_json
from ..published_models_20261215.runner import emit

ENV = Path("/home_new/xzf/envs/ple_domain_stop_20261218/phase0-3-env")


def coverage_path(output, group):
    return output / "coverage" / Path(*group) / "COVERAGE.json"


def coverage_record(group, receipt):
    return dict(source_sha256=receipt["sha256"], freeze_sha256=group["freeze_sha256"],
                validation_events_sha256=group["validation_events_sha256"],
                population_sha256=group["population_sha256"], population_file_sha256=group["population_file_sha256"],
                source_file_sha256=group["source_file_sha256"], original_directory=group["original_directory"],
                config=group["context"]["config"], hardware=group["hardware"], records=group["records"])


def scan(args, preparation, receipt):
    records = []
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "SOURCE.json", receipt)
    for key in GROUPS:
        dataset, arm, model = key
        try:
            group = read_group(args, key, preparation)
        except NotFrozen as error:
            records.extend(dict(dataset=dataset, arm=arm, model=model, seed=seed,
                                physical_domain=d, status="pending_freeze", reason=str(error))
                           for seed in SEEDS for d in range(3))
            continue
        path = coverage_path(args.output, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, coverage_record(group, receipt))
        records.extend(group["records"])
    tasks = [r for r in records if r["status"] == "censored"]
    require(len(records) == 120 and len({tuple(r[k] for k in ("dataset", "arm", "model", "seed", "physical_domain"))
                                        for r in records}) == 120, "Fixed matrix must contain 120 distinct domain keys")
    summary = dict(source_sha256=receipt["sha256"], records=records, tasks=tasks,
                   counts={state: sum(r["status"] == state for r in records) for state in
                           ("covered", "censored", "unavailable", "pending_freeze")},
                   saved_training_epochs=sum(r.get("saved_training_epochs", 0) for r in records),
                   max_replay_seconds_estimate=sum(r["max_replay_seconds_estimate"] for r in tasks))
    write_json(args.output / "SCAN.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("records", "tasks")}), flush=True)


def replay(args, preparation, receipt):
    group_key = (args.dataset, args.arm, args.model)
    group = read_group(args, group_key, preparation)
    coverage = read_json(coverage_path(args.output, group_key))
    require(coverage == coverage_record(group, receipt), "Re-scan this frozen group before replay")
    record = next(r for r in group["records"] if r["seed"] == args.seed and r["physical_domain"] == args.domain)
    require(record["status"] == "censored", "Only a right-censored route is a replay target")
    attempts = read_attempts(args.output, record)
    require(all(result["status"] != "complete" for _, result in attempts), "This domain already has an effective replay")
    require(not attempts or args.retry, "Use --retry after examining the preceding failed or interrupted attempt")
    directory = domain_directory(args.output, record) / f"attempt_{len(attempts) + 1:03d}"
    directory.mkdir(parents=True, exist_ok=False)
    log = directory / "events.jsonl"
    result = dict(record=record, source=receipt, config=group["context"]["config"],
                  original_validation_events_sha256=group["validation_events_sha256"],
                  previous_attempts=[dict(path=str(path), status=prior["status"], reason=prior.get("reason"))
                                     for path, prior in attempts], initial_verified=False, prefix_verified_epochs=0,
                  curve=[], status="running", argv=sys.argv)
    start = time.perf_counter()
    try:
        replay_domain(group, record, args.device, args.threads, log, result)
        result["status"] = "complete"
    except BaseException as error:
        result.update(status="failed", reason=str(error), error_type=type(error).__name__)
        if isinstance(error, PrefixMismatch):
            result["first_mismatch"] = error.detail
        emit(log, dict(event="failed", reason=str(error), error_type=type(error).__name__,
                       prefix_verified_epochs=result["prefix_verified_epochs"],
                       first_mismatch=result.get("first_mismatch")))
        raise
    finally:
        result["elapsed_seconds"] = time.perf_counter() - start
        write_json(directory / "RESULT.json", result)


def export(args, preparation, receipt):
    groups = {}
    for key in GROUPS:
        try:
            group = read_group(args, key, preparation)
        except NotFrozen:
            continue
        require(read_json(coverage_path(args.output, key)) == coverage_record(group, receipt),
                "Re-scan the newly frozen group before export")
        groups[key] = group
    result = export_tables(args, groups, receipt)
    write_json(args.analysis / "SUMMARY.json", dict(result, source=receipt))
    print(json.dumps(result), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("scan", "replay", "export"):
        sub = commands.add_parser(command)
        for name in ("cache-dir", "population-approval", "original-raw", "output"):
            sub.add_argument(f"--{name}", type=Path, required=True)
        if command == "replay":
            sub.add_argument("--dataset", choices=("movielens", "kuairand"), required=True)
            sub.add_argument("--arm", choices=("A", "E", "S"), required=True)
            sub.add_argument("--model", choices=("PLE", "MMoE"), required=True)
            sub.add_argument("--seed", choices=SEEDS, type=int, required=True)
            sub.add_argument("--domain", choices=range(3), type=int, required=True)
            sub.add_argument("--device", type=torch.device, required=True)
            sub.add_argument("--threads", type=int, default=1)
            sub.add_argument("--retry", action="store_true")
        if command == "export":
            sub.add_argument("--analysis", type=Path, required=True)
    args = parser.parse_args(argv)
    names = ("cache_dir", "population_approval", "original_raw", "output") + (("analysis",) if args.command == "export" else ())
    if any(not getattr(args, name).is_absolute() for name in names):
        parser.error("All paths must be absolute")
    for name in names:
        setattr(args, name, getattr(args, name).resolve())
    if any(args.output.is_relative_to(path) or path.is_relative_to(args.output)
           for path in (args.original_raw, args.cache_dir, args.population_approval)):
        parser.error("Supplement output must be independent of original raw records, cache and approval")
    if args.command == "export" and any(args.analysis.is_relative_to(path) or path.is_relative_to(args.analysis)
                                       for path in (args.original_raw, args.cache_dir, args.population_approval, args.output)):
        parser.error("Analysis output must be independent of the raw inputs and supplement raw directory")
    if args.command == "replay":
        if (args.dataset, args.arm, args.model) not in GROUPS or args.device.type != "cuda" or args.device.index is None or args.threads < 1:
            parser.error("Replay requires a fixed group, explicit CUDA index and positive thread count")
        if Path(sys.prefix).resolve() != ENV.resolve():
            parser.error(f"Replay requires the dedicated Conda clone {ENV}")
    return args


def main(argv=None):
    args = parse_args(argv)
    preparation, receipt = prepare_identity(args)
    {"scan": scan, "replay": replay, "export": export}[args.command](args, preparation, receipt)


if __name__ == "__main__":
    main()

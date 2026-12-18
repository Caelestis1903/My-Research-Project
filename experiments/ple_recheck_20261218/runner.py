"""PLE paper-LR recheck using EXP091 training and EXP088 evaluation."""
import argparse
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import statistics
import sys

import torch

from ..published_models_20261217 import PLE
from ..published_models_20261217 import runner as core

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEEDS = core.SEEDS
PAPER_LR = {"movielens": 0.01, "kuairand": 0.003}
CONTROL = {"movielens": 3, "kuairand": 4}
HISTORICAL_COMMIT = "912c88a9f94437d816093df8d75fd6384565014b"
HISTORICAL_SOURCE_SHA = "c1d2f2f06aa842f3f3e6835dfeb5ea03dba6d2bdb93affdd7e05749ce57ec902"
HISTORICAL_FREEZE_SHA = {
    "movielens": "ebcf8b2f27bdd2acd7b6d9949a8b54df5698e7b08b9f95af232a40dae69dcd14",
    "kuairand": "d1ed863854527cb1f1663c27331c86cfb5ca0a4ea18004de73afd9c1ef77b29d",
}
HISTORICAL = ROOT / "research_report/published_models_20261217/raw/PLE"
CHOICE_ORDER = ["C1", "C2", "C3", "C4", "R1", "R2"]


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def historical_receipt(dataset):
    """Read the pinned Validation-only selection artifacts."""
    directory = HISTORICAL / dataset
    freeze_path = directory / "CONFIGURATION_FROZEN.json"
    source_path = directory / "SOURCE.json"
    check(core.sha(freeze_path) == HISTORICAL_FREEZE_SHA[dataset]
          and core.sha(source_path) == HISTORICAL_SOURCE_SHA,
          "EXP091 frozen receipts differ from the approved history")
    frozen = core.read_json(freeze_path)
    source = core.read_json(source_path)
    check(source == frozen["source"] and source["repository_commit"] == HISTORICAL_COMMIT
          and source["sha256"] == core.exp068.digest({k: v for k, v in source.items() if k != "sha256"}),
          "EXP091 source receipt is inconsistent")
    current_source = core.source_receipt("PLE", core.HERE / "PLE/config.json")
    check(source["files"] == current_source["files"]
          and source["explicit_config"]["sha256"] == current_source["explicit_config"]["sha256"],
          "EXP091 historical source hashes do not match the reused code")
    expected = core.resolved_configs("PLE", PLE, core.HERE / "PLE/config.json")
    candidates = frozen["candidates"]
    check(frozen["model"] == "PLE" and frozen["dataset"] == dataset
          and frozen["protocol"] == core.PROTOCOL and frozen["routing"] == PLE.ROUTING
          and tuple(frozen["seeds"]) == SEEDS
          and [c["index"] for c in candidates] == [1, 2, 3, 4]
          and [c["config"] for c in candidates] == expected
          and not core.budget_review(candidates) and not frozen["budget_review_candidates"],
          "EXP091 historical matrix is inconsistent")
    for candidate in candidates:
        validate_candidate(candidate, frozen["population"]["fingerprint"])
    check(max(candidates, key=lambda c: c["score"])["index"]
          == frozen["winner"] == CONTROL[dataset], "EXP091 historical control differs")
    return dict(
        freeze_sha256=HISTORICAL_FREEZE_SHA[dataset], source_file_sha256=HISTORICAL_SOURCE_SHA,
        source_commit=HISTORICAL_COMMIT, source_sha256=source["sha256"],
        population={key: frozen["population"][key] for key in ("schema", "fingerprint")},
        candidates=[dict(candidate, id=f"C{candidate['index']}") for candidate in candidates],
        winner=f"C{frozen['winner']}", tuning_cost=frozen["tuning_cost"],
    )


def resolved_configs(dataset, path, history):
    config = core.read_json(path)
    control = history["candidates"][CONTROL[dataset] - 1]["config"]
    base = {key: value for key, value in control.items() if key != "lr"}
    candidates = [
        dict(id="R1", lr=PAPER_LR[dataset], batch_size=2048),
        dict(id="R2", lr=PAPER_LR[dataset], batch_size=40960),
    ]
    check(core.exp068.digest(config) == core.exp068.digest(dict(base=base, candidates=candidates)),
          "Configuration differs from the fixed PLE LR/batch matrix")
    return [dict(base, **{k: v for k, v in candidate.items() if k != "id"}) for candidate in candidates]


def source_receipt(config_path, history):
    record = core.source_receipt("PLE", core.HERE / "PLE/config.json")
    del record["sha256"]
    paths = [HERE / name for name in (
        "runner.py", "examples/train.py", "DESIGN.md", "config_movielens.json", "config_kuairand.json",
    )]
    record["files"].update({str(path.relative_to(ROOT)): core.sha(path) for path in paths})
    record["explicit_config"] = {"path": str(config_path.resolve()), "sha256": core.sha(config_path)}
    record["history"] = {
        "source_commit": HISTORICAL_COMMIT, "source_file_sha256": HISTORICAL_SOURCE_SHA,
        "freeze_sha256": HISTORICAL_FREEZE_SHA, "source_sha256": history["source_sha256"],
    }
    record["environment"] = dict(
        executable=sys.executable, prefix=sys.prefix, python=sys.version, torch=torch.__version__,
        cuda=torch.version.cuda, packages={name: version(name) for name in ("numpy", "pandas", "scikit-learn")},
    )
    return dict(record, sha256=core.exp068.digest(record))


def validate_candidate(candidate, fingerprint):
    """Recalculate each earliest peak and the five-seed mean at full precision."""
    config = candidate["config"]
    rows = fingerprint["train_domain_counts"]
    updates = [math.ceil(n / config["batch_size"]) for n in rows]
    check(core.candidate_score(candidate["seeds"]) == candidate["score"], "Candidate score differs")
    for run in candidate["seeds"]:
        selection = run["selection"]
        curve = run["final_macro_auc_curve"]
        epoch = selection["epoch"]
        check(len(curve) == run["last_epoch"] and all(math.isfinite(v) for v in curve)
              and curve.index(max(curve)) + 1 == epoch
              and selection["validation"]["macro_auc"] == max(curve)
              and run["last_validation"]["macro_auc"] == curve[-1]
              and selection["updates"] == [epoch * n for n in updates]
              and len(selection["state_sha256"]) == 3
              and [(m["route"], m["domain"], m["task"], m["route_seed"]) for m in run["members"]]
              == [(d, d, None, run["seed"] + 100_000 * d) for d in range(3)],
              "Candidate selection or routed identity differs")
        # Reproduce the stopping condition in core.fit from the recorded curve.
        best = 0
        stop = "epoch_limit"
        extended = False
        for index, value in enumerate(curve):
            if value > curve[best]:
                best = index
            e = index + 1
            if e >= config["min_epochs"] and index - best >= config["patience"]:
                stop = "patience"
                break
            if e == config["max_epochs"]:
                extended = best == index
                if not extended:
                    break
            if e == core.EXTENDED_EPOCHS:
                break
        if extended and stop == "epoch_limit":
            stop = "extended_epoch_limit"
        check(e == len(curve) and run["stop_reason"] == stop and run["extended"] == extended
              and (stop == "patience" or e == (core.EXTENDED_EPOCHS if extended else config["max_epochs"])),
              "Candidate budget differs from the approved stopping rule")
        for scores in (selection["validation"], run["last_validation"]):
            validate_scores(scores, fingerprint["split_rows"]["validation"])


def validate_scores(scores, rows):
    check(all(math.isfinite(scores[key]) for key in core.METRICS)
          and scores["macro_auc"] == math.fsum(scores[f"{c}_auc"] for c in core.CELLS) / 6
          and scores["macro_logloss"] == float(core.np.mean([scores[f"{c}_logloss"] for c in core.CELLS]))
          and sum(scores[f"{c}_count"] for c in core.CELLS) == 2 * rows,
          "Evaluation differs from the full-population six-cell protocol")


def choose(history, candidates):
    check([c["id"] for c in candidates] == CHOICE_ORDER[4:], "Incomplete paper-LR matrix")
    all_candidates = history["candidates"] + candidates
    check([c["id"] for c in all_candidates] == CHOICE_ORDER, "Incomplete unified matrix")
    return (max(candidates, key=lambda c: c["score"])["id"],
            max(all_candidates, key=lambda c: c["score"])["id"])


def audit_training(log, candidates, fingerprint):
    """Check the actual Adam groups and batch consumption logged by core.fit."""
    events = {}
    with log.open() as handle:
        for line in handle:
            event = json.loads(line)
            if event["event"] in ("fit_start", "epoch", "fit_complete"):
                events.setdefault((event["candidate"], event["seed"]), []).append(event)
    check(set(events) == {(c["index"], seed) for c in candidates for seed in SEEDS},
          "Training log does not cover the complete matrix")
    rows = fingerprint["train_domain_counts"]
    val_rows = fingerprint["split_rows"]["validation"]
    for candidate in candidates:
        config = candidate["config"]
        updates = [math.ceil(n / config["batch_size"]) for n in rows]
        for run in candidate["seeds"]:
            start, *epochs, complete = events[candidate["index"], run["seed"]]
            check(start["event"] == "fit_start" and start["config"] == config
                  and start["members"] == run["members"] and complete["event"] == "fit_complete"
                  and all(complete[k] == v for k, v in run.items()),
                  "Training receipt differs from trajectory summary")
            expected_optimizers = [[dict(
                lr=config["lr"], betas=config["adam_betas"], eps=config["adam_eps"],
                weight_decay=config["adam_weight_decay"], parameters=m["trainable_parameters"],
            )] for m in run["members"]]
            check(start["optimizers"] == expected_optimizers, "Actual optimizer settings differ")
            check([event["epoch"] for event in epochs] == list(range(1, run["last_epoch"] + 1))
                  and [event["validation"]["macro_auc"] for event in epochs] == run["final_macro_auc_curve"]
                  and epochs[run["selection"]["epoch"] - 1]["validation"] == run["selection"]["validation"]
                  and epochs[-1]["validation"] == run["last_validation"],
                  "Epoch log differs from the selected Validation curve")
            for event in epochs:
                check(event["stage"] == "final" and len(event["training"]) == 3,
                      "Incomplete synchronized epoch")
                validate_scores(event["validation"], val_rows)
                check(sum(m["rows"] for m in event["validation_cost"]["members"]) == val_rows,
                      "Validation member coverage differs")
                for d, member in enumerate(event["training"]):
                    check(member["route"] == d and member["rows"] == rows[d]
                          and member["labels"] == 2 * rows[d] and member["updates"] == updates[d]
                          and member["cumulative_updates"] == updates[d] * event["epoch"]
                          and member["domain_rows"] == [rows[d] if i == d else 0 for i in range(3)]
                          and set(member["objective"]) == {"loss", "task0_bce", "task1_bce", "task0_weight", "task1_weight"}
                          and math.isclose(member["objective"]["task0_weight"], .5, rel_tol=1e-6)
                          and math.isclose(member["objective"]["task1_weight"], .5, rel_tol=1e-6),
                          "Actual epoch update counts, routing or task objectives differ")


def verify_group(args, population, directory, frozen, freeze_sha256, weights, log):
    freeze_path = directory / "CONFIGURATION_FROZEN.json"
    check(core.sha(freeze_path) == freeze_sha256 and core.read_json(freeze_path) == frozen
          and frozen["model"] == args.model == "PLE" and frozen["dataset"] == args.dataset
          and tuple(frozen["seeds"]) == tuple(args.seeds) == SEEDS
          and frozen["routing"] == PLE.ROUTING and frozen["protocol"] == core.PROTOCOL,
          "Test gate rejected the frozen group")
    history = historical_receipt(args.dataset)
    source = source_receipt(args.config, history)
    check(source == frozen["source"] == core.read_json(directory / "SOURCE.json")
          and history == frozen["history"], "Test gate rejected the source or historical identity")
    identity = core.population_identity(args, population, directory)
    check(identity == frozen["population"]
          and all(identity[k] == history["population"][k] for k in ("schema", "fingerprint")),
          "Test gate rejected the population identity")
    configs = resolved_configs(args.dataset, args.config, history)
    candidates = frozen["candidates"]
    check([c["config"] for c in candidates] == configs and [c["index"] for c in candidates] == [1, 2],
          "Test gate rejected the candidate matrix")
    for candidate in candidates:
        validate_candidate(candidate, identity["fingerprint"])
        # Model geometry must match the historical K=2 control on every route.
        check(all(run["members"] == old["members"] for run, old in zip(
            candidate["seeds"], history["candidates"][CONTROL[args.dataset] - 1]["seeds"], strict=True)),
            "Test gate rejected the PLE member geometry")
    audit_training(log, candidates, identity["fingerprint"])
    check(not core.budget_review(candidates) and not frozen["budget_review_candidates"],
          "Test gate rejected the budget")
    paper, unified = choose(history, candidates)
    check(frozen["choice_order"] == CHOICE_ORDER and paper == frozen["paper_lr_winner"]
          and unified == frozen["unified_winner"] and len(weights) == len(SEEDS),
          "Test gate rejected the frozen choices")
    winner = next(c for c in candidates if c["id"] == paper)
    for run, states in zip(winner["seeds"], weights, strict=True):
        check(len(states) == 3
              and [core.state_geometry(state) for state in states] == [m["geometry"] for m in run["members"]]
              and core.state_digests(states) == run["selection"]["state_sha256"],
              "Test gate rejected the selected RAM state")
    return winner


def final_evaluate(args, population, train, directory, frozen, freeze_sha256, weights, log):
    if frozen["budget_review_candidates"] or not args.authorize_test:
        status = "BUDGET_REVIEW" if frozen["budget_review_candidates"] else "VALIDATION_ONLY"
        result = dict(status=status, configuration_sha256=freeze_sha256,
                      budget_review_candidates=frozen["budget_review_candidates"])
        core.write_json(directory / "VALIDATION_ONLY.json", result)
        core.emit(log, dict(event="validation_only", **result))
        return result

    winner = verify_group(args, population, directory, frozen, freeze_sha256, weights, log)
    identity = frozen["population"]["fingerprint"]
    receipt_path = directory / "TEST_AUTHORIZED.json"
    check(not receipt_path.exists() and not any((directory / f"seed_{s}.json").exists() for s in SEEDS),
          "Test receipt or endpoints already exist")
    receipt = dict(
        model="PLE", dataset=args.dataset, protocol=core.PROTOCOL, seeds=list(SEEDS),
        configuration_sha256=freeze_sha256, source_sha256=frozen["source"]["sha256"],
        winner=winner["id"], config=winner["config"], unified_winner=frozen["unified_winner"],
        test_split_row_fingerprint=identity["split_row_fingerprints"]["test"],
        test_split_row_id_hash=identity["split_row_id_hashes"]["test"],
        selections=[dict(seed=run["seed"], **run["selection"]) for run in winner["seeds"]],
    )
    endpoints = []
    test = None
    for run, states in zip(winner["seeds"], weights, strict=True):
        core.memory(args.device, reset=True)
        clock = core.Clock(args.device)
        members = core.restore_members(PLE, winner["config"], population, train, run, states, args.device)
        restoration = dict(clock.finish(), **core.memory(args.device))
        if test is None:
            core.write_json(receipt_path, receipt)
            receipt_sha256 = core.sha(receipt_path)
            core.emit(log, dict(event="test_authorized", **receipt))
            clock = core.Clock(args.device)
            core.memory(args.device, reset=True)
            test = core.Packed(population.features, population._arrays("test"))
            preprocessing = dict(clock.finish(), **core.memory(args.device))
            core.emit(log, dict(event="test_preprocessed", cost=preprocessing))
        scores, evaluation = core.score_split(members, test, winner["config"], args.device)
        validate_scores(scores, identity["split_rows"]["test"])
        endpoint = dict(
            role="test", model="PLE", dataset=args.dataset, seed=run["seed"], candidate=winner["id"],
            config=winner["config"], selection=run["selection"], source_sha256=frozen["source"]["sha256"],
            test_receipt_sha256=receipt_sha256, metrics=scores,
            cost={"restoration": restoration, "evaluation": evaluation},
        )
        core.write_json(directory / f"seed_{run['seed']}.json", endpoint)
        core.emit(log, dict(event="test_endpoint", **endpoint))
        endpoints.append(endpoint)
        del members
    aggregate = {}
    for metric in core.METRICS:
        values = [endpoint["metrics"][metric] for endpoint in endpoints]
        aggregate[metric] = dict(mean=math.fsum(values) / len(SEEDS), sample_sd=statistics.stdev(values))
    result = dict(status="COMPLETE", model="PLE", dataset=args.dataset, seeds=list(SEEDS),
                  paper_lr_winner=winner["id"], unified_winner=frozen["unified_winner"],
                  config=winner["config"], configuration_sha256=freeze_sha256,
                  source_sha256=frozen["source"]["sha256"], test_receipt_sha256=receipt_sha256,
                  test_preprocessing=preprocessing, endpoints=endpoints, aggregate=aggregate,
                  cost={stage: core.total_cost([endpoint["cost"][stage] for endpoint in endpoints])
                        for stage in ("restoration", "evaluation")})
    core.write_json(directory / "TEST_SUMMARY.json", result)
    core.emit(log, dict(event="test_complete", candidate=winner["id"], aggregate=aggregate))
    return result


def run_group(args, command):
    directory = args.output / "PLE" / args.dataset
    directory.mkdir(parents=True, exist_ok=False)
    log = directory / "events.jsonl"
    try:
        history = historical_receipt(args.dataset)
        configs = resolved_configs(args.dataset, args.config, history)
        source = source_receipt(args.config, history)
        core.write_json(directory / "SOURCE.json", source)
        hardware = core.backend(args.device, args.threads)
        hardware["pid"] = os.getpid()
        hardware["gpu_uuid"] = str(torch.cuda.get_device_properties(args.device).uuid)
        torch.set_default_dtype(torch.float32)
        core.emit(log, dict(event="start", model="PLE", dataset=args.dataset, seeds=list(SEEDS),
                            argv=command, cwd=str(Path.cwd()), hardware=hardware, protocol=core.PROTOCOL,
                            routing=PLE.ROUTING, candidates=configs, candidate_ids=CHOICE_ORDER[4:],
                            source_sha256=source["sha256"],
                            authorize_test=args.authorize_test))
        args.cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        raw_before = core.raw_identity(args.data)
        core.memory(args.device, reset=True)
        clock = core.Clock(args.device)
        population = core.Population(args.dataset, args.data, args.cache_dir)
        arrays = population.fit_arrays()
        train, validation = (core.Packed(population.features, arrays[split]) for split in ("train", "validation"))
        del arrays
        core.write_json(directory / "POPULATION.json", population.manifest)
        identity = core.population_identity(args, population, directory)
        check(raw_before == identity["raw_identity"]
              and all(identity[k] == history["population"][k] for k in ("schema", "fingerprint")),
              "Population differs from EXP091 or changed during preparation")
        core.emit(log, dict(event="population", identity=identity,
                            cost=dict(population.cost, preparation=clock.finish(), **core.memory(args.device))))

        with torch.autocast(device_type=args.device.type, enabled=False):
            candidates, retained, weights = core.run_candidates(
                PLE, configs, population, train, validation, args.device, log
            )
            del validation
            for candidate in candidates:
                candidate["id"] = f"R{candidate['index']}"
                validate_candidate(candidate, identity["fingerprint"])
            audit_training(log, candidates, identity["fingerprint"])
            paper, unified = choose(history, candidates)
            check(retained["id"] == paper, "Retained states differ from the paper-LR winner")
            frozen = dict(
                model="PLE", dataset=args.dataset, routing=PLE.ROUTING, seeds=list(SEEDS),
                protocol=core.PROTOCOL, source=source, population=identity, history=history,
                candidates=candidates, choice_order=CHOICE_ORDER, paper_lr_winner=paper,
                unified_winner=unified, budget_review_candidates=core.budget_review(candidates),
                tuning_cost={stage: core.total_cost([
                    run["cost"][stage] for candidate in candidates for run in candidate["seeds"]
                ]) for stage in ("setup", "search", "search_validation", "final", "final_validation")},
            )
            freeze_path = directory / "CONFIGURATION_FROZEN.json"
            core.write_json(freeze_path, frozen)
            freeze_sha256 = core.sha(freeze_path)
            core.emit(log, dict(event="configuration_frozen", paper_lr_winner=paper, unified_winner=unified,
                                configuration_sha256=freeze_sha256,
                                budget_review_candidates=frozen["budget_review_candidates"]))
            return final_evaluate(args, population, train, directory, frozen, freeze_sha256, weights, log)
    except BaseException as error:
        failure = dict(status="FAILED", error_type=type(error).__name__, error=str(error),
                       test_authorized=(directory / "TEST_AUTHORIZED.json").is_file(),
                       completed_test_seeds=[s for s in SEEDS if (directory / f"seed_{s}.json").is_file()])
        core.write_json(directory / "FAILED.json", failure)
        core.emit(log, dict(event="failed", **failure))
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("PLE",), required=True)
    parser.add_argument("--dataset", choices=tuple(PAPER_LR), required=True)
    for name in ("data", "config", "output", "cache-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs=5, required=True)
    parser.add_argument("--device", type=torch.device, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--authorize-test", action="store_true")
    args = parser.parse_args(argv)
    if not all(path.is_absolute() for path in (args.data, args.config, args.output, args.cache_dir)):
        parser.error("Data, config, output and cache-dir require absolute paths")
    if tuple(args.seeds) != SEEDS:
        parser.error("Seeds must be 2022 2023 2024 2025 2026 in that order")
    if args.device.type != "cuda" or args.device.index is None or args.threads < 1:
        parser.error("Specify a CUDA device index and at least one CPU thread")
    return args


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available() or args.device.index >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {args.device} is unavailable")
    command = [sys.executable, *sys.argv] if argv is None else [sys.executable, *argv]
    return run_group(args, command)

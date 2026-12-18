"""EXP093 fixed PLE/MMoE data-protocol diagnostic and live endpoint readout."""
import argparse
import importlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn

from ..published_models_20261215.data import Batch, Packed, exp068, read_json, write_json
from ..published_models_20261215.runner import Clock, Member, backend, batches, emit, logits, sha
from ..published_models_20261217.runner import (
    member_identity, memory, optimizer_settings, state_digests, total_cost, train_epoch,
)
from ..published_models_20261217.layers import FieldEncoder, linear, relu_mlp
from ..published_models_20261217.PLE.model import PLE, ExtractionLayer
from ..published_models_20261217.MMoE.model import MMoE

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MATRIX = read_json(HERE / "matrix.json")
SEEDS = tuple(MATRIX["seeds"])
CELLS = tuple(f"d{d}t{t}" for d in range(3) for t in range(2))
METRICS = tuple(f"{cell}_{name}" for cell in (*CELLS, "macro") for name in ("auc", "logloss"))
PROTOCOL = "EXP093_DIAGNOSTIC"
HISTORICAL_TOLERANCE = 1e-5


def archive_directory(dataset, model):
    archive = MATRIX["recipes"][dataset][model]["archive"]
    return ROOT / "research_report" / archive / "raw" / model / dataset


def archive_candidate(dataset, model):
    directory = archive_directory(dataset, model)
    frozen = read_json(directory / "CONFIGURATION_FROZEN.json")
    index = MATRIX["recipes"][dataset][model]["candidate"]
    candidate = next(record for record in frozen["candidates"] if record["index"] == index)
    return frozen, candidate


def config_for(dataset, arm, model):
    _, candidate = archive_candidate(dataset, model)
    config = dict(candidate["config"])
    if arm == "S":
        recipe = MATRIX["source_recipe"]
        config.update(lr=recipe["lr"][dataset], batch_size=recipe["batch_size"],
                      adam_weight_decay=recipe["adam_weight_decay"],
                      embedding_std=recipe["embedding_std"], scalar_dense=recipe["scalar_dense"])
    return config


def source_receipt(config_path):
    if read_json(config_path) != MATRIX:
        raise ValueError("Configuration must match the fixed EXP093 matrix")
    # All historical training and evaluation dependencies are covered by their existing
    # source receipts. Compare their contents against the archived file hashes.
    historical_files = {}
    archive_files = set()
    for dataset in MATRIX["arms"]:
        for model in MATRIX["models"]:
            frozen, _ = archive_candidate(dataset, model)
            for name, expected in frozen["source"]["files"].items():
                if name in historical_files and historical_files[name] != expected:
                    raise RuntimeError(f"Conflicting historical dependency receipts for {name}")
                historical_files[name] = expected
            directory = archive_directory(dataset, model)
            archive_files.update(directory / name for name in ("CONFIGURATION_FROZEN.json", "events.jsonl"))
    for name, expected in historical_files.items():
        if sha(ROOT / name) != expected:
            raise RuntimeError(f"Historical dependency differs from its receipt: {name}")
    new_files = {path for path in HERE.rglob("*") if path.is_file()
                 and path.suffix in {".py", ".json"}}
    new_files.add(HERE / "DESIGN.md")
    files = dict(historical_files, **{
        str(path.relative_to(ROOT)): sha(path) for path in sorted(new_files | archive_files)
    })
    record = dict(repository_commit=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        files=files, explicit_config={"path": str(config_path), "sha256": sha(config_path)})
    return dict(record, sha256=exp068.digest(record))


def raw_data_identity(args):
    result = {}
    for name in ("ml_data", "p3_data", "author_data"):
        path = getattr(args, name)
        info = path.stat()
        result[name] = dict(path=str(path), stat=[info.st_dev, info.st_ino, info.st_size,
                                                 info.st_mtime_ns, info.st_ctime_ns])
    return result


def prepare(args):
    from .population import prepare_all
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    inputs = raw_data_identity(args)
    source = source_receipt(args.config)
    prepare_all(args.cache_dir, args.ml_data, args.p3_data, args.author_data)
    if inputs != raw_data_identity(args):
        raise RuntimeError("Raw data identity changed during population preparation")
    receipt = dict(inputs=inputs, source=source, audit_sha256=sha(args.cache_dir / "AUDIT.json"))
    write_json(args.cache_dir / "PREPARATION.json", receipt)
    print(json.dumps({"event": "prepared", "audit_sha256": receipt["audit_sha256"]}), flush=True)


def verify_population_approval(args, source):
    preparation = read_json(args.cache_dir / "PREPARATION.json")
    audit_sha256 = sha(args.cache_dir / "AUDIT.json")
    if (preparation != dict(inputs=raw_data_identity(args), source=source, audit_sha256=audit_sha256)
            or read_json(args.population_approval).get("audit_sha256") != audit_sha256):
        raise RuntimeError("Population audit and preparation must match the approved source and data")
    return preparation


class PhysicalPacked(Packed):
    """Historical batching with distinct model-field and physical-domain tensors."""

    def __init__(self, schema, arrays, domain):
        super().__init__(schema, arrays)
        self.domain = torch.full((len(self.y),), domain, dtype=torch.int64)

    def batch(self, positions, device, task=None, labels=True):
        batch = super().batch(positions, device, task, labels)
        return Batch(batch.x, batch.y, self.domain[positions].to(device), batch.rows)


def packed_split(population, role, *, authorized=False):
    arrays = population.arrays(role, authorized=authorized)
    return [PhysicalPacked(schema, values, d) for d, (schema, values) in
            enumerate(zip(population.features, arrays, strict=True))]


class SourcePLE(PLE):
    """PLE with the fixed public source encoder initialization and dense representation."""

    def __init__(self, schema, config):
        nn.Module.__init__(self)
        self.encoder = FieldEncoder(schema, config["embedding_dim"], scalar_dense=config["scalar_dense"],
                                    embedding_std=config["embedding_std"])
        first_width, final_width = config["expert_hidden"]
        experts_per_group = config["experts_per_group"]
        self.first_layer = ExtractionLayer(
            self.encoder.output_dim, first_width, experts_per_group, propagate_shared=True,
        )
        self.final_layer = ExtractionLayer(
            first_width, final_width, experts_per_group, propagate_shared=False,
        )
        self.towers = nn.ModuleList(
            relu_mlp(final_width, config["tower_hidden"], 1) for _ in range(2)
        )
        self.task_loss_weights = tuple(config["task_loss_weights"])
        self.task_loss_decay = tuple(config["task_loss_decay"])


class SourceMMoE(MMoE):
    """MMoE with the same source encoder settings."""

    def __init__(self, schema, config):
        nn.Module.__init__(self)
        self.encoder = FieldEncoder(schema, config["embedding_dim"], scalar_dense=config["scalar_dense"],
                                    embedding_std=config["embedding_std"])
        expert_width = config["expert_hidden"]
        num_experts = config["num_experts"]
        self.experts = nn.ModuleList(
            relu_mlp(self.encoder.output_dim, [expert_width]) for _ in range(num_experts)
        )
        self.gates = nn.ModuleList(
            linear(self.encoder.output_dim, num_experts, bias=False) for _ in range(2)
        )
        self.towers = nn.ModuleList(
            relu_mlp(expert_width, config["tower_hidden"], 1) for _ in range(2)
        )


def build_members(dataset, arm, model_name, config, features, train, seed, device, *, optimize=True):
    module = importlib.import_module(f"..published_models_20261217.{model_name}", __package__)
    members = []
    for d, (schema, split) in enumerate(zip(features, train, strict=True)):
        route_seed = seed + 100_000 * d
        random.seed(route_seed)
        np.random.seed(route_seed)
        torch.random.default_generator.manual_seed(route_seed)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(route_seed)
        local = dict(config, seed=seed, route_id=d, route_seed=route_seed, dataset=dataset)
        if arm == "S":
            constructor = SourcePLE if model_name == "PLE" else SourceMMoE
            model = constructor(schema, local)
        else:
            model = module.build_model(schema, num_domains=1, num_tasks=2, config=local,
                                       train_data=split.batch(slice(None), torch.device("cpu")))
        model = model.to(device=device, dtype=torch.float32)
        optimizer = None
        if optimize:
            optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"],
                                         betas=tuple(config["adam_betas"]), eps=config["adam_eps"],
                                         weight_decay=config["adam_weight_decay"])
        members.append(Member(d, d, None, route_seed, model, optimizer,
                              torch.Generator(device="cpu").manual_seed(route_seed),
                              exp068.rng_state(device)))
    return members


@torch.no_grad()
def score_split(members, splits, config, device):
    """Exactly one sigmoid per evaluated label, with the historical metric implementation."""
    clock = Clock(device)
    memory(device, reset=True)
    predictions, costs = [], []
    for member, split in zip(members, splits, strict=True):
        member_clock = Clock(device)
        member.model.eval()
        positions = member.positions(split)
        prediction = torch.empty(tuple(split.y.shape), device=device)
        offset = forwards = 0
        for batch in batches(member, split, positions, config["batch_size"], device, labels=False):
            probabilities = logits(member.model(batch)).float().sigmoid()
            expected = (len(batch.rows), 2)
            if probabilities.shape != expected:
                raise RuntimeError(f"Expected {expected} probabilities, got {probabilities.shape}")
            prediction[offset:offset + len(batch.rows)] = probabilities
            offset += len(batch.rows)
            forwards += 1
        if offset != len(split.y):
            raise RuntimeError("Evaluation must score every routed row exactly once")
        values = prediction.cpu().numpy()
        if not np.isfinite(values).all():
            raise RuntimeError("Nonfinite evaluation predictions")
        predictions.append(values)
        costs.append(dict(route=member.route, rows=offset, forwards=forwards, **member_clock.finish()))
    start = time.perf_counter()
    scores = exp068.metrics(np.concatenate([split.y.numpy() for split in splits]),
                            np.concatenate(predictions),
                            np.concatenate([split.domain.numpy() for split in splits]))
    aucs = [scores[f"{cell}_auc"] for cell in CELLS]
    if any(value is None or not math.isfinite(value) for value in aucs):
        raise RuntimeError("Validation requires all six defined AUC cells")
    scores["macro_auc"] = math.fsum(aucs) / 6
    for cell in CELLS:
        scores[f"{cell}_positive_rate"] = scores[f"{cell}_positive"] / scores[f"{cell}_count"]
    if any(value is None or not math.isfinite(value) for value in scores.values()):
        raise RuntimeError("Nonfinite or undefined evaluation metric")
    detail = dict(members=costs, metrics_seconds=time.perf_counter() - start,
                  **clock.finish(), **memory(device))
    return scores, predictions, detail


def stage_record(entry, predictions, validation, metadata):
    from .metrics import diagnostics
    return dict(epoch=entry["epoch"], metrics=entry["validation"],
                diagnostics=diagnostics([split.y.numpy() for split in validation], predictions, metadata),
                updates=[record["cumulative_updates"] for record in entry["training"]],
                training=entry["training"])


def fit(dataset, arm, model, config, features, train, validation, metadata, seed, device, log):
    context = dict(dataset=dataset, arm=arm, model=model, seed=seed)
    memory(device, reset=True)
    clock = Clock(device)
    members = build_members(dataset, arm, model, config, features, train, seed, device)
    identities = [member_identity(member) for member in members]
    initial_sha256 = state_digests([member.model.state_dict() for member in members])
    batch_order_identity = [
        dict(route=member.route, route_seed=member.seed, row_id_sha256=exp068.state_digest(split.rows),
             initial_generator_sha256=exp068.state_digest(member.generator.get_state()),
             algorithm="torch.randperm, natural tail", batch_size=config["batch_size"])
        for member, split in zip(members, train, strict=True)
    ]
    setup_cost = dict(clock.finish(), **memory(device))
    emit(log, dict(context, event="fit_start", config=config, members=identities,
                   initial_state_sha256=initial_sha256, batch_order_identity=batch_order_identity, cost=setup_cost,
                   optimizers=[optimizer_settings(member) for member in members]))

    curve = []
    stage_inputs = {}
    selection = None
    weights = None
    extended = False
    stop_reason = "epoch_limit"
    for epoch in range(1, MATRIX["extended_epochs"] + 1):
        clock = Clock(device)
        memory(device, reset=True)
        training = []
        for member, split in zip(members, train, strict=True):
            training.append(train_epoch(member, split, config, device, "final", epoch, None))
            if epoch == 1:
                emit(log, dict(context, event="pilot_memory", epoch=epoch,
                               route=member.route, **memory(device)))
        if sum(record["labels"] for record in training) != sum(split.y.numel() for split in train):
            raise RuntimeError("The joint epoch must consume both labels of every training row")
        training_cost = dict(clock.finish(), **memory(device))
        scores, predictions, validation_cost = score_split(members, validation, config, device)
        entry = dict(epoch=epoch, training=training, validation=scores, training_cost=training_cost,
                     validation_cost=validation_cost)
        curve.append(entry)
        emit(log, dict(context, event="epoch", stage="final", **entry))
        if epoch in (1, 10):
            stage_inputs[f"E{epoch}"] = (entry, predictions)
        if selection is None or scores["macro_auc"] > selection["validation"]["macro_auc"]:
            weights = tuple(exp068.cpu_copy(member.model.state_dict()) for member in members)
            selection = dict(epoch=epoch, validation=scores, state_sha256=state_digests(weights),
                             updates=[member.steps for member in members])
            stage_inputs["selected"] = (entry, predictions)
            emit(log, dict(context, event="validation_peak", **selection))
        if epoch >= config["min_epochs"] and epoch - selection["epoch"] >= config["patience"]:
            stop_reason = "patience"
            break
        if epoch == config["max_epochs"]:
            extended = selection["epoch"] == epoch
            if extended:
                emit(log, dict(context, event="extend_budget", epoch=epoch,
                               max_epochs=MATRIX["extended_epochs"]))
            else:
                break
    if extended and stop_reason == "epoch_limit":
        stop_reason = "extended_epoch_limit"
    stage_inputs["last"] = (entry, predictions)
    # Multiple stage names may refer to the same epoch; calculate diagnostics once.
    clock = Clock(device)
    by_epoch = {}
    stages = {}
    for name, (stage_entry, stage_predictions) in stage_inputs.items():
        stage_epoch = stage_entry["epoch"]
        if stage_epoch not in by_epoch:
            by_epoch[stage_epoch] = stage_record(stage_entry, stage_predictions, validation, metadata)
        stages[name] = by_epoch[stage_epoch]
    summary = dict(context, config=config, selection=selection, members=identities,
                   initial_state_sha256=initial_sha256, batch_order_identity=batch_order_identity,
                   last_epoch=epoch, last_validation=scores,
                   stop_reason=stop_reason, extended=extended, curve=curve, stages=stages,
                   final_macro_auc_curve=[entry["validation"]["macro_auc"] for entry in curve],
                   peak_end_gap=selection["validation"]["macro_auc"] - scores["macro_auc"],
                   epochs_since_peak=epoch - selection["epoch"],
                   cost=dict(setup=setup_cost, diagnostics=clock.finish(),
                             final=total_cost([entry["training_cost"] for entry in curve]),
                             final_validation=total_cost([entry["validation_cost"] for entry in curve])))
    emit(log, dict(context, event="fit_complete", selection=selection, last_epoch=epoch,
                   stop_reason=stop_reason, extended=extended, cost=summary["cost"]))
    return summary, weights


def historical_validation(dataset, model, runs):
    """Preserve same-candidate, same-seed Validation comparisons to archived G."""
    _, candidate = archive_candidate(dataset, model)
    archive = archive_directory(dataset, model)
    old_epochs = {}
    with (archive / "events.jsonl").open() as handle:
        for line in handle:
            event = json.loads(line)
            if (event["event"] == "epoch" and event.get("stage") == "final"
                    and event.get("candidate") == candidate["index"]):
                old_epochs[event["seed"], event["epoch"]] = event["validation"]
    comparisons = []
    for run, old in zip(runs, candidate["seeds"], strict=True):
        if run["seed"] != old["seed"]:
            raise RuntimeError("Archived Validation seed order differs from fixed run")
        differences = []
        for entry in run["curve"]:
            reference = old_epochs.get((run["seed"], entry["epoch"]))
            if reference is not None:
                differences.append(dict(epoch=entry["epoch"], delta={
                    key: entry["validation"][key] - reference[key] for key in METRICS
                }))
        selected_delta = {key: run["selection"]["validation"][key] - old["selection"]["validation"][key]
                          for key in METRICS}
        max_difference = max(abs(delta) for entry in differences for delta in entry["delta"].values())
        comparisons.append(dict(seed=run["seed"], archived_selection=old["selection"],
                                archived_last_epoch=old["last_epoch"], epoch_deltas=differences,
                                selected_delta=selected_delta, max_common_epoch_abs_delta=max_difference,
                                review_required=(max_difference > HISTORICAL_TOLERANCE
                                                 or run["selection"]["epoch"] != old["selection"]["epoch"]
                                                 or run["last_epoch"] != old["last_epoch"])))
    return dict(archive=str(archive), candidate=candidate["index"], tolerance=HISTORICAL_TOLERANCE,
                runs=comparisons, review_required=any(item["review_required"] for item in comparisons))


def eligible_test(dataset, arm):
    return MATRIX["test_arms"][dataset] == arm


def budget_review(runs):
    # Same EXP091 rule: two or more of the five seed optima reach the E75 cap.
    return [run["seed"] for run in runs if run["selection"]["epoch"] == MATRIX["extended_epochs"]]


def verify_group(args, population, directory, frozen, freeze_sha256, runs, retained_weights):
    """Validate the single live group's five selected RAM states and frozen identities."""
    from .population import Population
    freeze_path = directory / "CONFIGURATION_FROZEN.json"
    if (sha(freeze_path) != freeze_sha256 or read_json(freeze_path) != frozen
            or read_json(directory / "APPROVE_TEST.json").get("configuration_sha256") != freeze_sha256
            or not eligible_test(args.dataset, args.arm)
            or tuple(run["seed"] for run in runs) != SEEDS
            or len(retained_weights) != len(SEEDS) or len(budget_review(runs)) >= 2):
        raise RuntimeError("Test requires the eligible five-seed frozen group within budget")
    if (source_receipt(args.config) != frozen["source"]
            or read_json(directory / "SOURCE.json") != frozen["source"]
            or verify_population_approval(args, frozen["source"]) != frozen["preparation"]
            or Population(args.dataset, args.arm, args.cache_dir).manifest != frozen["population"]
            or population.manifest != frozen["population"]
            or read_json(directory / "POPULATION.json") != frozen["population"]):
        raise RuntimeError("Test source or population differs from the frozen group")
    for run, states, frozen_seed in zip(runs, retained_weights, frozen["selections"], strict=True):
        earliest = max(run["curve"], key=lambda entry: entry["validation"]["macro_auc"])
        seed_file = directory / f"seed_{run['seed']}.json"
        if (sha(seed_file) != frozen_seed["seed_file_sha256"]
                or earliest["epoch"] != run["selection"]["epoch"]
                or earliest["validation"] != run["selection"]["validation"]
                or len(states) != 3
                or state_digests(states) != run["selection"]["state_sha256"]
                or dict(seed=run["seed"], **run["selection"]) != frozen_seed["selection"]):
            raise RuntimeError("Selected RAM state or Validation trajectory differs from the frozen group")


def await_test_approval(directory, freeze_sha256, timeout):
    """Wait for the orchestrator's explicit group-local approval while states stay in RAM."""
    approval_path = directory / "APPROVE_TEST.json"
    deadline = time.monotonic() + timeout
    rejected = None
    while True:
        if approval_path.is_file():
            try:
                approved = read_json(approval_path).get("configuration_sha256")
            except json.JSONDecodeError:
                approved = None
            if approved == freeze_sha256:
                return True
            current = sha(approval_path)
            if rejected != current:
                emit(directory / "events.jsonl", dict(event="invalid_test_approval",
                                                      approval_sha256=current))
                rejected = current
        if time.monotonic() >= deadline:
            return False
        time.sleep(min(5.0, max(0.0, deadline - time.monotonic())))


def test_readout(args, population, train, directory, frozen, freeze_sha256, runs, retained_weights, log):
    verify_group(args, population, directory, frozen, freeze_sha256, runs, retained_weights)
    receipt = dict(protocol=PROTOCOL, role="diagnostic_test", dataset=args.dataset, arm=args.arm,
                   model=args.model, seeds=list(SEEDS), configuration_sha256=freeze_sha256,
                   source_sha256=frozen["source"]["sha256"], population_sha256=exp068.digest(frozen["population"]),
                   selections=frozen["selections"], approval_sha256=sha(directory / "APPROVE_TEST.json"))
    receipt_path = directory / "TEST_AUTHORIZED.json"
    write_json(receipt_path, receipt)
    receipt_sha256 = sha(receipt_path)
    emit(log, dict(event="test_authorized", **receipt))

    clock = Clock(args.device)
    test = packed_split(population, "test", authorized=True)
    metadata = population.diagnostics("test", authorized=True)
    if args.arm == "A" and getattr(population, "test_label_audit", None) is not None:
        write_json(directory / "TEST_LABEL_AUDIT.json", population.test_label_audit)
        emit(log, dict(event="test_label_audit", audit=population.test_label_audit))
    emit(log, dict(event="test_preprocessed", cost=dict(clock.finish(), **memory(args.device))))
    from .metrics import diagnostics
    for run, states in zip(runs, retained_weights, strict=True):
        memory(args.device, reset=True)
        clock = Clock(args.device)
        members = build_members(args.dataset, args.arm, args.model, frozen["config"], population.features,
                                train, run["seed"], args.device, optimize=False)
        if [member_identity(member) for member in members] != run["members"]:
            raise RuntimeError("Restored members differ from the original route identities")
        for member, state in zip(members, states, strict=True):
            member.model.load_state_dict(state, strict=True)
        if state_digests([member.model.state_dict() for member in members]) != run["selection"]["state_sha256"]:
            raise RuntimeError("Loaded model state differs from frozen RAM state")
        restoration = dict(clock.finish(), **memory(args.device))
        scores, predictions, evaluation = score_split(members, test, frozen["config"], args.device)
        clock = Clock(args.device)
        diag = diagnostics([split.y.numpy() for split in test], predictions, metadata)
        endpoint = dict(role="test", protocol=PROTOCOL, dataset=args.dataset, arm=args.arm, model=args.model,
                        seed=run["seed"], config=frozen["config"], selection=run["selection"],
                        metrics=scores, diagnostics=diag, test_receipt_sha256=receipt_sha256,
                        cost=dict(restoration=restoration, evaluation=evaluation, diagnostics=clock.finish()))
        write_json(directory / f"test_seed_{run['seed']}.json", endpoint)
        emit(log, dict(event="test_endpoint", seed=run["seed"], metrics=scores, cost=endpoint["cost"]))
        del members
    result = dict(status="COMPLETE", configuration_sha256=freeze_sha256,
                  test_receipt_sha256=receipt_sha256, seeds=list(SEEDS))
    write_json(directory / "TEST_SUMMARY.json", result)
    emit(log, dict(event="test_complete", **result))
    return result


def run_group(args):
    from .population import Population
    directory = args.output / args.dataset / args.arm / args.model
    directory.mkdir(parents=True, exist_ok=False)
    log = directory / "events.jsonl"
    try:
        source = source_receipt(args.config)
        preparation = verify_population_approval(args, source)
        write_json(directory / "SOURCE.json", source)
        config = config_for(args.dataset, args.arm, args.model)
        hardware = backend(args.device, args.threads)
        torch.set_default_dtype(torch.float32)
        hardware["versions"] = {name: version(name) for name in ("numpy", "pandas", "scikit-learn")}
        emit(log, dict(event="start", protocol=PROTOCOL, dataset=args.dataset, arm=args.arm,
                       model=args.model, seeds=list(SEEDS), config=config, argv=sys.argv, cwd=str(Path.cwd()),
                       hardware=hardware, source_sha256=source["sha256"],
                       audit_sha256=preparation["audit_sha256"], inputs=preparation["inputs"]))
        clock = Clock(args.device)
        population = Population(args.dataset, args.arm, args.cache_dir)
        write_json(directory / "POPULATION.json", population.manifest)
        train = packed_split(population, "train")
        validation = packed_split(population, "validation")
        metadata = population.diagnostics("validation")
        emit(log, dict(event="population", identity_sha256=exp068.digest(population.manifest),
                       roles={role: [len(split.y) for split in splits]
                              for role, splits in (("train", train), ("validation", validation))},
                       cost=dict(clock.finish(), **memory(args.device))))

        runs = []
        retained_weights = []
        with torch.autocast(device_type=args.device.type, enabled=False):
            for seed in SEEDS:
                run, selected_weights = fit(args.dataset, args.arm, args.model, config, population.features,
                                            train, validation, metadata, seed, args.device, log)
                write_json(directory / f"seed_{seed}.json", run)
                runs.append(run)
                if eligible_test(args.dataset, args.arm):
                    retained_weights.append(selected_weights)
                del selected_weights
            cap_seeds = budget_review(runs)
            frozen = dict(protocol=PROTOCOL, dataset=args.dataset, arm=args.arm, model=args.model,
                          seeds=list(SEEDS), config=config, source=source, population=population.manifest,
                          preparation=preparation, budget_review_seeds=cap_seeds,
                          budget_review_required=len(cap_seeds) >= 2,
                          selections=[
                              dict(selection=dict(seed=run["seed"], **run["selection"]),
                                   seed_file_sha256=sha(directory / f"seed_{run['seed']}.json"))
                              for run in runs
                          ])
            if args.arm == "G":
                frozen["historical_validation"] = historical_validation(args.dataset, args.model, runs)
            if (source_receipt(args.config) != source
                    or verify_population_approval(args, source) != preparation
                    or Population(args.dataset, args.arm, args.cache_dir).manifest != population.manifest):
                raise RuntimeError("Source or population identity changed during the five-seed group")
            freeze_path = directory / "CONFIGURATION_FROZEN.json"
            write_json(freeze_path, frozen)
            freeze_sha256 = sha(freeze_path)
            emit(log, dict(event="configuration_frozen", configuration_sha256=freeze_sha256,
                           budget_review_required=frozen["budget_review_required"],
                           budget_review_seeds=cap_seeds))
            del validation, metadata
            if eligible_test(args.dataset, args.arm) and not frozen["budget_review_required"]:
                emit(log, dict(event="awaiting_test_approval", configuration_sha256=freeze_sha256))
                # Release unused accelerator cache while the CPU snapshots remain live.
                if args.device.type == "cuda":
                    torch.cuda.empty_cache()
                if await_test_approval(directory, freeze_sha256, args.test_approval_timeout):
                    return test_readout(args, population, train, directory, frozen, freeze_sha256,
                                        runs, retained_weights, log)
                status = "TEST_APPROVAL_TIMEOUT"
            else:
                status = "BUDGET_REVIEW" if frozen["budget_review_required"] else "VALIDATION_ONLY"
            result = dict(status=status, configuration_sha256=freeze_sha256, budget_review_seeds=cap_seeds)
            write_json(directory / "VALIDATION_ONLY.json", result)
            emit(log, dict(event="validation_complete", **result))
            return result
    except BaseException as error:
        failure = dict(status="FAILED", error_type=type(error).__name__, error=str(error),
                       completed_validation_seeds=[seed for seed in SEEDS if (directory / f"seed_{seed}.json").is_file()],
                       completed_test_seeds=[seed for seed in SEEDS if (directory / f"test_seed_{seed}.json").is_file()],
                       test_authorized=(directory / "TEST_AUTHORIZED.json").is_file())
        write_json(directory / "FAILED.json", failure)
        emit(log, dict(event="failed", **failure))
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    preparation = subparsers.add_parser("prepare", help="Build and audit shared populations")
    training = subparsers.add_parser("train", help="Run one fixed five-seed group")
    for subparser in (preparation, training):
        for name in ("ml-data", "p3-data", "author-data", "cache-dir", "config"):
            subparser.add_argument(f"--{name}", type=Path, required=True)
    training.add_argument("--dataset", choices=MATRIX["arms"], required=True)
    training.add_argument("--arm", choices=sorted({arm for arms in MATRIX["arms"].values() for arm in arms}),
                          required=True)
    training.add_argument("--model", choices=MATRIX["models"], required=True)
    training.add_argument("--seeds", nargs=5, type=int, required=True)
    training.add_argument("--device", type=torch.device, required=True)
    training.add_argument("--threads", type=int, default=1)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--population-approval", type=Path, required=True)
    training.add_argument("--test-approval-timeout", type=float, default=1800)
    args = parser.parse_args(argv)
    if any(not value.is_absolute() for value in vars(args).values() if isinstance(value, Path)):
        parser.error("All data, config, cache, approval and output paths must be absolute")
    if args.command == "train":
        if tuple(args.seeds) != SEEDS or args.arm not in MATRIX["arms"][args.dataset]:
            parser.error("Use the fixed five seeds and an arm in the approved dataset matrix")
        if args.device.type != "cuda" or args.device.index is None or args.threads < 1:
            parser.error("Specify a CUDA device index and at least one CPU thread")
        if not math.isfinite(args.test_approval_timeout) or args.test_approval_timeout < 0:
            parser.error("Test approval timeout must be a finite nonnegative duration")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.command == "prepare":
        return prepare(args)
    if not torch.cuda.is_available() or args.device.index >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {args.device} is unavailable")
    return run_group(args)

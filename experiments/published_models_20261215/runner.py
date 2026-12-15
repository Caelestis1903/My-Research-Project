"""Run one approved published-model seed under the EXP068 selection gate."""
import argparse
from dataclasses import dataclass
import hashlib
import importlib
import json
import math
from pathlib import Path
import platform
import random
import resource
import sys
import tempfile
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import (Batch, GRAPH_FIELDS, Packed, Population, exp068, file_lock,
                   read_json, write_json)

HERE = Path(__file__).resolve().parent
MODELS = ("STEM", "MPT-Rec", "MMFI", "MGOE")
DATASETS = {"ml": "movielens", "kr": "kuairand",
            "movielens": "movielens", "kuairand": "kuairand"}
SEEDS = list(range(2022, 2027))
PROTOCOL = {"population": "FULLTRAIN_NATURAL80_10_10", "selection": "AUC_SELECTED_V1"}


def emit(path, record):
    with path.open("a") as handle:
        handle.write(json.dumps(record, allow_nan=False) + "\n")
    print(json.dumps(record, allow_nan=False), flush=True)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def source_receipt(name):
    paths = [HERE / file for file in ("runner.py", "data.py", "DESIGN.md", "examples/train.py")]
    paths += [
        path for path in (HERE / name).iterdir()
        if path.is_file() and (path.suffix in {".py", ".json", ".yaml", ".yml"}
                               or path.name in {"DESIGN.md", "LICENSE", "NOTICE"})
    ]
    frozen = Path(exp068.__file__).parent
    # This is the frozen loader, identity and metric dependency tree.
    paths += [path for path in frozen.rglob("*") if path.suffix in {".py", ".json"}]
    paths += [Path(exp068.PLAN)]
    files = {str(file.relative_to(HERE.parents[1])): sha(file) for file in sorted(paths)}
    return {"files": files, "sha256": exp068.digest(files)}


def resolved_config(model, path):
    config = dict(model.CONFIG)
    if path is not None and read_json(path) != config:
        raise ValueError("--config must match the approved model configuration")
    config.setdefault("adam_betas", [0.9, 0.999])
    config.setdefault("adam_eps", 1e-8)
    config.setdefault("adam_weight_decay", 0.0)
    rates = config["learning_rates"]
    if (len(rates) != 2 or len(set(rates)) != 2 or min(rates) <= 0
            or not 1 <= config["min_epochs"] <= config["max_epochs"]
            or min(config["batch_size"], config["patience"]) <= 0):
        raise ValueError("Invalid approved training configuration")
    return config


def route_keys(routing):
    return {
        "mdmt": [(None, None)],
        "mdr": [(None, 0), (None, 1)],
        "mtl": [(0, None), (1, None), (2, None)],
    }[routing]


@dataclass
class Member:
    route: int
    domain: int | None
    task: int | None
    seed: int
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer | None
    generator: torch.Generator
    random_state: dict
    steps: int = 0

    def positions(self, split):
        if self.domain is None:
            return slice(None)
        return torch.where(split.domain == self.domain)[0]

    def snapshot(self):
        return {
            "model": exp068.cpu_copy(self.model.state_dict()),
            "optimizer": exp068.cpu_copy(self.optimizer.state_dict()),
            "rng": exp068.cpu_copy(self.random_state),
            "shuffle_rng": self.generator.get_state().clone(),
            "steps": self.steps,
        }

    def restore(self, state):
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(exp068.cpu_copy(state["optimizer"]))
        self.random_state = exp068.cpu_copy(state["rng"])
        self.generator.set_state(state["shuffle_rng"])
        self.steps = state["steps"]


def build_members(module, cfg, population, train, seed, lr, device, cache_dir):
    members = []
    for index, (domain, task) in enumerate(route_keys(module.ROUTING)):
        route_seed = seed + 100_000 * index
        random.seed(route_seed)
        np.random.seed(route_seed)
        torch.manual_seed(route_seed)
        local = dict(cfg, seed=seed, route_id=index, route_seed=route_seed, lr=lr,
                     dataset=population.manifest["dataset"], data_identity=population.identity,
                     cache_dir=str(cache_dir))
        rows = slice(None) if domain is None else torch.where(train.domain == domain)[0]
        model = module.build_model(
            population.features, num_domains=3 if domain is None else 1,
            num_tasks=2 if task is None else 1, config=local,
            train_data=train.batch(rows, torch.device("cpu"), task),
        ).to(device)
        optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, betas=tuple(cfg["adam_betas"]), eps=cfg["adam_eps"],
            weight_decay=cfg["adam_weight_decay"],
        )
        generator = torch.Generator().manual_seed(route_seed)
        members.append(Member(index, domain, task, route_seed, model, optimizer, generator,
                              exp068.rng_state(device)))
    return members


def batches(member, packed, positions, batch_size, device, *, shuffle=False, labels=True):
    if isinstance(positions, slice):
        count = len(packed.y)
    else:
        count = len(positions)
    if shuffle:
        permutation = torch.randperm(count, generator=member.generator)
        positions = permutation if isinstance(positions, slice) else positions[permutation]
    for offset in range(0, count, batch_size):
        span = slice(offset, min(offset + batch_size, count))
        rows = span if isinstance(positions, slice) else positions[span]
        yield packed.batch(rows, device, member.task, labels)


def logits(output):
    return output["logits"] if isinstance(output, dict) else output


class Clock:
    def __init__(self, device):
        self.start = time.perf_counter()
        self.events = None
        if device.type == "cuda":
            self.events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            self.events[0].record()

    def finish(self):
        accelerator = 0.0
        if self.events:
            self.events[1].record()
            self.events[1].synchronize()
            accelerator = self.events[0].elapsed_time(self.events[1]) / 1000
        return {"seconds": time.perf_counter() - self.start, "accelerator_seconds": accelerator}


@dataclass
class TrainBatches:
    member: Member
    packed: Packed
    positions: torch.Tensor | slice
    batch_size: int
    device: torch.device

    def __iter__(self):
        return batches(self.member, self.packed, self.positions, self.batch_size, self.device)


def train_epoch(member, train, positions, config, device, epoch):
    clock = Clock(device)
    model = member.model
    model.train()
    exp068.restore_rng(member.random_state, device)
    size = config["batch_size"]
    examples = labels = calls = 0
    total = None
    grl_first = grl_last = None
    for index, batch in enumerate(batches(member, train, positions, size, device,
                                          shuffle=config["shuffle"])):
        member.optimizer.zero_grad(set_to_none=True)
        output = model(batch)
        loss = (model.training_loss(batch, output, epoch=epoch, batch_index=index)
                if hasattr(model, "training_loss")
                else F.binary_cross_entropy_with_logits(logits(output), batch.y))
        components = loss if isinstance(loss, dict) else {"loss": loss}
        components["loss"].backward()
        if config.get("clip_grad_norm") is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip_grad_norm"])
        member.optimizer.step()
        rows = len(batch.rows)
        values = torch.stack([value.detach() if torch.is_tensor(value)
                              else torch.as_tensor(value, device=device)
                              for value in components.values()])
        if total is None:
            names = tuple(components)
            total = values * rows
            grl_first = components.get("grl_coefficient")
        else:
            total.add_(values, alpha=rows)
        grl_last = components.get("grl_coefficient")
        examples += rows
        labels += batch.y.numel()
        calls += 1
    member.steps += calls
    expected = len(train.y) if isinstance(positions, slice) else len(positions)
    if examples != expected or calls == 0:
        raise RuntimeError("Unexpected training member population")
    cost = clock.finish()
    values = total.cpu().tolist()
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError("Nonfinite objective during training")
    result = dict(route=member.route, rows=examples, labels=labels, optimizer_calls=calls,
                  objective={key: value / examples for key, value in zip(names, values)},
                  effective_lr=member.optimizer.param_groups[0]["lr"], **cost)
    if grl_first is not None:
        result["grl_coefficient_min"] = float(grl_first)
        result["grl_coefficient_max"] = float(grl_last)
    if hasattr(model, "after_train_epoch"):
        refresh = Clock(device)
        result["refresh"] = model.after_train_epoch(
            TrainBatches(member, train, positions, size, device), epoch=epoch)
        result["refresh_cost"] = refresh.finish()
    member.random_state = exp068.rng_state(device)
    return result


def add_counts(totals, counts, device):
    for key, value in counts.items():
        value = torch.as_tensor(value, device=device)
        if key in totals:
            totals[key].add_(value)
        else:
            totals[key] = value.clone()


@torch.no_grad()
def graph_coverage(member, packed, positions, size, device):
    coverage = {}
    for batch in batches(member, packed, positions, size, device, labels=False):
        add_counts(coverage, member.model.graph_coverage(batch), device)
    return {key: value.cpu().tolist() for key, value in coverage.items()}


@torch.no_grad()
def evaluate(members, packed, size, device, *, coverage=False):
    prediction = torch.empty(tuple(packed.y.shape), device=device)
    scored = torch.zeros(tuple(packed.y.shape), dtype=torch.int8)
    output_counts, costs = {}, []
    for member in members:
        clock = Clock(device)
        model = member.model
        model.eval()
        positions = member.positions(packed)
        task = slice(None) if member.task is None else slice(member.task, member.task + 1)
        count = len(packed.y) if isinstance(positions, slice) else len(positions)
        forwards = offset = 0
        graph_counts = {}
        for batch in batches(member, packed, positions, size, device, labels=False):
            output = model(batch)
            probabilities = logits(output).float().sigmoid()
            expected = (len(batch.rows), prediction[:, task].shape[1])
            if probabilities.shape != expected:
                raise RuntimeError(f"Expected {expected} logits, got {probabilities.shape}")
            span = slice(offset, offset + len(batch.rows))
            rows = span if isinstance(positions, slice) else positions[span]
            prediction[rows, task] = probabilities
            scored[rows, task] += 1
            if isinstance(output, dict) and "metrics" in output:
                add_counts(output_counts, output["metrics"], device)
            if coverage and hasattr(model, "graph_coverage"):
                add_counts(graph_counts, model.graph_coverage(batch), device)
            forwards += 1
            offset += len(batch.rows)
        if offset != count:
            raise RuntimeError("Unexpected evaluation member population")
        costs.append(dict(route=member.route, rows=count, forwards=forwards, **clock.finish()))
        if graph_counts:
            costs[-1]["graph_coverage"] = {key: value.cpu().tolist()
                                           for key, value in graph_counts.items()}
    if not torch.all(scored == 1):
        raise RuntimeError("Evaluation must score each label exactly once")
    values = prediction.cpu().numpy()
    if not np.isfinite(values).all():
        raise RuntimeError("Nonfinite evaluation predictions")
    start = time.perf_counter()
    result = exp068.metrics(packed.y.numpy(), values, packed.domain.numpy())
    aucs = [result[f"d{d}t{t}_auc"] for d in range(3) for t in range(2)]
    if any(value is None or not math.isfinite(value) for value in aucs):
        raise RuntimeError("EXP068 requires all six AUC cells")
    result["macro_auc"] = math.fsum(aucs) / 6
    totals = {key: value.cpu().tolist() for key, value in output_counts.items()}
    if "zero_masks" in totals and "total_masks" in totals:
        totals["zero_mask_fraction"] = [
            [zeros / count if count else None for zeros, count in zip(zero_row, total_row)]
            for zero_row, total_row in zip(totals["zero_masks"], totals["total_masks"])
        ]
    for d in range(3):
        for t in range(2):
            cell = f"d{d}t{t}"
            result[f"{cell}_positive_rate"] = result[f"{cell}_positive"] / result[f"{cell}_count"]
    return result, dict(members=costs, metrics_seconds=time.perf_counter() - start,
                        model_counters=totals)


class Selection:
    def __init__(self):
        self.best = None
        self.bad = 0

    def update(self, epoch, metrics, members, monitor=None, evaluation=None):
        if self.best is None or metrics["macro_auc"] > self.best["validation"]["macro_auc"]:
            self.best = {"epoch": epoch, "validation": metrics, "plateau_best": monitor,
                         "evaluation": evaluation, "state": tuple(member.snapshot() for member in members)}
            self.bad = 0
        else:
            self.bad += 1


def decay_lr(members, config, auc, monitor):
    plateau = config.get("plateau")
    if not plateau:
        return monitor
    if monitor is None or auc >= monitor + plateau["threshold"]:
        return auc
    for member in members:
        for group in member.optimizer.param_groups:
            group["lr"] = max(plateau["min_lr"], group["lr"] * plateau["factor"])
    return monitor


def snapshot_parameters(member):
    return dict(route=member.route, domain=member.domain, task=member.task, route_seed=member.seed,
                total_parameters=sum(p.numel() for p in member.model.parameters()),
                trainable_parameters=sum(p.numel() for p in member.model.parameters()
                                         if p.requires_grad))


def fit(module, config, population, train, validation, seed, lr, device, cache_dir, log):
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    members = build_members(module, config, population, train, seed, lr, device, cache_dir)
    build_seconds = time.perf_counter() - start
    size = config["batch_size"]
    positions = [member.positions(train) for member in members]
    builds = [snapshot_parameters(member) for member in members]
    for member, rows, member_record in zip(members, positions, builds):
        if hasattr(member.model, "reporting_metadata"):
            member_record["model_metadata"] = member.model.reporting_metadata
        if hasattr(member.model, "graph_receipt"):
            member_record["graph_receipt"] = member.model.graph_receipt
        if hasattr(member.model, "graph_coverage"):
            clock = Clock(device)
            member_record["train_graph_coverage"] = graph_coverage(member, train, rows, size, device)
            member_record["train_graph_coverage_cost"] = clock.finish()
    emit(log, dict(event="model_setup", lr=lr, seed=seed, routing=module.ROUTING,
                   members=builds, build_seconds=build_seconds, shuffle=config["shuffle"]))
    tracker = Selection()
    monitor = None
    epoch_costs = []
    for epoch in range(1, config["max_epochs"] + 1):
        training = [train_epoch(member, train, rows, config, device, epoch)
                    for member, rows in zip(members, positions)]
        if sum(record["labels"] for record in training) != train.y.numel():
            raise RuntimeError("Training routes must cover each label exactly once per epoch")
        scores, evaluation = evaluate(members, validation, size, device, coverage=epoch == 1)
        monitor = decay_lr(members, config, scores["macro_auc"], monitor)
        tracker.update(epoch, scores, members, monitor, evaluation)
        current = dict(event="validation", seed=seed, lr=lr, epoch=epoch, training=training,
                       metrics=scores, evaluation=evaluation, best_epoch=tracker.best["epoch"],
                       strict_nonimprovements=tracker.bad,
                       plateau_best=monitor,
                       next_lr=members[0].optimizer.param_groups[0]["lr"])
        emit(log, current)
        epoch_costs.append(current)
        if epoch >= config["min_epochs"] and tracker.bad >= config["patience"]:
            break
    cost = dict(
        seconds=time.perf_counter() - start, build_seconds=build_seconds,
        train_seconds=math.fsum(member["seconds"] for record in epoch_costs
                               for member in record["training"]),
        train_accelerator_seconds=math.fsum(member["accelerator_seconds"] for record in epoch_costs
                                           for member in record["training"]),
        refresh_seconds=math.fsum(member.get("refresh_cost", {}).get("seconds", 0)
                                 for record in epoch_costs for member in record["training"]),
        refresh_accelerator_seconds=math.fsum(
            member.get("refresh_cost", {}).get("accelerator_seconds", 0)
            for record in epoch_costs for member in record["training"]),
        validation_seconds=math.fsum(
            record["evaluation"]["metrics_seconds"] +
            math.fsum(member["seconds"] for member in record["evaluation"]["members"])
            for record in epoch_costs),
        validation_accelerator_seconds=math.fsum(
            member["accelerator_seconds"] for record in epoch_costs
            for member in record["evaluation"]["members"]),
        optimizer_calls=sum(member.steps for member in members),
        train_examples=sum(member["rows"] for record in epoch_costs for member in record["training"]),
        train_labels=train.y.numel() * epoch,
        total_parameters=sum(item["total_parameters"] for item in builds),
        trainable_parameters=sum(item["trainable_parameters"] for item in builds),
        accelerator_peak_allocated_bytes=torch.cuda.max_memory_allocated(device)
        if device.type == "cuda" else 0,
        accelerator_peak_reserved_bytes=torch.cuda.max_memory_reserved(device)
        if device.type == "cuda" else 0,
        host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )
    cost["graph_coverage_accelerator_seconds"] = math.fsum(
        record.get("train_graph_coverage_cost", {}).get("accelerator_seconds", 0)
        for record in builds)
    cost["accelerator_seconds"] = math.fsum(
        cost[key] for key in ("train_accelerator_seconds", "refresh_accelerator_seconds",
                              "validation_accelerator_seconds", "graph_coverage_accelerator_seconds"))
    summary = dict(lr=lr, seed=seed, best_epoch=tracker.best["epoch"],
                   validation=tracker.best["validation"], selected_evaluation=tracker.best["evaluation"],
                   last_epoch=epoch,
                   last_validation=epoch_costs[-1]["metrics"],
                   epochs_after_best=epoch - tracker.best["epoch"],
                   stop_reason="max_budget" if epoch == config["max_epochs"] else "patience",
                   cost=cost, members=builds)
    emit(log, dict(event="fit_complete", **summary))
    return tracker.best, members, summary


def graph_keys(module, dataset, path, arrays, cache_dir, graph_source):
    if not hasattr(module, "prepare_graph_keys"):
        return {}, {}
    split_rows = {role: values[2] for role, values in arrays.items()}
    keys, receipt = module.prepare_graph_keys(
        dataset=dataset, data_path=path, split_rows=split_rows,
        cache_dir=cache_dir, graph_source=graph_source)
    if keys.keys() != split_rows.keys():
        raise RuntimeError("Graph key roles do not match the authorized roles")
    for role, values in keys.items():
        if set(values) != set(GRAPH_FIELDS) or any(
            value.shape != split_rows[role].shape or value.dtype != np.int64
            for value in values.values()
        ):
            raise RuntimeError(f"Invalid row-aligned graph keys for {role}")
    return keys, receipt


def identity_record(args, config, routing, population, sources, graph_source_receipt):
    return dict(
        model=args.model, dataset=args.dataset, protocol=PROTOCOL, routing=routing,
        config=config, source_sha256=sources["sha256"], data_identity=population.identity,
        graph_source_receipt=graph_source_receipt,
    )


def matrix_record(identity, candidates, winner):
    initial_lr = candidates[winner]["lr"]
    return dict(
        **identity, status="FROZEN", selection_seed=SEEDS[0], selected_lr=initial_lr,
        selection_rule="strict maximum validation macro AUC, published LR wins exact tie",
        candidate_selection=[{key: record[key] for key in ("lr", "best_epoch", "validation")}
                             for record in candidates],
        matrix=[dict(seed=seed, lr=initial_lr, **identity) for seed in SEEDS],
        validation_only_selection=True, test_opened=False,
    )


def verify_matrix(frozen, identity):
    if (frozen["status"] != "FROZEN" or not frozen["validation_only_selection"]
            or frozen["test_opened"] or frozen["selection_seed"] != SEEDS[0]
            or any(frozen[key] != value for key, value in identity.items())):
        raise RuntimeError("Frozen experiment identity does not match this invocation")
    candidates = frozen["candidate_selection"]
    if [record["lr"] for record in candidates] != identity["config"]["learning_rates"]:
        raise RuntimeError("Frozen candidates differ from the approved search")
    winner = max(range(len(candidates)), key=lambda index: candidates[index]["validation"]["macro_auc"])
    lr = candidates[winner]["lr"]
    expected = [dict(seed=seed, lr=lr, **identity) for seed in SEEDS]
    if frozen["selected_lr"] != lr or frozen["matrix"] != expected:
        raise RuntimeError("Frozen experiment matrix or learning-rate winner is inconsistent")


def seal_selection(run_dir, args, matrix_path, identity, selected, summary):
    frozen = read_json(matrix_path)
    verify_matrix(frozen, identity)
    entry = frozen["matrix"][SEEDS.index(args.seed)]
    if summary["seed"] != entry["seed"] or summary["lr"] != entry["lr"]:
        raise RuntimeError("Selected trajectory does not match the frozen seed entry")
    if args.seed == SEEDS[0]:
        promoted = next(record for record in frozen["candidate_selection"]
                        if record["lr"] == entry["lr"])
        if (promoted["best_epoch"] != selected["epoch"]
                or promoted["validation"] != selected["validation"]):
            raise RuntimeError("Seed 2022 selection must be the promoted candidate state")
    weights = tuple(state["model"] for state in selected["state"])
    seal = dict(
        matrix_entry=entry, matrix_sha256=sha(matrix_path), epoch=selected["epoch"],
        optimizer_steps=[state["steps"] for state in selected["state"]],
        state_sha256=[exp068.state_digest(state) for state in weights],
        member_graph_cache_keys=[member.get("graph_receipt", {}).get("cache_key")
                                 for member in summary["members"]],
        validation=selected["validation"], test_opened=False,
    )
    write_json(run_dir / "SELECTION_FROZEN.json", seal)
    return weights, seal


def final_evaluate(module, args, population, cache_dir, members, weights, seal, run_dir,
                   matrix_path, log):
    if (read_json(run_dir / "SELECTION_FROZEN.json") != seal
            or seal["matrix_sha256"] != sha(matrix_path)
            or seal["state_sha256"] != [exp068.state_digest(state) for state in weights]
            or seal["matrix_entry"]["source_sha256"] != source_receipt(args.model)["sha256"]
            or seal["matrix_entry"]["data_identity"] != population.identity
            or seal["member_graph_cache_keys"] != [
                getattr(member.model, "graph_receipt", {}).get("cache_key") for member in members
            ]
            or seal["test_opened"]):
        raise RuntimeError("EXP068 Test gate rejected the sealed checkpoint")
    write_json(run_dir / "TEST_AUTHORIZED.json", {
        "protocol": PROTOCOL, "seed": args.seed,
        "selection_sha256": sha(run_dir / "SELECTION_FROZEN.json"),
        "configuration_sha256": seal["matrix_sha256"],
        "test_split_row_fingerprint": population.identity["split_row_fingerprints"]["test"],
        "test_split_row_id_hash": population.identity["split_row_id_hashes"]["test"],
        "state_sha256": seal["state_sha256"],
    })
    emit(log, dict(event="test_authorized", seed=args.seed, epoch=seal["epoch"],
                   state_sha256=seal["state_sha256"]))
    tick = time.perf_counter()
    for member, state in zip(members, weights, strict=True):
        member.model.to(args.device)
        member.model.load_state_dict(state)
    # This is the only scoring consumer of the held-out arrays.
    test = population._arrays("test")
    keys, graph_receipt = graph_keys(module, args.dataset, args.data, {"test": test},
                                     cache_dir, args.graph_source)
    if graph_receipt.get("source_sha256") != seal["matrix_entry"]["graph_source_receipt"].get("source_sha256"):
        raise RuntimeError("Test graph input source differs from the frozen training source")
    packed = Packed(population.features, test, keys.get("test"))
    preprocessing = time.perf_counter() - tick
    scores, cost = evaluate(members, packed, seal["matrix_entry"]["config"]["batch_size"],
                            args.device, coverage=True)
    cost["preprocessing_seconds"] = preprocessing
    cost["endpoint_wall_seconds"] = time.perf_counter() - tick
    cost["accelerator_seconds"] = math.fsum(
        member["accelerator_seconds"] for member in cost["members"])
    cost["host_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if args.device.type == "cuda":
        cost["accelerator_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(args.device)
        cost["accelerator_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(args.device)
    return dict(role="test", metrics=scores, cost=cost, graph_source_receipt=graph_receipt,
                selection=seal, test_receipt_sha256=sha(run_dir / "TEST_AUTHORIZED.json"))


def backend(device, threads):
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return dict(device=str(device), threads=threads, python=platform.python_version(),
                torch=torch.__version__, cuda=torch.version.cuda, precision="float32",
                platform=platform.platform(),
                device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None)


def main(argv=None, *, default_model=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=default_model is None, default=default_model)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--seed", choices=SEEDS, type=int)
    parser.add_argument("--device", type=torch.device)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--graph-source", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--threads", default=1, type=int)
    parser.add_argument("--print-config", action="store_true")
    args = parser.parse_args(argv)
    module = importlib.import_module(f".{args.model}", __package__)
    if args.print_config:
        print(json.dumps(module.CONFIG, indent=2, allow_nan=False))
        return
    for name in ("dataset", "data", "seed", "device", "output"):
        if getattr(args, name) is None:
            parser.error(f"--{name} is required for a run")
    if not args.data.is_absolute() or (args.graph_source and not args.graph_source.is_absolute()):
        parser.error("--data and --graph-source require absolute paths")
    if args.device.type not in {"cpu", "cuda"} or args.threads < 1:
        parser.error("Use a CPU or CUDA device and at least one thread")
    args.dataset = DATASETS[args.dataset]
    config = resolved_config(module, args.config)
    directory = args.output.resolve() / args.model / args.dataset
    directory.mkdir(parents=True, exist_ok=True)
    cache_dir = (args.cache_dir or Path(tempfile.gettempdir()) /
                 f"published_models_20261215_{Path.home().name}").resolve()
    cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with file_lock(directory / f".seed_{args.seed}.lock"):
        return run_seed(args, module, config, directory, cache_dir)


def run_seed(args, module, config, directory, cache_dir):
    finished = directory / f"seed_{args.seed}.json"
    matrix_path = directory / "CONFIGURATION_FROZEN.json"
    if args.seed != SEEDS[0] and not matrix_path.is_file():
        raise RuntimeError("Complete the seed 2022 LR search and configuration freeze first")
    if finished.is_file():
        result = read_json(finished)
        print(json.dumps({"event": "already_complete", "path": str(finished)}, allow_nan=False))
        return result
    start = time.perf_counter()
    storage = directory / f"seed_{args.seed}_attempts"
    storage.mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="run_", dir=storage))
    log = run_dir / "events.jsonl"
    hardware = backend(args.device, args.threads)
    sources = source_receipt(args.model)
    emit(log, dict(event="start", seed=args.seed, config=config, protocol=PROTOCOL,
                   command=[sys.executable, *sys.argv], cwd=str(Path.cwd()),
                   source_sha256=sources["sha256"], hardware=hardware))
    write_json(run_dir / "SOURCE.json", sources)
    tick = time.perf_counter()
    population = Population(args.dataset, args.data, cache_dir)
    arrays = population.fit_arrays()
    keys, graph_receipt = graph_keys(module, args.dataset, args.data, arrays, cache_dir,
                                     args.graph_source)
    train, validation = (Packed(population.features, arrays[role], keys.get(role))
                         for role in ("train", "validation"))
    del arrays, keys
    receipt_identity = getattr(module, "graph_source_identity", lambda receipt: receipt)(graph_receipt)
    identity = identity_record(args, config, module.ROUTING, population, sources, receipt_identity)
    preprocessing = dict(population.cost, total_seconds=time.perf_counter() - tick,
                         graph_source_receipt=graph_receipt)
    write_json(run_dir / "POPULATION.json", population.manifest)
    emit(log, dict(event="data", identity=identity["data_identity"], preprocessing=preprocessing))

    candidates = []
    if args.seed == SEEDS[0]:
        best = None
        winner = 0
        for index, lr in enumerate(config["learning_rates"]):
            selected, members, summary = fit(
                module, config, population, train, validation, args.seed, lr, args.device,
                cache_dir, log)
            candidates.append(summary)
            if best is None or selected["validation"]["macro_auc"] > best[0]["validation"]["macro_auc"]:
                best = (selected, members, summary)
                winner = index
            for member in members:
                member.optimizer = None
                member.model.to("cpu")
            del selected, members, summary
        selected, members, summary = best
        del best
        frozen = matrix_record(identity, candidates, winner)
        if matrix_path.is_file():
            if read_json(matrix_path) != frozen:
                raise RuntimeError("Seed 2022 replay differs from the existing configuration freeze")
        else:
            write_json(matrix_path, frozen)
        write_json(run_dir / "LR_SEARCH.json", {"candidates": candidates, "winner": winner})
    else:
        frozen = read_json(matrix_path)
        verify_matrix(frozen, identity)
        selected, members, summary = fit(
            module, config, population, train, validation, args.seed, frozen["selected_lr"],
            args.device, cache_dir, log)
    del train, validation
    weights, seal = seal_selection(run_dir, args, matrix_path, identity, selected, summary)
    del selected
    for member in members:
        member.optimizer = None
    endpoint = final_evaluate(module, args, population, cache_dir, members, weights, seal,
                              run_dir, matrix_path, log)
    del members, weights
    result = dict(event="complete", status="COMPLETE", model=args.model, dataset=args.dataset,
                  seed=args.seed, attempt=str(run_dir), fit=summary, test=endpoint,
                  tuning_seconds=math.fsum(record["cost"]["seconds"] for record in candidates),
                  extra_search_seconds=math.fsum(record["cost"]["seconds"] for record in candidates
                                                 if record["lr"] != summary["lr"]),
                  preprocessing=preprocessing, backend=hardware,
                  command=[sys.executable, *sys.argv],
                  wall_seconds=time.perf_counter() - start)
    write_json(finished, result)
    emit(log, result)
    return result

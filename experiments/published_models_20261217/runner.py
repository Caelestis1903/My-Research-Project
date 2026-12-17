"""Select one published baseline configuration across all five EXP088 seeds."""
import argparse
import importlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
import resource
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from ..published_models_20261215.data import Packed, Population, exp068, read_json, write_json
from ..published_models_20261215.runner import (
    PROTOCOL, Clock, Member, add_counts, backend, batches, emit, evaluate, logits, route_keys, sha,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEEDS = (2022, 2023, 2024, 2025, 2026)
BUDGET = {"max_epochs": 50, "min_epochs": 20, "patience": 10}
EXTENDED_EPOCHS = 75
CELLS = tuple(f"d{domain}t{task}" for domain in range(3) for task in range(2))
METRICS = tuple(f"{cell}_{name}" for cell in (*CELLS, "macro") for name in ("auc", "logloss"))
ADAM_KEYS = ("betas", "eps", "weight_decay")
MTL_SOURCE = "https://github.com/easezyc/Multitask-Recommendation-Library/tree/32a8432d74e09bf4ebef9ae9d2baaa0c0d70e428"
UPSTREAM = {
    "MMoE": [MTL_SOURCE, "https://doi.org/10.1145/3219819.3220007"],
    "PLE": [MTL_SOURCE, "https://doi.org/10.1145/3383313.3412236"],
    "STAR": [
        "https://arxiv.org/abs/2101.11427v5",
        "https://github.com/Xiaopengli1/Scenario-Wise-Rec/tree/60e63e596b3adc20a18bf9faddaf30f6f3c038c4",
        "https://github.com/QunBB/RecSys/tree/b145ae5e4cf9d4ca2c399fffd19e71885b396a20",
    ],
    "MultiFS": [
        "https://doi.org/10.1145/3616855.3635859",
        "https://github.com/dgliu/WSDM24_MultiFS/tree/b9e5c2bd85fa6781afced74f60823f86b62d7969",
        "https://dgliu.github.io/pubs/WSDM_2024_MultiFS.pdf",
    ],
}
M3OE_SOURCE = (
    "https://github.com/Applied-Machine-Learning-Lab/M3oE/tree/1b30217477836cac8f9bb68329a91e1c805aa4f5"
)
SUBDESIGN = {"MMoE": "MTL", "PLE": "MTL", "STAR": "STAR", "MultiFS": "MULTIFS"}
OVERRIDES = {
    "MMoE": [("lr", "num_experts")] * 4,
    "PLE": [("lr", "experts_per_group")] * 4,
    "STAR": [("lr",)] * 2,
    "MultiFS": [("lr",), ("lr",), ("lr", "search_epochs")],
}


def source_receipt(name, config_path):
    paths = [HERE / file for file in (
        "__init__.py", "runner.py", "examples/train.py", "DESIGN.md", f"{SUBDESIGN[name]}_DESIGN.md",
        f"{name}/__init__.py", f"{name}/model.py", f"{name}/config.json",
    )]
    if name != "MultiFS":
        paths.append(HERE / "layers.py")
    historical = HERE.parent / "published_models_20261215"
    paths.extend(historical / file for file in ("__init__.py", "data.py", "runner.py"))
    frozen = Path(exp068.__file__).parent
    paths += [frozen / "__init__.py", frozen / "protocol.py", Path(exp068.PLAN),
              ROOT / "requirements-phase0-3.lock"]
    paths += [
        path for path in (frozen / "vendor").rglob("*") if path.suffix in {".py", ".json"}
    ]
    config = config_path.resolve(strict=True)
    record = dict(
        repository_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        files={str(path.relative_to(ROOT)): sha(path) for path in sorted(paths)},
        explicit_config={"path": str(config), "sha256": sha(config)},
        upstream=UPSTREAM[name],
        m3oe_reference=M3OE_SOURCE,
        m3oe_paper="https://arxiv.org/abs/2404.18465v3",
    )
    if name == "MultiFS":
        record["paper_sha256"] = "bc7cec8bf960d6bb352cdeb623999d42247ad33b2c3ada674c2e5e4a38ec44a5"
    return dict(record, sha256=exp068.digest(record))


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def resolved_configs(name, module, path):
    config = read_json(path)
    if exp068.digest(config) != exp068.digest(module.CONFIG):
        raise ValueError("--config must match the approved model configuration")
    if not isinstance(config, dict) or set(config) != {"base", "candidates"}:
        raise ValueError("Configuration requires base and candidates")
    base, candidates = config["base"], config["candidates"]
    required = {"batch_size", *(f"adam_{key}" for key in ADAM_KEYS), *BUDGET}
    if (not isinstance(base, dict) or required - base.keys()
            or any(type(base[key]) is not int or base[key] != value for key, value in BUDGET.items())
            or type(base["batch_size"]) is not int or base["batch_size"] < 1):
        raise ValueError("Invalid common training budget or batch size")
    betas = base["adam_betas"]
    decay = base["adam_weight_decay"]
    if (not isinstance(betas, list) or len(betas) != 2
            or any(type(beta) not in (int, float) or not 0 <= beta < 1 for beta in betas)
            or not positive(base["adam_eps"])
            or type(decay) not in (int, float) or not math.isfinite(decay) or decay < 0):
        raise ValueError("Invalid Adam parameters")
    overrides = OVERRIDES[name]
    if not isinstance(candidates, list) or len(candidates) != len(overrides):
        raise ValueError("Invalid number of candidates")
    configs = []
    for candidate, keys in zip(candidates, overrides, strict=True):
        if (not isinstance(candidate, dict) or set(candidate) != set(keys)
                or not all(positive(value) for value in candidate.values())
                or any(type(value) is not int for key, value in candidate.items() if key != "lr")):
            raise ValueError("Invalid candidate override")
        effective = dict(base, **candidate)
        if name == "MultiFS" and (
            type(effective["search_epochs"]) is not int or effective["search_epochs"] < 2
        ):
            raise ValueError("MultiFS requires at least two search epochs")
        configs.append(effective)
    if len({exp068.digest(cfg) for cfg in configs}) != len(configs):
        raise ValueError("Duplicate candidates")
    return configs


def build_members(module, config, population, train, seed, device, stage):
    members = []
    for route, (domain, task) in enumerate(route_keys(module.ROUTING)):
        route_seed = seed + 100_000 * route
        random.seed(route_seed)
        np.random.seed(route_seed)
        torch.random.default_generator.manual_seed(route_seed)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(route_seed)
        positions = slice(None) if domain is None else torch.where(train.domain == domain)[0]
        model = module.build_model(
            population.features,
            num_domains=3 if domain is None else 1,
            num_tasks=2 if task is None else 1,
            config=dict(config, seed=seed, route_id=route, route_seed=route_seed,
                        dataset=population.manifest["dataset"]),
            train_data=train.batch(positions, torch.device("cpu"), task),
        ).to(device=device, dtype=torch.float32)
        optimizer = None
        if stage == "search":
            optimizer = model.make_optimizer(stage=stage, lr=config["lr"])
        elif stage == "final":
            adam = {key: config[f"adam_{key}"] for key in ADAM_KEYS}
            adam["betas"] = tuple(adam["betas"])
            optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], **adam)
        members.append(Member(
            route, domain, task, route_seed, model, optimizer,
            torch.Generator(device="cpu").manual_seed(route_seed),
            exp068.rng_state(device),
        ))
    return members


def state_geometry(state):
    return {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in state.items()}


def member_identity(member):
    model = member.model
    return dict(
        route=member.route, domain=member.domain, task=member.task, route_seed=member.seed,
        geometry=state_geometry(model.state_dict()),
        total_parameters=sum(param.numel() for param in model.parameters()),
        trainable_parameters=sum(param.numel() for param in model.parameters() if param.requires_grad),
    )


def optimizer_settings(member):
    return [
        dict(lr=group["lr"], betas=list(group["betas"]), eps=group["eps"],
             weight_decay=group["weight_decay"], parameters=sum(p.numel() for p in group["params"]))
        for group in member.optimizer.param_groups
    ]


def memory(device, *, reset=False):
    if reset and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    return dict(
        process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        accelerator_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        accelerator_peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0,
    )


def train_epoch(member, train, config, device, stage, epoch, star_positions):
    model = member.model
    optimizer = member.optimizer
    clock = Clock(device)
    exp068.restore_rng(member.random_state, device)
    model.train()
    if stage == "search":
        model.begin_search_epoch(epoch)
    size = config["batch_size"]
    domain_positions = member.positions(train)
    if star_positions is None:
        iterator = batches(member, train, domain_positions, size, device, shuffle=True)
    else:
        iterator = (
            train.batch(rows, device, member.task)
            for rows in star_positions(train.domain, size, member.generator)
        )
    objective, coverage = {}, {}
    domain_rows = torch.zeros(3, device=device, dtype=torch.int64)
    domain_batches = torch.zeros_like(domain_rows)
    tail_rows = torch.zeros_like(domain_rows)
    domains = torch.arange(3, device=device)
    training_loss = getattr(model, "training_loss", None)
    coverage_hook = getattr(model, "final_batch_coverage", None) if stage == "final" and epoch == 1 else None
    rows = labels = updates = 0
    for index, batch in enumerate(iterator):
        optimizer.zero_grad(set_to_none=True)
        output = model(batch)
        if logits(output).shape != batch.y.shape:
            raise RuntimeError("Training requires one logit per routed label")
        if training_loss is None:
            output_loss = F.binary_cross_entropy_with_logits(logits(output), batch.y.float())
        else:
            output_loss = training_loss(batch, output, epoch=epoch, batch_index=index)
        losses = output_loss if isinstance(output_loss, dict) else {"loss": output_loss}
        losses["loss"].backward()
        optimizer.step()
        n = len(batch.rows)
        add_counts(objective, {key: value.detach() * n for key, value in losses.items()}, device)
        per_domain = (batch.domain[:, None] == domains).sum(dim=0)
        domain_rows += per_domain
        if star_positions is not None:
            domain_batches += per_domain > 0
            if n < size:
                tail_rows += per_domain
        if coverage_hook is not None:
            with torch.no_grad():
                add_counts(coverage, coverage_hook(batch), device)
        rows += n
        labels += batch.y.numel()
        updates += 1

    expected = len(train.y) if isinstance(domain_positions, slice) else len(domain_positions)
    if rows != expected or labels != expected * (2 if member.task is None else 1) or not rows:
        raise RuntimeError("Training did not consume the complete routed population")
    member.steps += updates
    member.random_state = exp068.rng_state(device)
    objectives = {key: value.item() / rows for key, value in objective.items()}
    if any(not math.isfinite(value) for value in objectives.values()):
        raise RuntimeError("Nonfinite training objective")
    result = dict(route=member.route, rows=rows, labels=labels, updates=updates,
                  cumulative_updates=member.steps, objective=objectives,
                  domain_rows=domain_rows.tolist())
    if star_positions is not None:
        result.update(pn_domain_batches=domain_batches.tolist(), pn_tail_rows=tail_rows.tolist())
    if coverage_hook is not None:
        result["hard_ticket_coverage"] = {key: value.tolist() for key, value in coverage.items()}
    if stage == "search":
        result["search_diagnostics"] = model.search_diagnostics()
    return dict(result, **clock.finish())


def score_split(members, split, config, device):
    clock = Clock(device)
    memory(device, reset=True)
    scores, detail = evaluate(members, split, config["batch_size"], device)
    if any(value is None or not math.isfinite(value) for value in scores.values()):
        raise RuntimeError("Nonfinite or undefined evaluation metric")
    return scores, dict(detail, **clock.finish(), **memory(device))


def run_epoch(members, train, validation, config, device, stage, epoch, star_positions, log, context):
    clock = Clock(device)
    memory(device, reset=True)
    training = [train_epoch(m, train, config, device, stage, epoch, star_positions) for m in members]
    if sum(route["labels"] for route in training) != train.y.numel():
        raise RuntimeError("The joint epoch must consume both labels of every training row")
    training_cost = dict(clock.finish(), **memory(device))
    scores, validation_cost = score_split(members, validation, config, device)
    emit(log, dict(context, event="epoch", stage=stage, epoch=epoch, training=training,
                   training_cost=training_cost, validation=scores, validation_cost=validation_cost))
    return scores, training_cost, validation_cost


def total_cost(records):
    keys = ("seconds", "accelerator_seconds")
    peaks = ("process_peak_rss_bytes", "accelerator_peak_allocated_bytes",
             "accelerator_peak_reserved_bytes")
    return {
        **{key: math.fsum(record[key] for record in records) for key in keys},
        **{key: max((record[key] for record in records), default=0) for key in peaks},
    }


def fit(module, config, population, train, validation, seed, device, log, candidate):
    context = {"candidate": candidate, "seed": seed}
    has_search = "search_epochs" in config
    stage = "search" if has_search else "final"
    memory(device, reset=True)
    setup_clock = Clock(device)
    members = build_members(module, config, population, train, seed, device, stage)
    identities = [member_identity(member) for member in members]
    setup_cost = dict(setup_clock.finish(), **memory(device))
    emit(log, dict(context, event="fit_start", config=config, members=identities, stage=stage,
                   total_parameters=sum(entry["total_parameters"] for entry in identities),
                   optimizers=[optimizer_settings(member) for member in members], cost=setup_cost))
    star_positions = getattr(module, "iter_train_positions", None)
    search_costs, final_costs, search_validation_costs, final_validation_costs = [], [], [], []
    if has_search:
        for epoch in range(1, config["search_epochs"] + 1):
            _, training, scoring = run_epoch(
                members, train, validation, config, device, stage, epoch, star_positions, log, context
            )
            search_costs.append(training)
            search_validation_costs.append(scoring)
        memory(device, reset=True)
        transition_clock = Clock(device)
        audit = []
        for member in members:
            exp068.restore_rng(member.random_state, device)
            audit.append(member.model.finish_search())
            member.optimizer = member.model.make_optimizer(stage="final", lr=config["lr"])
            if member.optimizer.state:
                raise RuntimeError("MultiFS final Adam must start with empty state")
            member.random_state = exp068.rng_state(device)
        transition = dict(transition_clock.finish(), **memory(device))
        search_costs.append(transition)
        emit(log, dict(context, event="hard_ticket", members=audit, cost=transition,
                       optimizers=[optimizer_settings(member) for member in members]))

    best = None
    weights = None
    curve = []
    extended = False
    stop_reason = "epoch_limit"
    for epoch in range(1, EXTENDED_EPOCHS + 1):
        scores, training, scoring = run_epoch(
            members, train, validation, config, device, "final", epoch, star_positions, log, context
        )
        final_costs.append(training)
        final_validation_costs.append(scoring)
        auc = scores["macro_auc"]
        curve.append(auc)
        if best is None or auc > best["validation"]["macro_auc"]:
            weights = None
            weights = tuple(exp068.cpu_copy(member.model.state_dict()) for member in members)
            state_sha256 = [exp068.state_digest(state) for state in weights]
            best = dict(epoch=epoch, validation=scores, state_sha256=state_sha256,
                        updates=[member.steps for member in members])
            emit(log, dict(context, event="validation_peak", **best))
        if epoch >= config["min_epochs"] and epoch - best["epoch"] >= config["patience"]:
            stop_reason = "patience"
            break
        if epoch == config["max_epochs"]:
            extended = best["epoch"] == epoch
            if extended:
                emit(log, dict(context, event="extend_budget", epoch=epoch, max_epochs=EXTENDED_EPOCHS))
            else:
                break
    if extended and stop_reason == "epoch_limit":
        stop_reason = "extended_epoch_limit"
    summary = dict(
        seed=seed, selection=best, members=identities, last_epoch=epoch, last_validation=scores,
        peak_end_gap=best["validation"]["macro_auc"] - scores["macro_auc"],
        epochs_since_peak=epoch - best["epoch"], stop_reason=stop_reason, extended=extended,
        final_macro_auc_curve=curve,
        cost=dict(setup=setup_cost, search=total_cost(search_costs), final=total_cost(final_costs),
                  search_validation=total_cost(search_validation_costs),
                  final_validation=total_cost(final_validation_costs)),
    )
    emit(log, dict(context, event="fit_complete", **summary))
    return summary, weights


def candidate_score(trajectories):
    if tuple(record["seed"] for record in trajectories) != SEEDS:
        raise RuntimeError("Candidate must cover the five approved seeds in order")
    scores = [record["selection"]["validation"]["macro_auc"] for record in trajectories]
    if not all(math.isfinite(score) for score in scores):
        raise RuntimeError("Candidate has nonfinite Validation scores")
    return math.fsum(scores) / len(SEEDS)


def budget_review(candidates):
    return [candidate["index"] for candidate in candidates
            if sum(run["selection"]["epoch"] == EXTENDED_EPOCHS for run in candidate["seeds"]) >= 2]


def run_candidates(module, configs, population, train, validation, device, log):
    candidates = []
    winner = None
    retained_weights = None
    for index, config in enumerate(configs, start=1):
        trajectories, current_weights = [], []
        for seed in SEEDS:
            summary, weights = fit(module, config, population, train, validation, seed, device, log, index)
            trajectories.append(summary)
            current_weights.append(weights)
            del weights
        score = candidate_score(trajectories)
        candidate = dict(index=index, config=config, score=score, seeds=trajectories)
        candidates.append(candidate)
        emit(log, dict(event="candidate_complete", index=index, config=config, score=score))
        if winner is None or score > winner["score"]:
            winner, retained_weights = candidate, current_weights
        del current_weights
    return candidates, winner, retained_weights


def raw_identity(path):
    attrs = path.stat()
    return [attrs.st_dev, attrs.st_ino, attrs.st_size, attrs.st_mtime_ns, attrs.st_ctime_ns]


def population_identity(args, population, directory):
    cached = read_json(population.path / "manifest.json")
    recorded = read_json(directory / "POPULATION.json")
    expected = population.protocol["datasets"][args.dataset]["source"]
    if (cached != population.manifest or recorded != population.manifest
            or population.manifest["dataset"] != args.dataset
            or population.manifest["features"] != population.features
            or any(expected[key] != value or cached[key] != value
                   for key, value in population.identity.items())):
        raise RuntimeError("Population manifest differs from the verified EXP088 population")
    return dict(
        raw_path=str(args.data.resolve()), raw_identity=raw_identity(args.data),
        cache_path=str(population.path), schema=exp068.cpu_copy(population.features),
        fingerprint=exp068.cpu_copy(population.identity),
    )


def state_digests(states):
    return [exp068.state_digest(state) for state in states]


def verify_group(args, module, population, directory, frozen, freeze_sha256, weights):
    freeze_path = directory / "CONFIGURATION_FROZEN.json"
    if (sha(freeze_path) != freeze_sha256 or read_json(freeze_path) != frozen
            or frozen["model"] != args.model or frozen["dataset"] != args.dataset
            or tuple(frozen["seeds"]) != SEEDS or tuple(args.seeds) != SEEDS
            or frozen["routing"] != module.ROUTING or frozen["protocol"] != PROTOCOL):
        raise RuntimeError("Test gate rejected the frozen group")
    source = source_receipt(args.model, args.config)
    if source != frozen["source"] or read_json(directory / "SOURCE.json") != source:
        raise RuntimeError("Test gate rejected the source or configuration identity")
    if population_identity(args, population, directory) != frozen["population"]:
        raise RuntimeError("Test gate rejected the population identity")
    configs = resolved_configs(args.model, module, args.config)
    candidates = frozen["candidates"]
    actual_review = budget_review(candidates)
    if (len(configs) != len(candidates)
            or any(config != candidate["config"] or index != candidate["index"]
                   or candidate_score(candidate["seeds"]) != candidate["score"]
                   for index, (config, candidate) in enumerate(zip(configs, candidates), start=1))
            or actual_review or actual_review != frozen["budget_review_candidates"]):
        raise RuntimeError("Test gate rejected the candidate matrix or budget")
    winner = max(candidates, key=lambda candidate: candidate["score"])
    if winner["index"] != frozen["winner"] or len(weights) != len(SEEDS):
        raise RuntimeError("Test gate rejected the winning five-seed configuration")
    for run, states in zip(winner["seeds"], weights, strict=True):
        routes = route_keys(module.ROUTING)
        member_routes = [(entry["domain"], entry["task"]) for entry in run["members"]]
        geometry = [entry["geometry"] for entry in run["members"]]
        if (len(states) != len(routes) or member_routes != routes
                or [state_geometry(state) for state in states] != geometry
                or state_digests(states) != run["selection"]["state_sha256"]):
            raise RuntimeError("Test gate rejected the winning RAM state")
    return winner


def restore_members(module, config, population, train, run, states, device):
    members = build_members(module, config, population, train, run["seed"], device, stage=None)
    if [member_identity(member) for member in members] != run["members"]:
        raise RuntimeError("Restored members differ from the frozen route identities")
    for member, state in zip(members, states, strict=True):
        member.model.load_state_dict(state, strict=True)
    if state_digests([member.model.state_dict() for member in members]) != run["selection"]["state_sha256"]:
        raise RuntimeError("Loaded state differs from the frozen RAM state")
    return members


def final_evaluate(args, module, population, train, directory, frozen, freeze_sha256, weights, log):
    if frozen["budget_review_candidates"] or not args.authorize_test:
        status = "BUDGET_REVIEW" if frozen["budget_review_candidates"] else "VALIDATION_ONLY"
        result = dict(status=status, configuration_sha256=freeze_sha256,
                      budget_review_candidates=frozen["budget_review_candidates"])
        write_json(directory / "VALIDATION_ONLY.json", result)
        emit(log, dict(event="validation_only", **result))
        return result

    winner = verify_group(args, module, population, directory, frozen, freeze_sha256, weights)
    identity = frozen["population"]["fingerprint"]
    receipt_path = directory / "TEST_AUTHORIZED.json"
    if receipt_path.exists():
        raise RuntimeError("A Test receipt already exists for this group")
    receipt = dict(
        model=args.model, dataset=args.dataset, protocol=PROTOCOL, seeds=list(SEEDS),
        configuration_sha256=freeze_sha256, source_sha256=frozen["source"]["sha256"],
        winner=winner["index"], config=winner["config"],
        test_split_row_fingerprint=identity["split_row_fingerprints"]["test"],
        test_split_row_id_hash=identity["split_row_id_hashes"]["test"],
        selections=[dict(seed=run["seed"], **run["selection"]) for run in winner["seeds"]],
    )
    endpoints = []
    test = None
    for run, states in zip(winner["seeds"], weights, strict=True):
        memory(args.device, reset=True)
        clock = Clock(args.device)
        members = restore_members(module, winner["config"], population, train, run, states, args.device)
        restoration = dict(clock.finish(), **memory(args.device))
        if test is None:
            write_json(receipt_path, receipt)
            receipt_sha256 = sha(receipt_path)
            emit(log, dict(event="test_authorized", **receipt))
            clock = Clock(args.device)
            memory(args.device, reset=True)
            test = Packed(population.features, population._arrays("test"))
            preprocessing = dict(clock.finish(), **memory(args.device))
            emit(log, dict(event="test_preprocessed", cost=preprocessing))
        scores, evaluation = score_split(members, test, winner["config"], args.device)
        endpoint = dict(
            role="test", model=args.model, dataset=args.dataset, seed=run["seed"],
            candidate=winner["index"], config=winner["config"], selection=run["selection"],
            source_sha256=frozen["source"]["sha256"], test_receipt_sha256=receipt_sha256,
            metrics=scores, cost={"restoration": restoration, "evaluation": evaluation},
        )
        write_json(directory / f"seed_{run['seed']}.json", endpoint)
        emit(log, dict(event="test_endpoint", **endpoint))
        endpoints.append(endpoint)
        del members
    aggregate = {}
    for metric in METRICS:
        values = [endpoint["metrics"][metric] for endpoint in endpoints]
        aggregate[metric] = {"mean": math.fsum(values) / len(SEEDS), "sample_sd": statistics.stdev(values)}
    result = dict(status="COMPLETE", model=args.model, dataset=args.dataset, seeds=list(SEEDS),
                  config=winner["config"], configuration_sha256=freeze_sha256,
                  source_sha256=frozen["source"]["sha256"], test_receipt_sha256=receipt_sha256,
                  test_preprocessing=preprocessing, endpoints=endpoints, aggregate=aggregate,
                  cost={stage: total_cost([endpoint["cost"][stage] for endpoint in endpoints])
                        for stage in ("restoration", "evaluation")})
    write_json(directory / "TEST_SUMMARY.json", result)
    emit(log, dict(event="test_complete", config=winner["config"], aggregate=aggregate))
    return result


def run_group(args, module, command):
    directory = args.output / args.model / args.dataset
    directory.mkdir(parents=True, exist_ok=False)
    log = directory / "events.jsonl"
    try:
        configs = resolved_configs(args.model, module, args.config)
        source = source_receipt(args.model, args.config)
        write_json(directory / "SOURCE.json", source)
        hardware = backend(args.device, args.threads)
        torch.set_default_dtype(torch.float32)
        hardware["versions"] = {name: version(name) for name in ("numpy", "pandas", "scikit-learn")}
        emit(log, dict(event="start", model=args.model, dataset=args.dataset, seeds=list(SEEDS),
                       argv=command, cwd=str(Path.cwd()), hardware=hardware, protocol=PROTOCOL,
                       routing=module.ROUTING, candidates=configs, source_sha256=source["sha256"],
                       authorize_test=args.authorize_test))
        args.cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        raw_before = raw_identity(args.data)
        memory(args.device, reset=True)
        clock = Clock(args.device)
        population = Population(args.dataset, args.data, args.cache_dir)
        arrays = population.fit_arrays()
        train, validation = (Packed(population.features, arrays[split]) for split in ("train", "validation"))
        del arrays
        write_json(directory / "POPULATION.json", population.manifest)
        population_record = population_identity(args, population, directory)
        if raw_before != population_record["raw_identity"]:
            raise RuntimeError("Raw data changed during population preparation")
        emit(log, dict(event="population", identity=population_record,
                       cost=dict(population.cost, preparation=clock.finish(), **memory(args.device))))

        with torch.autocast(device_type=args.device.type, enabled=False):
            candidates, winner, weights = run_candidates(
                module, configs, population, train, validation, args.device, log
            )
            del validation
            frozen = dict(
                model=args.model, dataset=args.dataset, routing=module.ROUTING, seeds=list(SEEDS),
                protocol=PROTOCOL, source=source, population=population_record, candidates=candidates,
                winner=winner["index"], budget_review_candidates=budget_review(candidates),
                tuning_cost={
                    stage: total_cost([
                        run["cost"][stage] for candidate in candidates for run in candidate["seeds"]
                    ])
                    for stage in ("setup", "search", "search_validation", "final", "final_validation")
                },
            )
            freeze_path = directory / "CONFIGURATION_FROZEN.json"
            write_json(freeze_path, frozen)
            freeze_sha256 = sha(freeze_path)
            emit(log, dict(event="configuration_frozen", winner=winner["index"],
                           configuration_sha256=freeze_sha256,
                           budget_review_candidates=frozen["budget_review_candidates"]))
            return final_evaluate(
                args, module, population, train, directory, frozen, freeze_sha256, weights, log
            )
    except BaseException as error:
        failure = dict(
            status="FAILED", error_type=type(error).__name__, error=str(error),
            test_authorized=(directory / "TEST_AUTHORIZED.json").is_file(),
            completed_test_seeds=[seed for seed in SEEDS if (directory / f"seed_{seed}.json").is_file()],
        )
        write_json(directory / "FAILED.json", failure)
        emit(log, dict(event="failed", **failure))
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=UPSTREAM, required=True)
    parser.add_argument("--dataset", choices=("movielens", "kuairand"), required=True)
    for name in ("data", "config", "output", "cache-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs=5, required=True)
    parser.add_argument("--device", type=torch.device, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--authorize-test", action="store_true")
    args = parser.parse_args(argv)
    if not all(path.is_absolute() for path in (args.data, args.config, args.output, args.cache_dir)):
        parser.error("--data, --config, --output and --cache-dir require absolute paths")
    if tuple(args.seeds) != SEEDS:
        parser.error("--seeds must be 2022 2023 2024 2025 2026 in that order")
    if args.device.type != "cuda" or args.device.index is None or args.threads < 1:
        parser.error("Specify a CUDA device index and at least one CPU thread")
    return args


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available() or args.device.index >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {args.device} is unavailable")
    module = importlib.import_module(f".{args.model}", __package__)
    command = [sys.executable, *sys.argv] if argv is None else [sys.executable, *argv]
    return run_group(args, module, command)

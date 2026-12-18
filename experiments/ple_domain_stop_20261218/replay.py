"""Independent, exact-prefix replay of one right-censored physical route."""
import importlib
from importlib.metadata import version
import math
import random
import sys
import time

import numpy as np
import torch

from .history import CAP, DomainStop, TRAIN_FIELDS, domain_auc, domain_metrics, require
from ..ple_protocol_20261218.runner import PhysicalPacked, SourcePLE, SourceMMoE
from ..published_models_20261215.data import exp068
from ..published_models_20261215.runner import Clock, Member, backend, batches, emit, logits
from ..published_models_20261217.runner import member_identity, memory, optimizer_settings, state_digests, train_epoch


def packed_domain(population, d, role):
    require(role in ("train", "validation"), "Only Train and Validation arrays are available")
    arrays = tuple(population._role_array(d, role, name) for name in ("x", "y", "rows"))
    entry = population.manifest["physical_domains"][d]["roles"][role]
    require(len(arrays[0]) == len(arrays[1]) == len(arrays[2]) == entry["rows"]
            and arrays[1].shape == (entry["rows"], 2), "Cached domain role shape mismatch")
    return PhysicalPacked(population.features[d], arrays, d)


def build_member(dataset, arm, model_name, config, schema, train, seed, d, device):
    """Match EXP093 build_members for the actual d without constructing other routes."""
    module = importlib.import_module(f"..published_models_20261217.{model_name}", __package__)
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
                                   train_data=train.batch(slice(None), torch.device("cpu")))
    model = model.to(device=device, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"],
                                 betas=tuple(config["adam_betas"]), eps=config["adam_eps"],
                                 weight_decay=config["adam_weight_decay"])
    return Member(d, d, None, route_seed, model, optimizer,
                  torch.Generator(device="cpu").manual_seed(route_seed), exp068.rng_state(device))


@torch.no_grad()
def score_domain(member, split, config, device):
    """The EXP093 score_split prediction loop on the single physical domain."""
    clock = Clock(device)
    memory(device, reset=True)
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
    require(offset == len(split.y), "Evaluation must score every routed row exactly once")
    values = prediction.cpu().numpy()
    require(np.isfinite(values).all(), "Nonfinite evaluation predictions")
    cost = dict(route=member.route, rows=offset, forwards=forwards, **member_clock.finish())
    start = time.perf_counter()
    d = member.domain
    all_scores = exp068.metrics(split.y.numpy(), values, split.domain.numpy())
    for t in range(2):
        cell = f"d{d}t{t}"
        all_scores[f"{cell}_positive_rate"] = all_scores[f"{cell}_positive"] / all_scores[f"{cell}_count"]
    scores = domain_metrics(all_scores, d)
    require(all(v is not None and math.isfinite(v) for v in scores.values()), "Undefined single-domain metric")
    return scores, dict(member=cost, metrics_seconds=time.perf_counter() - start,
                        **clock.finish(), **memory(device))


class PrefixMismatch(ValueError):
    def __init__(self, field, expected, actual, epoch=None):
        self.detail = dict(field=field, expected=expected, actual=actual, epoch=epoch)
        super().__init__(f"Original identity mismatch at {field}, epoch={epoch}")


def exact(field, expected, actual, epoch=None):
    if isinstance(expected, dict) and isinstance(actual, dict) and expected.keys() == actual.keys():
        for key in expected:
            exact(f"{field}.{key}", expected[key], actual[key], epoch)
    elif expected != actual:
        raise PrefixMismatch(field, expected, actual, epoch)


def replay_domain(group, record, device, threads, log, result):
    """Append aggregate events and keep partial failure information in the caller's result."""
    dataset, arm, model = (record[k] for k in ("dataset", "arm", "model"))
    seed, d = record["seed"], record["physical_domain"]
    ctx = {k: record[k] for k in ("dataset", "arm", "model", "seed", "physical_domain")}
    run, population = group["runs"][seed], group["population"]
    config = run["config"]
    hardware = backend(device, threads)
    torch.set_default_dtype(torch.float32)
    hardware["versions"] = {name: version(name) for name in ("numpy", "pandas", "scikit-learn")}
    result["hardware"] = hardware
    result["environment"] = dict(executable=sys.executable, prefix=sys.prefix, autocast=False,
                                 matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                                 cudnn_tf32=torch.backends.cudnn.allow_tf32,
                                 cudnn_benchmark=torch.backends.cudnn.benchmark)
    result["original_hardware"] = group["hardware"]
    emit(log, dict(ctx, event="start", hardware=hardware, original_hardware=group["hardware"],
                   environment=result["environment"]))
    # A different CUDA index on the same hardware may pass the exact prefix check.
    for key, expected in group["hardware"].items():
        if key != "device":
            exact(f"hardware.{key}", expected, hardware[key])
    memory(device, reset=True)
    clock = Clock(device)
    train = packed_domain(population, d, "train")
    validation = packed_domain(population, d, "validation")
    member = build_member(dataset, arm, model, config, population.features[d], train, seed, d, device)
    identity = member_identity(member)
    initial = state_digests([member.model.state_dict()])[0]
    ordering = dict(route=d, route_seed=member.seed, row_id_sha256=exp068.state_digest(train.rows),
                    initial_generator_sha256=exp068.state_digest(member.generator.get_state()),
                    algorithm="torch.randperm, natural tail", batch_size=config["batch_size"])
    optimizer = optimizer_settings(member)
    roles = population.manifest["physical_domains"][d]["roles"]
    result["initial_identity"] = dict(member=identity, state_sha256=initial, batch_order_identity=ordering,
                                     optimizer=optimizer, roles={role: roles[role] for role in ("train", "validation")},
                                     setup_cost=dict(clock.finish(), **memory(device)))
    emit(log, dict(ctx, event="fit_start", **result["initial_identity"]))
    exact("member", run["members"][d], identity)
    exact("initial_state_sha256", run["initial_state_sha256"][d], initial)
    exact("batch_order_identity", run["batch_order_identity"][d], ordering)
    exact("optimizer", group["fits"][seed]["optimizers"][d], optimizer)
    result["initial_verified"] = True

    curve = result["curve"]
    stop = DomainStop()
    original_L = run["last_epoch"]
    peaks = group["peaks"][seed]
    require(record["status"] == "censored" and original_L < CAP, "Replay requires a censored source history")
    best_hash = None
    with torch.autocast(device_type=device.type, enabled=False):
        for e in range(1, CAP + 1):
            memory(device, reset=True)
            training = train_epoch(member, train, config, device, "final", e, None)
            scores, validation_cost = score_domain(member, validation, config, device)
            terminal = stop.update(e, domain_auc(scores, d))
            entry = dict(epoch=e, training=training, validation=scores, validation_cost=validation_cost,
                         segment="prefix" if e <= original_L else "extension", prefix_verified=False)
            curve.append(entry)
            # Compute hashes on source peak, terminal, or original synchronous peak epochs.
            if stop.b == e or terminal or e in peaks:
                entry["state_sha256"] = state_digests([member.model.state_dict()])[0]
            if stop.b == e:
                best_hash = entry["state_sha256"]
            if e <= original_L:
                reference = run["curve"][e - 1]
                exact("training", {k: reference["training"][d][k] for k in TRAIN_FIELDS},
                      {k: training[k] for k in TRAIN_FIELDS}, e)
                exact("validation", domain_metrics(reference["validation"], d), scores, e)
                if e in peaks:
                    exact("validation_peak.state_sha256", peaks[e]["state_sha256"][d], entry["state_sha256"], e)
                if e == run["selection"]["epoch"]:
                    exact("selection.state_sha256", run["selection"]["state_sha256"][d], entry["state_sha256"], e)
                require(not terminal, "Source stop inside a previously censored prefix")
                entry["prefix_verified"] = True
                result["prefix_verified_epochs"] = e
            else:
                require(result["prefix_verified_epochs"] == original_L, "Extension requires the complete verified prefix")
            emit(log, dict(ctx, event="epoch", **entry))
            if terminal:
                break
    decision = stop.record()
    require(decision["status"] == "covered", f"Source callback unavailable: {decision['reason']}")
    result.update(decision=decision, source_best_state_sha256=best_hash,
                  source_last_state_sha256=entry["state_sha256"],
                  returned_state_sha256=best_hash if decision["branch"] == "patience" else entry["state_sha256"])
    emit(log, dict(ctx, event="fit_complete", **decision, returned_state_sha256=result["returned_state_sha256"]))

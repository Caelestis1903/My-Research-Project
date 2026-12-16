"""SDSP quota training and post-validation search for the EXP068 runner."""

from dataclasses import dataclass
import hashlib
import math
import random
import resource
import time

import numpy as np
import torch

from .. import runner
from . import model


class QuotaSampler:
    def __init__(self, domain, widths):
        self.widths = tuple(widths)
        self.queues = [np.flatnonzero(domain.numpy() == index) for index in range(model.DOMAINS)]
        self.counts = [len(queue) for queue in self.queues]
        self.full_batches = min(count // width for count, width in zip(self.counts, self.widths))
        remaining = [count - self.full_batches * width
                     for count, width in zip(self.counts, self.widths)]
        self.residual_counts = []
        while any(remaining):
            counts = [min(count, width) for count, width in zip(remaining, self.widths)]
            self.residual_counts.append(counts)
            remaining = [count - used for count, used in zip(remaining, counts)]

    def __iter__(self):
        for queue in self.queues:
            np.random.shuffle(queue)
        total = self.full_batches + len(self.residual_counts)
        for offset in range(total):
            positions = np.concatenate([
                queue[offset * width:(offset + 1) * width]
                for queue, width in zip(self.queues, self.widths)
            ])
            if offset < self.full_batches:
                np.random.shuffle(positions)
            yield torch.from_numpy(positions)


class Selector:
    def __init__(self, config):
        self.epsilon = config["selector_epsilon"]
        self.minimum = config["selector_min_epsilon"]
        self.decay = config["selector_decay"]
        self.warmup = config["warmup_epochs"]
        self.interval = config["selection_interval"]
        self.scores = [[None] * model.DOMAINS for _ in range(model.DOMAINS)]
        self.states = [[None] * model.DOMAINS for _ in range(model.DOMAINS)]
        self.window = []

    def observe(self, epoch, aucs, scored, distances, rng):
        self.window.append((epoch, aucs))
        if epoch < self.warmup or (epoch - self.warmup) % self.interval:
            return None, None
        maxima = [max(row) for row in zip(*(scores for _, scores in self.window))]
        before = runner.exp068.cpu_copy({"scores": self.scores, "states": self.states})
        epsilon = self.epsilon
        for target, (sources, reward) in enumerate(zip(scored, maxima)):
            action = len(sources) - 1
            current = self.scores[target][action]
            if current is None or reward > current:
                self.scores[target][action] = reward
                self.states[target][action] = list(sources)
        endpoints = [self.window[0][0], self.window[-1][0]]
        self.window.clear()
        self.epsilon = max(self.minimum, self.epsilon * self.decay)
        pending, actions = [], []
        for target in range(model.DOMAINS):
            draw = rng.random()
            if draw < self.epsilon:
                action = rng.randint(0, model.DOMAINS - 1)
                proposal = model.nearest_domains(distances[target], action)
                branch = "explore"
            else:
                values = self.scores[target]
                action = max(range(model.DOMAINS),
                             key=lambda index: values[index] if values[index] is not None else -math.inf)
                proposal = self.states[target][action]
                branch = "exploit"
            pending.append(list(proposal))
            actions.append(dict(target=target, draw=draw, branch=branch,
                                requested_count=action, realized_state=len(proposal) - 1))
        return pending, {
            "window_epochs": endpoints, "window_max_auc": maxima,
            "epsilon_before": epsilon, "epsilon_after": self.epsilon,
            "before": before,
            "after": runner.exp068.cpu_copy({"scores": self.scores, "states": self.states}),
            "actions": actions, "pending_mask": pending,
        }


@dataclass
class NativeMember(runner.Member):
    sampler: QuotaSampler | None = None
    selector: Selector | None = None
    pending_mask: list | None = None
    prototypes: tuple | None = None
    geometry: dict | None = None
    epoch: int = 0

    def snapshot(self):
        state = super().snapshot()
        state["native"] = runner.exp068.cpu_copy(dict(
            queues=self.sampler.queues, selector=vars(self.selector), epoch=self.epoch,
            pending_mask=self.pending_mask, prototypes=self.prototypes, geometry=self.geometry,
        ))
        return state

    def restore(self, state):
        super().restore(state)
        native = runner.exp068.cpu_copy(state["native"])
        self.sampler.queues = native["queues"]
        vars(self.selector).update(native["selector"])
        self.pending_mask = native["pending_mask"]
        self.prototypes = native["prototypes"]
        self.geometry = native["geometry"]
        self.epoch = native["epoch"]


def build_members(config, population, train, seed, lr, device, cache_dir):
    members = runner.build_members(model, config, population, train, seed, lr, device, cache_dir)
    return [NativeMember(**vars(member), sampler=QuotaSampler(train.domain, member.model.widths),
                         selector=Selector(config)) for member in members]


def train_epoch(member, train, config, device, epoch):
    if epoch != member.epoch + 1:
        raise RuntimeError("SDSP continuation requires the next sequential epoch")
    clock = runner.Clock(device)
    runner.exp068.restore_rng(member.random_state, device)
    if member.pending_mask is not None:
        member.model.set_mask(member.pending_mask)
        member.pending_mask = None
    member.model.train()
    mask = member.model.mask_sets()
    ordered = hashlib.sha256()
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    examples = labels = calls = 0
    domain_counts = torch.zeros(model.DOMAINS, dtype=torch.int64)
    for calls, positions in enumerate(member.sampler, 1):
        real_ids = train.rows[positions].contiguous().numpy().tobytes()
        ordered.update(real_ids)
        domain_counts += torch.bincount(train.domain[positions], minlength=model.DOMAINS)
        batch = train.batch(positions, device, member.task)
        member.optimizer.zero_grad(set_to_none=True)
        loss, bce, reconstruction, prototypes = member.model.training_objective(
            batch, config["prototype_weight"])
        if calls == member.sampler.full_batches:
            member.prototypes = tuple(value.detach() for value in prototypes)
            member.geometry = dict(batch_index=calls, row_id_hash=hashlib.sha256(real_ids).hexdigest(),
                                   mask=mask, pre_update_optimizer_step=member.steps + calls - 1)
        loss.backward()
        member.optimizer.step()
        count = len(positions)
        totals += torch.stack((loss.detach(), bce.detach(), reconstruction.detach())) * count
        examples += count
        labels += batch.y.numel()
    member.steps += calls
    member.epoch = epoch
    member.random_state = runner.exp068.rng_state(device)
    cost = clock.finish()
    values = totals.cpu().tolist()
    if not all(math.isfinite(value) for value in values):
        raise RuntimeError("Nonfinite SDSP training objective")
    actual_counts = domain_counts.tolist()
    if (examples != len(train.y) or labels != len(train.y)
            or actual_counts != member.sampler.counts
            or calls != member.sampler.full_batches + len(member.sampler.residual_counts)):
        raise RuntimeError("SDSP quota stream did not cover the expected Train population")
    return dict(
        route=member.route, rows=examples, labels=labels, optimizer_calls=calls,
        ordered_train_row_id_hash=ordered.hexdigest(), domain_counts=actual_counts,
        full_batches=member.sampler.full_batches, residual_domain_counts=member.sampler.residual_counts,
        objective={key: value / examples for key, value in zip(("loss", "bce", "reconstruction"), values)},
        effective_lr=member.optimizer.param_groups[0]["lr"],
        phase="warmup" if epoch <= config["warmup_epochs"] else "search",
        scored_mask=mask, **cost,
    )


def after_validation(member, scores, device):
    clock = runner.Clock(device)
    runner.exp068.restore_rng(member.random_state, device)
    distances = model.directed_distances(member.prototypes)
    member.geometry["prototype_hash"] = runner.exp068.state_digest(member.prototypes)
    aucs = [scores[f"d{domain}t{member.task}_auc"] for domain in range(model.DOMAINS)]
    mask = member.model.mask_sets()
    member.pending_mask, decision = member.selector.observe(member.epoch, aucs, mask, distances, random)
    member.random_state = runner.exp068.rng_state(device)
    result = dict(last_full_batch=dict(member.geometry), distance_matrix=distances,
                  scored_mask=mask, decision=decision)
    return result, clock.finish()


def describe(member):
    return dict(runner.snapshot_parameters(member), model_metadata={
        "features": [*member.model.sparse, *member.model.dense],
        "train_domain_counts": member.sampler.counts,
        "prototype_widths": list(member.sampler.widths),
        "full_batches": member.sampler.full_batches,
        "residual_domain_counts": member.sampler.residual_counts,
        "updates_per_epoch": member.sampler.full_batches + len(member.sampler.residual_counts),
        "residual_policy": "ordered quota chunks over all remaining real rows",
    })


def fit(config, population, train, validation, seed, lr, device, cache_dir, log, sources, upstream):
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    members = build_members(config, population, train, seed, lr, device, cache_dir)
    build_seconds = time.perf_counter() - start
    builds = [describe(member) for member in members]
    runner.emit(log, dict(event="model_setup", lr=lr, seed=seed, routing=model.ROUTING,
                          members=builds, build_seconds=build_seconds, shuffle=config["shuffle"],
                          source_sha256=sources["sha256"], upstream=upstream, config=config))
    tracker = runner.Selection()
    curve = []
    for epoch in range(1, config["max_epochs"] + 1):
        training = [train_epoch(member, train, config, device, epoch) for member in members]
        scores, evaluation = runner.evaluate(members, validation, config["batch_size"], device)
        for member, record in zip(members, training):
            record["refresh"], record["refresh_cost"] = after_validation(member, scores, device)
        # Proposals update continuation state while the model buffer still carries the scoring mask.
        tracker.update(epoch, scores, members, evaluation=evaluation)
        current = dict(event="validation", seed=seed, lr=lr, epoch=epoch, training=training,
                       metrics=scores, evaluation=evaluation, best_epoch=tracker.best["epoch"],
                       strict_nonimprovements=tracker.bad, plateau_best=None, next_lr=lr)
        runner.emit(log, current)
        curve.append(current)
        if epoch >= config["min_epochs"] and tracker.bad >= config["patience"]:
            break

    routes = [member for record in curve for member in record["training"]]
    evaluations = [record["evaluation"] for record in curve]
    validation_routes = [member for evaluation in evaluations for member in evaluation["members"]]
    cost = dict(
        seconds=time.perf_counter() - start, build_seconds=build_seconds,
        train_seconds=math.fsum(record["seconds"] for record in routes),
        train_accelerator_seconds=math.fsum(record["accelerator_seconds"] for record in routes),
        refresh_seconds=math.fsum(record["refresh_cost"]["seconds"] for record in routes),
        refresh_accelerator_seconds=math.fsum(record["refresh_cost"]["accelerator_seconds"]
                                              for record in routes),
        validation_seconds=math.fsum(record["seconds"] for record in validation_routes)
        + math.fsum(record["metrics_seconds"] for record in evaluations),
        validation_accelerator_seconds=math.fsum(record["accelerator_seconds"]
                                                 for record in validation_routes),
        graph_coverage_accelerator_seconds=0,
        optimizer_calls=sum(member.steps for member in members),
        train_examples=sum(record["rows"] for record in routes),
        train_labels=sum(record["labels"] for record in routes),
        total_parameters=sum(item["total_parameters"] for item in builds),
        trainable_parameters=sum(item["trainable_parameters"] for item in builds),
        accelerator_peak_allocated_bytes=torch.cuda.max_memory_allocated(device)
        if device.type == "cuda" else 0,
        accelerator_peak_reserved_bytes=torch.cuda.max_memory_reserved(device)
        if device.type == "cuda" else 0,
        host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )
    cost["accelerator_seconds"] = math.fsum(
        cost[key] for key in ("train_accelerator_seconds", "refresh_accelerator_seconds",
                              "validation_accelerator_seconds", "graph_coverage_accelerator_seconds"))
    for phase in ("warmup", "search"):
        for field in ("seconds", "accelerator_seconds"):
            cost[f"{phase}_train_{field}"] = math.fsum(
                record[field] for record in routes if record["phase"] == phase)
    chosen = tracker.best
    summary = dict(lr=lr, seed=seed, best_epoch=chosen["epoch"], validation=chosen["validation"],
                   selected_evaluation=chosen["evaluation"], last_epoch=epoch,
                   last_validation=curve[-1]["metrics"], epochs_after_best=epoch - chosen["epoch"],
                   stop_reason="max_budget" if epoch == config["max_epochs"] else "patience",
                   cost=cost, members=builds,
                   selected_state_sha256=[runner.exp068.state_digest(state["model"])
                                          for state in chosen["state"]],
                   selected_masks=[curve[chosen["epoch"] - 1]["training"][i]["scored_mask"]
                                   for i in range(len(members))],
                   validation_curve=curve)
    runner.emit(log, dict(event="fit_complete", **summary))
    return chosen, members, summary

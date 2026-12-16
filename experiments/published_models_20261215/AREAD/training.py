"""Native AREAD warm-up, masked fit and HEMP stages for the frozen runner."""

from copy import deepcopy
from dataclasses import dataclass, field
import math
import resource
import time

import numpy as np
import torch

from ..data import exp068
from ..MGOE._cache import array_hash
from ..runner import Clock
from .augmentation import EXPECTED_DONOR_ROWS, augmented_batch, counterfactual_draws, substream
from .model import DOMAINS, MASK_SHAPES, Dispatch, canonical_mask, mask_receipt, objective


def elapsed(seconds):
    return {"seconds": seconds, "accelerator_seconds": 0.0}


def add_times(costs):
    return {key: math.fsum(cost[key] for cost in costs)
            for key in ("seconds", "accelerator_seconds")}


def stage(name, cost, *, natural_rows=0, counterfactual_rows=0, optimizer_calls=0, forwards=0,
          **details):
    return dict(stage=name, natural_rows=natural_rows, natural_labels=natural_rows,
                counterfactual_rows=counterfactual_rows, counterfactual_labels=counterfactual_rows,
                optimizer_calls=optimizer_calls, forwards=forwards, **cost, **details)


class Objectives:
    def __init__(self):
        self.total = None
        self.weight = 0

    def add(self, values, weight=1):
        row = torch.stack([value.detach() for value in values])
        if self.total is None:
            self.total = row * weight
        else:
            self.total.add_(row, alpha=weight)
        self.weight += weight

    def means(self):
        values = (self.total / self.weight).cpu().tolist()
        if not all(math.isfinite(value) for value in values):
            raise RuntimeError("Nonfinite AREAD probability objective")
        return dict(zip(("loss", "bce", "l2"), values, strict=True))


class DomainSampler:
    """A shuffled domain pool with its exact tail and reproducible cursor."""

    def __init__(self, count, batch_size, seed, stream, domain):
        self.count = count
        self.batch_size = batch_size
        self.rng = substream(seed, stream, domain)
        self.permutation = self.permutation_rng = self.permutation_sha256 = None
        self.cursor = self.cycle = 0

    def next(self):
        if self.permutation is None or self.cursor == self.count:
            self.permutation_rng = deepcopy(self.rng.bit_generator.state)
            self.permutation = self.rng.permutation(self.count)
            self.permutation_sha256 = array_hash(self.permutation)
            self.cursor = 0
            self.cycle += 1
        batch = self.permutation[self.cursor:self.cursor + self.batch_size]
        self.cursor += len(batch)
        return batch

    def snapshot(self):
        return deepcopy(dict(count=self.count, batch_size=self.batch_size, cursor=self.cursor,
                             cycle=self.cycle, permutation_rng=self.permutation_rng,
                             permutation_sha256=self.permutation_sha256,
                             rng=self.rng.bit_generator.state))

    def restore(self, state):
        if (self.count != state["count"] or self.batch_size != state["batch_size"]
                or not 0 <= state["cursor"] <= self.count):
            raise ValueError("AREAD sampler checkpoint pool or cursor differs")
        self.cursor = state["cursor"]
        self.cycle = state["cycle"]
        self.permutation_rng = deepcopy(state["permutation_rng"])
        self.permutation_sha256 = state["permutation_sha256"]
        self.permutation = None
        if self.permutation_rng is not None:
            self.rng.bit_generator.state = self.permutation_rng
            self.permutation = self.rng.permutation(self.count)
            if array_hash(self.permutation) != self.permutation_sha256:
                raise RuntimeError("AREAD sampler permutation changed on restore")
        self.rng.bit_generator.state = deepcopy(state["rng"])


def flat_gates(gates):
    return torch.cat([layer.flatten() for layer in gates])


def layers(flat):
    return (flat[:18].reshape(MASK_SHAPES[1]), flat[18:].reshape(MASK_SHAPES[2]))


class GateWindow:
    def __init__(self, limit):
        self.limit = limit
        self.entries = []

    def add(self, step, domain, rows, gates):
        self.entries.append((step, domain, rows, flat_gates(gates)))
        if len(self.entries) > self.limit:
            self.entries.pop(0)

    def clear(self):
        self.entries.clear()

    def scores(self, domain):
        values = [gates for _, source, _, gates in self.entries if source == domain]
        if not values:
            return None
        return layers(torch.stack(values).mean(dim=0).cpu().numpy())

    def receipt(self, domain, scores, floor):
        support = [(step, rows) for step, source, rows, _ in self.entries if source == domain]
        return dict(
            batches=len(support),
            natural_rows=sum(rows for _, rows in support),
            first_batch=support[0][0] if support else None,
            last_batch=support[-1][0] if support else None,
            **gate_receipt(scores, floor),
        )


def gate_receipt(scores, floor):
    if scores is None:
        return {"gate_sha256": None, "finite_positive_edges": [0, 0]}
    return {
        "gate_sha256": array_hash(np.concatenate([layer.ravel() for layer in scores])),
        "finite_positive_edges": [int((np.isfinite(layer) & (layer > floor)).sum())
                                  for layer in scores],
    }


def gate_cutoff(scores, quantile, floor):
    if scores is None:
        return None
    positives = [layer[np.isfinite(layer) & (layer > floor)] for layer in scores]
    cutoffs = [np.float32(np.quantile(values, quantile)) for values in positives if len(values)]
    return float(min(cutoffs)) if cutoffs else None


def random_bits(rng, probability):
    return tuple(rng.random(shape) < probability for shape in MASK_SHAPES)


def gate_proposal(scores, fraction, rng, config):
    cutoff = gate_cutoff(scores, 1 - fraction, config["positive_gate_floor"])
    if cutoff is not None:
        return (np.zeros(MASK_SHAPES[0], dtype=bool),
                *(np.isfinite(layer) & (layer >= cutoff) for layer in scores),
                np.zeros(MASK_SHAPES[-1], dtype=bool)), cutoff, False
    for _ in range(config["max_proposal_attempts"]):
        mask = canonical_mask(random_bits(rng, fraction))
        if mask[-1].any():
            return mask, None, True
    raise RuntimeError(f"AREAD Bernoulli proposal exhausted at fraction {fraction}")


def perturb(proposal, incumbent, fraction, sigma, rng, config, diagnostic):
    canonical = canonical_mask(proposal)
    # Preserve the raw initial proposal for the release's boundary-inclusive origin count.
    origin = incumbent if incumbent is not None else proposal
    baseline = incumbent if incumbent is not None else canonical
    density = sum(int(edge.sum()) for edge in origin) / sum(math.prod(s) for s in MASK_SHAPES)
    union = tuple(a | b for a, b in zip(origin, proposal, strict=True))
    flip = density > fraction
    redraw = config["perturbation_redraw_attempts"]
    for attempt in range(1, config["max_proposal_attempts"] + 1):
        if (attempt - 1) % redraw == 0:
            q = min(1.0, abs(rng.normal(0, sigma)))
        bits = random_bits(rng, q)
        trial = canonical_mask(tuple((edge ^ bit) if flip else (edge | bit)
                                     for edge, bit in zip(union, bits, strict=True)))
        if trial[-1].any() and any(not np.array_equal(a, b)
                                   for a, b in zip(trial, baseline, strict=True)):
            return trial, {"probability": q, "attempts": attempt, "operation": "xor" if flip else "or",
                           "origin_boundary_inclusive_density": density}
    raise RuntimeError(f"AREAD mask perturbation exhausted after {config['max_proposal_attempts']} "
                       f"attempts ({diagnostic}, fraction={fraction}, sigma={sigma}, "
                       f"origin_density={density}, xor={flip})")


def prune(mask, scores, config):
    floor = config["positive_gate_floor"]
    threshold = gate_cutoff(scores, config["prune_quantile"], floor)
    if threshold is None:
        raise RuntimeError("AREAD candidate pruning received no finite positive gate")
    edges = tuple(edge & np.isfinite(score) & (score >= threshold)
                  for edge, score in zip(mask[1:3], scores, strict=True))
    pruned = canonical_mask((mask[0], *edges, mask[-1]))
    retained = not pruned[-1].any()
    result = mask if retained else pruned
    return result, dict(threshold=threshold, empty_path_retained=retained,
                        **gate_receipt(scores, floor), **mask_receipt(result))


def anneal(config, refresh):
    return (
        config["initial_perturbation_sigma"] * config["perturbation_decay"] ** refresh,
        max(config["active_fraction_floor"],
            config["initial_active_fraction"] * config["active_fraction_decay"] ** refresh),
        max(1, math.floor(config["candidate_count"] * config["candidate_count_decay"] ** refresh)),
    )


def first_minimum(losses):
    return min(range(len(losses)), key=losses.__getitem__)


@dataclass
class Native:
    """Control state layered on the shared model, outer Adam and member RNG snapshot."""

    train: object
    task: int
    seed: int
    dataset: str
    config: dict
    augmentation: object
    natural: tuple = field(init=False)
    generated: tuple = field(init=False)
    schedule: np.ndarray = field(init=False)
    samplers: dict = field(init=False)
    search_rng: np.random.Generator = field(init=False)
    gates: GateWindow = field(init=False)
    epoch_completed: int = 0
    warmup_calls: int = 0
    warmup_completed: bool = False
    refresh_count: int = 0
    last_refresh_batch: int = 0

    def __post_init__(self):
        streams = self.config["streams"]
        size = self.config["batch_size"]
        domains = self.train.domain.numpy()
        self.natural = tuple(np.flatnonzero(domains == domain) for domain in range(DOMAINS))
        self.generated = tuple(self.augmentation.for_domain(domain) for domain in range(DOMAINS))
        natural_counts = [len(rows) for rows in self.natural]
        adaptation_counts = [count + len(generated)
                             for count, generated in zip(natural_counts, self.generated, strict=True)]
        counts = [math.ceil(count / size) for count in natural_counts]
        order = np.repeat(np.arange(DOMAINS), counts)
        self.schedule = substream(self.seed, streams["domain_schedule"]).permutation(order)
        self.schedule_sha256 = array_hash(self.schedule)
        pools = dict(warmup=natural_counts, masked_fit=natural_counts,
                     candidate_adaptation=adaptation_counts, candidate_scoring=natural_counts)
        self.samplers = {
            name: [DomainSampler(count, size, self.seed, streams[name], domain)
                   for domain, count in enumerate(domain_counts)]
            for name, domain_counts in pools.items()
        }
        self.search_rng = substream(self.seed, streams["mask_search"])
        self.gates = GateWindow(self.config["gate_window_batches"])

    def snapshot(self):
        return dict(
            route_seed=self.seed, task=self.task, dataset=self.dataset,
            train_items_sha256=self.augmentation.receipt["item_identity_sha256"],
            augmentation_sha256=self.augmentation.receipt["ordered_source_recipient_sha256"],
            domain_schedule_sha256=self.schedule_sha256,
            warmup_calls=self.warmup_calls, warmup_completed=self.warmup_completed,
            refresh_count=self.refresh_count, last_refresh_batch=self.last_refresh_batch,
            epoch_completed=self.epoch_completed,
            gate_entries=exp068.cpu_copy(self.gates.entries),
            samplers={name: tuple(sampler.snapshot() for sampler in samplers)
                      for name, samplers in self.samplers.items()},
            search_rng=deepcopy(self.search_rng.bit_generator.state),
        )

    def restore(self, state, device):
        if ((state["route_seed"], state["task"], state["dataset"]) != (self.seed, self.task, self.dataset)
                or state["train_items_sha256"] != self.augmentation.receipt["item_identity_sha256"]
                or state["augmentation_sha256"] != self.augmentation.receipt["ordered_source_recipient_sha256"]
                or state["domain_schedule_sha256"] != self.schedule_sha256):
            raise ValueError("AREAD Train augmentation or domain schedule changed on restore")
        self.warmup_calls = state["warmup_calls"]
        self.warmup_completed = state["warmup_completed"]
        self.refresh_count = state["refresh_count"]
        self.last_refresh_batch = state["last_refresh_batch"]
        self.epoch_completed = state["epoch_completed"]
        self.gates.entries = [(step, domain, rows, gate.to(device, copy=True))
                              for step, domain, rows, gate in state["gate_entries"]]
        for name, samplers in self.samplers.items():
            for sampler, saved in zip(samplers, state["samplers"][name], strict=True):
                sampler.restore(saved)
        self.search_rng.bit_generator.state = deepcopy(state["search_rng"])

    def batch(self, stage_name, domain, device, domain_column):
        selected = self.samplers[stage_name][domain].next()
        natural = self.natural[domain]
        if stage_name != "candidate_adaptation":
            return self.train.batch(torch.from_numpy(natural[selected]), device, self.task), 0
        synthetic = selected >= len(natural)
        rows = np.empty_like(selected)
        rows[~synthetic] = natural[selected[~synthetic]]
        rows[synthetic] = self.generated[domain][selected[synthetic] - len(natural)]
        return augmented_batch(self.train, self.task, domain_column, domain, rows, device), int(synthetic.sum())


def update(model, optimizer, batch, domain, *, bagging, candidate=None, collect_gates=False):
    optimizer.zero_grad(set_to_none=True)
    outputs, gates = model.branches(batch, domain, candidate=candidate, warmup=not bagging,
                                    collect_gates=collect_gates)
    losses = objective(model, outputs, batch.y, bagging=bagging)
    losses[0].backward()
    optimizer.step()
    return losses, gates


def warmup(member, native, device):
    model = member.model
    timer = Clock(device)
    objectives = Objectives()
    rows = [0] * DOMAINS
    count = native.config["warmup_batches"]
    first = native.warmup_calls
    for index in range(first, count):
        domain = DOMAINS - 1 - index % DOMAINS
        batch, _ = native.batch("warmup", domain, device, model.domain_column)
        losses, gates = update(model, member.optimizer, batch, domain,
                               bagging=False, collect_gates=True)
        objectives.add(losses)
        rows[domain] += len(batch.rows)
        native.warmup_calls += 1
        native.gates.add(index + 1, domain, len(batch.rows), gates)
    native.warmup_completed = True
    cost = timer.finish()
    return stage("warmup", cost, natural_rows=sum(rows), optimizer_calls=count - first,
                 forwards=count - first, natural_domain_rows=rows, objective=objectives.means(),
                 objective_definition="batch mean probability BCE on averaged heads plus L2")


def inner_adam(model, config):
    return torch.optim.Adam(model.parameters(), lr=config["candidate_lr"],
                            betas=tuple(config["adam_betas"]), eps=config["adam_eps"],
                            weight_decay=config["adam_weight_decay"])


def adapt(model, native, device, domain, mask):
    config = native.config
    steps = config["candidate_update_steps"]
    timer = Clock(device)
    optimizer = inner_adam(model, config)
    objectives = Objectives()
    prunes = []
    examples = generated = 0
    for _ in range(steps):
        batch, synthetic = native.batch("candidate_adaptation", domain, device, model.domain_column)
        losses, gates = update(model, optimizer, batch, domain, bagging=True,
                               candidate=Dispatch.compile(mask, device), collect_gates=True)
        objectives.add(losses)
        examples += len(batch.rows)
        generated += synthetic
        mask, receipt = prune(mask, layers(flat_gates(gates).cpu().numpy()), config)
        prunes.append(receipt)
    cost = timer.finish()
    return mask, stage("candidate_adaptation", cost, natural_rows=examples - generated,
                       counterfactual_rows=generated, optimizer_calls=steps, forwards=steps,
                       objective=objectives.means(), pruning=prunes,
                       objective_definition="batch mean per-branch probability BCE plus L2")


@torch.no_grad()
def score(model, native, device, domain, mask):
    timer = Clock(device)
    steps = native.config["candidate_score_steps"]
    dispatch = Dispatch.compile(mask, device)
    objectives = Objectives()
    rows = 0
    for _ in range(steps):
        batch, _ = native.batch("candidate_scoring", domain, device, model.domain_column)
        outputs, _ = model.branches(batch, domain, candidate=dispatch)
        objectives.add(objective(model, outputs, batch.y, bagging=False))
        rows += len(batch.rows)
    cost = timer.finish()
    return stage("candidate_scoring", cost, natural_rows=rows, forwards=steps,
                 objective=objectives.means(),
                 objective_definition="mean of batch BCE on averaged heads plus L2")


def combine_stages(name, records, **details):
    forwards = sum(record["forwards"] for record in records)
    objective_record = None
    if forwards and all("objective" in record for record in records):
        objective_record = {key: math.fsum(record["objective"][key] * record["forwards"]
                                           for record in records) / forwards
                            for key in records[0]["objective"]}
    return stage(name, add_times(records),
                 **{key: sum(record[key] for record in records)
                    for key in ("natural_rows", "counterfactual_rows", "optimizer_calls", "forwards")},
                 **({"objective": objective_record} if objective_record is not None else {}),
                 **details)


def refresh_masks(member, native, device, epoch, next_step, held_domain, journal):
    model = member.model
    config = native.config
    timer = Clock(device)
    refresh = native.refresh_count + 1
    sigma, fraction, candidates = anneal(config, refresh)
    selected, adaptations, scores, domains = [], [], [], []
    anchor = {key: value.detach().clone() for key, value in model.state_dict().items()}
    try:
        for domain in range(DOMAINS):
            gate_means = native.gates.scores(domain)
            gate_support = native.gates.receipt(domain, gate_means, config["positive_gate_floor"])
            incumbent = model.committed_mask(domain) if refresh > 1 else None
            masks, records, losses = [], [], []
            for candidate in range(candidates):
                diagnostic = f"route={member.route}, refresh={refresh}, domain={domain}, candidate={candidate}"
                proposal, cutoff, fallback = gate_proposal(gate_means, fraction, native.search_rng, config)
                mask, change = perturb(proposal, incumbent, fraction, sigma, native.search_rng,
                                       config, diagnostic)
                initial = mask_receipt(mask)
                model.load_state_dict(anchor)
                trained_mask, adaptation = adapt(model, native, device, domain, mask)
                scoring = score(model, native, device, domain, trained_mask)
                loss = scoring["objective"]["loss"]
                record = dict(
                    candidate=candidate, proposal_gate_cutoff=cutoff, fallback_bernoulli=fallback,
                    initial_mask=initial, perturbation=change, candidate_loss=loss,
                    final_mask=mask_receipt(trained_mask), adaptation=adaptation, scoring=scoring)
                journal("aread_candidate", route=member.route, epoch=epoch, refresh=refresh,
                        next_global_masked_batch=next_step, domain=domain, **record)
                adaptations.append(adaptation)
                scores.append(scoring)
                masks.append(trained_mask)
                records.append(record)
                losses.append(loss)
            winner = first_minimum(losses)
            selected.append(masks[winner])
            domains.append(dict(domain=domain, gate_window=gate_support,
                                incumbent=mask_receipt(incumbent) if incumbent is not None else None,
                                gate_fallback=records[0]["fallback_bernoulli"],
                                candidates=records, candidate_losses=losses, selected_candidate=winner,
                                final_mask=mask_receipt(masks[winner])))
    finally:
        model.load_state_dict(anchor)
        model.zero_grad(set_to_none=True)
    model.install_masks(selected)
    native.refresh_count = refresh
    native.last_refresh_batch = next_step
    native.gates.clear()
    full_cost = timer.finish()
    separate_cost = add_times([*adaptations, *scores])
    overhead = {key: max(0.0, value - separate_cost[key]) for key, value in full_cost.items()}
    bookkeeping = stage("mask_refresh", overhead, route=member.route, epoch=epoch, refresh=refresh,
                        next_global_masked_batch=next_step, held_outer_domain=held_domain,
                        gate_window_source="warmup" if refresh == 1 else "natural_masked_fit",
                        initial_active_fraction=fraction, perturbation_sigma=sigma,
                        candidate_count=candidates, paper_interlevel_target=config["paper_interlevel_target"],
                        domains=domains)
    journal("aread_refresh", **bookkeeping)
    return [
        bookkeeping,
        combine_stages("candidate_adaptation", adaptations, refresh=refresh,
                       pruning_steps=sum(len(item["pruning"]) for item in adaptations)),
        combine_stages("candidate_scoring", scores, refresh=refresh),
    ]


def is_refresh(step, config):
    return step == 1 or step % config["refresh_interval"] == 0


def is_window(step, config):
    return 0 < config["refresh_interval"] - step % config["refresh_interval"] <= config["gate_window_batches"]


def create_native(member, train, config, dataset, items, *, check_support=True):
    started = time.perf_counter()
    expected = EXPECTED_DONOR_ROWS[dataset][member.task] if check_support else None
    copies = counterfactual_draws(
        dataset, train.rows.numpy(), train.domain.numpy(), train.y[:, member.task].numpy(),
        items, member.seed, config["streams"]["augmentation"], fraction=config["augmentation_fraction"],
        expected_support=expected,
    )
    native = Native(train, member.task, member.seed, dataset, config, copies)
    cost = elapsed(time.perf_counter() - started)
    return native, stage("augmentation_construction", cost,
                         natural_rows_examined=len(train.rows), natural_labels_examined=len(train.rows),
                         **copies.receipt)


def train_epoch(member, train, positions, config, device, epoch, *, dataset, items,
                journal, shared_stages=(), check_support=True):
    model = member.model
    if member.domain is not None or member.task not in (0, 1) or positions != slice(None):
        raise ValueError("AREAD requires a whole-Train, single-task MDR member")
    model.train()
    exp068.restore_rng(member.random_state, device)
    stages = list(shared_stages)
    native = getattr(model, "native", None)
    if native is None:
        native, construction = create_native(member, train, config, dataset, items,
                                             check_support=check_support)
        pending = model.__dict__.pop("_pending_native", None)
        if pending is not None:
            native.restore(pending, device)
        model.native = native
        stages.append(construction)
        journal("aread_stage", epoch=epoch, route=member.route, **construction)
    if epoch != native.epoch_completed + 1:
        raise RuntimeError(f"AREAD route {member.route} expected epoch {native.epoch_completed + 1}")
    if not native.warmup_completed:
        prefit = warmup(member, native, device)
        stages.append(prefit)
        journal("aread_stage", epoch=epoch, route=member.route, **prefit)

    masked_costs = []
    objectives = Objectives()
    batch_counts, row_counts, tail_counts = ([0] * DOMAINS for _ in range(3))
    timer = Clock(device)
    for domain in native.schedule:
        domain = int(domain)
        step = member.steps + 1
        # Draw the held natural batch before HEMP. Auxiliary samplers have their own cursors.
        batch, _ = native.batch("masked_fit", domain, device, model.domain_column)
        if is_refresh(step, config):
            masked_costs.append(timer.finish())
            stages.extend(refresh_masks(member, native, device, epoch, step, domain, journal))
            timer = Clock(device)
        collect = is_window(step, config)
        losses, gates = update(model, member.optimizer, batch, domain,
                               bagging=True, collect_gates=collect)
        rows = len(batch.rows)
        objectives.add(losses, weight=rows)
        if collect:
            native.gates.add(step, domain, rows, gates)
        member.steps = step
        row_counts[domain] += rows
        batch_counts[domain] += 1
        if rows < config["batch_size"]:
            tail_counts[domain] += rows
    masked_costs.append(timer.finish())
    fit_samplers = native.samplers["masked_fit"]
    if (row_counts != [len(rows) for rows in native.natural]
            or any(sampler.cycle != epoch or sampler.cursor != sampler.count for sampler in fit_samplers)):
        raise RuntimeError("AREAD masked fit did not cover the natural Train population exactly once")
    native.epoch_completed = epoch
    member.random_state = exp068.rng_state(device)
    return dict(
        route=member.route, rows=sum(row_counts), labels=sum(row_counts),
        optimizer_calls=len(native.schedule), objective=objectives.means(),
        effective_lr=member.optimizer.param_groups[0]["lr"], **add_times(masked_costs),
        native_stages=stages, refresh_cost=add_times(stages),
        natural_domain_rows=row_counts, natural_domain_batches=batch_counts,
        natural_domain_tail_rows=tail_counts, domain_schedule_sha256=native.schedule_sha256,
        natural_domain_permutation_sha256=[sampler.permutation_sha256 for sampler in fit_samplers],
        next_global_masked_batch=member.steps + 1,
        stream_ids=dict(config["streams"]),
        resource_sample=memory_sample(device),
    )


def memory_sample(device):
    result = dict(host_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        result.update(accelerator_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      accelerator_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                      device_resident_bytes=total - free, device_cuda_usable_bytes=total)
    return result

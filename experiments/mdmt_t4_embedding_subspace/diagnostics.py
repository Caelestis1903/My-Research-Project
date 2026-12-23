"""Train-batch-only geometry, dose, support and cost receipts.

Statistics are accumulated on device and copied to the host once per epoch.
They never participate in the training loss or consume a random stream.
"""
from contextlib import contextmanager
import math
import time

import torch
from torch.nn import functional as F

from .directions import backup_persistence


DOSE_EDGES = {
    "raw_grad_norm": (1e-12, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, .1, 1.),
    "native_length": (1e-8, 1e-6, 1e-4, .001, .01, .025, .05, .1, .25, .5, 1., 2., 4., 8.),
    "actual_length": (1e-8, 1e-6, 1e-4, .001, .01, .025, .05, .1, .25, .5, 1., 2., 4., 8.),
    "relative_length": (.001, .01, .1, .25, .5, .75, .9, .99, 1.000001, 1.25, 1.5, 2., 4., 8.),
}
FREQUENCIES = ((0, 1, "0"), (1, 2, "1"), (2, 10, "2_9"), (10, 100, "10_99"),
               (100, 1000, "100_999"), (1000, None, "1000_plus"))


def ratio(num, den):
    return torch.where(den > 0., num / torch.where(den > 0., den, 1.), torch.nan)


def source_cosines(history):
    m = (history.M / history.N.clamp_min(1e-12)[:, None, None]).reshape(3, 2, history.fields, 16)
    n = m.norm(dim=-1)
    cosine = ratio((m[:, 0] * m[:, 1]).sum(dim=-1), n[:, 0] * n[:, 1]).clamp(-1., 1.)
    return torch.where((n > 1e-12).all(dim=1), cosine, torch.nan)


class MetricBank:
    """Accumulate sums and defined support by domain and optional subaxis."""
    def __init__(self, device, width):
        self.device = device
        self.width = width
        self.names = None
        self.sums = self.counts = None

    def add(self, masks, metrics):
        names = tuple(metrics)
        if self.names is None:
            self.names = names
            shape = (3, self.width, len(names))
            self.sums = torch.zeros(shape, device=self.device, dtype=torch.float64)
            self.counts = torch.zeros_like(self.sums)
        elif self.names != names:
            raise ValueError("T4 diagnostic schema changed within epoch")
        stacked = torch.stack(tuple(metrics.values()), dim=-1).reshape(len(masks.T), -1).float()
        defined = torch.isfinite(stacked)
        # FP32 batch reductions are diagnostic only. The epoch accumulators
        # retain FP64 sums, including exact per-batch integer counts.
        self.sums.add_((masks @ torch.where(defined, stacked, 0.)).reshape_as(self.sums))
        self.counts.add_((masks @ defined.float()).reshape_as(self.counts))

    def records(self, counts, axis, labels=None):
        if self.names is None:
            return []
        sums = torch.cat((self.sums.sum(dim=0, keepdim=True), self.sums)).cpu().tolist()
        defined = torch.cat((self.counts.sum(dim=0, keepdim=True), self.counts)).cpu().tolist()
        result = []
        for d, total, domain_sums, domain_counts in zip(("all", 0, 1, 2), counts, sums, defined, strict=True):
            for f, (field_sums, field_counts) in enumerate(zip(domain_sums, domain_counts, strict=True)):
                metrics = {}
                for name, value, n in zip(self.names, field_sums, field_counts, strict=True):
                    n = int(n)
                    if not math.isfinite(value) or n < 0 or n > total:
                        raise ValueError(f"Invalid T4 diagnostic support for {name}")
                    metrics[name] = dict(n=n, mean=value / n if n else None, sum=value, undefined=total - n)
                row = dict(d=d, rows=total, metrics=metrics)
                if axis == "field":
                    row.update(field_index=f, field=labels[f])
                elif axis == "task":
                    row.update(t=f)
                result.append(row)
        return result


class Diagnostics:
    def __init__(self, config, device):
        self.config = config
        self.device = torch.device(device)
        self.fields = config["non_domain_width"] // 16
        self.field_names = None
        self.dose = MetricBank(self.device, 1)
        self.geometry = MetricBank(self.device, self.fields)
        self.cells = MetricBank(self.device, 2)
        self.counts = torch.zeros(3, device=self.device, dtype=torch.float64)
        self.edges = {name: torch.tensor(edges, device=self.device, dtype=torch.float32) for name, edges in DOSE_EDGES.items()}
        self.hist = {name: torch.zeros((3, len(edges)), device=device, dtype=torch.float64)
                     for name, edges in self.edges.items()}
        self.arrival_counts = torch.zeros((2, self.fields), device=device, dtype=torch.long)
        self.arrival_step_sum = torch.zeros_like(self.arrival_counts)
        self.arrival_first = torch.full_like(self.arrival_counts, torch.iinfo(torch.long).max)
        self.arrival_last = torch.zeros_like(self.arrival_counts)
        self.samples = []
        self.host_times = {}
        self.events = {}
        self.state_bytes_by_tensor = {}
        self.work = dict(updates=0, rows=0, embedding_forwards=0, fast_lookups=0, post_lookups=0,
                         natural_forwards=0, student_clean_forwards=0, perturbed_forwards=0, probe_forwards=0,
                         probe_vjps=0, source_vjps=0, backward_calls=0, ema_fast_updates=0, ema_teacher_updates=0)

    @contextmanager
    def time(self, name):
        """Measure host dispatch and, on CUDA, stream elapsed time separately."""
        events = self.device.type == "cuda"
        if events:
            start = torch.cuda.Event(enable_timing=True)
            finish = torch.cuda.Event(enable_timing=True)
            start.record()
        before = time.perf_counter()
        try:
            yield
        finally:
            self.host_times[name] = self.host_times.get(name, 0.) + time.perf_counter() - before
            if events:
                finish.record()
                self.events.setdefault(name, []).append((start, finish))

    @torch.no_grad()
    def add(self, *, geometry, visit, history, masks, domains, embedding, perturbed,
            gradient, scale, logits, y, p_target, adv, weight, step=None):
        g = geometry
        self.field_names = history.field_names
        width = self.config["non_domain_width"]
        mask_float = masks.float()
        self.counts.add_(mask_float.sum(dim=1))
        nominal = self.config["eps_rel"] * scale.flatten()
        observed = (perturbed[:, :width].detach() - embedding[:, :width].detach()).norm(dim=1)
        grad_norm = gradient.norm(dim=1)
        relative = ratio(g.actual_length, nominal)
        gap = (g.target_length - g.actual_length).abs()
        dose = dict(raw_grad_norm=grad_norm, native_length=g.native_length, actual_length=g.actual_length,
                    relative_length=relative, native_relative_length=ratio(g.native_length, nominal),
                    observed_length=observed, nominal_length=nominal, target_length=g.target_length,
                    clamped=g.clamped, exact_zero=g.zero, actual_nonzero=g.actual_length > 0.,
                    changed=g.changed, cosine=g.cosine, row_fallback=g.row_fallback, ready=g.ready.expand_as(g.zero),
                    length_mismatch=g.length_mismatch, length_gap=gap,
                    mismatch_gap=torch.where(g.length_mismatch, gap, 0.), exceeds_nominal=g.actual_length > nominal)
        self.dose.add(mask_float, dose)
        for name, edges in self.edges.items():
            self.hist[name].add_(mask_float @ (dose[name][:, None] < edges).float())

        radius = g.radius.reshape(len(g.radius), self.fields, 16)
        r_norm = radius.norm(dim=-1)
        energy = ratio(r_norm.square(), g.actual_length[:, None].square())
        native_energy = ratio(g.native_field_norm.square(), g.native_length[:, None].square())
        projection = (radius * g.axis).sum(dim=-1)
        parallel_share = ratio(projection.square(), r_norm.square()).clamp(0., 1.)
        axis_usable = g.available & ~g.axis_zero
        parallel_share = torch.where(axis_usable, parallel_share, torch.nan)
        pre_parallel = ratio(g.parallel.norm(dim=-1).square(), g.native_field_norm.square()).clamp(0., 1.)
        pre_parallel = torch.where(axis_usable, pre_parallel, torch.nan)
        changed_gain = (g.gain_a != 1.) | (g.gain_b != 1.)
        effective = changed_gain & ~g.row_fallback[:, None]
        fields = dict(
            history_norm=g.history_norm, native_field_length=g.native_field_norm, actual_field_length=r_norm,
            native_field_energy=native_energy, field_energy=energy,
            native_parallel_share=pre_parallel, native_orthogonal_share=1. - pre_parallel,
            parallel_share=parallel_share, orthogonal_share=1. - parallel_share,
            parallel_energy=energy * parallel_share, orthogonal_energy=energy * (1. - parallel_share),
            task_proxy_cosine=source_cosines(history)[domains], source_zero_count=g.source_zero,
            mapped=visit.mapped, prior_visits=visit.counts, train_frequency=visit.frequency,
            visited_twice=visit.counts >= 2, available=g.available, valid=g.valid,
            axis_rank=axis_usable, effective_rank=effective, gain_a=g.gain_a, gain_b=g.gain_b,
            # Multiplication preserves NA for every zero-radius denominator,
            # even when a particular fallback or invalidity flag is false.
            fallback=~effective, fallback_energy=energy * (~effective),
            fallback_native_energy=native_energy * (~effective),
            unavailable_energy=energy * (~g.available), invalid_energy=energy * (~g.valid),
        )
        reasons = dict(warmup=g.warmup.expand_as(g.available), unmapped=~visit.mapped,
                       sparse=visit.mapped & (visit.counts < 2), small_history=~g.history_ok,
                       tiny_field=~g.field_nonzero, zero_axis=g.axis_zero,
                       degenerate=g.available & g.degenerate, clamp=g.clamped[:, None].expand_as(g.available),
                       zero_gradient=g.zero[:, None].expand_as(g.available),
                       unit_gain=g.valid & ~changed_gain, row_fallback=g.row_fallback[:, None].expand_as(g.available))
        for reason, flag in reasons.items():
            fields[f"fallback_{reason}"] = flag
            fields[f"fallback_{reason}_energy"] = energy * flag
        for lower, upper, label in FREQUENCIES:
            group = visit.mapped & (visit.frequency >= lower)
            if upper is not None:
                group = group & (visit.frequency < upper)
            fields[f"frequency_{label}"] = group
            fields[f"frequency_{label}_twice"] = group & (visit.counts >= 2)
            fields[f"frequency_{label}_available"] = group & g.available
            fields[f"frequency_{label}_fallback"] = group & ~effective
            # These are row-exposure statistics stratified by domain and
            # Train frequency. Unique table-row arrivals are recorded from
            # the deduplicated commit separately, including cross-domain IDs.
            if step is not None:
                reaches_two = group & (visit.counts == 1)
                fields[f"frequency_{label}_reaches_two"] = reaches_two
                fields[f"frequency_{label}_reaches_two_step"] = torch.where(reaches_two, float(step), torch.nan)
        if history.backup:
            displacement, source, pooled, omega = backup_persistence(history)
            fields.update(displacement_persistence=displacement.expand_as(r_norm),
                          source_persistence_t0=source.reshape(3, 2, -1)[:, 0][domains],
                          source_persistence_t1=source.reshape(3, 2, -1)[:, 1][domains],
                          pooled_persistence=pooled.expand_as(r_norm),
                          shrink_t0=omega.reshape(3, 2)[:, 0][domains, None].expand_as(r_norm),
                          shrink_t1=omega.reshape(3, 2)[:, 1][domains, None].expand_as(r_norm))
            gain = torch.maximum(g.gain_a, g.gain_b)
            for lower, upper in ((1., 1.25), (1.25, 1.5), (1.5, 1.75), (1.75, 2.000001)):
                fields[f"gain_bin_{lower}_{upper}"] = (gain >= lower) & (gain < upper)
        self.geometry.add(mask_float, fields)

        supervised = F.binary_cross_entropy_with_logits(logits.detach(), y, reduction="none")
        consistency = F.binary_cross_entropy_with_logits(adv.detach(), p_target, reduction="none")
        entropy = -(torch.special.xlogy(p_target, p_target) + torch.special.xlogy(1. - p_target, 1. - p_target))
        weighted = weight * consistency
        self.cells.add(mask_float, dict(supervised_bce=supervised, consistency_bce=consistency,
                                         weighted_consistency=weighted, total_loss=supervised + weighted,
                                         student_target_entropy=entropy, consistency_minus_entropy=consistency - entropy,
                                         absolute_prediction_difference=(adv.detach().sigmoid() - p_target).abs()))
        self.work["rows"] += len(g.radius)
        for count in ("embedding_forwards", "fast_lookups", "natural_forwards", "student_clean_forwards",
                      "perturbed_forwards", "probe_forwards", "probe_vjps"):
            self.work[count] += 1

    @torch.no_grad()
    def committed(self, history, arrivals, step, support=None, X=None):
        if self.work["updates"] == 0:
            # All committed-history tensors keep their storage across updates.
            # Count each allocation once, including mapping and frequency.
            counted = set()
            for name, tensor in vars(history).items():
                if isinstance(tensor, torch.Tensor):
                    storage = tensor.untyped_storage()
                    key = (tensor.device, storage.data_ptr())
                    self.state_bytes_by_tensor[name] = 0 if key in counted else storage.nbytes()
                    counted.add(key)
        self.arrival_counts.add_(arrivals)
        self.arrival_step_sum.add_(arrivals * step)
        self.arrival_first.copy_(torch.where(arrivals > 0, self.arrival_first.clamp_max(step), self.arrival_first))
        self.arrival_last.copy_(torch.where(arrivals > 0, step, self.arrival_last))
        for count in ("updates", "backward_calls", "ema_fast_updates", "ema_teacher_updates"):
            self.work[count] += 1
        if support is not None:
            self.work["source_vjps"] += 6
            self.work["post_lookups"] += int(history.backup)
            current = dict(step=step, clock=history.clock, support=support.clone(),
                           X_norm=X.norm(dim=-1), M_norm=history.M.norm(dim=-1), A=history.A.clone(),
                           N=history.N.clone(), nonempty=history.nonempty.clone(), last=history.last.clone(),
                           ready=history.ready(), task_proxy_cosine=source_cosines(history))
            if history.backup:
                displacement, source, pooled, omega = backup_persistence(history)
                current.update(H_norm=history.H.norm(dim=-1), J=history.J.clone(), A_global=history.A_global.clone(),
                               displacement_persistence=displacement, source_persistence=source,
                               pooled_persistence=pooled, shrink=omega)
            self.samples.append(current)

    def records(self):
        """Return JSON-safe epoch records, including support for every average."""
        state_receipt = dict(state_bytes=sum(self.state_bytes_by_tensor.values()),
                             state_bytes_by_tensor=dict(self.state_bytes_by_tensor))
        if self.work["rows"] == 0:
            return dict(dose=[], geometry=[], cells=[], sources=dict(samples=[], arrivals=[]), timing={},
                        work=dict(self.work, main_forward_calls=0, teacher_forwards=0), **state_receipt)
        counts = [int(n) for n in self.counts.cpu().tolist()]
        counts = [sum(counts), *counts]
        dose = self.dose.records(counts, None)
        geometry = self.geometry.records(counts, "field", self.field_names)
        cells = self.cells.records(counts, "task")
        for name, values in self.hist.items():
            cumulative = torch.cat((values.sum(dim=0, keepdim=True), values)).cpu().tolist()
            for row, bins, n in zip(dose, cumulative, counts, strict=True):
                bins = [0, *(int(value) for value in bins), n]
                counts_by_bin = [b - a for a, b in zip(bins[:-1], bins[1:], strict=True)]
                if any(c < 0 for c in counts_by_bin):
                    raise ValueError(f"Invalid T4 histogram for {name}")
                row.setdefault("histograms", {})[name] = dict(edges=list(DOSE_EDGES[name]), counts=counts_by_bin)

        arrivals = []
        for field, values in enumerate(zip(self.arrival_counts.T.cpu().tolist(), self.arrival_step_sum.T.cpu().tolist(),
                                           self.arrival_first.T.cpu().tolist(), self.arrival_last.T.cpu().tolist(), strict=True)):
            for threshold, (count, step_sum, first, last) in enumerate(zip(*values, strict=True), 1):
                arrivals.append(dict(field=self.field_names[field], field_index=field, threshold=threshold,
                                     count=count, mean_step=step_sum / count if count else None,
                                     first_step=first if count else None, last_step=last if count else None))
        samples = [{k: _json(v) for k, v in sample.items()} for sample in self.samples]
        timings = {name: dict(host_seconds=value) for name, value in self.host_times.items()}
        for name, events in self.events.items():
            timings[name]["cuda_seconds"] = math.fsum(start.elapsed_time(end) for start, end in events) / 1000.
        work = dict(self.work, main_forward_calls=self.work["natural_forwards"] + self.work["student_clean_forwards"]
                    + self.work["perturbed_forwards"] + self.work["probe_forwards"], teacher_forwards=0)
        return dict(dose=dose, geometry=geometry, cells=cells, sources=dict(samples=samples, arrivals=arrivals),
                    timing=timings, work=work, **state_receipt)


def _json(value):
    if isinstance(value, torch.Tensor):
        return _json(value.detach().cpu().tolist())
    if isinstance(value, list):
        return [_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value

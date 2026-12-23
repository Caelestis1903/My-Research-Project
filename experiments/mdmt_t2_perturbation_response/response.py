"""Detached historical response selection and strength-matched outer VAT."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch
from torch.nn import functional as F


MIN_SCALE = 1e-6
MIN_SUPPORT = 32
MIN_NORM = 1e-6
MIN_KL = 1e-12
HISTOGRAM_EDGES = 2049


def require_tensor(condition, message):
    """Raise on invalid numerical input, without a CUDA host round trip."""
    torch._assert_async(condition, message)


@dataclass
class Choice:
    observation: torch.Tensor
    score: torch.Tensor
    valid: torch.Tensor
    scale: torch.Tensor
    local_ready: torch.Tensor
    pooled_ready: torch.Tensor
    ready: torch.Tensor
    low_norm: torch.Tensor
    cosine: torch.Tensor
    teacher_used: torch.Tensor
    shuffled: torch.Tensor
    shuffle_eligible: torch.Tensor
    singleton: torch.Tensor


@dataclass
class Match:
    weight: torch.Tensor
    entropy: torch.Tensor
    bce: torch.Tensor
    kl: torch.Tensor
    center: torch.Tensor
    effective: torch.Tensor
    insufficient_kl: torch.Tensor
    residual: torch.Tensor
    tolerance: torch.Tensor


@torch.no_grad()
def batch_medians(observation, masks, nonzero):
    """Six domain/task groups and two task pools, using the lower median."""
    membership = torch.cat((masks, torch.ones_like(masks[:1])), dim=0)
    support = (membership & nonzero[None, :]).sum(dim=1)
    values = observation.T[None, :, :].expand(4, -1, -1)
    values = values.masked_fill(~(membership & nonzero[None, :])[:, None, :], float("inf"))
    sorted_values = values.sort(dim=-1).values
    indices = ((support - 1).clamp_min(0) // 2)[:, None, None].expand(-1, 2, -1)
    medians = sorted_values.gather(-1, indices).squeeze(-1)
    enough = (support >= MIN_SUPPORT)[:, None].expand(-1, 2)
    return torch.where(enough, medians, torch.zeros_like(medians)), enough


class ScaleHistory:
    """Read committed statistics only. New values are returned, then committed."""
    def __init__(self, device):
        self.count = torch.zeros((4, 2), dtype=torch.int64, device=device)
        self.median = torch.zeros((4, 2), dtype=torch.float32, device=device)

    @torch.no_grad()
    def scales(self, domains, pooled_only):
        ready = self.count >= 2
        local = ready[domains]
        pool = ready[3].expand_as(local)
        if pooled_only:
            local = torch.zeros_like(local)
        use_pool = ~local & pool
        scale = torch.where(local, self.median[domains], self.median[3])
        return scale.clamp_min(MIN_SCALE), local, use_pool

    @torch.no_grad()
    def propose(self, observation, masks, nonzero):
        batch, supported = batch_medians(observation, masks, nonzero)
        next_median = torch.where(self.count == 0, batch, .9 * self.median + .1 * batch)
        return (self.count + supported, torch.where(supported, next_median, self.median))

    def commit(self, proposed):
        self.count, self.median = proposed


@torch.no_grad()
def shuffle_teacher(teacher, masks, eligible, config, epoch, step):
    """Private PCG64 cyclic shifts of complete two-task vectors within domains."""
    support = masks & eligible[None, :]
    counts = support.sum(dim=1)
    shifts = []
    for d, n in enumerate(counts.cpu().tolist()):
        if n < 2:
            shifts.append(0)
            continue
        key = f"T2|shuffle|{config['dataset']}|{config['seed']}|{epoch}|{step}|{d}"
        seed = int.from_bytes(sha256(key.encode("utf-8")).digest()[:8], "little")
        shifts.append(int(np.random.Generator(np.random.PCG64(seed)).integers(1, n)))

    rows = torch.arange(len(teacher), device=teacher.device)
    # Fixed-size sorting avoids dynamic CUDA allocations for per-domain lists.
    permutation = torch.where(support, rows, len(rows)).argsort(dim=1)
    offset = torch.tensor(shifts, device=teacher.device)[:, None]
    count = counts[:, None]
    source_position = torch.where(rows < count, (rows - offset) % count.clamp_min(1), rows)
    source_rows = permutation.gather(1, source_position)
    mapping = torch.empty_like(permutation).scatter_(1, permutation, source_rows)
    domains = masks.to(torch.long).argmax(dim=0)
    source = mapping[domains, rows]
    shuffled = eligible & (source != rows)
    singleton = eligible & (counts[domains] == 1)
    return teacher[source], shuffled, singleton, source


def task_vectors(student, teacher, scale):
    x, y = student / scale, teacher / scale
    nx, ny = x.norm(dim=1), y.norm(dim=1)
    return x, y, nx, ny


@torch.no_grad()
def choose(student, teacher, masks, nonzero, history, config, epoch, step):
    family, variant = config["t2_family"], config["t2_variant"]
    domains = masks.to(torch.long).argmax(dim=0)
    scale, local, pool = history.scales(domains, pooled_only=variant == "POOL")
    ready = local | pool
    eligible = nonzero
    low_norm = torch.zeros_like(eligible)
    shuffled = torch.zeros_like(eligible)
    singleton = torch.zeros_like(eligible)
    teacher_used = teacher
    cosine = torch.zeros_like(student)

    if family == "C":
        if variant == "CURRENT":
            x = student / scale
            nx = x.norm(dim=1)
            low_norm = nx < MIN_NORM
            require_tensor(torch.isfinite(nx).all(), "Nonfinite standardized student response norm")
        else:
            x, y, nx, ny = task_vectors(student, teacher, scale)
            require_tensor(torch.isfinite(nx).all() & torch.isfinite(ny).all(),
                           "Nonfinite standardized response norm")
            low_norm = nx < MIN_NORM
            low_norm = low_norm | (ny < MIN_NORM)
        eligible = nonzero & ready.all(dim=1) & ~low_norm
        if variant == "SHUFFLE":
            teacher_used, shuffled, singleton, _ = shuffle_teacher(
                teacher, masks, eligible, config, epoch, step)
            x, y, nx, ny = task_vectors(student, teacher_used, scale)
        if variant == "CURRENT":
            cos = 2 * x[:, 0] * x[:, 1] / torch.where(eligible, nx.square(), 1.)
        else:
            cos = (x * y).sum(dim=1) / torch.where(eligible, nx * ny, 1.)
        cosine = cos.clamp(-1, 1)[:, None].expand_as(student)
        valid = eligible[:, None].expand_as(student)
        score = (1 - cosine) / 2
        observation = student.abs()
    else:
        if variant == "SHUFFLE":
            teacher_used, shuffled, singleton, _ = shuffle_teacher(
                teacher, masks, eligible, config, epoch, step)
        observation = student.abs() if variant == "CURRENT" else (student - teacher_used).abs()
        valid = nonzero[:, None] & ready
        score = observation / (observation + scale)

    return Choice(observation, torch.where(valid, score, 0.), valid, scale,
                  local, pool, ready, low_norm, cosine, teacher_used, shuffled,
                  eligible if variant == "SHUFFLE" else torch.zeros_like(eligible), singleton)


@torch.no_grad()
def matched_weights(adv, target, choice, sign, alpha, force_unit=False):
    """Compute KL and centered weights from the actual dropout logits in FP64."""
    a, p = adv.detach().double(), target.detach().double()
    entropy = -(torch.special.xlogy(p, p) + torch.special.xlogy(1 - p, 1 - p))
    bce = F.binary_cross_entropy_with_logits(a, p, reduction="none")
    raw_kl = bce - entropy
    require_tensor(torch.isfinite(raw_kl).all() & (raw_kl >= -MIN_KL).all(),
                   "Nonfinite or materially negative Bernoulli KL")
    kl = raw_kl.clamp_min(0)
    eligible_kl = torch.where(choice.valid, kl, 0.)
    mass = eligible_kl.sum()
    n = choice.valid.sum()
    insufficient = (n == 0) | (mass <= MIN_KL * n.double())
    center = (eligible_kl * choice.score.double()).sum() / torch.where(mass > 0, mass, 1.)
    center = center.clamp(0, 1)
    effective = choice.valid & ~insufficient & (not force_unit) & (alpha != 0)
    weight = (1 + torch.where(effective, sign * alpha * (choice.score.double() - center), 0.)).float()
    residual = ((weight.double() - 1) * kl).sum().abs()
    tolerance = MIN_KL + 1e-6 * kl.sum()
    require_tensor(torch.isfinite(weight).all() & (weight >= .5).all() & (weight <= 1.5).all()
                   & (residual <= tolerance), "Weight range or total KL residual violation")
    return Match(weight, entropy, bce, kl, center, effective, insufficient, residual, tolerance)


def outer_consistency(adv, target, match):
    # A unit batch uses the native scalar reduction and native backward path.
    if bool(match.weight.eq(1).all()):
        return F.binary_cross_entropy_with_logits(adv, target)
    bce = F.binary_cross_entropy_with_logits(adv, target, reduction="none")
    return (match.weight * bce + (1 - match.weight) * match.entropy.float()).mean()


def histogram_edges(name):
    if name in ("q", "p", "relative_radius"):
        return np.linspace(0, 1.000002, HISTOGRAM_EDGES)
    if name == "w":
        return np.linspace(.5, 1.5, HISTOGRAM_EDGES)
    if name == "cosine":
        return np.linspace(-1, 1, HISTOGRAM_EDGES)
    if name in ("delta_s", "delta_h", "delta_h_used"):
        positive = np.geomspace(1e-15, 1e8, HISTOGRAM_EDGES // 2)
        return np.concatenate((-positive[::-1], [0.], positive))
    # Nonnegative amplitudes, scales and lengths span many orders of magnitude.
    return np.concatenate(([0.], np.geomspace(1e-15, 1e8, HISTOGRAM_EDGES - 1)))


QUANTILES = ("delta_s", "delta_h", "delta_h_used", "u", "q", "w", "cosine",
             "scale", "raw_grad_norm", "radius", "nominal_radius", "relative_radius", "p")

MEANS = ("supervised_bce", "native_bce", "weighted_bce", "entropy", "native_kl",
         "weighted_kl", "native_gradient_abs", "weighted_gradient_abs",
         "native_gradient_sq", "weighted_gradient_sq",
         "native_logit_gradient_abs", "weighted_logit_gradient_abs",
         "native_total_loss", "weighted_total_loss", "target_label",
         "saturated_abs_delta_s", "saturated_abs_delta_h",
         "unsaturated_abs_delta_s", "unsaturated_abs_delta_h",
         "saturated_delta_s", "saturated_delta_h", "unsaturated_delta_s", "unsaturated_delta_h")

COUNTERS = (
    "nonzero_perturbation", "local_ready", "pool_ready", "scale_ready", "score_valid",
    "effective", "fallback_zero_radius", "fallback_scale_unready", "fallback_low_norm",
    "fallback_low_kl", "fallback_forced_unit", "weight_nonunit", "weight_lower", "weight_upper",
    "zero_delta_s", "zero_delta_h", "near_zero_delta_s", "near_zero_delta_h",
    "nonzero_response_pair", "sign_flip", "amplitude_increase", "amplitude_decrease",
    "same_amplitude", "low_norm", "shuffle_eligible", "shuffled", "shuffle_singleton",
    "zero_grad", "clamped_grad", "saturated_target",
)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _quantile(counts, edges, fraction, low, high):
    """Histogram quantiles bounded by the observed extrema."""
    total = int(counts.sum())
    if not total:
        return None
    index = np.searchsorted(np.cumsum(counts), max(1, int(np.ceil(fraction * total))))
    if index == 0:
        return float(low)
    if index == len(edges):
        return float(high)
    return float(np.clip((edges[index - 1] + edges[index]) / 2, low, high))


class EpochAudit:
    """Fixed-size, device-resident statistics. No sample responses survive a step."""
    def __init__(self, config, device):
        self.config = config
        self.device = device
        self.metric_names = (*QUANTILES, *MEANS)
        self.edges_cpu = np.stack([histogram_edges(name) for name in QUANTILES])
        self.edges = torch.as_tensor(self.edges_cpu, device=device, dtype=torch.float32)
        k = len(self.metric_names)
        self.sums = torch.zeros((6, k, 3), device=device, dtype=torch.float64)
        self.histograms = torch.zeros((len(QUANTILES), 6, HISTOGRAM_EDGES + 1),
                                      device=device, dtype=torch.long)
        self.extrema = torch.full((6, len(QUANTILES), 2), float("inf"), device=device)
        self.extrema[:, :, 1] = -float("inf")
        self.counts = torch.zeros((6, 1 + len(COUNTERS)), device=device, dtype=torch.float64)
        self.steps = 0
        self.unit_steps = torch.zeros((), device=device, dtype=torch.long)
        self.max_residual = torch.zeros((), device=device, dtype=torch.float64)
        self.max_residual_ratio = torch.zeros_like(self.max_residual)
        self.residual_sum = torch.zeros_like(self.max_residual)
        self.zero_gradient_batches = torch.zeros_like(self.unit_steps)
        self.gradient_ratio_sum = torch.zeros_like(self.max_residual)
        self.low_kl_batches = torch.zeros_like(self.unit_steps)

    @torch.no_grad()
    def add(self, *, student, teacher, choice, match, p, adv, supervised, y, masks,
            nonzero, dose, nominal, consistency_weight=1.):
        def rows(value):
            return value[:, None].expand_as(student)

        w, k, h = match.weight, match.kl, match.entropy
        b = F.binary_cross_entropy_with_logits(adv, p, reduction="none")
        weighted_bce = w * b + (1 - w) * h.float()
        gradient = (adv.sigmoid() - p).double()
        abs_s, abs_h = student.abs(), teacher.abs()
        saturated = (p < 1e-4) | (p > 1 - 1e-4)
        pair = student.ne(0) & teacher.ne(0)
        metrics = {
            "delta_s": (student, None), "delta_h": (teacher, None),
            "delta_h_used": (choice.teacher_used, None), "u": (choice.observation, None),
            "q": (choice.score, choice.valid), "w": (w, None),
            "cosine": (choice.cosine, choice.valid if self.config["t2_family"] == "C" else torch.zeros_like(choice.valid)),
            "scale": (choice.scale, choice.ready), "raw_grad_norm": (rows(dose.raw_grad_norm), None),
            "radius": (rows(dose.radius), None), "nominal_radius": (rows(nominal), None),
            "relative_radius": (rows(dose.relative_radius), None), "p": (p, None),
            "supervised_bce": (supervised, None), "native_bce": (b, None),
            "weighted_bce": (weighted_bce, None), "entropy": (h, None),
            "native_kl": (k, None), "weighted_kl": (w * k, None),
            "native_gradient_abs": (gradient.abs(), None),
            "weighted_gradient_abs": ((w * gradient).abs(), None),
            "native_gradient_sq": (gradient.square(), None),
            "weighted_gradient_sq": ((w * gradient).square(), None),
            "native_logit_gradient_abs": (gradient.abs() / p.numel(), None),
            "weighted_logit_gradient_abs": ((w * gradient).abs() / p.numel(), None),
            "native_total_loss": (supervised + consistency_weight * b, None),
            "weighted_total_loss": (supervised + consistency_weight * weighted_bce, None),
            "target_label": (y, None),
            "saturated_abs_delta_s": (abs_s, saturated), "saturated_abs_delta_h": (abs_h, saturated),
            "unsaturated_abs_delta_s": (abs_s, ~saturated), "unsaturated_abs_delta_h": (abs_h, ~saturated),
            "saturated_delta_s": (student, saturated), "saturated_delta_h": (teacher, saturated),
            "unsaturated_delta_s": (student, ~saturated), "unsaturated_delta_h": (teacher, ~saturated),
        }
        # The 6-cell selector counts task elements, including the natural tail.
        cells = (masks.to(torch.long).argmax(dim=0)[:, None] * 2
                 + torch.arange(2, device=self.device)).flatten()
        membership = F.one_hot(cells, num_classes=6).T.to(torch.float64)
        full = torch.ones_like(choice.valid)
        values = torch.stack([metrics[name][0].flatten().double() for name in self.metric_names])
        valid = torch.stack([(mask if mask is not None else full).flatten()
                             for _, mask in (metrics[name] for name in self.metric_names)])
        safe = torch.where(valid, values, 0.)
        counts = membership @ valid.T.to(torch.float64)
        totals = membership @ safe.T
        squares = membership @ safe.square().T
        self.sums.add_(torch.stack((counts, totals, squares), dim=-1))

        # Histograms aggregate integer counts. Edges are documented in end_epoch.
        quantile_values = values[:len(QUANTILES)].float().contiguous()
        quantile_valid = valid[:len(QUANTILES)]
        bins = torch.searchsorted(self.edges, quantile_values, right=False)
        width = HISTOGRAM_EDGES + 1
        fields = torch.arange(len(QUANTILES), device=self.device)[:, None]
        indices = ((fields * 6 + cells[None, :]) * width + bins).flatten()
        self.histograms.view(-1).scatter_add_(0, indices, quantile_valid.flatten().long())
        cell_index = cells[None, :].expand(len(QUANTILES), -1)
        for i, reduce, fill in ((0, "amin", float("inf")), (1, "amax", -float("inf"))):
            extrema = torch.full((len(QUANTILES), 6), fill, device=self.device)
            extrema.scatter_reduce_(1, cell_index, torch.where(quantile_valid, quantile_values, fill),
                                    reduce=reduce)
            if i == 0:
                self.extrema[:, :, i] = torch.minimum(self.extrema[:, :, i], extrema.T)
            else:
                self.extrema[:, :, i] = torch.maximum(self.extrema[:, :, i], extrema.T)

        scale_ready = choice.ready if self.config["t2_family"] == "P" else rows(choice.ready.all(dim=1))
        counter_masks = dict(
            nonzero_perturbation=rows(nonzero), local_ready=choice.local_ready,
            pool_ready=choice.pooled_ready, scale_ready=scale_ready,
            score_valid=choice.valid, effective=match.effective,
            fallback_zero_radius=rows(~nonzero),
            fallback_scale_unready=rows(nonzero) & ~scale_ready,
            fallback_low_norm=rows(nonzero & choice.low_norm) & scale_ready,
            fallback_low_kl=choice.valid & match.insufficient_kl,
            fallback_forced_unit=choice.valid & self.config.get("t2_force_unit", False),
            weight_nonunit=w.ne(1), weight_lower=w.eq(.5), weight_upper=w.eq(1.5),
            zero_delta_s=student.eq(0), zero_delta_h=teacher.eq(0),
            near_zero_delta_s=abs_s.le(1e-6), near_zero_delta_h=abs_h.le(1e-6),
            nonzero_response_pair=pair, sign_flip=pair & (student.sign() != teacher.sign()),
            amplitude_increase=abs_s > abs_h, amplitude_decrease=abs_s < abs_h,
            same_amplitude=abs_s == abs_h, low_norm=rows(choice.low_norm) & rows(nonzero) & scale_ready,
            shuffle_eligible=rows(choice.shuffle_eligible), shuffled=rows(choice.shuffled),
            shuffle_singleton=rows(choice.singleton), zero_grad=rows(dose.zero),
            clamped_grad=rows(dose.clamped), saturated_target=saturated)
        matrix = torch.stack([full.flatten(), *(counter_masks[name].flatten() for name in COUNTERS)])
        self.counts.add_(membership @ matrix.T.to(torch.float64))
        self.steps += 1
        self.unit_steps.add_(w.eq(1).all())
        self.max_residual = torch.maximum(self.max_residual, match.residual)
        self.max_residual_ratio = torch.maximum(self.max_residual_ratio, match.residual / match.tolerance)
        self.residual_sum.add_(match.residual)
        native_norm = gradient.norm()
        self.zero_gradient_batches.add_(native_norm.eq(0))
        self.gradient_ratio_sum.add_(torch.where(native_norm > 0, (w * gradient).norm() / native_norm, 0.))
        self.low_kl_batches.add_(match.insufficient_kl)

    def records(self, history):
        sums = self.sums.cpu().numpy()
        histogram = self.histograms.cpu().numpy()
        extrema = self.extrema.cpu().numpy()
        counts = self.counts.cpu().numpy()
        sums = np.concatenate((sums.sum(axis=0, keepdims=True), sums))
        histogram = np.concatenate((histogram.sum(axis=1, keepdims=True), histogram), axis=1)
        overall_extrema = np.stack((extrema[:, :, 0].min(axis=0), extrema[:, :, 1].max(axis=0)), axis=-1)
        extrema = np.concatenate((overall_extrema[None, :, :], extrema))
        counts = np.concatenate((counts.sum(axis=0, keepdims=True), counts))
        cells = []
        for i, (d, t) in enumerate([("all", "all"), *((d, t) for d in range(3) for t in range(2))]):
            cell = dict(d=d, t=t, n=int(counts[i, 0]))
            metrics = {}
            for j, name in enumerate(self.metric_names):
                n, total, square = map(float, sums[i, j])
                metric = dict(n=int(n), sum=total, mean=_ratio(total, n),
                              sd=(max(0., (square - total * total / n) / (n - 1)) ** .5) if n > 1 else None)
                if name in QUANTILES:
                    low, high = map(float, extrema[i, j])
                    h = histogram[j, i]
                    metric.update(min=low if n else None, max=high if n else None,
                                  **{key: _quantile(h, self.edges_cpu[j], q, low, high)
                                     for key, q in (("p05", .05), ("p50", .5), ("p95", .95))})
                metrics[name] = metric
            counter = {name: int(counts[i, j + 1]) for j, name in enumerate(COUNTERS)}
            denominators = dict(sign_flip=counter["nonzero_response_pair"],
                                shuffled=counter["shuffle_eligible"],
                                shuffle_singleton=counter["shuffle_eligible"])
            rates = {name: _ratio(value, denominators.get(name, cell["n"]))
                     for name, value in counter.items()}
            gradient_before = metrics["native_gradient_sq"]["sum"]
            cell.update(metrics=metrics, counts=counter, rates=rates,
                        gradient_norm_ratio=(metrics["weighted_gradient_sq"]["sum"] / gradient_before) ** .5
                        if gradient_before > 0 else None,
                        shuffle_non_singleton_rate=_ratio(counter["shuffled"],
                                                           counter["shuffle_eligible"] - counter["shuffle_singleton"]),
                        kl_mass_change=metrics["weighted_kl"]["sum"] - metrics["native_kl"]["sum"])
            cells.append(cell)
        stats = torch.stack((self.unit_steps.double(), self.max_residual, self.max_residual_ratio,
                             self.residual_sum, self.zero_gradient_batches.double(),
                             self.gradient_ratio_sum, self.low_kl_batches.double())).cpu().tolist()
        unit, maximum, ratio, residual, zero, gradients, insufficient = stats
        count, median = history.count.cpu().tolist(), history.median.cpu().tolist()
        return dict(active_steps=self.steps, unit_steps=int(unit), max_kl_residual=maximum,
                    max_kl_residual_over_tolerance=ratio, abs_kl_residual_sum=residual,
                    zero_gradient_batches=int(zero), low_kl_batches=int(insufficient),
                    gradient_norm_ratio_step_mean=_ratio(gradients, self.steps - zero),
                    scales=[dict(d=d, t=t, n=count[i][t], median=median[i][t] if count[i][t] else None)
                            for i, d in enumerate((0, 1, 2, "pool")) for t in range(2)],
                    cells=cells, histogram_quantiles="epoch pooled order statistics approximated by fixed histogram bins",
                    histogram_spec=dict(edge_count=HISTOGRAM_EDGES,
                                        signed_log_range=[1e-15, 1e8], nonnegative_log_range=[1e-15, 1e8],
                                        linear_ranges={"q": [0, 1.000002], "p": [0, 1.000002],
                                                       "relative_radius": [0, 1.000002], "w": [.5, 1.5],
                                                       "cosine": [-1, 1]}))


class ResponseState:
    """One trajectory's committed history, with fresh epoch-level diagnostics."""
    def __init__(self, config, device):
        self.config = config
        self.device = torch.device(device)
        self.history = ScaleHistory(device)
        self.audit = None
        self.pending = None
        self.trace = None  # Optional check-only tensor capture.

    def begin_epoch(self):
        if self.pending is not None:
            raise RuntimeError("Uncommitted response step")
        self.audit = EpochAudit(self.config, self.device)

    def stage(self, proposed, audit_inputs):
        if self.pending is not None:
            raise RuntimeError("Uncommitted response step")
        if self.audit is None:
            raise RuntimeError("ResponseState.begin_epoch must precede active steps")
        self.pending = proposed, audit_inputs

    def commit(self):
        if self.pending is not None:
            proposed, audit_inputs = self.pending
            self.audit.add(**audit_inputs)
            self.history.commit(proposed)
            self.pending = None

    def discard(self):
        self.pending = None

    def end_epoch(self):
        if self.pending is not None:
            raise RuntimeError("Uncommitted response step at epoch end")
        if self.audit is None:
            raise RuntimeError("Missing epoch response accumulator")
        return self.audit.records(self.history)

"""Device-side scalar reductions; diagnostic state has no input to the policy."""
import math
from contextlib import contextmanager
import time
import torch
from torch.nn import functional as F

from .policy import REASONS, finite, rank_correct_totals

# EXP094 worker.BIN_EDGES, kept explicit to avoid importing historical worker/run.
BIN_EDGES = (0., .001, .01, .1, .25, .5, .75, .9, .99, 1.000001)
QUALITY = ("W", "Q", "n_eff", "R", "H", "positive_mass", "negative_mass", "age", "initial_mass", "C", "rank")
GATE_COUNTS = ("samples", "positives", "negatives", "bce_diff_sum", "teacher_better", "eligible_slots",
               "changed_slots", "shuffle_eligible_slots", "batch_count", "rank_pairs", "rank_total",
               "rank_batch_sum", "rank_batches", "rank_skipped_batches",
               "supported_samples", "supported_bce_diff_sum", "supported_teacher_better",
               "supported_rank_pairs", "supported_rank_total", "supported_rank_batch_sum", "supported_rank_batches")
DOSE_NAMES = ("rows", "embedding_norm", "raw_grad_norm", "radius", "relative_radius", "zero",
              "clamped", "effective", "near_nominal", "abs_adv_difference", "entropy_adjusted_bce",
              "matched_target_eta", "selected_history_norm", "unmatched_local_zero")


def ratio(value, denominator):
    return value / denominator if denominator else None


class Diagnostics:
    def __init__(self, config, device):
        self.config = config
        self.device = torch.device(device)
        self.gate = torch.zeros((3, 2, 2, len(GATE_COUNTS)), device=device, dtype=torch.float64)
        self.prior = torch.zeros((3, 2, 2, len(QUALITY), 2), device=device, dtype=torch.float64)
        self.reasons = torch.zeros((3, 2, len(REASONS)), device=device, dtype=torch.int64)
        self.own_gate = torch.zeros((3, 2, 5), device=device, dtype=torch.float64)
        self.action_counts = torch.zeros((3, 2, 5), device=device, dtype=torch.float64)
        self.action_rows = torch.zeros(7, device=device, dtype=torch.int64)
        self.dose_sums = torch.zeros((3, len(DOSE_NAMES) + len(BIN_EDGES)), device=device, dtype=torch.float64)
        self.losses = torch.zeros(5, device=device, dtype=torch.float64)
        self.edges = torch.tensor(BIN_EDGES[1:], device=device, dtype=torch.float32)
        self.geometry = []
        self.batches = 0
        self.vjp_calls = 0
        self.diagnostic_vjp_calls = 0
        self.timing_events = []
        self.host_diagnostic_seconds = 0.

    @contextmanager
    def timed(self):
        started = time.perf_counter()
        if self.device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
        try:
            yield
        finally:
            self.host_diagnostic_seconds += time.perf_counter() - started
            if self.device.type == "cuda":
                end.record()
                self.timing_events.append((start, end))

    @torch.no_grad()
    def observe(self, previous, own_action, observation, labels, masks, domains, student_logits, teacher_logits,
                action, eligibility, changed, flippable, source, cell_action):
        dmask = masks.double()
        modes = action[:, 0].long() * 2 + action[:, 1].long()
        rows = torch.stack(tuple((modes == code).sum() for code in range(4)) + (
            changed.any(dim=1).sum(), flippable.any(dim=1).sum(), (eligibility.sum(dim=1) == 1).sum()))
        self.action_rows.add_(rows)
        n = observation.n
        applied = dmask @ action.double()
        available = dmask @ eligibility.double()
        flips = dmask @ changed.double()
        shuffle = dmask @ flippable.double()
        step_rate = applied / torch.where(n > 0., n, 1.)
        self.action_counts.add_(torch.stack((applied, available, flips, shuffle, step_rate), dim=-1))
        self.own_gate.add_(torch.stack((own_action, previous.available, n > 0., observation.pairs > 0.,
                                        observation.pairs == 0.), dim=-1).double())
        self.reasons.add_(previous.reasons.long())

        # Grouped ranking is necessary for shuffled controls, where cells can
        # contain both actions. On source/L/T arms each cell has one action,
        # so reuse the exact clean observation's sorted-pair calculation.
        if cell_action is None:
            rank_domains = 2 * domains[:, None] + action.long()
            rank_masks = torch.arange(6, device=self.device)[:, None, None] == rank_domains.T[None, :, :]
            rank_total = (rank_correct_totals(teacher_logits, labels, rank_masks, rank_domains) -
                          rank_correct_totals(student_logits, labels, rank_masks, rank_domains)).reshape(3, 2, 2).transpose(1, 2)
        else:
            rank_total = torch.stack((observation.rank_total * ~cell_action,
                                      observation.rank_total * cell_action), dim=-1)

        # Prior quality summaries are batch-level snapshots, by actual action.
        quality = torch.stack((previous.W, previous.Q, previous.n_eff, previous.R, previous.H,
                               previous.positive, previous.negative, previous.age.double(),
                               torch.full_like(previous.W, previous.initial_mass), previous.C, previous.rank), dim=-1)
        valid_mass = (previous.W > 0.) & (previous.Q > 0.)
        valid = torch.stack((torch.ones_like(valid_mass), torch.ones_like(valid_mass), valid_mass,
                             valid_mass, valid_mass, torch.ones_like(valid_mass), torch.ones_like(valid_mass),
                             previous.age >= 1, torch.ones_like(valid_mass), torch.ones_like(valid_mass), previous.C > 0.), dim=-1)
        for a in (0, 1):
            weight = (action == bool(a)).double()
            count = dmask @ weight
            positive = dmask @ (weight * labels)
            negative = count - positive
            pair_count = positive * negative
            total_rank = rank_total[..., a]
            valid_rank = pair_count > 0.
            rank_value = total_rank / torch.where(valid_rank, pair_count, 1.)
            present = count > 0.
            diff_total = dmask @ (weight * observation.diff)
            better_total = dmask @ (weight * (observation.diff > 0.))
            support_count = dmask @ (weight * eligibility)
            supported = present & (support_count == count)
            values = torch.stack((count, positive, negative, diff_total,
                                  better_total, support_count,
                                  dmask @ (weight * changed), dmask @ (weight * flippable), present.double(),
                                  pair_count, total_rank, rank_value, valid_rank.double(),
                                  (present & ~valid_rank).double(), support_count, diff_total * supported,
                                  better_total * supported, pair_count * supported, total_rank * supported,
                                  rank_value * supported, (valid_rank & supported).double()), dim=-1)
            self.gate[:, :, a].add_(values)
            # Summaries for prior statistics retain all observed batches;
            # eligibility is available separately in gate_counts and reasons.
            include = present.unsqueeze(-1) & valid
            self.prior[:, :, a, :, 0].add_(torch.where(include, quality, 0.))
            self.prior[:, :, a, :, 1].add_(include)

    @torch.no_grad()
    def add_dose(self, terms, masks, adv, target, weight, selected_raw, target_eta, unmatched):
        dose = terms.dose
        row_bce = F.binary_cross_entropy_with_logits(adv.detach(), target, reduction="none")
        entropy = -torch.special.xlogy(target, target) - torch.special.xlogy(1. - target, 1. - target)
        adjusted = (row_bce - entropy).sum(dim=1)
        relative = dose.relative_radius
        values = torch.stack((torch.ones_like(relative), terms.embedding_norm, dose.raw_grad_norm, dose.radius,
                              relative, dose.zero, dose.clamped, dose.radius > 0., relative >= .99,
                              terms.difference.sum(dim=1), adjusted, target_eta, selected_raw, unmatched), dim=1).double()
        cumulative_bins = (relative[:, None] < self.edges).double()
        self.dose_sums.add_(masks.double() @ torch.cat((values, cumulative_bins, values[:, :1]), dim=1))
        size = len(adv)
        self.losses.add_(torch.stack((terms.supervised.detach(), terms.consistency.detach(),
                                     weight * terms.consistency.detach(), terms.total.detach(),
                                     terms.total.new_ones(()))).double() * size)
        finite(adv, "enhanced logits")
        finite(terms.total, "training loss")
        finite(dose.raw_grad_norm, "perturbation gradient norm")
        finite(relative, "relative radius")
        torch._assert_async((relative <= 1.000002).all(), "Perturbation exceeds native relative-radius bound")
        self.batches += 1

    def records(self):
        rows = self.action_rows.cpu().tolist()
        counts = self.action_counts.cpu().tolist()
        gate = self.gate.cpu().tolist()
        prior = self.prior.cpu().tolist()
        own = self.own_gate.cpu().tolist()
        reasons = self.reasons.cpu().tolist()
        dose = torch.cat((self.dose_sums.sum(dim=0, keepdim=True), self.dose_sums), dim=0).cpu().tolist()
        losses = self.losses.cpu().tolist()
        cells = []
        per_cell = []
        for d in range(3):
            for t in range(2):
                per_cell.append(dict(d=d, t=t, selected_slots=int(counts[d][t][0]),
                                     eligible_slots=int(counts[d][t][1]), changed_slots=int(counts[d][t][2]),
                                     shuffle_eligible_slots=int(counts[d][t][3]),
                                     steps_present=int(own[d][t][2]), own_selected_steps=int(own[d][t][0]),
                                     own_eligible_steps=int(own[d][t][1]),
                                     rank_valid_steps=int(own[d][t][3]), rank_skipped_steps=int(own[d][t][4]),
                                     absent_steps=self.batches-int(own[d][t][2]),
                                     mean_step_rate=ratio(counts[d][t][4], own[d][t][2]),
                                     sample_rate=ratio(counts[d][t][0], gate[d][t][0][0]+gate[d][t][1][0]),
                                     fallback_counts=dict(zip(REASONS, reasons[d][t], strict=True))))
                for a in (0, 1):
                    value = dict(zip(GATE_COUNTS, gate[d][t][a], strict=True))
                    n = value["samples"]
                    value.update(d=d, t=t, a=a, mean_bce_diff=ratio(value["bce_diff_sum"], n),
                                 teacher_better_frac=ratio(value["teacher_better"], n),
                                 rank_pair_weighted=ratio(value["rank_total"], value["rank_pairs"]),
                                 rank_batch_mean=ratio(value["rank_batch_sum"], value["rank_batches"]),
                                 supported_bce_mean=ratio(value["supported_bce_diff_sum"], value["supported_samples"]),
                                 supported_better_frac=ratio(value["supported_teacher_better"], value["supported_samples"]),
                                 supported_rank_batch_mean=ratio(value["supported_rank_batch_sum"], value["supported_rank_batches"]),
                                 prior={name: dict(mean=ratio(s, count), n=int(count))
                                        for name, (s, count) in zip(QUALITY, prior[d][t][a], strict=True)})
                    cells.append(value)
        row_dose = []
        for d, values in zip(("all", 0, 1, 2), dose, strict=True):
            if not all(math.isfinite(value) for value in values):
                raise ValueError("Nonfinite epoch dose diagnostics")
            named = dict(zip(DOSE_NAMES, values[:len(DOSE_NAMES)], strict=True))
            n = named["rows"]
            bins = []
            last = 0
            for low, high, count in zip(BIN_EDGES, (*BIN_EDGES[1:], None), values[len(DOSE_NAMES):], strict=True):
                bins.append(dict(lower=low, upper=high, count=int(count-last)))
                last = count
            if last != n or any(item["count"] < 0 for item in bins):
                raise ValueError("Dose histogram coverage mismatch")
            row_dose.append(dict(d=d, **named, **{f"{name}_mean": ratio(named[name], n)
                                                  for name in DOSE_NAMES[1:]},
                                 relative_radius_bins=bins,
                                 mean_per_slot_abs_difference=ratio(named["abs_adv_difference"], 2*n),
                                 mean_per_slot_entropy_adjusted_bce=ratio(named["entropy_adjusted_bce"], 2*n)))
        selected = sum(int(row[0]) for domain in counts for row in domain)
        eligible = sum(int(row[1]) for domain in counts for row in domain)
        changed = sum(int(row[2]) for domain in counts for row in domain)
        flippable = sum(int(row[3]) for domain in counts for row in domain)
        geometry = [item.records() for item in self.geometry]
        # The preceding epoch-level transfers have completed all event pairs.
        elapsed = (sum(start.elapsed_time(end) for start, end in self.timing_events) / 1000.
                   if self.device.type == "cuda" else self.host_diagnostic_seconds)
        if selected != rows[1] + rows[2] + 2 * rows[3] or sum(rows[:4]) != losses[4]:
            raise ValueError("Action/dose row exposure mismatch")
        return dict(action_slots=selected, eligible_slots=eligible, changed_slots=changed,
                    shuffle_eligible_slots=flippable, total_slots=2 * int(sum(rows[:4])),
                    row_modes=rows[:4], changed_rows=rows[4], shuffle_eligible_rows=rows[5],
                    single_eligible_rows=rows[6], gate=dict(cells=cells, per_cell=per_cell), row_dose=row_dose,
                    geometry=geometry, active_batches=self.batches, vjp_calls=self.vjp_calls,
                    diagnostic_vjp_calls=self.diagnostic_vjp_calls, diagnostic_seconds=elapsed,
                    diagnostic_host_seconds=self.host_diagnostic_seconds,
                    losses=dict(supervised=ratio(losses[0], losses[4]), consistency=ratio(losses[1], losses[4]),
                                weighted_consistency=ratio(losses[2], losses[4]), total=ratio(losses[3], losses[4])))


def row_norm(value):
    return value.norm(dim=1)


def cosine(a, b, na, nb):
    valid = (na > 0.) & (nb > 0.)
    unit_a = a / torch.where(na > 0., na, 1.)[:, None]
    unit_b = b / torch.where(nb > 0., nb, 1.)[:, None]
    value = (unit_a * unit_b).sum(dim=1)
    return value.clamp(-1., 1.), valid


def vector_metrics(local, history, combined):
    n_l, n_h, n_g = map(row_norm, (local, history, combined))
    always = torch.ones_like(n_l, dtype=torch.bool)
    valid_hl = (n_l > 0.) & (n_h > 0.)
    metrics = {"local_norm": (n_l, always), "history_norm": (n_h, always), "combined_norm": (n_g, always),
               "history_share": (n_h / (n_l+n_h+1e-12), valid_hl),
               "local_zero": ((n_l == 0.).float(), always), "history_zero": ((n_h == 0.).float(), always),
               "combined_zero": ((n_g == 0.).float(), always)}
    for name, a, b, na, nb in (("local_history", local, history, n_l, n_h),
                               ("combined_local", combined, local, n_g, n_l),
                               ("combined_history", combined, history, n_g, n_h)):
        val, valid = cosine(a, b, na, nb)
        metrics[f"{name}_cosine"] = (val, valid)
        metrics[f"{name}_angle_rad"] = (val.acos(), valid)
        metrics[f"{name}_near_opposite"] = ((val < -.99).float(), valid)
    return metrics


class Geometry:
    """Small same-graph decomposition summaries retained only as scalar tensors."""
    @torch.no_grad()
    def __init__(self, masks, action, step, selected, local, history, local_parts, hist_parts,
                 actual, counterfactual):
        self.step = step
        self.counterfactual = counterfactual
        modes = action[:, 0].long() * 2 + action[:, 1].long()
        memberships = [torch.ones_like(modes, dtype=torch.bool), *masks.unbind(0)]
        labels = [dict(d="all", mode="all"), *[dict(d=d, mode="all") for d in range(3)]]
        for d in range(3):
            for mode in range(4):
                memberships.append(masks[d] & (modes == mode))
                labels.append(dict(d=d, mode=f"{mode:02b}"))
        groups = torch.stack(memberships).double()
        task = tuple(l+h for l, h in zip(local_parts, hist_parts, strict=True))
        combined = local + history
        residual = selected - combined
        task_residual = selected - (task[0] + task[1])
        self.residuals = []
        for name, difference, reference in (("bce_decomposition", residual, selected), ("task_sum", task_residual, selected),
                                             ("local_task_sum", local - sum(local_parts), local),
                                             ("history_task_sum", history - sum(hist_parts), history)):
            magnitude = difference.double().norm() / reference.double().norm().clamp_min(1e-30)
            max_abs = difference.abs().max()
            torch._assert_async((magnitude <= 1e-4) | (max_abs <= 1e-7), f"Direction decomposition failed: {name}")
            self.residuals.append((name, torch.stack((magnitude, max_abs.double()))))
        always = torch.ones(len(selected), device=selected.device, dtype=torch.bool)
        values = vector_metrics(local, history, selected)
        n0, n1 = map(row_norm, task)
        val, valid = cosine(task[0], task[1], n0, n1)
        values.update(task_cosine=(val, valid), task_angle_rad=(val.acos(), valid),
                      task_near_opposite=((val < -.99).float(), valid),
                      task1_to_task0_norm_ratio=(n1 / torch.where(n0 > 0., n0, 1.), valid),
                      actual_gradient_norm=(row_norm(actual), always),
                      decomposition_residual_norm=(row_norm(residual), always),
                      task_sum_residual_norm=(row_norm(task_residual), always))
        for name, reference in (("local", local), ("history", history), ("selected", selected)):
            val, valid = cosine(actual, reference, row_norm(actual), row_norm(reference))
            values[f"actual_{name}_cosine"] = (val, valid)
            values[f"actual_{name}_angle_rad"] = (val.acos(), valid)
            values[f"actual_{name}_near_opposite"] = ((val < -.99).float(), valid)
        for t in range(2):
            for name, item in vector_metrics(local_parts[t], hist_parts[t], task[t]).items():
                values[f"t{t}_{name}"] = item
        self.names = tuple(values)
        numerators = torch.stack([torch.where(valid, value, 0.) for value, valid in values.values()], dim=1).double()
        denominators = torch.stack([valid for _, valid in values.values()], dim=1).double()
        self.sums = groups @ torch.cat((numerators, denominators), dim=1)
        self.count = groups.sum(dim=1)
        finite(self.sums, "geometry diagnostics")
        self.labels = labels

    def records(self):
        output = []
        width = len(self.names)
        for label, row, n in zip(self.labels, self.sums.cpu().tolist(), self.count.cpu().tolist(), strict=True):
            metrics = {name: dict(sum=total, n=int(count), mean=ratio(total, count), missing=int(n-count))
                       for name, total, count in zip(self.names, row[:width], row[width:], strict=True)}
            output.append(dict(**label, rows=int(n), **metrics))
        return dict(step=self.step, counterfactual_direction=self.counterfactual, groups=output,
                    residuals={name: dict(relative=values[0], max_abs=values[1])
                               for name, tensor in self.residuals for values in [tensor.cpu().tolist()]})

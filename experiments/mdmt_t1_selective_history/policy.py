"""Prequential clean-input reliability state, with successful-step commits."""
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Previous:
    W: torch.Tensor
    Q: torch.Tensor
    R: torch.Tensor
    H: torch.Tensor
    n_eff: torch.Tensor
    positive: torch.Tensor
    negative: torch.Tensor
    age: torch.Tensor
    initial_mass: float
    available: torch.Tensor
    C: torch.Tensor
    rank: torch.Tensor
    # Overlapping reasons for the safety fallback, in registered cell order.
    reasons: torch.Tensor


REASONS = ("mass", "positive", "negative", "unseen", "stale", "teacher_initial_mass", "pairs")


@dataclass(frozen=True)
class Observation:
    n: torch.Tensor
    positive: torch.Tensor
    negative: torch.Tensor
    total: torch.Tensor
    square: torch.Tensor
    better: torch.Tensor
    pairs: torch.Tensor
    rank_total: torch.Tensor
    diff: torch.Tensor


def finite(tensor, name):
    """Check immediately on the device without forcing a host round trip."""
    torch._assert_async(torch.isfinite(tensor).all(), f"Nonfinite {name}")


@torch.no_grad()
def rank_correct_totals(logits, labels, masks, domains):
    """Exact within-domain win plus half-tie counts, from sorted score groups.

    Stable domain sorting after score sorting makes each domain contiguous.
    Prefix counts give each positive row the negative count strictly below its
    score and the negative count tied with it. No pair matrix or dynamic GPU
    indexing is needed.
    """
    size = len(logits)
    positions = torch.arange(size, device=logits.device)
    totals = []
    for task in range(2):
        by_score = logits[:, task].argsort(stable=True)
        domain = domains if domains.ndim == 1 else domains[:, task]
        task_masks = masks if masks.ndim == 2 else masks[:, task]
        order = by_score[domain[by_score].argsort(stable=True)]
        d = domain[order]
        z = logits[order, task]
        positive = labels[order, task].double()
        negative = 1. - positive
        cumulative = torch.cat((negative.new_zeros(1), negative.cumsum(0)))

        domain_start = torch.cat((d.new_ones(1, dtype=torch.bool), d[1:] != d[:-1]))
        group_start = domain_start.clone()
        group_start[1:] |= z[1:] != z[:-1]
        domain_begin = torch.where(domain_start, positions, 0).cummax(0).values
        tie_begin = torch.where(group_start, positions, 0).cummax(0).values
        end_group = torch.cat((group_start[1:], group_start.new_ones(1)))
        end_mark = torch.where(end_group, positions + 1, size)
        tie_end = end_mark.flip(0).cummin(0).values.flip(0)
        below = cumulative[tie_begin] - cumulative[domain_begin]
        tied = cumulative[tie_end] - cumulative[tie_begin]
        totals.append(task_masks[:, order].double() @ (positive * (below + .5 * tied)))
    return torch.stack(totals, dim=1)


@torch.no_grad()
def clean_observation(student_logits, teacher_logits, labels, masks, domains):
    finite(student_logits, "clean student logits")
    finite(teacher_logits, "clean teacher logits")
    # BCE differences are made in native FP32 before FP64 accumulation.
    diff = (F.binary_cross_entropy_with_logits(student_logits, labels, reduction="none") -
            F.binary_cross_entropy_with_logits(teacher_logits, labels, reduction="none")).double()
    finite(diff, "clean BCE difference")
    dmask = masks.double()
    n = dmask.sum(dim=1, keepdim=True).expand(-1, 2)
    positive = dmask @ labels.double()
    negative = n - positive
    pairs = positive * negative
    rank_total = (rank_correct_totals(teacher_logits, labels, masks, domains) -
                  rank_correct_totals(student_logits, labels, masks, domains))
    return Observation(n, positive, negative, dmask @ diff, dmask @ diff.square(),
                       dmask @ (diff > 0.).double(), pairs, rank_total, diff)


class Policy:
    def __init__(self, steps_per_epoch, h, rho_teacher, signal, device):
        if not (steps_per_epoch > 0 and h > 0 and 0. < rho_teacher < 1. and signal in ("bce", "rank")):
            raise ValueError("Invalid reliability policy configuration")
        self.K = steps_per_epoch
        self.h = h
        self.rho_teacher = rho_teacher
        self.signal = signal
        self.alpha = 2. ** (-1. / (h * steps_per_epoch))
        self.max_age = math.ceil(h * steps_per_epoch)
        self.state = torch.zeros((3, 2, 8), device=device, dtype=torch.float64)
        self.decay = self.state.new_tensor([self.alpha, self.alpha**2, self.alpha, self.alpha,
                                            self.alpha, self.alpha, self.alpha, self.alpha])
        # W,Q,M,U,N+,N-,C,Z
        self.j = torch.zeros((3, 2), device=device, dtype=torch.int64)
        self.last_step = 3 * steps_per_epoch
        self.pending = None

    @torch.no_grad()
    def read_previous(self, epoch, step):
        if (epoch < 4 or step != self.last_step + 1 or
                epoch != (step - 1) // self.K + 1 or self.pending is not None):
            raise ValueError("Reliability clock is out of sequence")
        W, Q, M, U, positive, negative, C, Z = self.state.unbind(-1)
        W_safe = torch.where(W > 0., W, 1.)
        Q_safe = torch.where(Q > 0., Q, 1.)
        mean = M / W_safe
        n_eff = W.square() / Q_safe
        variance = (U / W_safe - mean.square()).clamp_min(0.)
        threshold = (variance / torch.where(n_eff > 0., n_eff, 1.)).sqrt()
        age = torch.where(self.j > 0, step - self.j, -1)
        initial_mass = self.rho_teacher ** (step - 1)
        reasons = torch.stack(((W < 128.) | (Q <= 0.), positive < 32., negative < 32.,
                               self.j == 0, (age < 1) | (age > self.max_age),
                               torch.full_like(self.j, initial_mass > .5, dtype=torch.bool),
                               (C < 128.) if self.signal == "rank" else torch.zeros_like(self.j, dtype=torch.bool)),
                              dim=-1)
        available = ~reasons[..., :6].any(dim=-1)
        rank = Z / torch.where(C > 0., C, 1.)
        finite(self.state, "reliability state")
        # Views of the current state are safe until the next successful commit.
        return Previous(W, Q, mean, threshold, n_eff, positive, negative, age,
                        initial_mass, available, C, rank, reasons)

    def decide(self, previous):
        quality = ((previous.C >= 128.) & (previous.rank > 0.)
                   if self.signal == "rank" else previous.R > previous.H)
        return previous.available & quality

    def observe_clean(self, student_logits, teacher_logits, y, masks, domains, step):
        if step != self.last_step + 1 or self.pending is not None:
            raise ValueError("Observation already staged or clock out of sequence")
        observation = clean_observation(student_logits, teacher_logits, y, masks, domains)
        self.pending = (step, observation)
        return observation

    @torch.no_grad()
    def commit(self):
        if self.pending is None:
            raise ValueError("No pending observation to commit")
        step, obs = self.pending
        observed = obs.n > 0.
        if self.signal == "rank":
            observed &= obs.pairs > 0.
        increments = torch.stack((obs.n, obs.n, obs.total, obs.square, obs.positive,
                                  obs.negative, obs.pairs, obs.rank_total), dim=-1)
        increments = torch.where(observed.unsqueeze(-1), increments, 0.)
        state = self.state * self.decay + increments
        finite(state, "committed reliability statistics")
        self.state = state
        self.j = torch.where(observed, step, self.j)
        self.last_step = step
        self.pending = None

    def discard(self):
        self.pending = None

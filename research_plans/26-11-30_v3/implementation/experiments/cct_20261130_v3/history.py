"""Raw FP64 event moments with separate old reads and post-Adam writes."""
import math
from dataclasses import dataclass

import torch

from .projection import digest
from .solver import ridge_solve


@dataclass(frozen=True)
class Moments:
    psi: torch.Tensor
    q: torch.Tensor
    psipsi: torch.Tensor
    psiq: torch.Tensor

    def tensors(self):
        return (self.psi, self.q, self.psipsi, self.psiq)

    def covariance(self):
        return self.psipsi - torch.outer(self.psi, self.psi), self.psiq - self.psi * self.q


@torch.no_grad()
def make_event(psi, q):
    psi, q = psi.detach().double(), q.detach().double()
    if not len(psi) or q.shape != (len(psi),):
        raise ValueError("History events require aligned nonempty pair observations")
    return Moments(psi.mean(0), q.mean(), psi.T @ psi / len(psi), psi.T @ q / len(psi))


def merge_events(events):
    return Moments(*(torch.stack(parts).mean(0) for parts in zip(*(event.tensors() for event in events))))


def bias_den(beta, count):
    return 0. if count == 0 else 1. if beta == 0. else -math.expm1(count * math.log(beta))


def group_map(group):
    return {
        "CELL": (0, 1, 2, 3, 4, 5),
        "GLOBAL": (0, 0, 0, 0, 0, 0),
        "DOMAIN": (0, 0, 1, 1, 2, 2),
        "TASK": (0, 1, 0, 1, 0, 1),
    }[group]


@dataclass(frozen=True)
class OldFit:
    count: int
    moments: Moments
    slope: torch.Tensor
    covariance: torch.Tensor
    cross: torch.Tensor
    status: dict

    def predict_q(self, psi):
        return self.moments.q + (psi - self.moments.psi) @ self.slope


class CCTHistory:
    version = "cct-raw-event-moments-v1"

    def __init__(self, groups, K, beta_h, *, projection_hash=None, mapping=None, device=None):
        self.identity = dict(version=self.version, groups=groups, K=K, beta_h=beta_h,
                             projection_hash=projection_hash, group_map_hash=digest(mapping))
        self.beta = beta_h
        zero = dict(device=device, dtype=torch.float64)
        self.raw = Moments(torch.zeros((groups, K), **zero), torch.zeros(groups, **zero),
                           torch.zeros((groups, K, K), **zero), torch.zeros((groups, K), **zero))
        self.counts = [0] * groups
        self.last_step = [-1] * groups
        self.pairs = [0] * groups
        self.endpoints = [0] * groups
        self.step_raw = [0.] * groups
        self.epoch_raw = [0.] * groups
        self.step_raw2 = [0.] * groups
        self.epoch_raw2 = [0.] * groups
        self.event_age = [0.] * groups
        self.event_age2 = [0.] * groups

    @torch.no_grad()
    def read(self, group, rho_ridge, *, solve=True, within=None):
        count = self.counts[group]
        den = bias_den(self.beta, count)
        moments = Moments(*(t[group] / den if count else t[group].clone() for t in self.raw.tensors()))
        C, b = moments.covariance()
        status = dict(solve_status="EMPTY" if not count else "NOT_REQUIRED")
        if within is not None and count and solve:
            C, b = within
            pooled_C, pooled_b = moments.covariance()
            status.update(within_trace=float(C.trace()), between_trace=float((pooled_C - C).trace()),
                          within_cross_norm=float(b.norm()), between_cross_norm=float((pooled_b - b).norm()))
        if solve and count:
            slope, details = ridge_solve(C, b, rho_ridge)
            status.update(details)
        else:
            slope = torch.zeros_like(moments.psi)
        status["bias_denominator"] = den
        return OldFit(count, moments, slope, C, b, status)

    @torch.no_grad()
    def write(self, group, event, *, step, epoch, pairs=0, endpoints=0):
        if step <= self.last_step[group]:
            raise ValueError("History requires a strictly later event per group")
        old_den = bias_den(self.beta, self.counts[group])
        self.event_age2[group] = self.beta * (self.event_age2[group] + 2 * self.event_age[group] + old_den)
        self.event_age[group] = self.beta * (self.event_age[group] + old_den)
        for raw, observed in zip(self.raw.tensors(), event.tensors()):
            raw[group].mul_(self.beta).add_(observed, alpha=1 - self.beta)
        self.counts[group] += 1
        self.last_step[group] = step
        self.pairs[group] += pairs
        self.endpoints[group] += endpoints
        self.step_raw[group] = self.beta * self.step_raw[group] + (1 - self.beta) * step
        self.epoch_raw[group] = self.beta * self.epoch_raw[group] + (1 - self.beta) * epoch
        self.step_raw2[group] = self.beta * self.step_raw2[group] + (1 - self.beta) * step ** 2
        self.epoch_raw2[group] = self.beta * self.epoch_raw2[group] + (1 - self.beta) * epoch ** 2

    def support(self, group, step, epoch):
        count = self.counts[group]
        den = bias_den(self.beta, count)
        ess = ((1 + self.beta) / (1 - self.beta) * den / (2 - den)) if count else 0.
        def variance(first, second):
            return max(0., second / den - (first / den) ** 2) if count else None

        return dict(seen_pairs=self.pairs[group], sum_event_unique_endpoints=self.endpoints[group],
                    last_global_step=self.last_step[group],
                    event_ess=ess, event_weight_sq_sum=1 / ess if ess else 0.,
                    event_half_life=math.log(.5) / math.log(self.beta) if self.beta else 0.,
                    history_mean_global_age=step - self.step_raw[group] / den if count else None,
                    history_mean_epoch_age=epoch - self.epoch_raw[group] / den if count else None,
                    history_mean_cell_event_age=self.event_age[group] / den if count else 0.,
                    history_global_age_variance=variance(self.step_raw[group], self.step_raw2[group]),
                    history_epoch_age_variance=variance(self.epoch_raw[group], self.epoch_raw2[group]),
                    history_cell_event_age_variance=variance(self.event_age[group], self.event_age2[group]))

    _clock_fields = ("counts", "last_step", "pairs", "endpoints", "step_raw", "epoch_raw",
                     "step_raw2", "epoch_raw2", "event_age", "event_age2")

    def state_dict(self):
        return dict(identity=self.identity.copy(), raw=tuple(t.clone() for t in self.raw.tensors()),
                    **{name: getattr(self, name).copy() for name in self._clock_fields})

    def load_state_dict(self, state):
        if state["identity"] != self.identity:
            raise ValueError("CCT history identity mismatch")
        for target, saved in zip(self.raw.tensors(), state["raw"], strict=True):
            if target.shape != saved.shape or target.dtype != saved.dtype or not torch.isfinite(saved).all():
                raise ValueError("CCT history raw moment mismatch")
            target.copy_(saved)
        for name in self._clock_fields:
            saved = list(state[name])
            if len(saved) != len(self.counts):
                raise ValueError("CCT history clock length mismatch")
            setattr(self, name, saved)

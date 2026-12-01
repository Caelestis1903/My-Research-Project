"""Registered CCT history loss and source routing controls."""
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .history import bias_den, group_map, make_event
from .pairs import keyed_rng, ordered_ids_hash
from .solver import ridge_solve

METHODS = {
    "M00": "SCALAR_HIST", "M01": "CURRENT_FIT", "M02": "SHUFFLE", "M03": "AGE_REPLAY",
    "M04": "SOFT_KD", "M05": "CURRENT_CONF", "M06": "NONNEG_PAIR", "M07": "REVERSE",
    "M08": "VAR_MARGIN",
}
NATIVE = {"H01": "GLOBAL", "H02": "DOMAIN", "H03": "TASK"}
POOLED = {"H10": "CELL", "H11": "GLOBAL", "H12": "DOMAIN", "H13": "TASK", "H20": "GLOBAL"}
NO_PROJECTION = {"SCALAR_HIST", "CURRENT_CONF", "VAR_MARGIN", "AGE_REPLAY"}


@dataclass(frozen=True)
class HistoryTerm:
    loss: torch.Tensor | None = None
    pair_loss: torch.Tensor | None = None
    a: torch.Tensor | None = None
    details: dict | None = None


def history_coefficient(psi, old):
    return ((psi - psi.mean(0)) @ old.slope).detach()


def build_history_term(control_id, margin, q, psi, old, event, config, context, cell, *, replay_margin=None):
    """Create the history addition, or replace ordinary pair loss for NONNEG."""
    if old is None or not old.count:
        return HistoryTerm()
    if control_id == "AGE_REPLAY":
        if replay_margin is None:
            raise ValueError("Active replay history requires its old margin")
        return HistoryTerm(loss=F.softplus(-replay_margin).mean())
    if control_id == "VAR_MARGIN":
        a = (margin - margin.mean()).detach().double()
        return HistoryTerm(loss=(margin - margin.mean()).square().mean() * .5, a=a)
    if control_id == "SCALAR_HIST":
        a = old.moments.q.expand_as(q).detach()
    elif control_id == "CURRENT_CONF":
        a = q - q.mean()
    elif control_id == "CURRENT_FIT":
        slope, status = ridge_solve(*event.covariance(), config["rho_ridge"])
        a = ((psi - psi.mean(0)) @ slope).detach()
        return HistoryTerm(loss=(a.to(margin) * margin).mean(), a=a, details={"current_fit": status})
    else:
        a = history_coefficient(psi, old)
    if control_id == "SHUFFLE":
        order = keyed_rng("CCT-SHUFFLE-v1", context, cell, "coefficient").permutation(len(a))
        a = a[torch.as_tensor(order, device=a.device)]
    elif control_id == "REVERSE":
        a = -a
    elif control_id == "SOFT_KD":
        target = (old.predict_q(psi) + 1).clamp(0, 1).detach()
        return HistoryTerm(loss=F.binary_cross_entropy_with_logits(margin, target.to(margin)),
                           a=(q + 1 - target).detach(),
                           details={"distillation_target_mean": float(target.mean())})
    elif control_id == "NONNEG_PAIR":
        rms = a.square().mean().sqrt()
        gamma = config.get("gamma", 1.)
        if not gamma or not float(rms):
            return HistoryTerm(a=a, details={"weight_ess": len(a), "weight_mean": 1., "weight_max": 1.})
        w = (len(a) * torch.softmax(-gamma * a / (rms + config.get("eps_w", 1e-12)), dim=0)).detach()
        return HistoryTerm(pair_loss=(w.to(margin) * F.softplus(-margin)).mean(), a=a,
                           details=dict(weight_ess=float(w.sum().square() / w.square().sum()),
                                        weight_mean=float(w.mean()), weight_max=float(w.max()), weights=w))
    return HistoryTerm(loss=(a.to(margin) * margin).mean(), a=a)


def pooled_positions(mode, pairs, context):
    """Partition identical non-overlapping positions across six receivers."""
    if set(pairs) != set(range(6)):
        return {}
    mapping = group_map(mode)
    incoming = {receiver: {} for receiver in range(6)}
    for cell, pair in pairs.items():
        if pair.M != 256:
            raise ValueError("Balanced history requires 256 draws per current cell")
        rng = keyed_rng("CCT-BALANCED-BANK-v1", context, cell, "positions")
        bank = rng.permutation(256)[:252]
        targets = [receiver for receiver in range(6) if mapping[receiver] == mapping[cell]]
        for receiver, positions in zip(targets, np.split(bank, len(targets))):
            incoming[receiver][cell] = positions
    return incoming


class ReplayBank:
    def __init__(self, bundle, beta):
        self.train_x, self.ids = bundle.train_x, bundle.train_row_ids
        self.beta = beta
        self.events = [[] for _ in range(6)]

    def write(self, pairs, context):
        for cell, pair in pairs.items():
            self.events[cell].append((context["global_step"], context["epoch"], pair.row_pairs))

    def sample(self, pairs, context, device):
        draws, receipts = {}, {}
        for cell, pair in pairs.items():
            events = self.events[cell]
            k = len(events)
            if not k:
                continue
            beta = self.beta
            age = np.arange(k - 1, -1, -1)
            weights = (1 - beta) * beta ** age / bias_den(beta, k)
            rng = keyed_rng("CCT-REPLAY-v1", context, cell, "events")
            selected = rng.choice(k, pair.M, replace=True, p=weights / weights.sum())
            pos_rng = keyed_rng("CCT-REPLAY-v1", context, cell, "positions")
            rows = np.empty((pair.M, 2), dtype=np.int64)
            clock = np.empty((pair.M, 3), dtype=np.int64)
            for e in np.unique(selected):
                step, epoch, event = events[e]
                mask = selected == e
                rows[mask] = event[pos_rng.integers(len(event), size=int(mask.sum()))]
                clock[mask] = (context["global_step"] - step, context["epoch"] - epoch, k - 1 - e)
            endpoints, inverse = np.unique(rows, return_inverse=True)
            idx = np.searchsorted(self.ids, endpoints)
            if (idx >= len(self.ids)).any() or not np.array_equal(self.ids[idx], endpoints):
                raise ValueError("Replay contains a row outside frozen Train")
            x = torch.as_tensor(self.train_x[idx], device=device).T
            draws[cell] = (x, torch.as_tensor(inverse.reshape(rows.shape), device=device))
            receipts[cell] = dict(sample_hash=ordered_ids_hash(rows), samples=pair.M,
                                  unique_pairs=len(np.unique(rows, axis=0)), unique_rows=len(endpoints),
                                  ages=clock.tolist(), bank_bytes=sum(event[2].nbytes for event in events))
        return draws, receipts

    def state_dict(self):
        return [[(step, epoch, rows.copy()) for step, epoch, rows in events] for events in self.events]

    def load_state_dict(self, state):
        self.events = [[(step, epoch, rows.copy()) for step, epoch, rows in events] for events in state]


def balanced_events(mode, pairs, psi, q, context, *, within=False):
    pending, sides, trace = {}, {}, {}
    for receiver, sources in pooled_positions(mode, pairs, context).items():
        observations, ids = [], []
        for cell, positions in sources.items():
            part = torch.as_tensor(positions, device=q[cell].device)
            part_psi, part_q = psi[cell][part], q[cell][part]
            observations.append((part_psi, part_q))
            ids.append(pairs[cell].row_pairs[positions])
            if within:
                sides[6 * receiver + cell] = make_event(part_psi, part_q)
        pending[receiver] = make_event(*(torch.cat(values) for values in zip(*observations)))
        combined = np.concatenate(ids)
        trace[receiver] = dict(source_positions={k: len(v) for k, v in sources.items()},
                               position_hashes={k: ordered_ids_hash(v) for k, v in sources.items()},
                               pair_count=len(combined), unique_endpoints=len(np.unique(combined)))
    return pending, sides, trace

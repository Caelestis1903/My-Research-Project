"""Scalar diagnostics computed from existing train and evaluation forwards."""

import numpy as np
import torch

from common.metrics import evaluate_cells

from .member_schedule import MEMBER_COUNT
from .optimizer import input_adapters

VALIDATION_AUX_KEYS = ("member_logits", "router_weights")


def collect_diagnostics(model, output, batch, loss_parts, epoch):
    if output.diagnostics:
        return output.diagnostics
    return {
        "ordinary_steps": int(model.wide),
        "joint_steps": int(not model.wide),
        "ordinary_rows": 0,
        **{f"assigned_rows_{k}": 0 for k in range(MEMBER_COUNT)},
    }


def parameter_counts(model):
    vocabulary = sum(adapter.table.weight.numel() for adapter in input_adapters(model))
    total = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"dense": total - vocabulary, "vocabulary": vocabulary}


@torch.no_grad()
def epoch_diagnostics(model):
    if model.wide:
        return {}
    shared, *private = [
        torch.linalg.vector_norm(adapter.table.weight) for adapter in input_adapters(model)
    ]
    ratios = (torch.stack(private) / (shared + 1e-12)).tolist()
    return {f"private_shared_norm_ratio_{k}": ratio for k, ratio in enumerate(ratios)}


@torch.no_grad()
def validation_diagnostics(aux, y, domain, valid_mask):
    if not aux:
        return {}
    members = aux["member_logits"]
    probabilities = members.sigmoid().cpu().numpy()
    logits = members.cpu().numpy()
    weights = aux["router_weights"].cpu().numpy()[valid_mask].astype(np.float64)
    diagnostics = {}
    for k in range(MEMBER_COUNT):
        metrics = evaluate_cells(y, probabilities[..., k], domain, valid_mask)
        diagnostics.update({f"member_{k}_{name}": value for name, value in metrics.items()})

    for d in range(3):
        for t in range(2):
            key = f"d{d}t{t}_member_cosine"
            eligible = (domain == d) & valid_mask[:, t]
            diagnostics[key] = None
            if eligible.any():
                centered = logits[eligible, t].astype(np.float64)
                centered -= centered.mean(axis=0)
                norms = np.linalg.norm(centered, axis=0)
                if np.any(norms == 0):
                    diagnostics[f"{key}_reason"] = "zero_centered_logit_norm"
                else:
                    unit = centered / norms
                    pairwise = unit.T @ unit
                    diagnostics[key] = float((pairwise[0, 1] + pairwise[0, 2] + pairwise[1, 2]) / 3)

    log_weights = np.log(weights, where=weights > 0, out=np.zeros_like(weights))
    diagnostics["router_entropy"] = float(-(weights * log_weights).sum(axis=-1).mean() / np.log(3))
    for k, mean in enumerate(weights.mean(axis=0)):
        diagnostics[f"router_weight_{k}"] = float(mean)
    return diagnostics

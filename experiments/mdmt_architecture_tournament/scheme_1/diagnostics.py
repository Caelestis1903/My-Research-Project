"""Additive training diagnostics reduced on device until the epoch flush."""

import math

import torch


@torch.no_grad()
def collect_diagnostics(model, output, batch, loss_parts, epoch):
    stats = output.diagnostics
    rho = stats["rho"]
    eligible = batch.valid_mask[..., None]
    count_by_task = eligible.sum(dim=0)
    mean = rho.masked_fill(~eligible, 0).sum(dim=0) / count_by_task.clamp_min(1)
    deviations = (rho - mean).square().masked_fill(~eligible, 0)
    sd = (deviations.sum(dim=0) / (count_by_task - 1).clamp_min(1)).sqrt()
    weight = count_by_task.masked_fill(count_by_task < 2, 0)
    total = rho.sum(dim=-1, keepdim=True)
    probabilities = rho / torch.where(total > 0, total, 1)
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=-1)
    gate_entropy_sum = entropy.masked_fill(~batch.valid_mask, 0).sum() / math.log(rho.shape[-1])

    return {
        **{name: value for name, value in stats.items() if name != "rho"},
        "stream_rows": rho.shape[0],
        "affine_elements": rho.shape[0] * model.field_code.weight.numel(),
        "gate_sd_weighted_sum": (sd * weight).sum(),
        "gate_sd_weight": weight.sum() * rho.shape[-1],
        "gate_entropy_sum": gate_entropy_sum,
        "gate_entropy_count": count_by_task.sum(),
    }

"""Training coverage, gradients and same-forward raw ranking readouts."""

import math

import numpy as np
from scipy.stats import rankdata
import torch

from .pair_sampler import CELLS, PAIR_K, cell_name

VALIDATION_AUX_KEYS = ("rank_logits",)
CELL_FIELDS = (
    "anchors_y0", "anchors_y1", "fallback_steps", "sampled_y0", "sampled_y1",
    "unique_y0", "unique_y1", "coverage_y0", "coverage_y1", "pairs", "margin_mean",
    "pair_grad_norm_mean", "pair_grad_entries", "pair_grad_finite_fraction",
)


def parameter_counts(model):
    vocabulary = model.adapter.table.weight.numel()
    total = sum(p.numel() for p in model.parameters())
    return {"vocabulary": vocabulary, "dense": total - vocabulary, "total": total}


@torch.no_grad()
def collect_diagnostics(model, output, batch, loss_parts, epoch):
    step = batch.step_context.pop("scheme_3")
    added = len(step.added.x)
    diagnostics = output.diagnostics
    margins = diagnostics.pop("margin_sums")
    values = {
        **diagnostics,
        "calibration_backbone_probe_count": int(batch.step_context["batch_ordinal"] == 1),
        "calibration_rows": len(step.calibration_rows),
        "calibration_labels": len(step.calibration_labels),
        "sampled_rows": added,
        "max_added_rows_per_step": added,
    }
    gradients = [scores.grad for scores in step.scores]
    norms = torch._foreach_norm(gradients)
    finite = torch.isfinite(torch.cat(gradients))
    torch._assert_async(finite.all(), "Nonfinite Scheme 3 pair-score gradients")
    lengths = [len(grad) for grad in gradients]
    groups = finite.split(lengths)
    for (d, t), cell, margin, norm, flags in zip(model.cells, step.cells, margins, norms, groups, strict=True):
        prefix = cell_name(d, t)
        n0, n1 = cell.anchor_counts
        k0, k1 = cell.pool_counts
        values.update({
            f"{prefix}_anchors_y0": n0,
            f"{prefix}_anchors_y1": n1,
            f"{prefix}_fallback_steps": int(not (n0 or n1)),
            f"{prefix}_sampled_y0": k0,
            f"{prefix}_sampled_y1": k1,
            f"{prefix}_pairs": PAIR_K * ((n0 + n1) or PAIR_K),
            f"{prefix}_margin_sum": margin,
            f"{prefix}_pair_grad_norm": norm,
            f"{prefix}_pair_grad_entries": len(flags),
            f"{prefix}_pair_grad_finite": flags.sum(),
        })
    return values


@torch.no_grad()
def epoch_diagnostics(model, state, sums, updates):
    probe_count = int(sums["calibration_backbone_probe_count"])
    slopes = torch.stack([calibrator.slopes() for calibrator in model.calibrators.values()])
    slope_min, slope_max, *scales = torch.cat((
        slopes.amin().view(1), slopes.amax().view(1), model.bridge_scales,
    )).cpu().tolist()
    if not all(math.isfinite(value) for value in (slope_min, slope_max, *scales)):
        raise ValueError("Nonfinite Scheme 3 calibrator slopes or bridge scales")

    values = {key: int(sums[key]) for key in (
        "calibration_rows", "calibration_labels", "sampled_rows", "max_added_rows_per_step",
    )}
    values.update(
        shared_grad_norm_mean=sums["shared_grad_norm"] / updates,
        calibration_backbone_grad_norm=sums["calibration_backbone_grad_norm"] / probe_count,
        calibration_backbone_probe_count=probe_count,
        slope_min=slope_min,
        slope_max=slope_max,
        calibration_logit_change_mean=sums["calibration_logit_change_sum"] / values["calibration_labels"],
    )
    values.update({f"bridge_d{d}": scale for d, scale in enumerate(scales)})
    for d, t in CELLS:
        key = cell_name(d, t)
        if key not in state.pools:
            values.update({f"{key}_{field}": None for field in CELL_FIELDS})
            continue
        for field in (
            "anchors_y0", "anchors_y1", "fallback_steps", "sampled_y0", "sampled_y1",
            "pairs", "pair_grad_entries",
        ):
            name = f"{key}_{field}"
            values[name] = int(sums[name])
        for label, seen in enumerate(state.seen[key]):
            unique = int(seen.sum())
            values[f"{key}_unique_y{label}"] = unique
            values[f"{key}_coverage_y{label}"] = unique / len(seen)
            seen.fill(False)
        values[f"{key}_margin_mean"] = sums[f"{key}_margin_sum"] / values[f"{key}_pairs"]
        values[f"{key}_pair_grad_norm_mean"] = sums[f"{key}_pair_grad_norm"] / updates
        values[f"{key}_pair_grad_finite_fraction"] = (
            sums[f"{key}_pair_grad_finite"] / values[f"{key}_pair_grad_entries"]
        )
    return values


def validation_diagnostics(aux, y, domain, valid_mask):
    logits = np.asarray(aux["rank_logits"])
    values, aucs, rows = {}, [], []
    for d, t in CELLS:
        eligible = (domain == d) & valid_mask[:, t]
        target = y[eligible, t]
        name = f"raw_{cell_name(d, t)}_auc"
        values[name] = None
        if len(target):
            scores = logits[eligible, t]
            positives = target == 1
            n1 = int(positives.sum())
            n0 = len(target) - n1
            if not (n0 and n1 and np.isfinite(scores).all()):
                raise ValueError(f"Raw rank AUC requires finite scores and two classes in {name}")
            ranks = rankdata(scores, method="average")
            auc = float((ranks[positives].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
            values[name] = auc
            aucs.append(auc)
            rows.append(len(target))
    values["raw_macro_auc"] = float(np.mean(aucs))
    values["raw_traffic_auc"] = float(np.average(aucs, weights=rows))
    return values

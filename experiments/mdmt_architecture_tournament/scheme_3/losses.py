"""Equal-cell pairwise logistic loss and natural-subset calibration BCE."""

import torch
from torch.nn import functional as F

from .pair_sampler import PAIR_K


def _margins(scores, cell):
    n0, n1 = cell.anchor_counts
    anchors, negative, positive = scores.split((n0 + n1, *cell.pool_counts))
    if not (n0 or n1):
        return (positive[:, None] - negative[None, :],)
    margins = []
    if n0:
        margins.append(positive[None, :] - anchors.index_select(0, cell.anchor_rows[0])[:, None])
    if n1:
        margins.append(anchors.index_select(0, cell.anchor_rows[1])[:, None] - negative[None, :])
    return margins


def pairwise_logistic(margins):
    return F.softplus(-margins)


def compute_loss(output, batch, model, loss_config, step_context):
    step = step_context["scheme_3"]
    cell_losses = []
    margin_sums = []
    for scores, cell in zip(step.scores, step.cells, strict=True):
        margins = _margins(scores, cell)
        pairs = PAIR_K * (sum(cell.anchor_counts) or PAIR_K)
        cell_losses.append(sum(pairwise_logistic(margin).sum() for margin in margins) / pairs)
        margin_sums.append(sum(margin.detach().sum() for margin in margins))
    rank_loss = torch.stack(cell_losses).mean()

    cal_scores, cal_logits = model.calibration_forward(batch, step)
    cal_loss = F.binary_cross_entropy_with_logits(cal_logits, step.calibration_labels)
    probe_count = int(step_context["batch_ordinal"] == 1)
    probe_norm = cal_loss.new_zeros(())
    if probe_count:
        gradients = torch.autograd.grad(
            cal_loss, tuple(model.ranker_parameters()), allow_unused=True, retain_graph=True,
        )
        live = [gradient for gradient in gradients if gradient is not None]
        if live:
            probe_norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(live))).detach()
    with torch.no_grad():
        all_scores = torch.cat((*step.scores, cal_scores, cal_logits))
        torch._assert_async(torch.isfinite(all_scores).all(), "Nonfinite Scheme 3 training scores")
        output.diagnostics.update(
            margin_sums=torch.stack(margin_sums),
            calibration_logit_change_sum=(cal_logits - cal_scores).abs().sum(),
            calibration_backbone_grad_norm=probe_norm,
        )
    return rank_loss + cal_loss, {"rank_loss": rank_loss.detach(), "calibration_bce": cal_loss.detach()}

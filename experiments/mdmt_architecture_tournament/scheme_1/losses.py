"""Equal-weight BCE over eligible row-task labels."""

from torch.nn import functional as F


def compute_loss(output, batch, model, loss_config, step_context):
    valid = batch.valid_mask
    denominator = valid.sum()
    main_bce = F.binary_cross_entropy_with_logits(output.logits, batch.y, reduction="none")
    aux_bce = F.binary_cross_entropy_with_logits(output.aux["logits"], batch.y, reduction="none")
    main = main_bce.masked_fill(~valid, 0).sum() / denominator
    aux = aux_bce.masked_fill(~valid, 0).sum() / denominator
    return main + aux, {"main": main.detach(), "aux": aux.detach()}

"""Masked BCE objectives and isolated member/router gradients."""

from torch.nn import functional as F


PART_KEYS = ("ordinary_bce", "member_bce", "representation_bce", "router_bce", "semantic_ce")


def masked_bce(logits, y, valid_mask, valid_count):
    element = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return element.masked_fill(~valid_mask, 0).sum() / valid_count


def joint_objectives(members, weights, y, valid_mask, *, learned_router):
    valid_count = valid_mask.sum(dtype=y.dtype)
    element = F.binary_cross_entropy_with_logits(members, y[..., None].expand_as(members), reduction="none")
    member_bce = element.masked_fill(~valid_mask[..., None], 0).sum() / (valid_count * members.shape[-1])
    if learned_router:
        representation = (weights.detach() * members).sum(dim=-1)
        router_logits = (weights * members.detach()).sum(dim=-1)
        router_bce = masked_bce(router_logits, y, valid_mask, valid_count)
        utility = (-element.detach() / 0.5).softmax(dim=-1)
        semantic = -(utility * (weights + 1e-8).log()).sum(dim=-1)
        semantic_ce = semantic.masked_fill(~valid_mask, 0).sum() / valid_count
    else:
        representation = members.mean(dim=-1)
        router_bce = semantic_ce = member_bce.new_zeros(())
    representation_bce = masked_bce(representation, y, valid_mask, valid_count)
    return member_bce, representation_bce, router_bce, semantic_ce


def compute_loss(output, batch, model, loss_config, step_context):
    y = batch.y.masked_fill(~batch.valid_mask, 0)
    if "member_logits" in output.aux:
        joint_parts = joint_objectives(
            output.aux["member_logits"], output.aux["router_weights"], y, batch.valid_mask,
            learned_router=model.router is not None,
        )
        loss = 0.5 * sum(joint_parts)
        parts = (loss.new_zeros(()), *joint_parts)
    else:
        valid_count = batch.valid_mask.sum(dtype=y.dtype)
        loss = masked_bce(output.logits, y, batch.valid_mask, valid_count)
        zero = loss.new_zeros(())
        parts = (loss, zero, zero, zero, zero)
    return loss, {key: part.detach() for key, part in zip(PART_KEYS, parts, strict=True)}

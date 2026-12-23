"""EXP094 A2 training graph with detached outer response weights."""
from contextlib import contextmanager

import torch
from torch.nn import functional as F

from experiments.va_hat_20261220 import models as native
from .response import ResponseState, choose, matched_weights, outer_consistency, require_tensor


@contextmanager
def preserve_modes(*models):
    modes = [(module, module.training) for model in models for module in model.modules()]
    try:
        yield
    finally:
        for module, mode in modes:
            module.training = mode


@torch.no_grad()
def student_clean_logits(model, dataset, embedding, masks):
    with preserve_modes(model):
        model.eval()
        return native.forward_from_embedding(model, dataset, embedding.detach(), masks)


@torch.no_grad()
def measure_response(model, teacher, dataset, embedding, perturbed, masks, clean_logits):
    """Three extra eval forwards on the same detached student representation."""
    with preserve_modes(model, teacher):
        model.eval()
        teacher.eval()
        ds = native.forward_from_embedding(model, dataset, perturbed.detach(), masks) - clean_logits
        teacher_clean = native.forward_from_embedding(teacher, dataset, embedding.detach(), masks)
        dh = native.forward_from_embedding(teacher, dataset, perturbed.detach(), masks) - teacher_clean
    return ds, dh


def loss_terms(model, teacher, config, x, y, masks, epoch, step, state):
    if config["mechanism"] != "A2":
        raise ValueError("T2 requires the native A2 direction and target")
    weight = native.consistency_weight(config, epoch)
    alpha = config.get("t2_alpha", 0.)
    if not weight or alpha == 0:
        return native.loss_terms(model, teacher, config, x, y, masks, epoch, step)
    if (config["t2_family"] not in ("P", "C")
            or config["t2_variant"] not in ("HIST", "CURRENT", "SHUFFLE", "POOL")
            or config["t2_sign"] not in (-1, 1) or alpha != .5):
        raise ValueError("Unregistered response configuration")
    if state.pending is not None:
        raise RuntimeError("Prior response step requires commit or discard")

    dataset = config["dataset"]
    width = config["non_domain_width"]

    # Same supervised graph and operation order as native.loss_terms.
    embedding = native.embed(model, dataset, x)
    if dataset == native.p.KUAI:
        logits = native.r5.forward_from_embedding(model, embedding, masks)
    else:
        h, _ = native.r7.trunk_from_embedding(model, embedding, masks, return_cross=True)
        logits = native.r7.logits_from_trunk(model, h, masks, detach_gate=True)
    supervised = F.binary_cross_entropy_with_logits(logits, y)

    clean_logits = student_clean_logits(model, dataset, embedding, masks)
    target = clean_logits.sigmoid()
    with preserve_modes(model):
        direction = native.probe_direction(model, teacher, config, embedding, masks,
                                           target, None, epoch, step)
    perturbed, radius = native.perturb(embedding, width, config["eps_rel"], direction)
    student, historical = measure_response(model, teacher, dataset, embedding, perturbed, masks, clean_logits)
    nonzero = radius.ne(0).any(dim=1)
    require_tensor(torch.isfinite(student).all() & torch.isfinite(historical).all()
                   & torch.isfinite(clean_logits).all() & torch.isfinite(direction.gradient).all()
                   & torch.isfinite(radius).all(), "Nonfinite perturbation or response")
    choice = choose(student, historical, masks, nonzero, state.history, config, epoch, step)
    require_tensor(torch.isfinite(choice.observation).all() & torch.isfinite(choice.score).all(),
                   "Nonfinite response score")
    proposed = state.history.propose(choice.observation, masks, nonzero)

    # The native isolated training-mode dropout, with unchanged perturbed E.
    if dataset == native.p.KUAI:
        with native.r5.isolated_dropout(embedding.device, config["seed"], epoch, step):
            adv = native.r5.forward_from_embedding(model, perturbed, masks)
    else:
        with native.r7._isolated_rng(perturbed.device, dataset, config["seed"], epoch, step, "vat_dropout"):
            h_adv = native.r7.trunk_from_embedding(model, perturbed, masks)
            adv = native.r7.logits_from_trunk(model, h_adv, masks, detach_gate=True)
    match = matched_weights(adv, target, choice, config["t2_sign"], alpha,
                            config.get("t2_force_unit", False))
    consistency = outer_consistency(adv, target, match)
    total = supervised + weight * consistency
    require_tensor(torch.isfinite(total), "Nonfinite total response loss")

    with torch.no_grad():
        dose = native.dose_values(radius, config["eps_rel"], direction)
        require_tensor(torch.isfinite(dose.raw_grad_norm).all()
                       & torch.isfinite(dose.radius).all()
                       & torch.isfinite(dose.relative_radius).all(), "Nonfinite VAT dose")
        state.stage(proposed, dict(
            student=student, teacher=historical, choice=choice, match=match,
            p=target, adv=adv.detach(),
            supervised=F.binary_cross_entropy_with_logits(logits.detach(), y, reduction="none"),
            y=y.detach(), masks=masks, nonzero=nonzero, dose=dose,
            nominal=config["eps_rel"] * direction.scale.flatten(), consistency_weight=weight,
        ))
        if state.trace is not None:
            # Used only by cloned-step checks. No extra train-path forward or RNG.
            state.trace.update(embedding=embedding.detach(), p=target, g=direction.gradient,
                               r=radius, perturbed=perturbed.detach(), adv=adv.detach(),
                               delta_s=student, delta_h=historical,
                               w=match.weight, q=choice.score, valid=choice.valid,
                               scale=choice.scale, history_count=state.history.count,
                               history_median=state.history.median)
    return native.Terms(supervised, consistency, total, direction.raw_norm, dose,
                        (adv.detach().sigmoid() - target).abs())

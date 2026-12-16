"""Fixed1 and the Round 9 historical-teacher training objectives."""

from contextlib import ExitStack, contextmanager
from functools import cache
from typing import NamedTuple

from . import provenance

import torch
from torch.nn import functional as F

from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.m3oe_havat_cur_asam_r8_20261215 import models as r8_models
from experiments.m3oe_havat_r5_20261215 import models as r5_models
from experiments.m3oe_dsmh_cross_r7_20261215 import models as r7_models, provenance as r7
from experiments.m3oe_pert_ema_r4_20261214.models import derive_seed, membership


XI = 0.01
PGD2_EPS_REL = 0.10
ASAM_TENSORS = 33
ASAM_SCALARS = {provenance.KUAI: 1_563_008, provenance.ML: 569_984}

embed = r7_models.embed
trunk_from_embedding = r7_models.trunk_from_embedding
logits_from_trunk = r7_models.logits_from_trunk


def asam_parameters(model):
    return tuple((name, parameter) for name, parameter in model.named_parameters()
                 if parameter.requires_grad and not name.startswith("embedding.") and parameter.ndim >= 2)


def build_model(bundle, dataset, arm, seed):
    expected = provenance.PARAM_COUNTS[dataset][arm]
    if _recipe(arm)["profile"] == "a00":
        model = r7_models.views.make_model(bundle, r7.source_config()["datasets"][dataset])
        model.non_domain_width = provenance.NONDOMAIN_DIM[dataset]
    else:
        plain_arm = r7.DS_MH if dataset == provenance.KUAI else r7.INCUMBENT
        model = r7_models.build_model(bundle, dataset, plain_arm, seed)
    if sum(parameter.numel() for parameter in model.parameters()) != expected:
        raise ValueError(f"Unexpected fixed1 parameter count for {dataset}")
    upper = asam_parameters(model)
    if len(upper) != ASAM_TENSORS or sum(parameter.numel() for _, parameter in upper) != ASAM_SCALARS[dataset]:
        raise ValueError(f"Unexpected ASAM parameter subset for {dataset}")
    return model


def initialize_model(bundle, dataset, arm, seed, device):
    baseline.setup(seed, baseline.A1, device)
    return build_model(bundle, dataset, arm, seed).to(device)


def base_state_dict(model):
    return model.state_dict()


def forward_from_embedding(model, embedding, masks):
    return logits_from_trunk(model, trunk_from_embedding(model, embedding, masks), masks)


def forward_clean_logits(model, x, masks):
    return forward_from_embedding(model, embed(model, x), masks)


def native_probabilities_and_logits(model, x, masks):
    """Keep native probabilities and route the raw logits from the same forward."""
    tower_outputs = []

    def capture(_tower, _inputs, output):
        tower_outputs.append(output.squeeze(1))

    with ExitStack() as hooks:
        for tower in model.tower:
            hooks.enter_context(tower.register_forward_hook(capture))
        probabilities = model(x.T)

    if len(tower_outputs) != model.task_num * model.domain_num:
        raise RuntimeError("Unexpected native tower forward count")
    logits = torch.zeros_like(probabilities)
    for task in range(model.task_num):
        for domain in range(model.domain_num):
            tower_index = task * model.domain_num + domain
            logits[:, task] = torch.where(masks[domain], tower_outputs[tower_index], logits[:, task])
    return probabilities, logits


def mh_logits(z_fast, z_slow):
    return 0.5 * (z_fast + z_slow)


@cache
def _recipe(arm):
    return provenance.arm_recipe(arm)


def _ramp(epoch):
    return min(1.0, max(0.0, (epoch - 3) / 6))


def consistency_weight(arm, epoch):
    return _recipe(arm)["lambda_max"] * _ramp(epoch)


def epsilon_relative(arm, epoch):
    return _recipe(arm)["eps_rel"] if epoch >= 4 else None


def asam_radius(arm, epoch):
    rho_max = _recipe(arm)["asam_rho_max"]
    return rho_max * _ramp(epoch) if epoch >= 4 and rho_max is not None else None


def stream_key(dataset, seed, epoch, step, stream):
    if stream in ("vat_dir", "vat_dropout"):
        if dataset == provenance.KUAI:
            return r5_models.stream_key(seed, epoch, step, stream)
        return r7_models.stream_key(dataset, seed, epoch, step, stream)
    return r8_models.stream_key(dataset, seed, epoch, step, stream)


def private_generator(device, dataset, seed, epoch, step, stream):
    seed_key = stream_key(dataset, seed, epoch, step, stream)
    return torch.Generator(device=device).manual_seed(derive_seed(seed_key))


@contextmanager
def isolated_rng(device, dataset, seed, epoch, step, stream):
    devices = []
    generator = torch.default_generator
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        devices = [index]
        generator = torch.cuda.default_generators[index]
    with torch.random.fork_rng(devices=devices):
        generator.manual_seed(derive_seed(stream_key(dataset, seed, epoch, step, stream)))
        yield


def _normalize_rows(vector):
    return vector / vector.norm(dim=1, keepdim=True).clamp_min(1e-8)


class Direction(NamedTuple):
    emb_norm: torch.Tensor
    emb_scale: torch.Tensor
    emb_random: torch.Tensor
    emb_gradient: torch.Tensor
    emb_adversarial: torch.Tensor


def perturb_embedding(embedding, width, scaled_direction):
    return torch.cat((embedding[:, :width] + scaled_direction, embedding[:, width:]), dim=1)


def _probe_inputs(embedding, width, *, dataset, seed, epoch, step):
    reference = embedding.detach()
    non_domain = reference[:, :width]
    emb_norm = non_domain.norm(dim=1, keepdim=True)
    emb_scale = emb_norm.clamp_min(1e-6)
    generator = private_generator(embedding.device, dataset, seed, epoch, step, "vat_dir")
    emb_random = _normalize_rows(torch.randn(non_domain.shape, device=embedding.device, dtype=embedding.dtype,
                                            generator=generator))
    return reference, emb_norm.squeeze(1), emb_scale, emb_random


def _probe_gradient(model, reference, masks, target, delta):
    delta = delta.detach().requires_grad_(True)
    logits = forward_from_embedding(model, perturb_embedding(reference, model.non_domain_width, delta), masks)
    probe_loss = F.binary_cross_entropy_with_logits(logits, target)
    (gradient,) = torch.autograd.grad(probe_loss, (delta,), only_inputs=True)
    return gradient.detach()


def vat_direction(model, embedding, masks, target, *, dataset, seed, epoch, step):
    reference, emb_norm, emb_scale, emb_random = _probe_inputs(
        embedding, model.non_domain_width, dataset=dataset, seed=seed, epoch=epoch, step=step,
    )
    delta = XI * emb_scale * emb_random
    was_training = model.training
    try:
        model.eval()
        gradient = _probe_gradient(model, reference, masks, target, delta)
    finally:
        model.train(was_training)
    return Direction(emb_norm, emb_scale, emb_random, gradient, _normalize_rows(gradient))


def pgd2_direction(model, embedding, masks, target, *, dataset, seed, epoch, step):
    """Return the projected displacement in emb_adversarial."""
    reference, emb_norm, emb_scale, emb_random = _probe_inputs(
        embedding, model.non_domain_width, dataset=dataset, seed=seed, epoch=epoch, step=step,
    )
    delta = XI * emb_scale * emb_random
    radius = PGD2_EPS_REL * emb_scale
    increment = (0.5 * PGD2_EPS_REL) * emb_scale
    was_training = model.training
    try:
        model.eval()
        for _ in range(2):
            gradient = _probe_gradient(model, reference, masks, target, delta)
            delta.add_(increment * _normalize_rows(gradient))
    finally:
        model.train(was_training)
    projection = (radius / delta.norm(dim=1, keepdim=True).clamp_min_(1e-8)).clamp_max_(1.0)
    return Direction(emb_norm, emb_scale, emb_random, gradient, delta.mul_(projection))


def clean_logits(model, embedding, masks):
    trunk = trunk_from_embedding(model, embedding, masks)
    return logits_from_trunk(model, trunk, masks), trunk


def adversarial_logits(model, embedding, masks, scaled_direction, *, dataset, seed, epoch, step):
    perturbed = perturb_embedding(embedding, model.non_domain_width, scaled_direction)
    with isolated_rng(embedding.device, dataset, seed, epoch, step, "vat_dropout"):
        return forward_from_embedding(model, perturbed, masks)


@torch.no_grad()
def _asam_displacement(parameters, rho):
    # One flat FP32 reduction over the entire registered subset implements the joint norm.
    originals = torch.cat([parameter.flatten() for parameter in parameters])
    gradients = torch.cat([parameter.grad.flatten() for parameter in parameters])
    scales = originals.abs().clamp_min_(1e-3)
    weighted = scales * gradients
    joint_norm = weighted.square_().sum().sqrt_().clamp_min_(1e-12)
    del weighted
    displacement = scales.square_().mul_(gradients).mul_(rho).div_(joint_norm)
    pieces = displacement.split([parameter.numel() for parameter in parameters])
    displacements = tuple(piece.view_as(parameter) for piece, parameter in zip(pieces, parameters, strict=True))
    return originals, displacements, displacement.norm()


@torch.no_grad()
def _restore_asam(parameters, originals):
    pieces = originals.split([parameter.numel() for parameter in parameters])
    torch._foreach_copy_(parameters, tuple(piece.view_as(parameter)
                                          for piece, parameter in zip(pieces, parameters, strict=True)))


def _asam_backward(model, optimizer, x, y, masks, scaled_direction, target, weight, rho, rng):
    parameters = tuple(parameter for _, parameter in asam_parameters(model) if parameter.grad is not None)
    originals, displacements, perturbation_norm = _asam_displacement(parameters, rho)
    try:
        with torch.no_grad():
            torch._foreach_add_(parameters, displacements)
        optimizer.zero_grad(set_to_none=True)
        embedding = embed(model, x)
        with isolated_rng(embedding.device, **rng, stream="asam_clean_dropout"):
            logits, _ = clean_logits(model, embedding, masks)
        supervised = F.binary_cross_entropy_with_logits(logits, y)
        adversarial = adversarial_logits(model, embedding, masks, scaled_direction, **rng)
        vat = F.binary_cross_entropy_with_logits(adversarial, target)
        loss = supervised + weight * vat
        loss.backward()
    finally:
        _restore_asam(parameters, originals)
    return loss.detach(), perturbation_norm


class BatchTerms(NamedTuple):
    supervised: torch.Tensor
    vat: torch.Tensor | None
    loss: torch.Tensor
    asam_loss: torch.Tensor | None
    asam_pert_norm: torch.Tensor | None
    emb_norm: torch.Tensor
    trunk_norm: torch.Tensor
    grad_nonzero: torch.Tensor | None
    abs_difference: torch.Tensor | None
    clean_hist: torch.Tensor | None


def backward_batch(model, teacher, optimizer, x, y, masks, *, dataset, arm, seed, epoch, step):
    """Compute the gradients for one Adam update and return detached diagnostics."""
    weight = consistency_weight(arm, epoch)
    optimizer.zero_grad(set_to_none=True)
    embedding = embed(model, x)
    logits, trunk = clean_logits(model, embedding, masks)
    supervised = F.binary_cross_entropy_with_logits(logits, y)
    trunk_norm = trunk.detach().norm(dim=1)
    if weight == 0.0:
        emb_norm = embedding[:, :model.non_domain_width].detach().norm(dim=1)
        supervised.backward()
        return BatchTerms(supervised.detach(), None, supervised.detach(), None, None,
                          emb_norm, trunk_norm, None, None, None)

    with torch.no_grad():
        teacher.eval()
        target = forward_clean_logits(teacher, x, masks).sigmoid()
    rng = dict(dataset=dataset, seed=seed, epoch=epoch, step=step)
    recipe = _recipe(arm)
    if recipe["method"] == "pgd2":
        direction = pgd2_direction(model, embedding, masks, target, **rng)
        scaled_direction = direction.emb_adversarial
    else:
        direction = vat_direction(model, embedding, masks, target, **rng)
        scaled_direction = (recipe["eps_rel"] * direction.emb_scale) * direction.emb_adversarial
    emb_norm = direction.emb_norm
    grad_nonzero = direction.emb_gradient.ne(0).any(dim=1)
    del direction
    adversarial = adversarial_logits(model, embedding, masks, scaled_direction, **rng)
    vat = F.binary_cross_entropy_with_logits(adversarial, target)
    clean_hist = None
    if recipe["method"] == "sym_hist":
        clean_hist = F.binary_cross_entropy_with_logits(logits, target)
        loss = supervised + weight * (0.5 * clean_hist + vat)
        clean_hist = clean_hist.detach()
    else:
        loss = supervised + weight * vat
    loss.backward()

    asam_loss = asam_pert_norm = None
    rho = asam_radius(arm, epoch)
    if rho is not None:
        asam_loss, asam_pert_norm = _asam_backward(model, optimizer, x, y, masks, scaled_direction, target,
                                                  weight, rho, rng)
    abs_difference = (adversarial.detach().sigmoid() - target).abs()
    return BatchTerms(supervised.detach(), vat.detach(), loss.detach(), asam_loss, asam_pert_norm,
                      emb_norm, trunk_norm, grad_nonzero, abs_difference, clean_hist)

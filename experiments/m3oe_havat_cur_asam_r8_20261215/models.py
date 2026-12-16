"""Plain fixed1 and the Round 8 embedded HA-VAT and upper-weight ASAM passes."""

from contextlib import ExitStack, contextmanager
from typing import NamedTuple

from . import provenance

import torch
from torch.nn import functional as F

from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.m3oe_dsmh_cross_r7_20261215 import models as r7_models, provenance as r7
from experiments.m3oe_pert_ema_r4_20261214.models import derive_seed, membership


XI = 0.01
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
    # Both selectors use plain fixed1. R7 registered its INCUMBENT selector only on MovieLens.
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


def consistency_weight(arm, epoch):
    ramp_epochs = {provenance.CUR: 3, provenance.ASAM: 6}[arm]
    return min(1.0, max(0.0, (epoch - 3) / ramp_epochs))


def epsilon_relative(arm, epoch):
    if epoch <= 3:
        return None
    if arm == provenance.CUR:
        return 0.02 + 0.14 * min(1.0, max(0.0, (epoch - 4) / 8.0))
    if arm == provenance.ASAM:
        return 0.10
    raise ValueError(f"Unknown Round 8 arm {arm}")


def asam_radius(arm, epoch):
    if arm == provenance.ASAM and epoch >= 4:
        return 0.05 * consistency_weight(arm, epoch)
    return None


def stream_key(dataset, seed, epoch, step, stream):
    return f"{provenance.VERSION}|{dataset}|{seed}|{epoch}|{step}|{stream}"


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


def vat_direction(model, embedding, masks, target, *, dataset, seed, epoch, step):
    width = model.non_domain_width
    reference = embedding.detach()
    non_domain = reference[:, :width]
    emb_norm = non_domain.norm(dim=1, keepdim=True)
    emb_scale = emb_norm.clamp_min(1e-6)
    generator = private_generator(embedding.device, dataset, seed, epoch, step, "vat_dir")
    emb_random = _normalize_rows(torch.randn(non_domain.shape, device=embedding.device, dtype=embedding.dtype,
                                            generator=generator))
    delta = (XI * emb_scale * emb_random).requires_grad_(True)
    try:
        model.eval()
        logits = forward_from_embedding(model, perturb_embedding(reference, width, delta), masks)
        probe_loss = F.binary_cross_entropy_with_logits(logits, target)
        (gradient,) = torch.autograd.grad(probe_loss, (delta,), only_inputs=True)
    finally:
        model.train()
    gradient = gradient.detach()
    return Direction(emb_norm.squeeze(1), emb_scale, emb_random, gradient, _normalize_rows(gradient))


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
def _restore_asam(parameters, originals, displacements):
    torch._foreach_sub_(parameters, displacements)
    restored = torch.cat([parameter.flatten() for parameter in parameters])
    return restored.sub_(originals).abs_().amax()


@torch.no_grad()
def _reset_asam(parameters, originals):
    pieces = originals.split([parameter.numel() for parameter in parameters])
    torch._foreach_copy_(parameters, tuple(piece.view_as(parameter)
                                          for piece, parameter in zip(pieces, parameters, strict=True)))


def _asam_backward(model, optimizer, x, y, masks, scaled_direction, target, weight, rho, rng):
    parameters = tuple(parameter for _, parameter in asam_parameters(model) if parameter.grad is not None)
    originals, displacements, perturbation_norm = _asam_displacement(parameters, rho)
    try:
        with torch.no_grad():
            torch._foreach_add_(parameters, displacements)
    except BaseException:
        _reset_asam(parameters, originals)
        raise
    try:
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
        try:
            error = _restore_asam(parameters, originals, displacements).item()
            if not error < 1e-6:
                raise FloatingPointError(f"ASAM weight restoration exceeded tolerance: {error}")
        except BaseException:
            _reset_asam(parameters, originals)
            raise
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
                          emb_norm, trunk_norm, None, None)

    with torch.no_grad():
        teacher.eval()
        target = forward_clean_logits(teacher, x, masks).sigmoid()
    rng = dict(dataset=dataset, seed=seed, epoch=epoch, step=step)
    direction = vat_direction(model, embedding, masks, target, **rng)
    eps = epsilon_relative(arm, epoch)
    scaled_direction = ((eps * direction.emb_scale) * direction.emb_adversarial).detach()
    emb_norm = direction.emb_norm
    grad_nonzero = direction.emb_gradient.ne(0).any(dim=1)
    del direction
    adversarial = adversarial_logits(model, embedding, masks, scaled_direction, **rng)
    vat = F.binary_cross_entropy_with_logits(adversarial, target)
    loss = supervised + weight * vat
    loss.backward()

    asam_loss = asam_pert_norm = None
    rho = asam_radius(arm, epoch)
    if rho is not None:
        asam_loss, asam_pert_norm = _asam_backward(model, optimizer, x, y, masks, scaled_direction, target,
                                                  weight, rho, rng)
    abs_difference = (adversarial.detach().sigmoid() - target).abs()
    return BatchTerms(supervised.detach(), vat.detach(), loss.detach(), asam_loss, asam_pert_norm,
                      emb_norm, trunk_norm, grad_nonzero, abs_difference)

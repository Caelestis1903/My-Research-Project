"""Field-aware historical-teacher objectives for the exact native fixed1 model."""

from contextlib import contextmanager
from typing import NamedTuple

import torch
from torch.nn import functional as F

from .provenance import FIELD, FSD, VERSION

from experiments.m3oe_pert_ema_r4_20261214.models import (
    DOMAIN_START, FIELDS, FIELD_WIDTH, derive_seed, field_order, forward_from_embedding, membership,
)

XI = 0.01
EPS_REL = {FIELD: 0.12, FSD: 0.10}
FIELD_DROP_RATE = 0.06


def embed(model, x):
    return model.embedding(x.T, model.features, squeeze_dim=True)


def forward_clean_logits(model, x, masks):
    return forward_from_embedding(model, embed(model, x), masks)


def stream_key(seed, epoch, step, stream):
    return f"{VERSION}|kuairand|{seed}|{epoch}|{step}|{stream}"


def private_generator(device, seed, epoch, step, stream):
    return torch.Generator(device=device).manual_seed(derive_seed(stream_key(seed, epoch, step, stream)))


@contextmanager
def isolated_dropout(device, seed, epoch, step):
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        generator = torch.cuda.default_generators[device.index] if devices else torch.default_generator
        generator.manual_seed(derive_seed(stream_key(seed, epoch, step, "vat_dropout")))
        yield


def field_drop(fields, order, *, seed, epoch, step):
    generator = private_generator(fields.device, seed, epoch, step, "field_drop")
    keep_rng = torch.rand((len(fields), FIELDS), device=fields.device, dtype=torch.float32,
                          generator=generator) >= FIELD_DROP_RATE
    keep_fields = keep_rng.index_select(1, order).unsqueeze(2).to(torch.float32)
    keep_flat = keep_fields.expand_as(fields).flatten(1)
    dropped = (fields * (keep_fields / (1 - FIELD_DROP_RATE))).flatten(1)
    return dropped, keep_flat, keep_fields


def normalize(vector):
    return vector / vector.norm(dim=-1, keepdim=True).clamp_min(1e-8)


class Direction(NamedTuple):
    scale: torch.Tensor
    random: torch.Tensor
    delta: torch.Tensor
    gradient: torch.Tensor
    adversarial: torch.Tensor


def vat_direction(model, non_domain, domain, masks, target, *, keep_flat, seed, epoch, step):
    non_domain = non_domain.detach()
    domain = domain.detach()
    scale = non_domain.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    generator = private_generator(non_domain.device, seed, epoch, step, "vat_dir")
    gaussian = torch.randn(non_domain.shape, device=non_domain.device,
                           dtype=non_domain.dtype, generator=generator)
    if keep_flat is not None:
        gaussian = gaussian * keep_flat
    random = normalize(gaussian)
    delta = (XI * scale * random).requires_grad_(True)

    try:
        model.eval()
        logits = forward_from_embedding(model, torch.cat([(non_domain + delta).flatten(1), domain], dim=1), masks)
        probe = F.binary_cross_entropy_with_logits(logits, target)
        (gradient,) = torch.autograd.grad(probe, (delta,), only_inputs=True)
    finally:
        model.train()
    gradient = gradient.detach()
    if keep_flat is not None:
        gradient = gradient * keep_flat
    return Direction(scale, random, delta.detach(), gradient, normalize(gradient))


def perturb_embedding(non_domain, domain, scale, direction, eps_rel):
    moved = non_domain + (eps_rel * scale) * direction
    return torch.cat([moved.flatten(1), domain], dim=1)


def adversarial_logits(model, non_domain, domain, masks, direction, eps_rel, *, seed, epoch, step):
    perturbed = perturb_embedding(non_domain, domain, direction.scale, direction.adversarial, eps_rel)
    with isolated_dropout(perturbed.device, seed, epoch, step):
        return forward_from_embedding(model, perturbed, masks)


class Objective(NamedTuple):
    supervised: torch.Tensor
    vat: torch.Tensor
    loss: torch.Tensor
    raw_norm: torch.Tensor
    gradient_nonzero: torch.Tensor
    abs_difference: torch.Tensor
    dropped_fields: torch.Tensor


def objective(model, teacher, x, y, masks, weight, *, arm, order, seed, epoch, step):
    embedding = embed(model, x)
    clean_logits = forward_from_embedding(model, embedding, masks)
    supervised = F.binary_cross_entropy_with_logits(clean_logits, y)
    with torch.no_grad():
        teacher.eval()
        target = forward_clean_logits(teacher, x, masks).sigmoid()

    raw_non_domain, domain = embedding[:, :DOMAIN_START], embedding[:, DOMAIN_START:]
    non_domain = raw_non_domain.reshape(len(embedding), FIELDS, FIELD_WIDTH)
    keep_flat = None
    dropped_fields = embedding.new_zeros(())
    if arm == FSD:
        non_domain, keep_flat, keep_fields = field_drop(non_domain, order, seed=seed, epoch=epoch, step=step)
        dropped_fields = keep_fields.eq(0).sum()
    direction = vat_direction(model, non_domain, domain, masks, target, keep_flat=keep_flat,
                              seed=seed, epoch=epoch, step=step)
    logits = adversarial_logits(model, non_domain, domain, masks, direction, EPS_REL[arm],
                                seed=seed, epoch=epoch, step=step)
    vat = F.binary_cross_entropy_with_logits(logits, target)
    gradient_nonzero = direction.gradient.flatten(1).ne(0).any(dim=1)
    return Objective(supervised, vat, supervised + weight * vat, raw_non_domain.detach().norm(dim=1),
                     gradient_nonzero, (logits.detach().sigmoid() - target).abs(), dropped_fields)

"""ResLive and the historical-teacher adversarial objective."""

from contextlib import contextmanager
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .provenance import VERSION
from experiments.m3oe_pert_ema_r4_20261214.models import (
    derive_seed, forward_from_embedding as fixed1_logits, membership,
)

XI = 0.01
EPS_REL = 0.10
FIXED1_ND = 528
RESLIVE_ND = 1056


class M3oE_ResLive(nn.Module):
    embed_dim = 32
    trunk_dim = 320
    domain_num = 3
    task_num = 2

    def __init__(self, vocab_sizes, dropout):
        super().__init__()
        if len(vocab_sizes) != 34 or vocab_sizes[-1] != self.domain_num:
            raise ValueError("Expected 34 features with the three-domain indicator last")
        trunk, hidden = self.trunk_dim, 128
        self.embeds = nn.ModuleList(nn.Embedding(vocab, self.embed_dim) for vocab in vocab_sizes)
        for embedding in self.embeds:
            nn.init.normal_(embedding.weight, std=0.02)
        self.shared_proj = nn.Linear(1088, trunk)
        self.shared_norm = nn.LayerNorm(trunk)
        self.domain_gamma = nn.ModuleList(nn.Linear(trunk, trunk) for _ in range(self.domain_num))
        for gamma in self.domain_gamma:
            nn.init.normal_(gamma.weight, std=0.01)
            nn.init.zeros_(gamma.bias)
        self.domain_bias = nn.ParameterList(nn.Parameter(torch.zeros(trunk)) for _ in range(self.domain_num))
        self.trunk_out_norm = nn.LayerNorm(trunk)
        self.trunk_drop = nn.Dropout(dropout)

        def expert():
            return nn.Sequential(nn.Linear(trunk, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))

        self.shared_experts = nn.ModuleList(expert() for _ in range(4))
        self.domain_experts = nn.ModuleList(expert() for _ in range(self.domain_num))
        self.task_experts = nn.ModuleList(expert() for _ in range(self.task_num))
        cells = self.domain_num * self.task_num
        self.gates = nn.ModuleList(nn.Linear(trunk, 6) for _ in range(cells))
        self.towers = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1))
            for _ in range(cells)
        )

    def embed(self, x):
        columns = x.long().unbind(dim=1)
        return torch.cat([table(column) for table, column in zip(self.embeds, columns, strict=True)], dim=1)

    def forward_from_embedding(self, embedding, masks, gate_sums=None):
        h0 = F.gelu(self.shared_norm(self.shared_proj(embedding)))
        h = torch.zeros_like(h0)
        for d, (gamma, bias) in enumerate(zip(self.domain_gamma, self.domain_bias, strict=True)):
            modified = (1.0 + torch.tanh(gamma(h0))) * h0 + bias
            h = torch.where(masks[d].unsqueeze(1), modified, h)
        h = self.trunk_drop(F.gelu(self.trunk_out_norm(h + h0)))
        shared = [expert(h) for expert in self.shared_experts]
        domains = [expert(h) for expert in self.domain_experts]
        tasks = [expert(h) for expert in self.task_experts]
        outputs = []
        for t, task in enumerate(tasks):
            output = embedding.new_zeros(len(embedding))
            for d, domain in enumerate(domains):
                idx = t * self.domain_num + d
                weights = F.softmax(self.gates[idx](h), dim=1)
                candidates = torch.stack([*shared, domain, task], dim=1)
                fused = torch.bmm(weights.unsqueeze(1), candidates).squeeze(1)
                logits = self.towers[idx](fused).squeeze(1)
                output = torch.where(masks[d], logits, output)
                if gate_sums is not None:
                    mass = (weights * masks[d, :, None]).sum(dim=0, dtype=torch.float64)
                    gate_sums[d].add_(torch.stack((mass[:4].sum(), mass[4], mass[5])))
            outputs.append(output)
        return torch.stack(outputs, dim=1)


def non_domain_width(model):
    return RESLIVE_ND if isinstance(model, M3oE_ResLive) else FIXED1_ND


def embed(model, x):
    if isinstance(model, M3oE_ResLive):
        return model.embed(x)
    return model.embedding(x.T, model.features, squeeze_dim=True)


def forward_from_embedding(model, embedding, masks):
    if isinstance(model, M3oE_ResLive):
        return model.forward_from_embedding(embedding, masks)
    return fixed1_logits(model, embedding, masks)


def forward_clean_logits(model, x, masks):
    return forward_from_embedding(model, embed(model, x), masks)


def stream_key(seed, epoch, step, stream):
    return f"{VERSION}|kuairand|{seed}|{epoch}|{step}|{stream}"


@contextmanager
def isolated_dropout(device, seed, epoch, step):
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        generator = torch.cuda.default_generators[device.index] if devices else torch.default_generator
        generator.manual_seed(derive_seed(stream_key(seed, epoch, step, "vat_dropout")))
        yield


class Direction(NamedTuple):
    raw_norm: torch.Tensor
    scale: torch.Tensor
    random: torch.Tensor
    adversarial: torch.Tensor
    nonzero: torch.Tensor


def vat_direction(model, embedding, masks, target, *, seed, epoch, step):
    width = non_domain_width(model)
    non_domain = embedding[:, :width].detach()
    domain = embedding[:, width:].detach()
    raw_norm = non_domain.norm(dim=1, keepdim=True)
    scale = raw_norm.clamp_min(1e-6)
    generator = torch.Generator(device=embedding.device)
    generator.manual_seed(derive_seed(stream_key(seed, epoch, step, "vat_dir")))
    random = torch.randn(non_domain.shape, device=embedding.device, dtype=embedding.dtype, generator=generator)
    random = random / random.norm(dim=1, keepdim=True).clamp_min(1e-8)
    delta = (XI * scale * random).requires_grad_(True)

    try:
        model.eval()
        logits = forward_from_embedding(model, torch.cat([non_domain + delta, domain], dim=1), masks)
        probe = F.binary_cross_entropy_with_logits(logits, target)
        (gradient,) = torch.autograd.grad(probe, (delta,), only_inputs=True)
    finally:
        model.train()
    gradient = gradient.detach()
    adversarial = gradient / gradient.norm(dim=1, keepdim=True).clamp_min(1e-8)
    return Direction(raw_norm, scale, random, adversarial, gradient.ne(0).any(dim=1))


def perturb_embedding(embedding, width, scale, direction):
    return torch.cat([embedding[:, :width] + (EPS_REL * scale) * direction, embedding[:, width:]], dim=1)


def adversarial_logits(model, embedding, masks, direction, *, seed, epoch, step):
    perturbed = perturb_embedding(embedding, non_domain_width(model), direction.scale, direction.adversarial)
    with isolated_dropout(embedding.device, seed, epoch, step):
        return forward_from_embedding(model, perturbed, masks)


class Objective(NamedTuple):
    supervised: torch.Tensor
    vat: torch.Tensor | None
    loss: torch.Tensor
    raw_norm: torch.Tensor
    gradient_nonzero: torch.Tensor | None
    abs_difference: torch.Tensor | None


def objective(model, teacher, x, y, masks, weight, *, seed, epoch, step):
    embedding = embed(model, x)
    clean_logits = forward_from_embedding(model, embedding, masks)
    supervised = F.binary_cross_entropy_with_logits(clean_logits, y)
    if weight == 0:
        norm = embedding.detach()[:, :non_domain_width(model)].norm(dim=1, keepdim=True)
        return Objective(supervised, None, supervised, norm, None, None)
    with torch.no_grad():
        teacher.eval()
        target = forward_clean_logits(teacher, x, masks).sigmoid()
    direction = vat_direction(model, embedding, masks, target, seed=seed, epoch=epoch, step=step)
    logits = adversarial_logits(model, embedding, masks, direction, seed=seed, epoch=epoch, step=step)
    vat = F.binary_cross_entropy_with_logits(logits, target)
    abs_difference = (logits.detach().sigmoid() - target).abs()
    return Objective(supervised, vat, supervised + weight * vat,
                     direction.raw_norm, direction.nonzero, abs_difference)

"""Fixed1 replay kernels, registered direction ablations and EMA readouts."""
from typing import NamedTuple

import torch
from torch.nn import functional as F

from . import provenance as p
from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.m3oe_havat_r5_20261215 import models as r5
from experiments.m3oe_dsmh_cross_r7_20261215 import models as r7
from experiments.m3oe_havat_hpo_test_r10_20261216 import models as r10

membership = r7.membership
forward_clean_logits = r10.forward_clean_logits
eval_kernel = r10.eval_kernel
metrics = r10.metrics


def build_model(bundle, config):
    dataset = config["dataset"]
    arm = p.REPLAY_ARMS[config["profile"]]
    return r10.build_model(bundle, dict(config, arm=arm))


def initialize(bundle, config, device):
    baseline.setup(config["seed"], baseline.A1, device)
    return build_model(bundle, config).to(device)


class Shadows:
    def __init__(self, model, config):
        self.fast = baseline.Shadow(model, config["rho_fast"])
        self.teacher = self.fast if config["mechanism"] == "A8" else baseline.Shadow(model, config["rho_teacher"])
        self.fast.model.eval()
        self.teacher.model.eval()

    def update(self):
        self.fast.update()
        if self.teacher is not self.fast:
            self.teacher.update()

    def readouts(self, model):
        return dict(zip(p.READOUTS, (model, self.fast.model, self.teacher.model), strict=True))


def embed(model, dataset, x):
    return r5.embed(model, x) if dataset == p.KUAI else r7.embed(model, x)


def forward_from_embedding(model, dataset, embedding, masks):
    if dataset == p.KUAI:
        return r5.forward_from_embedding(model, embedding, masks)
    return r7.logits_from_trunk(model, r7.trunk_from_embedding(model, embedding, masks),
                                masks, detach_gate=True)


def evaluate(evaluators, dataset, epoch, x_values, y_values, batch_size, device, readouts=p.READOUTS):
    representatives = {}
    aliases = {}
    for role in readouts:
        model = evaluators[role]
        aliases[role] = representatives.setdefault(id(model), role)
    distinct = {role: evaluators[role] for role in representatives.values()}
    values = r10.evaluate(distinct, dataset, epoch, x_values, y_values, batch_size, device,
                          readouts=tuple(distinct))
    return {role: values[aliases[role]] for role in readouts}


def consistency_weight(config, epoch):
    return config["lambda_max"] * min(1., max(0., (epoch - 3) / 6.))


class Dose(NamedTuple):
    raw_grad_norm: torch.Tensor | None
    radius: torch.Tensor
    relative_radius: torch.Tensor
    clamped: torch.Tensor | None
    zero: torch.Tensor | None


class Terms(NamedTuple):
    supervised: torch.Tensor
    consistency: torch.Tensor | None
    total: torch.Tensor
    embedding_norm: torch.Tensor
    dose: Dose | None
    difference: torch.Tensor | None


class Direction(NamedTuple):
    raw_norm: torch.Tensor
    scale: torch.Tensor
    unit: torch.Tensor
    gradient: torch.Tensor | None


def random_probe(config, embedding, epoch, step):
    """Match the respective R5/R7 randn, norm layout and private seed."""
    dataset, seed = config["dataset"], config["seed"]
    width = config["non_domain_width"]
    base = embedding[:, :width].detach()
    if dataset == p.KUAI:
        raw_norm = base.norm(dim=1, keepdim=True)
        scale = raw_norm.clamp_min(1e-6)
        generator = torch.Generator(device=embedding.device)
        generator.manual_seed(r5.derive_seed(r5.stream_key(seed, epoch, step, "vat_dir")))
        unit = torch.randn(base.shape, device=base.device, dtype=base.dtype, generator=generator)
        unit = unit / unit.norm(dim=1, keepdim=True).clamp_min(1e-8)
    else:
        raw_norm = base.norm(dim=1)
        scale = raw_norm[:, None].clamp_min(1e-6)
        generator = r7.private_generator(embedding.device, dataset, seed, epoch, step, "vat_dir")
        unit = r7._random_direction(base, generator)
    return raw_norm.flatten(), scale, unit


def probe_direction(model, teacher, config, embedding, masks, p_target, q_target, epoch, step):
    """Direction gradients use detached Student embeddings and a single eval probe."""
    dataset = config["dataset"]
    arm = config["mechanism"]
    width = config["non_domain_width"]
    if dataset == p.ML and arm in ("A5", "A6", "A8"):
        # R10's ML HA kernel already exposes the raw gradient required for dose.
        direction = r7.vat_direction(model, embedding, masks, q_target, dataset=dataset,
                                     arm=p.r7.INCUMBENT, seed=config["seed"], epoch=epoch, step=step)
        return Direction(direction.emb_norm, direction.emb_scale, direction.emb_adversarial, direction.emb_gradient)

    raw_norm, scale, unit = random_probe(config, embedding, epoch, step)
    if arm == "A1":
        return Direction(raw_norm, scale, unit, None)
    base = embedding[:, :width].detach()
    protected = embedding[:, width:].detach()
    delta = (config["xi"] * scale * unit).requires_grad_(True)
    estimator = teacher if arm == "A4" else model
    was_training = estimator.training
    try:
        estimator.eval()
        if arm == "A4":
            with torch.no_grad():
                probe_target = forward_from_embedding(teacher, dataset, embedding.detach(), masks).sigmoid()
        else:
            probe_target = p_target if arm in ("A2", "A3") else q_target
        logits = forward_from_embedding(estimator, dataset, torch.cat((base + delta, protected), dim=1), masks)
        if arm == "A7":
            (gradient,) = torch.autograd.grad(logits, (delta,), grad_outputs=(p_target - q_target) / (2 * len(delta)),
                                               only_inputs=True)
        else:
            probe = F.binary_cross_entropy_with_logits(logits, probe_target)
            (gradient,) = torch.autograd.grad(probe, (delta,), only_inputs=True)
    finally:
        estimator.train(was_training)
    gradient = gradient.detach()
    unit = gradient / gradient.norm(dim=1, keepdim=True).clamp_min(1e-8)
    return Direction(raw_norm, scale, unit, gradient)


def perturb(embedding, width, eps_rel, direction):
    radius = (eps_rel * direction.scale) * direction.unit
    perturbed = torch.cat((embedding[:, :width] + radius, embedding[:, width:]), dim=1)
    return perturbed, radius


def dose_values(radius, eps_rel, direction):
    with torch.no_grad():
        actual = radius.norm(dim=1)
        relative = actual / (eps_rel * direction.scale.flatten())
        if direction.gradient is None:
            return Dose(None, actual, relative, None, None)
        grad = direction.gradient.norm(dim=1)
        zero = ~direction.gradient.ne(0).any(dim=1)
        clamped = (grad > 0.) & (grad < 1e-8)
        return Dose(grad, actual, relative, clamped, zero)


def clean_student_target(model, dataset, embedding, masks):
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            return forward_from_embedding(model, dataset, embedding.detach(), masks).sigmoid()
    finally:
        model.train(was_training)


def loss_terms(model, teacher, config, x, y, masks, epoch, step):
    dataset = config["dataset"]
    width = config["non_domain_width"]
    arm = config["mechanism"]
    weight = consistency_weight(config, epoch)
    if dataset == p.KUAI and epoch <= 3:
        # The native R5 warmup uses probability BCE and one native forward.
        norms = []

        def capture(_layer, _args, embedding):
            norms.append(embedding.detach()[:, :width].norm(dim=1))

        with model.embedding.register_forward_hook(capture):
            supervised = F.binary_cross_entropy(model(x.T), y)
        return Terms(supervised, None, supervised, norms[0], None, None)

    embedding = embed(model, dataset, x)
    if dataset == p.KUAI:
        logits = r5.forward_from_embedding(model, embedding, masks)
    else:
        h, _ = r7.trunk_from_embedding(model, embedding, masks, return_cross=True)
        logits = r7.logits_from_trunk(model, h, masks, detach_gate=True)
    supervised = F.binary_cross_entropy_with_logits(logits, y)
    if not weight:
        return Terms(supervised, None, supervised, embedding[:, :width].detach().norm(dim=1), None, None)

    # Compute only the clean targets used by the assigned arm, from eval-mode
    # networks. The native HA path observes exactly the R5/R7 operation order.
    p_target = clean_student_target(model, dataset, embedding, masks) if arm in ("A2", "A3", "A6", "A7") else None
    q_target = None
    if arm != "A2":
        with torch.no_grad():
            teacher.eval()
            q_target = forward_clean_logits(teacher, dataset, x, masks).sigmoid()
    direction = probe_direction(model, teacher, config, embedding, masks, p_target, q_target, epoch, step)
    perturbed, radius = perturb(embedding, width, config["eps_rel"], direction)
    if dataset == p.KUAI:
        with r5.isolated_dropout(embedding.device, config["seed"], epoch, step):
            adv = r5.forward_from_embedding(model, perturbed, masks)
    else:
        with r7._isolated_rng(perturbed.device, dataset, config["seed"], epoch, step, "vat_dropout"):
            h_adv = r7.trunk_from_embedding(model, perturbed, masks)
            adv = r7.logits_from_trunk(model, h_adv, masks, detach_gate=True)
    target = p_target if arm in ("A2", "A6") else q_target
    consistency = F.binary_cross_entropy_with_logits(adv, target)
    return Terms(supervised, consistency, supervised + weight * consistency, direction.raw_norm,
                 dose_values(radius, config["eps_rel"], direction), (adv.detach().sigmoid() - target).abs())

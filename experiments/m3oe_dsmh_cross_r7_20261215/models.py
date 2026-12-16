"""Native fixed1, the Cross residual, and the R7 historical objectives."""

from contextlib import contextmanager
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from . import provenance
from experiments.kuairand_diagnosis_20261205 import train as baseline
from experiments.mdmt_history_information_20261103.vendor.v3.vendor.ema02.vendor.gradient_aug_20261031_v2 import views
from experiments.m3oe_pert_ema_r4_20261214.models import _mix_experts, derive_seed, membership

FIELD_WIDTH = 16
TRUNK_WIDTH = 256
CROSS_RANK = 32
DROPOUT = 0.30
XI = 0.01
EPS_INCUMBENT = 0.10
EPS_EMBEDDING = 0.12
EPS_TRUNK = 0.08
DISTILL_TEMPERATURE = 1.5


class CrossResidual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.fm_norm = nn.LayerNorm(FIELD_WIDTH)
        self.cross_u = nn.Linear(width, CROSS_RANK, bias=False)
        self.cross_v = nn.Linear(CROSS_RANK, width, bias=False)
        self.cross_b = nn.Parameter(torch.zeros(width))
        self.cross_norm = nn.LayerNorm(width)
        self.cross_proj = nn.Sequential(
            nn.Linear(FIELD_WIDTH + width, TRUNK_WIDTH),
            nn.LayerNorm(TRUNK_WIDTH),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
        )
        nn.init.xavier_uniform_(self.cross_u.weight)
        nn.init.normal_(self.cross_v.weight, std=0.02)
        nn.init.constant_(self.cross_proj[1].weight, 0.25)
        nn.init.zeros_(self.cross_proj[1].bias)

    def forward(self, input_emb):
        non_domain = input_emb[:, :self.width]
        fields = non_domain.reshape(len(non_domain), self.width // FIELD_WIDTH, FIELD_WIDTH)
        fm = 0.5 * (fields.sum(dim=1).square() - fields.square().sum(dim=1))
        cross = non_domain * (self.cross_v(self.cross_u(non_domain)) + self.cross_b)
        return self.cross_proj(torch.cat((self.fm_norm(fm), self.cross_norm(cross)), dim=1))


class M3oECross(views.MDMTRec):
    def forward(self, x, test_flag=False):
        rows = x.T
        return forward_clean_logits(self, rows, membership(rows[:, -1])).sigmoid()


def stream_key(dataset, seed, epoch, step, stream):
    return f"{provenance.VERSION}|{dataset}|{seed}|{epoch}|{step}|{stream}"


def private_generator(device, dataset, seed, epoch, step, stream):
    return torch.Generator(device=device).manual_seed(derive_seed(stream_key(dataset, seed, epoch, step, stream)))


@contextmanager
def _isolated_rng(device, dataset, seed, epoch, step, stream):
    devices = []
    generator = torch.default_generator
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        devices = [index]
        generator = torch.cuda.default_generators[index]
    with torch.random.fork_rng(devices=devices):
        generator.manual_seed(derive_seed(stream_key(dataset, seed, epoch, step, stream)))
        yield


def build_model(bundle, dataset, arm, seed):
    """Build the CPU model from the ambient fixed1 initialization stream."""
    if dataset == provenance.KUAI:
        model = baseline.build_model(bundle, baseline.A1)
    else:
        model = views.make_model(bundle, provenance.source_config()["datasets"][dataset])
        for expert in (*model.expert, *model.domain_expert, *model.task_expert):
            expert.domain_specific.append(nn.Dropout(DROPOUT))
        for tower in model.tower:
            layers = list(tower.named_children())
            tower._modules.clear()
            for name, layer in layers:
                tower.add_module(name, layer)
                if isinstance(layer, nn.ReLU):
                    tower.add_module("dropout", nn.Dropout(DROPOUT))

    width = provenance.NONDOMAIN_DIM[dataset]
    blocks = [(i, i + FIELD_WIDTH) for i in range(0, width, FIELD_WIDTH)]
    domain_end = width + FIELD_WIDTH
    if (sorted(model.perturb_slices) != blocks
            or model.field_slices["domain_indicator"] != (width, domain_end)
            or model.star_dim[-1] != TRUNK_WIDTH):
        raise ValueError("Unexpected fixed1 embedding or trunk layout")
    if dataset == provenance.ML:
        columns = bundle.features.columns
        if (tuple(columns[i] for i in (0, 3, 5, 7)) != ("user_id", "age", "zip", "domain_indicator")
                or model.input_dim != domain_end + 1
                or model.field_slices["age"] != (domain_end, domain_end + 1)
                or bundle.features.oov_index != 0):
            raise ValueError("Unexpected MovieLens raw or embedded layout")
        if any(model.embedding.embed_dict[str(i)].padding_idx is not None for i in (0, 5)):
            raise ValueError("MovieLens OOV rows must be trainable")
    elif model.input_dim != domain_end:
        raise ValueError("Unexpected KuaiRand embedding width")

    model.non_domain_width = width
    if arm == provenance.CROSS:
        with _isolated_rng(torch.device("cpu"), dataset, seed, 0, 0, "cross_init"):
            model.cross = CrossResidual(width)
        model.__class__ = M3oECross
    if sum(parameter.numel() for parameter in model.parameters()) != provenance.PARAM_COUNTS[dataset][arm]:
        raise ValueError(f"Unexpected parameter count for {dataset}/{arm}")
    return model


def initialize_model(bundle, dataset, arm, seed, device):
    baseline.setup(seed, baseline.A1, device)
    return build_model(bundle, dataset, arm, seed).to(device)


def base_state_dict(model):
    return {name: value for name, value in model.state_dict().items() if not name.startswith("cross.")}


def embed(model, x):
    if model.non_domain_width == provenance.NONDOMAIN_DIM[provenance.ML] and x.dtype != torch.float32:
        raise ValueError("MovieLens raw features must retain float32 dense age")
    return model.embedding(x.T, model.features, squeeze_dim=True)


def cross_residual(model, input_emb):
    return model.cross(input_emb)


def trunk_from_embedding(model, input_emb, masks, *, return_cross=False):
    skip = model.skip_conn(input_emb)
    star = input_emb.new_zeros((len(input_emb), model.star_dim[1]))
    for i, (weight, bias) in enumerate(zip(model.slot_weight, model.slot_bias, strict=True)):
        projected = torch.matmul(input_emb, torch.multiply(weight, model.shared_weight)) + bias + model.shared_bias
        star = torch.where(masks[i].unsqueeze(1), projected, star)
    h = model.star_mlp(star) + skip
    residual = None
    if isinstance(model, M3oECross):
        residual = cross_residual(model, input_emb)
        h = h + residual
    return (h, residual) if return_cross else h


def logits_from_trunk(model, h, masks, *, detach_gate=True):
    """Apply fixed1 gate, expert, fusion and tower operations in native order."""
    gate_input = h.detach() if detach_gate else h
    gates = [gate(gate_input).unsqueeze(1) for gate in model.gate]
    shared = [expert(h) for expert in model.expert]
    domains = [expert(h) for expert in model.domain_expert]
    tasks = [expert(h) for expert in model.task_expert]
    shared = torch.cat([value.unsqueeze(1) for value in shared], dim=1)
    domains = torch.cat([value.unsqueeze(1) for value in domains], dim=1)
    tasks = torch.cat([value.unsqueeze(1) for value in tasks], dim=1)
    domain_mix = _mix_experts(domains, model.bal_d)
    task_mix = _mix_experts(tasks, model.bal_t)
    fused = [
        torch.bmm(gate, shared).squeeze(1)
        + model.exp_d * domain_mix[i % model.domain_num]
        + model.exp_t * task_mix[i // model.domain_num]
        for i, gate in enumerate(gates)
    ]
    logits = [tower(value).squeeze(1) for tower, value in zip(model.tower, fused, strict=True)]
    result = h.new_zeros((len(h), model.task_num))
    for t in range(model.task_num):
        for d in range(model.domain_num):
            result[:, t] = torch.where(masks[d], logits[t * model.domain_num + d], result[:, t])
    return result


def forward_clean_logits(model, x, masks):
    return logits_from_trunk(model, trunk_from_embedding(model, embed(model, x), masks), masks)


def mh_logits(z_fast, z_teacher):
    return 0.5 * z_fast + 0.5 * z_teacher


def consistency_weight(epoch):
    return min(1.0, max(0.0, (epoch - 3) / 6.0))


def oov_columns(churn, key):
    return tuple((row["column"], row[key]) for row in churn if row[key] > 0.0)


def mask_oov(x_full, columns, *, dataset, seed, epoch, step, stream):
    count = x_full.new_zeros((), dtype=torch.long)
    if not columns:
        return x_full, count
    generator = private_generator(x_full.device, dataset, seed, epoch, step, stream)
    x_masked = x_full.clone()
    for column, probability in columns:
        draws = torch.rand(len(x_full), device=x_full.device, dtype=torch.float32, generator=generator)
        replace = draws < probability
        x_masked[:, column].masked_fill_(replace, 0)
        count.add_(replace.sum())
    return x_masked, count


def _normalize(vector):
    return vector / vector.norm(dim=1, keepdim=True).clamp_min(1e-8)


def _random_direction(reference, generator):
    return _normalize(torch.randn(reference.shape, device=reference.device, dtype=reference.dtype,
                                  generator=generator))


def _temperature_bce(logits, target, temperature):
    if temperature == 1.0:
        return F.binary_cross_entropy_with_logits(logits, target)
    return temperature ** 2 * F.binary_cross_entropy_with_logits(logits / temperature, target)


class Direction(NamedTuple):
    emb_norm: torch.Tensor
    emb_scale: torch.Tensor
    emb_random: torch.Tensor
    emb_gradient: torch.Tensor
    emb_adversarial: torch.Tensor
    trunk_norm: torch.Tensor | None
    trunk_scale: torch.Tensor | None
    trunk_random: torch.Tensor | None
    trunk_gradient: torch.Tensor | None
    trunk_adversarial: torch.Tensor | None


def vat_direction(model, embedding, masks, target, *, dataset, arm, seed, epoch, step):
    dual = arm != provenance.INCUMBENT
    temperature = DISTILL_TEMPERATURE if dual else 1.0
    width = model.non_domain_width
    non_domain = embedding[:, :width].detach()
    rest = embedding[:, width:].detach()
    emb_norm = non_domain.norm(dim=1)
    emb_scale = emb_norm[:, None].clamp_min(1e-6)
    generator = private_generator(embedding.device, dataset, seed, epoch, step, "vat_dir")
    emb_random = _random_direction(non_domain, generator)
    delta_emb = (XI * emb_scale * emb_random).requires_grad_(True)

    trunk_norm = trunk_scale = trunk_random = trunk_gradient = trunk_adversarial = None
    try:
        model.eval()
        deltas = (delta_emb,)
        if dual:
            with torch.no_grad():
                h_base = trunk_from_embedding(model, embedding.detach(), masks)
                trunk_norm = h_base.norm(dim=1)
                trunk_scale = trunk_norm[:, None].clamp_min(1e-6)
                trunk_random = _random_direction(h_base, generator)
            delta_trunk = (XI * trunk_scale * trunk_random).requires_grad_(True)
            deltas = (delta_emb, delta_trunk)

        h_probe = trunk_from_embedding(model, torch.cat((non_domain + delta_emb, rest), dim=1), masks)
        if dual:
            h_probe = h_probe + delta_trunk
        z_probe = logits_from_trunk(model, h_probe, masks, detach_gate=not dual)
        probe_loss = _temperature_bce(z_probe, target, temperature)
        gradients = torch.autograd.grad(probe_loss, deltas, only_inputs=True)
    finally:
        model.train()

    emb_gradient = gradients[0].detach()
    if dual:
        trunk_gradient = gradients[1].detach()
        trunk_adversarial = _normalize(trunk_gradient)
    return Direction(emb_norm, emb_scale, emb_random, emb_gradient, _normalize(emb_gradient),
                     trunk_norm, trunk_scale, trunk_random, trunk_gradient, trunk_adversarial)


class Objective(NamedTuple):
    supervised: torch.Tensor
    vat: torch.Tensor | None
    loss: torch.Tensor
    emb_norm: torch.Tensor
    trunk_norm: torch.Tensor
    grad_e_nonzero: torch.Tensor | None
    grad_h_nonzero: torch.Tensor | None
    oov_sup_count: torch.Tensor
    oov_aux_count: torch.Tensor
    cross_rms: torch.Tensor | None
    abs_difference: torch.Tensor | None


def objective(model, teacher, x_full, y, masks, weight, *, dataset, arm, seed, epoch, step,
              oov_sup=(), oov_aux=()):
    dual = arm != provenance.INCUMBENT
    rng = dict(dataset=dataset, seed=seed, epoch=epoch, step=step)
    x_sup, sup_count = mask_oov(x_full, oov_sup if dual else (), stream="oov_sup", **rng)
    e_sup = embed(model, x_sup)
    h_sup, cross = trunk_from_embedding(model, e_sup, masks, return_cross=True)
    z_sup = logits_from_trunk(model, h_sup, masks, detach_gate=True)
    supervised = F.binary_cross_entropy_with_logits(z_sup, y)
    cross_rms = None if cross is None else cross.detach().square().mean(dim=1).sqrt()
    width = model.non_domain_width
    trunk_norm = h_sup.detach().norm(dim=1)
    if weight == 0.0:
        emb_norm = e_sup[:, :width].detach().norm(dim=1)
        return Objective(supervised, None, supervised, emb_norm, trunk_norm, None, None,
                         sup_count, sup_count.new_zeros(()), cross_rms, None)

    temperature = DISTILL_TEMPERATURE if dual else 1.0
    with torch.no_grad():
        teacher.eval()
        z_teacher = forward_clean_logits(teacher, x_full, masks)
        target = (z_teacher / temperature).sigmoid() if dual else z_teacher.sigmoid()

    x_aux, aux_count = mask_oov(x_full, oov_aux if dual else (), stream="oov_aux", **rng)
    e_aux = e_sup if x_aux is x_sup else embed(model, x_aux)
    direction = vat_direction(model, e_aux, masks, target, arm=arm, **rng)
    eps_emb = EPS_EMBEDDING if dual else EPS_INCUMBENT
    moved = e_aux[:, :width] + (eps_emb * direction.emb_scale) * direction.emb_adversarial
    e_adv = torch.cat((moved, e_aux[:, width:]), dim=1)
    grad_h_nonzero = None
    with _isolated_rng(e_adv.device, dataset, seed, epoch, step, "vat_dropout"):
        h_adv = trunk_from_embedding(model, e_adv, masks)
        if dual:
            h_adv = h_adv + (EPS_TRUNK * direction.trunk_scale) * direction.trunk_adversarial
        z_adv = logits_from_trunk(model, h_adv, masks, detach_gate=True)
    if dual:
        trunk_norm = direction.trunk_norm
        grad_h_nonzero = direction.trunk_gradient.ne(0).any(dim=1)

    vat = _temperature_bce(z_adv, target, temperature)
    abs_difference = (z_adv.detach().sigmoid() - z_teacher.sigmoid()).abs()
    return Objective(supervised, vat, supervised + weight * vat, direction.emb_norm, trunk_norm,
                     direction.emb_gradient.ne(0).any(dim=1), grad_h_nonzero, sup_count, aux_count,
                     cross_rms, abs_difference)

"""Fixed1's upper path and the two shared-embedding objectives."""

from contextlib import contextmanager

import torch
from torch.nn import functional as F

from experiments.mdmt_history_information_20261103.vendor.v3.vendor.ema02.vendor.gradient_aug_20261031_v2.protocol import derive_seed

from .provenance import VERSION

FIELDS = 33
FIELD_WIDTH = 16
DOMAIN_START = FIELDS * FIELD_WIDTH
FIELD_DROP_RATE = 0.10
MIX_BETA = 0.40
AUX_WEIGHT = 0.50


def membership(domain):
    return torch.stack([domain == d for d in range(3)])


def _mix_experts(features, own_weight):
    number = features.size(1)
    mixtures = []
    for i in range(number):
        mixture = own_weight * features[:, i, :]
        for j in range(number):
            if j != i:
                mixture += (1 - own_weight) / (number - 1) * features[:, j, :]
        mixtures.append(mixture)
    return mixtures


def forward_from_embedding(model, input_emb, masks):
    """Run the native STAR, expert, fusion and tower order with raw routed outputs."""
    skip = model.skip_conn(input_emb)
    emb = input_emb.new_zeros((len(input_emb), model.star_dim[1]))
    for i, (weight, bias) in enumerate(zip(model.slot_weight, model.slot_bias, strict=True)):
        projected = torch.matmul(input_emb, torch.multiply(weight, model.shared_weight)) + bias + model.shared_bias
        emb = torch.where(masks[i].unsqueeze(1), projected, emb)
    emb = model.star_mlp(emb) + skip

    gates = [gate(emb.detach()).unsqueeze(1) for gate in model.gate]
    shared = [expert(emb) for expert in model.expert]
    domains = [expert(emb) for expert in model.domain_expert]
    tasks = [expert(emb) for expert in model.task_expert]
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
    result = emb.new_zeros((len(emb), model.task_num))
    for t in range(model.task_num):
        for d in range(model.domain_num):
            result[:, t] = torch.where(masks[d], logits[t * model.domain_num + d], result[:, t])
    return result


def field_order(model, device):
    """Map each contiguous 16-wide input block to its registered RNG column."""
    starts = tuple((lo, hi) for lo, hi in model.perturb_slices)
    blocks = tuple((i, i + FIELD_WIDTH) for i in range(0, DOMAIN_START, FIELD_WIDTH))
    if (tuple(sorted(starts)) != blocks or tuple(model.field_slices["domain_indicator"]) != (528, 544)
            or model.input_dim != 544):
        raise ValueError("Unexpected fixed1 FieldDrop embedding layout")
    return torch.tensor([starts.index(block) for block in blocks], device=device)


def stream_key(seed, epoch, step, stream):
    return f"{VERSION}|kuairand|{seed}|{epoch}|{step}|{stream}"


def field_drop(embedding, order, seed, epoch, step, stream):
    generator = torch.Generator(device=embedding.device)
    generator.manual_seed(derive_seed(stream_key(seed, epoch, step, stream)))
    keep = torch.rand((len(embedding), FIELDS), device=embedding.device,
                      dtype=torch.float32, generator=generator) >= FIELD_DROP_RATE
    multipliers = keep.index_select(1, order).to(torch.float32) / (1 - FIELD_DROP_RATE)
    fields = embedding[:, :DOMAIN_START].reshape(len(embedding), FIELDS, FIELD_WIDTH)
    masked = (fields * multipliers.unsqueeze(2)).flatten(1)
    return torch.cat((masked, embedding[:, DOMAIN_START:]), dim=1), keep


@contextmanager
def isolated_rng(device, seed, epoch, step, stream):
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        generator = torch.cuda.default_generators[device.index] if devices else torch.default_generator
        generator.manual_seed(derive_seed(stream_key(seed, epoch, step, stream)))
        yield


def perturbed_forward(model, embedding, masks, seed, epoch, step, stream):
    with isolated_rng(embedding.device, seed, epoch, step, stream):
        return forward_from_embedding(model, embedding, masks)


def jeffreys_kl(z1, z2):
    probability_difference = z1.sigmoid() - z2.sigmoid()
    return (0.5 * probability_difference * (z1 - z2)).mean(), probability_difference.detach()


def frdrop_objective(model, embedding, masks, y, order, *, seed, epoch, step):
    view1, keep1 = field_drop(embedding, order, seed, epoch, step, "field_v1")
    view2, keep2 = field_drop(embedding, order, seed, epoch, step, "field_v2")
    logits1 = perturbed_forward(model, view1, masks, seed, epoch, step, "dropout_v1")
    logits2 = perturbed_forward(model, view2, masks, seed, epoch, step, "dropout_v2")
    supervised = 0.5 * (F.binary_cross_entropy_with_logits(logits1, y)
                        + F.binary_cross_entropy_with_logits(logits2, y))
    consistency, difference = jeffreys_kl(logits1, logits2)
    return supervised, consistency, (keep1, keep2, difference)


def mixup_sample(masks, seed, epoch, step):
    rows = masks.size(1)
    device = masks.device
    with isolated_rng(device, seed, epoch, step, "mixup"):
        permutation = torch.arange(rows, device=device)
        for mask in masks:
            idx = mask.nonzero(as_tuple=True)[0]
            if len(idx) > 1:
                permutation[idx] = idx[torch.randperm(len(idx), device=device)]
        concentration = torch.full((rows, 1), MIX_BETA, device=device, dtype=torch.float32)
        coefficient = torch.distributions.Beta(concentration, concentration).sample()
        alpha = torch.maximum(coefficient, 1.0 - coefficient)
    return permutation, alpha


def mixup_views(embedding, y, permutation, alpha):
    fields = embedding[:, :DOMAIN_START]
    complement = 1.0 - alpha
    mixed = alpha * fields + complement * fields[permutation]
    mixed_embedding = torch.cat((mixed, embedding[:, DOMAIN_START:]), dim=1)
    mixed_target = alpha * y + complement * y[permutation]
    return mixed_embedding, mixed_target


def hmix_objective(model, embedding, masks, y, *, seed, epoch, step):
    clean = forward_from_embedding(model, embedding, masks)
    clean_loss = F.binary_cross_entropy_with_logits(clean, y)
    permutation, alpha = mixup_sample(masks, seed, epoch, step)
    mixed_embedding, mixed_target = mixup_views(embedding, y, permutation, alpha)
    mixed = perturbed_forward(model, mixed_embedding, masks, seed, epoch, step, "mixup_dropout")
    mix_loss = F.binary_cross_entropy_with_logits(mixed, mixed_target)
    return clean_loss, mix_loss, (permutation, alpha)

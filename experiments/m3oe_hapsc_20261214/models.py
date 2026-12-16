"""Fixed1's upper path and the registered shared-embedding training views."""

import torch
from torch.nn import functional as F

from experiments.mdmt_history_information_20261103.vendor.v3.vendor.ema02.vendor.gradient_aug_20261031_v2.protocol import derive_seed

NAT = "M3_HAPSC_NAT"
DB = "M3_HAPSC_DB"
FIELDS = 33
FIELD_WIDTH = 16
DOMAIN_START = FIELDS * FIELD_WIDTH
FIELD_DROP_RATE = 0.15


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
    return f"m3oe-hapsc-20261214|kuairand|{seed}|{epoch}|{step}|{stream}"


def field_drop(embedding, order, seed, epoch, step):
    generator = torch.Generator(device=embedding.device)
    generator.manual_seed(derive_seed(stream_key(seed, epoch, step, "field")))
    keep = torch.rand((len(embedding), FIELDS), device=embedding.device,
                      dtype=torch.float32, generator=generator) >= FIELD_DROP_RATE
    multipliers = keep.index_select(1, order).to(torch.float32) / (1 - FIELD_DROP_RATE)
    fields = embedding[:, :DOMAIN_START].reshape(len(embedding), FIELDS, FIELD_WIDTH)
    masked = (fields * multipliers.unsqueeze(2)).flatten(1)
    return torch.cat((masked, embedding[:, DOMAIN_START:]), dim=1), keep


def perturbed_forward(model, embedding, masks, seed, epoch, step):
    device_index = embedding.device.index
    with torch.random.fork_rng(devices=[device_index]):
        torch.cuda.default_generators[device_index].manual_seed(
            derive_seed(stream_key(seed, epoch, step, "dropout"))
        )
        return forward_from_embedding(model, embedding, masks)


def consistency_loss(element_loss, masks, counts, arm):
    if len(element_loss) == 0:
        raise ValueError("HA-PSC requires a nonempty batch")
    if arm == NAT:
        return element_loss.mean()
    row_loss = element_loss.mean(dim=1)
    domain_loss = (masks * row_loss).sum(dim=1) / counts.clamp_min(1)
    return domain_loss.sum() / (counts > 0).sum()


def active_objective(model, teacher, x, y, arm, order, weight, *, seed, epoch, step):
    if len(x) == 0:
        raise ValueError("HA-PSC requires a nonempty batch")
    columns = x.T
    masks = membership(columns[-1].detach())
    counts = masks.sum(dim=1)
    embedding = model.embedding(columns, model.features, squeeze_dim=True)
    clean = forward_from_embedding(model, embedding, masks)
    supervised = F.binary_cross_entropy_with_logits(clean, y)
    masked, keep = field_drop(embedding, order, seed, epoch, step)
    perturbed = perturbed_forward(model, masked, masks, seed, epoch, step)
    with torch.no_grad():
        teacher_embedding = teacher.embedding(columns, teacher.features, squeeze_dim=True)
        target = forward_from_embedding(teacher, teacher_embedding, masks).sigmoid().detach()
    element_loss = F.binary_cross_entropy_with_logits(perturbed, target, reduction="none")
    consistency = consistency_loss(element_loss, masks, counts, arm)
    return (supervised, consistency, supervised + weight * consistency,
            keep, masks, counts, perturbed.detach(), target)

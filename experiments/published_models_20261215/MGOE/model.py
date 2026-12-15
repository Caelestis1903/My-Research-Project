"""Macro-neighbor experts, expert fusion, and cascading MGOE readout."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class Dice(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, value):
        mean = value.mean(dim=0)
        std = value.std(dim=0, correction=int(len(value) > 1))
        normalized = (value - mean) / std.masked_fill(std == 0, 1.0)
        probability = torch.sigmoid(normalized + 1e-8)
        return value * (probability + self.alpha * (1 - probability))


def masked_softmax(scores, valid):
    scores = scores.masked_fill(~valid, float("-inf"))
    scores = torch.where(valid.any(dim=-1, keepdim=True), scores, 0.0)
    return scores.softmax(dim=-1).masked_fill(~valid, 0.0)


class NeighborAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(width, 2 * width, bias=False)
        self.key = nn.Linear(width, 2 * width, bias=False)
        self.value = nn.Linear(width, 2 * width, bias=False)
        self.scale = (2 * width) ** -0.5

    def macro(self, centers, neighbors, valid, weights):
        keys = self.key(centers)
        queries = self.query(neighbors)
        values = self.value(neighbors)
        attention = masked_softmax(keys @ queries.T * self.scale, valid)
        return tuple((attention * weight) @ values for weight in weights)

    def history(self, center, neighbors, valid):
        queries = self.query(neighbors)
        key = self.key(center).unsqueeze(-1)
        scores = torch.bmm(queries, key).squeeze(-1) * self.scale
        attention = masked_softmax(scores, valid)
        return torch.bmm(attention.unsqueeze(1), self.value(neighbors)).squeeze(1)


def mlp(input_dim, hidden, output_dim):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(input_dim, width), nn.ReLU()))
        input_dim = width
    layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


class BatchedLinear(nn.Module):
    """Independent linear maps with a single batched matrix multiply."""

    def __init__(self, count, in_features, out_features):
        super().__init__()
        bound = 1 / math.sqrt(in_features)
        self.weight = nn.Parameter(torch.empty(count, out_features, in_features))
        self.bias = nn.Parameter(torch.empty(count, 1, out_features))
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, inputs):
        return torch.baddbmm(self.bias, inputs, self.weight.transpose(1, 2))


class ExpertFusion(nn.Module):
    def __init__(self, input_dim, expert_widths, gate_widths, specific_count, shared_count):
        super().__init__()
        self.specific_count = specific_count
        self.shared_count = shared_count
        expert_count = 2 * specific_count + shared_count
        widths = (input_dim, *expert_widths)
        self.experts = nn.Sequential(*[
            module for left, right in zip(widths, widths[1:])
            for module in (BatchedLinear(expert_count, left, right), nn.ReLU())
        ])
        widths = (input_dim, *gate_widths)
        self.gates = nn.Sequential(*[
            module for left, right in zip(widths, widths[1:])
            for module in (BatchedLinear(3, left, right), nn.ReLU())
        ], BatchedLinear(3, widths[-1], expert_count))

    def forward(self, first, last):
        group_input = torch.cat((
            first.unsqueeze(0).expand(self.specific_count, -1, -1),
            last.unsqueeze(0).expand(self.specific_count + self.shared_count, -1, -1),
        ))
        outputs = self.experts(group_input).transpose(0, 1)
        weights = self.gates(torch.stack((first + last, last + last, last))).softmax(dim=-1)
        own0, own1, shared = outputs.split((self.specific_count, self.specific_count, self.shared_count), dim=1)
        gate0 = torch.cat((own0, own1.detach(), shared), dim=1)
        gate1 = torch.cat((own0.detach(), own1, shared), dim=1)
        return tuple(torch.bmm(gate.unsqueeze(1), experts).squeeze(1)
                     for gate, experts in zip(weights.unbind(), (gate0, gate1, outputs)))


def product_logits(base, correction):
    log_probability = F.logsigmoid(base) + F.logsigmoid(correction)
    log_complement = torch.logaddexp(
        F.logsigmoid(-base), F.logsigmoid(base) + F.logsigmoid(-correction)
    )
    return log_probability - log_complement


def encode(vocab, ids):
    positions = torch.searchsorted(vocab, ids.contiguous())
    possible = positions.clamp(max=len(vocab) - 1)
    return torch.where(vocab[possible] == ids, possible + 1, len(vocab) + 1)


class MGOE(nn.Module):
    def __init__(self, arrays, receipt, architecture):
        super().__init__()
        self.graph_receipt = receipt
        for key, value in arrays.items():
            self.register_buffer(key, torch.from_numpy(value), persistent=False)
        self.dim = dim = architecture["embedding_dim"]
        self.user_embed = nn.Embedding(len(self.u_vocab) + 2, 3 * dim)
        self.item_embed = nn.Embedding(len(self.i_vocab) + 2, 3 * dim)
        self.u_macro_embed = nn.Embedding(architecture["clusters"], 3 * dim)
        self.i_macro_embed = nn.Embedding(architecture["clusters"], 3 * dim)
        for table in (self.user_embed, self.item_embed, self.u_macro_embed, self.i_macro_embed):
            nn.init.xavier_uniform_(table.weight)
        self.user_attention = nn.ModuleList(NeighborAttention(dim) for _ in range(3))
        self.item_attention = nn.ModuleList(NeighborAttention(dim) for _ in range(3))
        self.macro_gates = nn.ModuleList(
            mlp(8 * dim, architecture["gate_widths"], 3) for _ in range(2)
        )
        self.fusion = ExpertFusion(
            14 * dim, architecture["expert_widths"], architecture["gate_widths"],
            architecture["specific_experts"], architecture["shared_experts"],
        )
        self.explicit_l2 = architecture["explicit_l2"]
        last_expert = architecture["expert_widths"][-1]
        first_tower, last_tower = architecture["tower_widths"]
        self.towers = nn.ModuleList(
            nn.Sequential(nn.Linear(last_expert, first_tower), Dice(),
                          nn.Linear(first_tower, last_tower), Dice(),
                          nn.Linear(last_tower, 1))
            for _ in range(2)
        )
        self.cascade = nn.Parameter(torch.randn(()))

    def batch_keys(self, batch):
        user = encode(self.u_vocab, batch.x["__graph_user"])
        item = encode(self.i_vocab, batch.x["__graph_item"])
        if self.training:
            positions = torch.searchsorted(self.train_rows, batch.rows)
            version = self.train_versions[positions].long()
        else:
            version = torch.full_like(user, self.u_seen.shape[0] - 1)
        return user, item, version

    def correction_count(self, user, item, version):
        cluster = self.i_cluster[version, item]
        counts = self.frequencies[version, user, cluster.clamp_min(0), 1]
        return counts.masked_fill(cluster < 0, 0)

    @torch.no_grad()
    def graph_coverage(self, batch):
        user, item, version = self.batch_keys(batch)
        counts = {
            "rows": len(user),
            "unknown_user": (user == len(self.u_vocab) + 1).sum(),
            "unknown_item": (item == len(self.i_vocab) + 1).sum(),
            "cold_user": (~self.u_seen[version, user]).sum(),
            "cold_item": (~self.i_seen[version, item]).sum(),
            "task1_positive_frequency": (self.correction_count(user, item, version) > 0).sum(),
        }
        for task in range(2):
            counts[f"task{task}_user_history"] = self.u_recent[version, user, task].ne(0).any(-1).sum()
            counts[f"task{task}_item_history"] = self.i_recent[version, item, task].ne(0).any(-1).sum()
        return counts

    def forward(self, batch):
        user, item, version = self.batch_keys(batch)
        u_micro = self.user_embed(user).split(self.dim, dim=-1)
        i_micro = self.item_embed(item).split(self.dim, dim=-1)
        u_macro = self.u_macro_embed.weight.split(self.dim, dim=-1)
        i_macro = self.i_macro_embed.weight.split(self.dim, dim=-1)

        u_valid, i_valid = self.u_active[version], self.i_active[version]
        u1, u2 = self.u_1[version, user], self.u_2[version, user]
        i1, i2 = self.i_1[version, item], self.i_2[version, item]
        macro_experts = []
        for slot, (u_attention, i_attention) in enumerate(zip(
            self.user_attention, self.item_attention
        )):
            # Each side uses the same projected cluster table for its two hops.
            u1_emb, i2_emb = i_attention.macro(
                i_micro[slot], i_macro[slot], i_valid, (u1, i2)
            )
            u2_emb, i1_emb = u_attention.macro(
                u_micro[slot], u_macro[slot], u_valid, (u2, i1)
            )
            macro_experts.append(torch.cat((u1_emb, u2_emb, i1_emb, i2_emb), dim=-1))
        stacked_macro = torch.stack(macro_experts, dim=1)

        u_history_ids = self.u_recent[version, user]
        i_history_ids = self.i_recent[version, item]
        inputs = []
        for task in range(2):
            gate = self.macro_gates[task](macro_experts[task]).softmax(dim=-1)
            macro = torch.bmm(gate.unsqueeze(1), stacked_macro).squeeze(1)
            mu1, mu2, mi1, mi2 = macro.split(2 * self.dim, dim=-1)

            slot = slice(task * self.dim, (task + 1) * self.dim)
            u_ids, i_ids = u_history_ids[:, task], i_history_ids[:, task]
            u_history = self.item_attention[task].history(
                i_micro[task], F.embedding(u_ids, self.item_embed.weight[:, slot]), u_ids.ne(0)
            )
            i_history = self.user_attention[task].history(
                u_micro[task], F.embedding(i_ids, self.user_embed.weight[:, slot]), i_ids.ne(0)
            )
            inputs.append(torch.cat((u_micro[task], mu1, mu2, u_history,
                                     i_micro[task], mi1, mi2, i_history), dim=-1))

        first, last, _ = self.fusion(*inputs)
        z0 = self.towers[0](first).squeeze(-1)
        z1 = self.towers[1](last).squeeze(-1) + self.cascade * torch.sigmoid(z0)
        correction = self.correction_count(user, item, version).to(z0.dtype)
        return product_logits(torch.stack((z0, z1), dim=1),
                              torch.stack((torch.full_like(z0, 10), correction), dim=1))

    def training_loss(self, batch, output, *, epoch, batch_index):
        bce = F.binary_cross_entropy_with_logits(output, batch.y, reduction="none").mean(dim=0)
        l2 = self.explicit_l2 * sum(parameter.square().sum() for parameter in self.parameters())
        return {"loss": bce.sum() + l2, "bce_task0": bce[0], "bce_task1": bce[1], "l2": l2}

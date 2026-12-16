"""Active AREAD predictor adapted from Luo et al.'s Apache-2.0 release."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..data import Batch
from ..MGOE._cache import array_hash

DOMAINS = 3
EXPERT_COUNTS = (3, 6, 12)
MASK_SHAPES = ((1, 3), (3, 6), (6, 12), (12, 1))


def canonical_mask(raw):
    """Enable the boundary edges of each complete input-to-output path."""
    if tuple(edge.shape for edge in raw) != MASK_SHAPES:
        raise ValueError("Invalid AREAD mask bounds")
    if any(edge.dtype != np.bool_ for edge in raw):
        raise TypeError("AREAD masks must be Boolean")
    incoming, outgoing = raw[1:3]
    through = incoming.any(axis=0) & outgoing.any(axis=1)
    incoming = incoming & through
    outgoing = outgoing & through[:, None]
    mask = (incoming.any(axis=1)[None, :], incoming, outgoing,
            outgoing.any(axis=0)[:, None])
    for edge in mask:
        edge.setflags(write=False)
    return mask


def mask_receipt(mask):
    return {
        "sha256": array_hash(np.concatenate([edge.ravel() for edge in mask])),
        "interlevel_density": sum(int(edge.sum()) for edge in mask[1:3]) / 90,
        "boundary_inclusive_density": sum(int(edge.sum()) for edge in mask) / 105,
        "active_expert_ids": [np.flatnonzero(edge.any(axis=0)).tolist()
                              for edge in mask[:-1]],
    }


@dataclass(frozen=True)
class Dispatch:
    active: tuple[tuple[int, ...], ...]
    input_ids: tuple[torch.Tensor, ...]
    edges: tuple[torch.Tensor, ...]

    @classmethod
    def compile(cls, mask, device):
        active = tuple(tuple(np.flatnonzero(edge.any(axis=0))) for edge in mask[:-1])
        if not all(active):
            raise ValueError("AREAD mask has no complete path")
        # Gate softmax includes every source ID. Compact the values after masking.
        edges = tuple(torch.tensor(edge[:, ids].T, device=device)
                      for edge, ids in zip(mask[1:3], active[1:], strict=True))
        input_ids = tuple(torch.tensor(ids, dtype=torch.long, device=device) for ids in active)
        return cls(active, input_ids, edges)


class Expert(nn.Sequential):
    def __init__(self, width, hidden, dropout):
        layers = []
        for output in hidden:
            layers.extend((nn.Linear(width, output), nn.BatchNorm1d(output),
                           nn.ReLU(), nn.Dropout(dropout)))
            width = output
        super().__init__(*layers)

    def forward(self, x):
        if self.training and len(x) == 1:
            for layer in self:
                if not isinstance(layer, nn.BatchNorm1d):
                    x = layer(x)
            return x
        return super().forward(x)


class CrossNetwork(nn.Module):
    def __init__(self, width, layers):
        super().__init__()
        self.weights = nn.ModuleList(nn.Linear(width, 1, bias=False) for _ in range(layers))
        self.biases = nn.ParameterList(nn.Parameter(torch.zeros(width)) for _ in range(layers))

    def forward(self, u):
        value = u
        for weight, bias in zip(self.weights, self.biases, strict=True):
            value = u * weight(value) + bias + value
        return value


class AREAD(nn.Module):
    def __init__(self, schema, config):
        super().__init__()
        self.columns = tuple(schema["columns"])
        self.domain_column = schema["domain_column"]
        self.domain_index = self.columns.index(self.domain_column)
        dense = tuple(schema["dense_columns"])
        if dense not in ((), ("age",)) or self.domain_column in dense:
            raise ValueError("AREAD requires the audited MovieLens or KuaiRand feature schema")
        self.sparse = tuple(column for column in self.columns if column not in dense)
        self.age_index = self.columns.index("age") if dense else None
        width = config["embedding_dim"]
        offsets = [0]
        for column in self.sparse:
            offsets.append(offsets[-1] + schema["vocab_sizes"][column])
        self.register_buffer("offsets", torch.tensor(offsets[:-1]), persistent=False)
        self.embedding = nn.Embedding(offsets[-1], width)
        self.age = nn.Linear(1, width, bias=False) if dense else None
        self.group_embedding = nn.Embedding(EXPERT_COUNTS[0], width)
        flat = len(self.columns) * width
        self.linear = nn.Linear(flat, 1)
        self.cross = CrossNetwork(flat, config["cross_layers"])

        dropout = config["dropout"]
        bottom = config["mmoe_widths"]
        self.mmoe_experts = nn.ModuleList(
            Expert(flat, bottom, dropout) for _ in range(config["mmoe_experts"]))
        self.mmoe_gates = nn.ModuleList(
            nn.Linear(flat, config["mmoe_experts"]) for _ in range(EXPERT_COUNTS[0]))

        widths = config["hei_widths"]
        self.towers = nn.ModuleList(
            nn.ModuleList(Expert(input_width, hidden, dropout) for _ in range(count))
            for input_width, hidden, count in zip(
                (bottom[-1], widths[0][-1], widths[1][-1]), widths, EXPERT_COUNTS, strict=True)
        )
        self.tower_gates = nn.ModuleList(
            nn.ModuleList(nn.Linear(2 * width, source) for _ in range(target))
            for source, target in zip(EXPERT_COUNTS[:-1], EXPERT_COUNTS[1:], strict=True)
        )
        self.heads = nn.ModuleList(nn.Linear(flat + widths[-1][-1], 1, bias=False)
                                   for _ in range(EXPERT_COUNTS[-1]))

        self.l2 = config["l2"]
        # The release's numeric MLP layer names include BatchNorm scale weights.
        expert_weights = tuple(
            f"{prefix}.{name}" for prefix in ("mmoe_experts", "towers")
            for name, _ in self.get_submodule(prefix).named_parameters()
            if "weight" in name and "bn" not in name)
        self.regularized_names = (
            "embedding.weight", *(("age.weight",) if dense else ()), "linear.weight",
            *(f"cross.weights.{i}.weight" for i in range(config["cross_layers"])),
            *expert_weights,
        )
        for index, shape in enumerate(MASK_SHAPES):
            self.register_buffer(f"committed_mask_{index}",
                                 torch.zeros((DOMAINS, *shape), dtype=torch.bool))
        self._dispatch = (None,) * DOMAINS
        self.register_load_state_dict_post_hook(self._restore_dispatch)
        self.reporting_metadata = {
            "paper": "One for Dozens: Adaptive REcommendation for All Domains with Counterfactual Augmentation",
            "routing": "one three-domain member per binary task",
            "predictor": "MMoE + HEI + DCN + shared linear, terminal probability mean",
            "omitted_release_paths": ["discarded attention output", "inactive optional final gate"],
            "regularized_parameters": list(self.regularized_names),
            "augmentation_item_in_predictor": schema.get("dataset") == "movielens",
        }

    def _mask_buffers(self):
        return tuple(getattr(self, f"committed_mask_{index}") for index in range(len(MASK_SHAPES)))

    def _restore_dispatch(self, _module, _incompatible_keys):
        # One transfer per mask matrix, including when a full candidate rewind restores buffers.
        matrices = tuple(edge.detach().cpu().numpy() for edge in self._mask_buffers())
        device = self.embedding.weight.device
        dispatch = []
        for domain in range(DOMAINS):
            mask = tuple(edge[domain] for edge in matrices)
            checked = canonical_mask(mask)
            if any(not np.array_equal(a, b) for a, b in zip(mask, checked, strict=True)):
                raise ValueError(f"AREAD domain {domain} restored a noncanonical mask")
            dispatch.append(Dispatch.compile(checked, device) if checked[-1].any() else None)
        if any(plan is None for plan in dispatch) and any(plan is not None for plan in dispatch):
            raise ValueError("AREAD requires all three committed masks together")
        self._dispatch = tuple(dispatch)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self._restore_dispatch(self, None)
        return self

    def committed_mask(self, domain):
        return tuple(edge[domain].detach().cpu().numpy().copy() for edge in self._mask_buffers())

    @torch.no_grad()
    def install_masks(self, masks):
        if len(masks) != DOMAINS:
            raise ValueError("AREAD requires three domain masks")
        masks = [canonical_mask(mask) for mask in masks]
        device = self.embedding.weight.device
        dispatch = tuple(Dispatch.compile(mask, device) for mask in masks)
        for buffer, domain_masks in zip(self._mask_buffers(), zip(*masks), strict=True):
            buffer.copy_(torch.tensor(np.stack(domain_masks), device=buffer.device))
        self._dispatch = dispatch

    def explicit_l2(self):
        parameters = dict(self.named_parameters())
        return self.l2 * sum(parameters[name].square().sum() for name in self.regularized_names)

    def embed(self, x):
        sparse = torch.stack([x[column] for column in self.sparse], dim=1)
        fields = self.embedding(sparse + self.offsets)
        if self.age is not None:
            i = self.age_index
            age = self.age(x["age"][:, None])[:, None, :]
            fields = torch.cat((fields[:, :i], age, fields[:, i:]), dim=1)
        return fields.flatten(start_dim=1), fields[:, self.domain_index]

    def branches(self, batch, domain, *, candidate=None, warmup=False, collect_gates=False):
        """Return [expert, row, 1] probabilities and optional raw batch-mean gates."""
        if not 0 <= domain < DOMAINS:
            raise ValueError(f"Invalid AREAD routing domain {domain}")
        plan = None if warmup else (candidate if candidate is not None else self._dispatch[domain])
        if plan is None and not warmup:
            raise RuntimeError(f"AREAD mask for domain {domain} has not been committed")
        active = (tuple(range(n)) for n in EXPERT_COUNTS) if warmup else iter(plan.active)

        u, domain_vector = self.embed(batch.x)
        cross = self.cross(u)
        wide = self.linear(u)
        if warmup:
            group = torch.zeros_like(domain_vector)
        else:
            group = self.group_embedding(plan.input_ids[0]).mean(dim=0).expand_as(domain_vector)
        gate_input = torch.cat((domain_vector, group), dim=1)

        first = next(active)
        bottom = torch.stack([expert(u) for expert in self.mmoe_experts], dim=1)
        gate = torch.stack([self.mmoe_gates[i](u).softmax(dim=1) for i in first], dim=1)
        mixed = torch.bmm(gate, bottom)
        values = torch.stack([self.towers[0][i](mixed[:, j]) for j, i in enumerate(first)], dim=1)

        batch_gates = []
        for level, ids in enumerate(active):
            raw = torch.stack([self.tower_gates[level][i](gate_input).softmax(dim=1)
                               for i in ids], dim=1)
            if not warmup:
                raw = raw * plan.edges[level]
            if collect_gates:
                means = raw.detach().mean(dim=0).T
                if warmup:
                    batch_gates.append(means.contiguous())
                else:
                    full = raw.new_zeros(MASK_SHAPES[level + 1])
                    full.index_copy_(1, plan.input_ids[level + 1], means)
                    batch_gates.append(full)
            weights = raw
            if not warmup:
                weights = weights.index_select(2, plan.input_ids[level])
                weights = weights / (raw.sum(dim=2, keepdim=True) + 1e-8)
            mixed = torch.bmm(weights, values)
            values = torch.stack(
                [self.towers[level + 1][i](mixed[:, j]) for j, i in enumerate(ids)], dim=1)

        probabilities = torch.stack(
            [(self.heads[i](torch.cat((cross, values[:, j]), dim=1)) + wide).sigmoid()
             for j, i in enumerate(ids)])
        return probabilities, tuple(batch_gates)

    def forward(self, batch):
        result = self.embedding.weight.new_full((len(batch.rows), 1), float("nan"))
        for domain in range(DOMAINS):
            positions = torch.where(batch.domain == domain)[0]
            if len(positions):
                sliced = Batch({name: value[positions] for name, value in batch.x.items()}, None,
                               batch.domain[positions], batch.rows[positions])
                probabilities, _ = self.branches(sliced, domain)
                result.index_copy_(0, positions, probabilities.mean(dim=0).logit())
        return result


def objective(model, branches, labels, *, bagging):
    if bagging:
        bce = F.binary_cross_entropy(branches, labels.expand_as(branches))
    else:
        bce = F.binary_cross_entropy(branches.mean(dim=0), labels)
    l2 = model.explicit_l2()
    return bce + l2, bce, l2

"""Two explicit field-interaction streams and six domain-task heads."""

import math
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from common.config import CONTROL, NO_CONDITION, PRIMARY
from common.model_api import ModelOutput


EMBEDDING_WIDTH = 16
STREAM_WIDTH = 128
DROPOUT = 0.3
SUPPORTED_ARMS = (PRIMARY, CONTROL, NO_CONDITION)


def linear(in_features, out_features, *, relu=False):
    layer = nn.Linear(in_features, out_features)
    if relu:
        nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
    else:
        nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def embedding(size, padding_idx=None):
    table = nn.Embedding(size, EMBEDDING_WIDTH, padding_idx=padding_idx)
    nn.init.normal_(table.weight, std=0.02)
    if padding_idx is not None:
        with torch.no_grad():
            table.weight[padding_idx].zero_()
    return table


def training_dropout(x, generator):
    if generator is None:
        return x
    keep = torch.rand(x.shape, generator=generator, device=x.device, dtype=x.dtype) >= DROPOUT
    return x * keep / (1 - DROPOUT)


def pair_values(tokens, pair_indices, additive):
    left = tokens.index_select(1, pair_indices[0])
    right = tokens.index_select(1, pair_indices[1])
    if additive:
        return (left + right) / math.sqrt(2)
    return left * right


class Stream(nn.Module):
    def __init__(self, flattened_width):
        super().__init__()
        self.linear = linear(flattened_width, STREAM_WIDTH)
        self.linear_norm = nn.LayerNorm(STREAM_WIDTH)
        self.cross_norm = nn.LayerNorm(STREAM_WIDTH)
        self.projection = linear(2 * STREAM_WIDTH, STREAM_WIDTH, relu=True)
        self.proj_norm = nn.LayerNorm(STREAM_WIDTH)
        self.block1 = linear(STREAM_WIDTH, STREAM_WIDTH, relu=True)
        self.block_norm = nn.LayerNorm(STREAM_WIDTH)
        self.block2 = linear(STREAM_WIDTH, STREAM_WIDTH, relu=True)
        self.out_norm = nn.LayerNorm(STREAM_WIDTH)

    def forward(self, tokens, pair_indices, coefficients, additive, drop):
        pairs = pair_values(tokens, pair_indices, additive)
        raw_cross = torch.einsum("bjd,kj->bkd", pairs, coefficients) / math.sqrt(pairs.shape[1])
        raw_cross = raw_cross.flatten(1)
        raw_linear = self.linear(tokens.flatten(1))
        paths = torch.cat((self.linear_norm(raw_linear), self.cross_norm(raw_cross)), dim=-1)
        projected = drop(F.relu(self.proj_norm(self.projection(paths))))
        residual = drop(F.relu(self.block_norm(self.block1(projected))))
        features = self.out_norm(projected + self.block2(residual))
        return features, raw_cross, raw_linear


class Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = linear(2 * STREAM_WIDTH, 64, relu=True)
        self.norm = nn.LayerNorm(64)
        self.output = linear(64, 1)

    def forward(self, x, drop):
        return self.output(drop(F.relu(self.norm(self.hidden(x)))))


class Scheme1(nn.Module):
    def __init__(self, dataset_spec, arm, dropout_seed):
        super().__init__()
        self.arm = arm
        self.dropout_seed = dropout_seed
        self.dropout_generator = None
        self.columns = tuple(dataset_spec["columns"])
        domain_column = dataset_spec["domain_column"]
        capacities = dataset_spec["vocab_sizes"]
        self.sparse_indices = tuple(
            i for i, name in enumerate(self.columns) if name in capacities
        )
        self.embeddings = nn.ModuleList(
            embedding(
                capacities[self.columns[i]],
                padding_idx=None if self.columns[i] == domain_column else dataset_spec["oov_index"],
            )
            for i in self.sparse_indices
        )
        self.age_index = None
        if dataset_spec["dense_columns"]:
            self.age_index = self.columns.index("age")
            self.age_mean = dataset_spec["age_mean"]
            self.age_std = dataset_spec["age_std"]
            self.age_weight = nn.Parameter(torch.empty(EMBEDDING_WIDTH))
            nn.init.normal_(self.age_weight, std=0.02)
            self.age_bias = nn.Parameter(torch.zeros(EMBEDDING_WIDTH))

        fields = len(self.columns)
        self.domain_code = embedding(3)
        self.task_code = embedding(2)
        self.field_code = embedding(fields)
        self.conditioner = nn.Sequential(
            linear(64, 64), nn.LayerNorm(64), nn.ReLU(), linear(64, 32)
        )
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)

        self.register_buffer("pair_indices", torch.triu_indices(fields, fields, offset=1))
        self.pair_coefficients = nn.Parameter(torch.empty(2, 8, self.pair_indices.shape[1]))
        nn.init.normal_(self.pair_coefficients)
        self.shared_stream = Stream(fields * EMBEDDING_WIDTH)
        self.conditional_stream = Stream(fields * EMBEDDING_WIDTH)
        self.gate = nn.Sequential(
            linear(288, 64), nn.LayerNorm(64), nn.ReLU(), linear(64, STREAM_WIDTH)
        )
        self.towers = nn.ModuleList(Tower() for _ in range(6))
        self.aux_heads = nn.ModuleList(linear(STREAM_WIDTH, 1) for _ in range(6))

    def embed_fields(self, x):
        ids = x.T.to(dtype=torch.long, memory_format=torch.contiguous_format)
        tokens = [table(ids[i]) for i, table in zip(self.sparse_indices, self.embeddings, strict=True)]
        if self.age_index is not None:
            age = (x[:, self.age_index, None] - self.age_mean) / (self.age_std + 1e-8)
            tokens.insert(self.age_index, age * self.age_weight + self.age_bias)
        return torch.stack(tokens, dim=1)

    def condition_fields(self, tokens, domain_code):
        rows, fields, _ = tokens.shape
        content = tokens.detach()
        context = torch.cat((domain_code, content.mean(dim=1)), dim=-1)
        cond_in = torch.cat(
            (content, context[:, None].expand(-1, fields, -1),
             self.field_code.weight[None].expand(rows, -1, -1)),
            dim=-1,
        )
        alpha, beta = self.conditioner(cond_in).chunk(2, dim=-1)
        gamma = 2 * alpha.sigmoid()
        return gamma * tokens + beta, gamma, beta

    def fuse(self, shared, conditional, domain_code):
        context = torch.cat((shared.detach(), conditional.detach(), domain_code.detach()), dim=-1)
        gate_in = torch.cat(
            (context[:, None].expand(-1, 2, -1),
             self.task_code.weight[None].expand(shared.shape[0], -1, -1)),
            dim=-1,
        )
        return self.gate(gate_in).sigmoid()

    def cell_logits(self, main_input, aux_input, batch, drop):
        logits = main_input.new_zeros(batch.valid_mask.shape)
        aux_logits = aux_input.new_zeros(batch.valid_mask.shape)
        for domain in range(3):
            if batch.domain_indices is None:
                domain_main, domain_aux = main_input, aux_input
            else:
                rows = batch.domain_indices[domain]
                domain_main = main_input.index_select(0, rows)
                domain_aux = aux_input.index_select(0, rows)
            main = torch.cat([
                self.towers[2 * domain + task](domain_main[:, task], drop)
                for task in range(2)
            ], dim=-1)
            aux = torch.cat([
                self.aux_heads[2 * domain + task](domain_aux[:, task])
                for task in range(2)
            ], dim=-1)
            if batch.domain_indices is None:
                in_domain = batch.domain[:, None] == domain
                logits = torch.where(in_domain, main, logits)
                aux_logits = torch.where(in_domain, aux, aux_logits)
            else:
                logits.index_copy_(0, rows, main)
                aux_logits.index_copy_(0, rows, aux)
        return logits.masked_fill(~batch.valid_mask, 0), aux_logits.masked_fill(~batch.valid_mask, 0)

    def forward(self, batch, *, training):
        if training and self.dropout_generator is None:
            self.dropout_generator = torch.Generator(device=batch.x.device).manual_seed(self.dropout_seed)
        drop = partial(training_dropout, generator=self.dropout_generator if training else None)
        tokens = self.embed_fields(batch.x)
        domain_code = self.domain_code(batch.domain)
        additive = self.arm == CONTROL
        shared, g_cross, g_linear = self.shared_stream(
            tokens, self.pair_indices, self.pair_coefficients[0], additive, drop,
        )
        conditioned = self.arm != NO_CONDITION
        with torch.set_grad_enabled(torch.is_grad_enabled() and conditioned):
            transformed, gamma, beta = self.condition_fields(tokens, domain_code)
            conditional, c_cross, c_linear = self.conditional_stream(
                transformed, self.pair_indices, self.pair_coefficients[1], additive, drop,
            )
        rho = self.fuse(shared, conditional, domain_code)
        aux_input = rho * conditional.detach()[:, None]
        main_conditional = rho * conditional[:, None] if conditioned else torch.zeros_like(aux_input)
        main_input = torch.cat((shared[:, None].expand(-1, 2, -1), main_conditional), dim=-1)
        logits, aux_logits = self.cell_logits(main_input, aux_input, batch, drop)

        stats = {}
        if training:
            with torch.no_grad():
                stats = {
                    "g_cross_sq": g_cross.square().sum(),
                    "g_linear_sq": g_linear.square().sum(),
                    "c_cross_sq": c_cross.square().sum(),
                    "c_linear_sq": c_linear.square().sum(),
                    "g_l2_sum": torch.linalg.vector_norm(shared, dim=-1).sum(),
                    "c_l2_sum": torch.linalg.vector_norm(conditional, dim=-1).sum(),
                    "affine_abs_sum": ((gamma - 1).abs() + beta.abs()).sum(),
                    "rho": rho.detach(),
                }
        return ModelOutput(logits=logits, aux={"logits": aux_logits}, diagnostics=stats)


def build_model(dataset_spec, scheme_config, seed, device):
    arm = scheme_config["arm"]
    if arm not in SUPPORTED_ARMS:
        raise ValueError(f"{arm} is outside the Scheme 1 backend")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = Scheme1(dataset_spec, arm, scheme_config["dropout_seed"])
    return model.to(device=device)


def forward_batch(model, batch, *, training):
    return model(batch, training=training)

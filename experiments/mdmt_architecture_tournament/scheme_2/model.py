"""Shared/private input ensemble and capacity-matched single predictor."""

from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from common.model_api import ModelOutput

from .member_schedule import MEMBER_COUNT, is_joint, ordinary_groups

PRIMARY = "S2_FUNCTION_ENSEMBLE"
WIDE = "S2_EQUAL_CAPACITY_SINGLE_WIDE"
NO_ROUTER = "S2_NO_ROUTER"
SUPPORTED_ARMS = (PRIMARY, WIDE, NO_ROUTER)
KEEP_PROBABILITY = 0.7


def linear(in_features, out_features, *, relu=False, age=False):
    layer = nn.Linear(in_features, out_features)
    if age:
        nn.init.normal_(layer.weight, std=0.02)
    elif relu:
        nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
    else:
        nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def dropout(values, generator):
    if generator is None:
        return values
    keep = torch.empty_like(values).bernoulli_(KEEP_PROBABILITY, generator=generator)
    return values * keep.div_(KEEP_PROBABILITY)


class InputAdapter(nn.Module):
    def __init__(self, vocabulary_size, width, oov_rows, has_age):
        super().__init__()
        weight = torch.empty(vocabulary_size, width)
        nn.init.normal_(weight, std=0.02)
        weight[oov_rows] = 0
        self.table = nn.Embedding.from_pretrained(weight, freeze=False)
        self.age = linear(1, width, age=True) if has_age else None

    def forward(self, packed_ids, oov_mask, age):
        tokens = self.table(packed_ids).masked_fill(oov_mask[..., None], 0)
        if self.age is not None:
            tokens = torch.cat((tokens, self.age(age)[:, None]), dim=1)
        return tokens


class Tower(nn.Module):
    def __init__(self, input_width):
        super().__init__()
        self.hidden = linear(input_width, 64, relu=True)
        self.norm = nn.LayerNorm(64)
        self.output = linear(64, 1)

    def forward(self, features, drop):
        return self.output(drop(F.relu(self.norm(self.hidden(features))))).squeeze(-1)


class Predictor(nn.Module):
    def __init__(self, adapter, input_width, widths):
        super().__init__()
        self.adapter = adapter
        first, second, third = widths
        self.first = linear(input_width, first)
        self.second = linear(first, second)
        self.third = linear(second, third)
        self.residual = linear(first, third)
        self.norms = nn.ModuleList(nn.LayerNorm(width) for width in widths)
        self.towers = nn.ModuleList(Tower(third) for _ in range(6))

    def forward(self, inputs, domains, ml_mask, drop):
        first = drop(F.gelu(self.norms[0](self.first(inputs))))
        second = drop(F.gelu(self.norms[1](self.second(first))))
        features = drop(F.gelu(self.norms[2](self.third(second) + self.residual(first))))
        task_logits = []
        for task in range(2):
            logits = features.new_zeros(len(inputs))
            for domain, rows in enumerate(domains):
                if len(rows) and (not ml_mask or (task, domain) != (1, 0)):
                    tower = self.towers[3 * task + domain]
                    logits.index_copy_(0, rows, tower(features.index_select(0, rows), drop))
            task_logits.append(logits)
        return torch.stack(task_logits, dim=1)


class Router(nn.Module):
    def __init__(self, member_width):
        super().__init__()
        self.project = linear(member_width, 32)
        self.project_norm = nn.LayerNorm(32)
        self.hidden = linear(56, 32)
        self.hidden_norm = nn.LayerNorm(32)
        self.output = linear(32, MEMBER_COUNT)
        self.domain_code = nn.Embedding(3, 16)
        self.task_code = nn.Embedding(2, 8)
        nn.init.normal_(self.domain_code.weight, std=0.02)
        nn.init.normal_(self.task_code.weight, std=0.02)

    def forward(self, inputs, domain):
        mean_inputs = torch.stack([values.detach() for values in inputs]).mean(dim=0)
        projected = F.gelu(self.project_norm(self.project(mean_inputs)))
        per_row = torch.cat((projected, self.domain_code(domain)), dim=-1)
        router_input = torch.cat((
            per_row[:, None].expand(-1, 2, -1),
            self.task_code.weight[None].expand(len(domain), -1, -1),
        ), dim=-1)
        return self.output(F.gelu(self.hidden_norm(self.hidden(router_input)))).softmax(dim=-1)


class Scheme2(nn.Module):
    def __init__(self, dataset_spec, arm, run_seed, dropout_seed):
        super().__init__()
        self.wide = arm == WIDE
        self.run_seed = run_seed
        self.dropout_seed = dropout_seed
        self.dropout_generator = None
        columns = dataset_spec["columns"]
        sparse = dataset_spec["sparse_columns"]
        domain_column = dataset_spec["domain_column"]
        vocabulary_sizes = dataset_spec["vocab_sizes"]
        self.oov_index = dataset_spec["oov_index"]
        self.age_index = columns.index("age") if dataset_spec["dense_columns"] else None
        if self.age_index is not None:
            self.age_mean = dataset_spec["age_mean"]
            self.age_std = dataset_spec["age_std"]

        offsets = []
        vocabulary_size = 0
        for field in sparse:
            offsets.append(vocabulary_size)
            vocabulary_size += vocabulary_sizes[field]
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long))
        self.register_buffer("sparse_indices", torch.tensor([columns.index(field) for field in sparse]))
        self.register_buffer("has_oov", torch.tensor([field != domain_column for field in sparse]))
        oov_rows = self.offsets[self.has_oov] + self.oov_index
        adapter_width = 32 if self.wide else 8

        def adapter():
            return InputAdapter(vocabulary_size, adapter_width, oov_rows, self.age_index is not None)

        self.shared = None if self.wide else adapter()
        input_width = (32 if self.wide else 16) * len(columns)
        wide_width = 320 if dataset_spec["dataset"] == "kuairand" else 336
        widths = (wide_width, 256, 128) if self.wide else (192, 128, 64)
        self.predictors = nn.ModuleList(
            Predictor(adapter(), input_width, widths)
            for _ in range(1 if self.wide else MEMBER_COUNT)
        )
        self.router = Router(input_width) if arm == PRIMARY else None

    def prepare_input(self, x):
        ids = x.index_select(1, self.sparse_indices).to(dtype=torch.long)
        oov_mask = (ids == self.oov_index) & self.has_oov
        age = None
        if self.age_index is not None:
            age = (x[:, self.age_index, None] - self.age_mean) / (self.age_std + 1e-8)
        return ids + self.offsets, oov_mask, age

    def ordinary_forward(self, batch, drop):
        rows, sizes, domain_groups = ordinary_groups(self.run_seed, batch.step_context, batch.x.device)
        ids, oov_mask, age = self.prepare_input(batch.x.index_select(0, rows))
        shared = self.shared(ids, oov_mask, age)
        logits = []
        start = 0
        for predictor, size, domains in zip(self.predictors, sizes, domain_groups, strict=True):
            if size:
                subset = slice(start, start + size)
                private = predictor.adapter(ids[subset], oov_mask[subset], None if age is None else age[subset])
                inputs = torch.cat((shared[subset], private), dim=-1).flatten(1)
                logits.append(predictor(inputs, domains, self.age_index is not None, drop))
            start += size
        packed_logits = torch.cat(logits, dim=0)
        assigned_logits = packed_logits.new_zeros(batch.y.shape).index_copy_(0, rows, packed_logits)
        return ModelOutput(
            assigned_logits.masked_fill(~batch.valid_mask, 0), {},
            {"ordinary_steps": 1, "joint_steps": 0, "ordinary_rows": len(rows),
             **{f"assigned_rows_{k}": size for k, size in enumerate(sizes)}},
        )

    def forward(self, batch, *, training):
        if training and self.dropout_generator is None:
            self.dropout_generator = torch.Generator(device=batch.x.device).manual_seed(self.dropout_seed)
        drop = partial(dropout, generator=self.dropout_generator if training else None)
        if not self.wide and training and not is_joint(batch.step_context["optimizer_step"]):
            return self.ordinary_forward(batch, drop)

        adapter_input = self.prepare_input(batch.x)
        domains = batch.domain_indices
        ml_mask = self.age_index is not None
        if self.wide:
            predictor = self.predictors[0]
            inputs = predictor.adapter(*adapter_input).flatten(1)
            logits = predictor(inputs, domains, ml_mask, drop).masked_fill(~batch.valid_mask, 0)
            return ModelOutput(logits, {}, {})

        shared = self.shared(*adapter_input)
        inputs = [
            torch.cat((shared, predictor.adapter(*adapter_input)), dim=-1).flatten(1)
            for predictor in self.predictors
        ]
        mask = batch.valid_mask[..., None]
        members = torch.stack([
            predictor(values, domains, ml_mask, drop)
            for predictor, values in zip(self.predictors, inputs, strict=True)
        ], dim=-1).masked_fill(~mask, 0)
        if self.router is None:
            weights = torch.full_like(members, 1 / MEMBER_COUNT).masked_fill(~mask, 0)
            logits = members.mean(dim=-1)
        else:
            weights = self.router(inputs, batch.domain).masked_fill(~mask, 0)
            logits = (weights * members).sum(dim=-1)
        return ModelOutput(
            logits, {"member_logits": members, "router_weights": weights}, {},
        )


def build_model(dataset_spec, scheme_config, seed, device):
    arm = scheme_config["arm"]
    if arm not in SUPPORTED_ARMS:
        raise ValueError(f"{arm} is outside the Scheme 2 backend")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = Scheme2(dataset_spec, arm, scheme_config["seed"], scheme_config["dropout_seed"])
    return model.to(device=device)


def forward_batch(model, batch, *, training):
    return model(batch, training=training)

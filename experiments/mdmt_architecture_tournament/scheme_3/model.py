"""Domain-task rankers with an identity gradient bridge and monotone calibrators."""

from contextlib import nullcontext
from functools import partial
import math

import torch
from torch import nn
from torch.nn import functional as F

from common.model_api import ModelOutput

from .pair_sampler import CELLS, cell_name

PRIMARY = "S3_RANK_CAL_DECOUPLED"
COUPLED = "S3_RANK_CAL_COUPLED_GRAD"
NO_BRIDGE = "S3_NO_SHARED_GRADIENT_BRIDGE"
SUPPORTED_ARMS = (PRIMARY, COUPLED, NO_BRIDGE)
KEEP_PROBABILITY = 0.7
SLOPE_FLOOR = 1e-4


def linear(inputs, outputs, *, relu=False, age=False, bias=True):
    layer = nn.Linear(inputs, outputs, bias=bias)
    if age:
        nn.init.normal_(layer.weight, std=0.02)
    elif relu:
        nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
    else:
        nn.init.xavier_uniform_(layer.weight)
    if bias:
        nn.init.zeros_(layer.bias)
    return layer


def dropout(values, generator):
    if generator is None:
        return values
    mask = torch.empty_like(values).bernoulli_(KEEP_PROBABILITY, generator=generator)
    return values * mask.div_(KEEP_PROBABILITY)


class InputAdapter(nn.Module):
    def __init__(self, spec):
        super().__init__()
        columns = spec["columns"]
        sparse = spec["sparse_columns"]
        self.oov_index = spec["oov_index"]
        self.age_index = columns.index("age") if spec["dense_columns"] else None
        self.age = linear(1, 16, age=True) if self.age_index is not None else None
        if self.age is not None:
            self.age_mean = spec["age_mean"]
            self.age_std = spec["age_std"]

        offsets = []
        vocabulary_size = 0
        for field in sparse:
            offsets.append(vocabulary_size)
            vocabulary_size += spec["vocab_sizes"][field]
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long))
        self.register_buffer("sparse_indices", torch.tensor([columns.index(field) for field in sparse]))
        self.register_buffer("has_oov", torch.tensor([field != spec["domain_column"] for field in sparse]))
        oov_rows = self.offsets[self.has_oov] + self.oov_index
        weight = torch.empty(vocabulary_size, 16)
        nn.init.normal_(weight, std=0.02)
        weight[oov_rows] = 0
        self.table = nn.Embedding.from_pretrained(weight, freeze=False)

    def forward(self, x):
        ids = x.index_select(1, self.sparse_indices).long()
        mask = (ids == self.oov_index) & self.has_oov
        tokens = self.table(ids + self.offsets).masked_fill(mask[..., None], 0)
        if self.age is not None:
            age = (x[:, self.age_index, None] - self.age_mean) / self.age_std
            tokens = torch.cat((tokens, self.age(age)[:, None]), dim=1)
        return tokens.flatten(1)


class ResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = linear(192, 192, relu=True)
        self.norm = nn.LayerNorm(192)
        self.second = linear(192, 192, relu=True)

    def forward(self, features, drop):
        hidden = drop(F.relu(self.norm(self.first(features))))
        return features + drop(self.second(hidden))


class Trunk(nn.Module):
    def __init__(self, input_width):
        super().__init__()
        self.input = linear(input_width, 192)
        self.input_norm = nn.LayerNorm(192)
        self.blocks = nn.ModuleList(ResidualBlock() for _ in range(2))
        self.final_norm = nn.LayerNorm(192)

    def forward(self, inputs, drop):
        features = drop(F.relu(self.input_norm(self.input(inputs))))
        for block in self.blocks:
            features = block(features, drop)
        return self.final_norm(features)


class Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = linear(192, 128, relu=True)
        self.first_norm = nn.LayerNorm(128)
        self.second = linear(128, 64, relu=True)
        self.second_norm = nn.LayerNorm(64)
        self.output = linear(64, 1, bias=False)

    def forward(self, features, drop):
        features = drop(F.relu(self.first_norm(self.first(features))))
        features = drop(F.relu(self.second_norm(self.second(features))))
        return self.output(features).squeeze(-1)


class SharedGradientBridge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, scales):
        ctx.save_for_backward(scales)
        return features

    @staticmethod
    def backward(ctx, gradient):
        scales, = ctx.saved_tensors
        return gradient * scales, None


def _piecewise_linear(scores, slopes, intercept, knots):
    hinges = F.relu(scores[..., None] - knots)
    changes = slopes[..., 1:] - slopes[..., :-1]
    return intercept + slopes[..., 0] * scores + (changes * hinges).sum(dim=-1)


class Calibrator(nn.Module):
    def __init__(self, counts):
        super().__init__()
        self.alpha = nn.Parameter(torch.full((10,), math.log(math.expm1(1 - SLOPE_FLOOR))))
        self.intercept = nn.Parameter(torch.tensor(math.log(counts[1] / counts[0])))

    def slopes(self):
        return F.softplus(self.alpha) + SLOPE_FLOOR

    def forward(self, scores, knots):
        return _piecewise_linear(scores, self.slopes(), self.intercept, knots)


class Scheme3(nn.Module):
    def __init__(self, spec, arm, dropout_seed):
        super().__init__()
        self.coupled = arm == COUPLED
        self.dropout_seed = dropout_seed
        self.dropout_generator = None
        self.adapter = InputAdapter(spec)
        self.trunk = Trunk(16 * len(spec["columns"]))
        self.cells = tuple((d, t) for d, t in CELLS if spec["dataset"] != "movielens" or (d, t) != (0, 1))
        self.towers = nn.ModuleDict((cell_name(d, t), Tower()) for d, t in self.cells)
        fit = spec["scheme_3_fit"]
        self.calibrators = nn.ModuleDict(
            (cell_name(d, t), Calibrator(fit["class_counts"][cell_name(d, t)])) for d, t in self.cells
        )
        self.register_buffer("domain_mass", torch.tensor(fit["domain_mass"]))
        self.register_buffer("bridge_scales", torch.ones_like(self.domain_mass) if arm == NO_BRIDGE
                             else 3 * self.domain_mass)
        self.register_buffer("knots", torch.arange(-4, 5, dtype=torch.float32))

    def shared_parameters(self):
        yield from self.adapter.parameters()
        yield from self.trunk.parameters()

    def ranker_parameters(self):
        yield from self.shared_parameters()
        yield from self.towers.parameters()

    def _rank(self, x, groups):
        features = self.trunk(self.adapter(x), dropout_disabled)
        return tuple(tower(features.index_select(0, rows), dropout_disabled)
                     for tower, rows in zip(self.towers.values(), groups, strict=True))

    def _ranking_forward(self, batch):
        step = batch.step_context["scheme_3"]
        if self.dropout_generator is None:
            self.dropout_generator = torch.Generator(device=batch.x.device).manual_seed(self.dropout_seed)
        drop = partial(dropout, generator=self.dropout_generator)
        x = torch.cat((batch.x, step.added.x))
        domain = torch.cat((batch.domain, step.added.domain))
        features = self.trunk(self.adapter(x), drop)
        features = SharedGradientBridge.apply(features, self.bridge_scales[domain, None])
        packed = features.index_select(0, step.trunk_rows)
        # Separate tower calls preserve the registered dropout order for anchors and label pools.
        chunk_sizes = tuple((sum(cell.anchor_counts), *cell.pool_counts) for cell in step.cells)
        groups = packed.split([sum(sizes) for sizes in chunk_sizes])
        scores_by_cell = []
        for tower, group, sizes in zip(self.towers.values(), groups, chunk_sizes, strict=True):
            chunks = group.split(sizes)
            scores = torch.cat([tower(chunk, drop) for chunk in chunks if chunk.size(0)])
            scores.retain_grad()
            scores_by_cell.append(scores)
        step.scores = tuple(scores_by_cell)
        rank = torch.cat([scores[:sizes[0]] for scores, sizes in zip(step.scores, chunk_sizes, strict=True)])
        return rank.new_zeros(batch.y.numel()).index_copy_(0, step.output_rows, rank).view_as(batch.y)

    def calibration_forward(self, batch, step):
        x = batch.x.index_select(0, step.calibration_rows)
        was_training = self.training
        self.eval()
        try:
            with nullcontext() if self.coupled else torch.no_grad():
                scores = torch.cat(self._rank(x, step.calibration_groups))
        finally:
            self.train(was_training)
        slopes = torch.stack([calibrator.slopes() for calibrator in self.calibrators.values()])
        intercepts = torch.stack([calibrator.intercept for calibrator in self.calibrators.values()])
        indices = step.calibration_cell_ids
        calibrated = _piecewise_linear(
            scores, slopes.index_select(0, indices), intercepts.index_select(0, indices), self.knots,
        )
        return scores, calibrated

    def forward(self, batch, *, training):
        if training:
            return ModelOutput(self._ranking_forward(batch), {}, {})

        domains = batch.domain_indices
        if domains is None:
            domains = tuple(torch.where(batch.domain == d)[0] for d in range(3))
        rows = tuple(domains[d] for d, _ in self.cells)
        scores = self._rank(batch.x, rows)
        calibrated = [calibrator(values, self.knots)
                      for calibrator, values in zip(self.calibrators.values(), scores, strict=True)]
        indices = torch.cat([2 * group + t for (_, t), group in zip(self.cells, rows, strict=True)])
        raw, cal = [batch.x.new_zeros(batch.y.numel()).index_copy_(0, indices, torch.cat(parts))
                    .view_as(batch.y).masked_fill(~batch.valid_mask, 0) for parts in (scores, calibrated)]
        return ModelOutput(cal, {"rank_logits": raw}, {})


def dropout_disabled(values):
    return values


def build_model(dataset_spec, scheme_config, seed, device):
    arm = scheme_config["arm"]
    if arm not in SUPPORTED_ARMS:
        raise ValueError(f"{arm} is outside the Scheme 3 backend")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = Scheme3(dataset_spec, arm, scheme_config["dropout_seed"])
    return model.to(device=device)


def forward_batch(model, batch, *, training):
    return model(batch, training=training)

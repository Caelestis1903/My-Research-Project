from itertools import accumulate

import torch
from torch import nn
from torch.nn import functional as F


ROUTING = "mdmt"


class _BatchNorm(nn.BatchNorm1d):
    def forward(self, values):
        if self.training and values.shape[0] == 1:
            return F.batch_norm(values, self.running_mean, self.running_var,
                                self.weight, self.bias, training=False, eps=self.eps)
        return super().forward(values)


class _Stream(nn.Module):
    def __init__(self, vocab_sizes, dense_dims, config):
        super().__init__()
        embedding_dim = config["embedding_dim"]
        self.register_buffer("offsets", torch.tensor([0, *accumulate(vocab_sizes[:-1])]), persistent=False)
        self.embedding = nn.Embedding(sum(vocab_sizes), embedding_dim)
        nn.init.xavier_uniform_(self.embedding.weight)
        self.dense_projection = nn.Linear(dense_dims, embedding_dim) if dense_dims else None
        self.bottom = nn.Linear(embedding_dim, config["shared_bottom_dim"])
        self.shared_experts = nn.Linear(config["shared_bottom_dim"], config["shared_experts"] * config["expert_dim"])
        self.num_experts = config["shared_experts"]

    def embed(self, categorical, dense):
        tokens = self.embedding(categorical + self.offsets)
        if self.dense_projection is not None:
            tokens = torch.cat((tokens, self.dense_projection(dense).unsqueeze(1)), dim=1)
        return tokens

    def project(self, tokens):
        bottom = self.bottom(tokens)
        shared = self.shared_experts(bottom).unflatten(-1, (self.num_experts, -1))
        return tokens, bottom, shared


class _Cell(nn.Module):
    def __init__(self, num_fields, num_pairs, config):
        super().__init__()
        self.num_shared = config["shared_experts"]
        self.num_local = config["local_experts"]
        self.indicator_dim = config["indicator_dim"]
        expert_dim = config["expert_dim"]
        self.gate = nn.Linear(self.indicator_dim + config["embedding_dim"], self.num_shared + self.num_local)
        self.pair_experts = nn.Linear(config["shared_bottom_dim"], self.num_local * expert_dim)
        self.field_experts = nn.Linear(config["shared_bottom_dim"], self.num_local * expert_dim)
        self.pair_scores = nn.Sequential(nn.Linear(num_pairs * expert_dim, num_pairs), _BatchNorm(num_pairs))
        self.field_scores = nn.Sequential(nn.Linear(num_fields * expert_dim, num_fields), _BatchNorm(num_fields))
        self.pair_reduce = nn.Linear(num_pairs, 1, bias=False) if config["hard_sparse"] else None
        self.temperature = config["temperature"]

    def _mixture(self, stream, context_logits, local_experts):
        tokens, bottom, shared = stream
        token_logits = F.linear(tokens, self.gate.weight[:, self.indicator_dim:])
        weights = (token_logits + context_logits.unsqueeze(1)).softmax(dim=-1)
        local = local_experts(bottom).unflatten(-1, (self.num_local, -1))
        shared_sum = weights[..., :self.num_shared].unsqueeze(-2) @ shared
        local_sum = weights[..., self.num_shared:].unsqueeze(-2) @ local
        return (shared_sum + local_sum).squeeze(-2).flatten(1)

    def token_weights(self, pair_stream, field_stream, context):
        context_logits = F.linear(context, self.gate.weight[:, :self.indicator_dim], self.gate.bias)
        pair_scores = self.pair_scores(self._mixture(pair_stream, context_logits, self.pair_experts))
        field_scores = self.field_scores(self._mixture(field_stream, context_logits, self.field_experts))
        if self.pair_reduce is None:
            pair_weights = (pair_scores / self.temperature).softmax(1)
        else:
            pair_weights = pair_scores.tanh().relu()
        return pair_weights, (field_scores / self.temperature).softmax(1)

    def forward(self, pair_stream, field_stream, context):
        pair_weights, field_weights = self.token_weights(pair_stream, field_stream, context)
        coefficients = pair_weights if self.pair_reduce is None else pair_weights * self.pair_reduce.weight
        pair_sum = torch.bmm(coefficients.unsqueeze(1), pair_stream[0]).squeeze(1)
        field_sum = torch.bmm(field_weights.unsqueeze(1), field_stream[0]).squeeze(1)
        return pair_sum, field_sum, pair_weights


class MMFI(nn.Module):
    def __init__(self, feature_specs, num_domains, num_tasks, config):
        super().__init__()
        domain_column = feature_specs["domain_column"]
        self.categorical_fields = [name for name in feature_specs["sparse_columns"] if name != domain_column]
        self.dense_fields = [name for name in feature_specs["dense_columns"] if name != domain_column]
        vocab_sizes = [feature_specs["vocab_sizes"][name] for name in self.categorical_fields]
        self.num_fields = len(vocab_sizes) + bool(self.dense_fields)
        pair_indices = torch.triu_indices(self.num_fields, self.num_fields, offset=1)
        self.num_pairs = pair_indices.shape[1]
        self.register_buffer("pair_indices", pair_indices, persistent=False)
        self.num_domains = num_domains
        self.num_tasks = num_tasks
        self.hard_sparse = config["hard_sparse"]
        self.reporting_metadata = {"num_fields": self.num_fields, "num_pairs": self.num_pairs,
                                   "hard_sparse": self.hard_sparse}

        self.pairs = _Stream(vocab_sizes, len(self.dense_fields), config)
        self.fields = _Stream(vocab_sizes, len(self.dense_fields), config)
        self.pair_scale = nn.Parameter(torch.empty(1, self.num_pairs, 1))
        self.context_scale = nn.Parameter(torch.empty(num_tasks, num_domains, 1))
        self.domain_embedding = nn.Embedding(num_domains, config["indicator_dim"])
        self.task_embedding = nn.Embedding(num_tasks, config["indicator_dim"])
        nn.init.xavier_normal_(self.pair_scale)
        nn.init.xavier_normal_(self.context_scale)
        nn.init.xavier_uniform_(self.domain_embedding.weight)
        nn.init.xavier_uniform_(self.task_embedding.weight)
        self.cell_bias = nn.Parameter(torch.zeros(num_tasks, num_domains, config["embedding_dim"]))
        self.cells = nn.ModuleList([
            nn.ModuleList([_Cell(self.num_fields, self.num_pairs, config) for _ in range(num_tasks)])
            for _ in range(num_domains)
        ])
        self.towers = nn.ModuleList()
        for _ in range(num_tasks):
            layers = []
            width = 2 * config["embedding_dim"]
            for hidden in config["tower_widths"]:
                layers.extend((nn.Linear(width, hidden), _BatchNorm(hidden), nn.ReLU()))
                width = hidden
            self.towers.append(nn.Sequential(*layers, nn.Linear(width, 1)))

    def streams(self, batch):
        categorical = torch.stack([batch.x[name] for name in self.categorical_fields], dim=1)
        dense = torch.stack([batch.x[name] for name in self.dense_fields], dim=1) if self.dense_fields else None
        embedded = self.pairs.embed(categorical, dense)
        left = embedded.index_select(1, self.pair_indices[0])
        right = embedded.index_select(1, self.pair_indices[1])
        pair_tokens = left * right * self.pair_scale
        field_tokens = self.fields.embed(categorical, dense)
        return self.pairs.project(pair_tokens), self.fields.project(field_tokens)

    def forward(self, batch):
        pair_stream, field_stream = self.streams(batch)
        domains = batch.domain
        domain_embedding = self.domain_embedding(domains)
        logits = []
        if not self.training:
            domain_rows = [(domains == domain).nonzero(as_tuple=True)[0] for domain in range(self.num_domains)]
            zero_masks = domains.new_zeros((self.num_domains, self.num_tasks))
            total_masks = torch.zeros_like(zero_masks)
        for task, tower in enumerate(self.towers):
            context = domain_embedding * self.task_embedding.weight[task] * self.context_scale[task, domains]
            if self.training:
                branches = []
                for cell in self.cells:
                    pair_sum, field_sum, _ = cell[task](pair_stream, field_stream, context)
                    branches.append(torch.cat((pair_sum, field_sum), dim=1))
                selected = torch.stack(branches, dim=1)[torch.arange(domains.numel(), device=domains.device), domains]
                pair_sum, field_sum = selected.chunk(2, dim=1)
            else:
                pair_sum = pair_stream[0].new_zeros((domains.numel(), pair_stream[0].shape[-1]))
                field_sum = torch.zeros_like(pair_sum)
                for domain, rows in enumerate(domain_rows):
                    if rows.numel() == 0:
                        continue
                    pairs = tuple(value.index_select(0, rows) for value in pair_stream)
                    fields = tuple(value.index_select(0, rows) for value in field_stream)
                    pair, field, masks = self.cells[domain][task](pairs, fields, context.index_select(0, rows))
                    pair_sum.index_copy_(0, rows, pair)
                    field_sum.index_copy_(0, rows, field)
                    zero_masks[domain, task] = (masks == 0).sum()
                    total_masks[domain, task] = masks.numel()
            logits.append(tower(torch.cat((pair_sum, field_sum + self.cell_bias[task, domains]), dim=1)))

        output = {"logits": torch.cat(logits, dim=1)}
        if not self.training:
            output["metrics"] = {"zero_masks": zero_masks, "total_masks": total_masks}
        return output

    def training_loss(self, batch, output, *, epoch, batch_index):
        per_task = F.binary_cross_entropy_with_logits(output["logits"], batch.y, reduction="none").mean(0)
        return {"loss": per_task.mean(), "bce_task0": per_task[0], "bce_task1": per_task[1]}


def build_model(feature_specs, *, num_domains, num_tasks, config, train_data):
    if (num_domains, num_tasks) != (3, 2):
        raise ValueError("MMFI expects three domains and two tasks")
    return MMFI(feature_specs, num_domains, num_tasks, config)

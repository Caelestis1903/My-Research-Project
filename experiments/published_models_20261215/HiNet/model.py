"""HiNet adapted from mrchor/HiNet at 17f07286e10dc2432f21278c66abf3dc2321affe."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _embedding(count, width):
    table = nn.Embedding(count, width)
    std = 1 / math.sqrt(width)
    nn.init.trunc_normal_(table.weight, std=std, a=-2 * std, b=2 * std)
    return table


def _linear(in_features, out_features):
    layer = nn.Linear(in_features, out_features)
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def _relu_mlp(input_dim, widths, dropout=0.0):
    layers = []
    for width in widths:
        layers.extend((_linear(input_dim, width), nn.ReLU()))
        if dropout:
            layers.append(nn.Dropout(dropout))
        input_dim = width
    return nn.Sequential(*layers)


class SubExpertIntegration(nn.Module):
    def __init__(self, input_dim, widths, count, dropout):
        super().__init__()
        self.experts = nn.ModuleList(_relu_mlp(input_dim, widths, dropout) for _ in range(count))
        self.gate = _linear(input_dim, count)

    def forward(self, x):
        values = torch.stack([expert(x) for expert in self.experts], dim=1)
        weights = self.gate(x).relu().softmax(dim=1)
        return (values * weights.unsqueeze(-1)).sum(dim=1)


class HiNet(nn.Module):
    def __init__(self, feature_specs, num_domains, num_tasks, config):
        super().__init__()
        self.num_domains = num_domains
        self.num_tasks = num_tasks
        columns = feature_specs["columns"]
        sparse = set(feature_specs["sparse_columns"])
        dense = set(feature_specs["dense_columns"])
        vocab_sizes = feature_specs["vocab_sizes"]
        domain = feature_specs["domain_column"]
        if (len(columns) != len(set(columns)) or sparse & dense
                or (sparse | dense) != set(columns) or domain not in sparse
                or vocab_sizes.get(domain) != num_domains or len(columns) < 2):
            raise ValueError("HiNet requires the joint packed feature schema")
        self.predictors = tuple(name for name in columns if name != domain)
        self.dense = dense
        self.embeddings = nn.ModuleDict({
            name: _embedding(vocab_sizes[name], config["embedding_dim"])
            for name in self.predictors if name in sparse
        })
        self.scenario_embedding = _embedding(num_domains, config["scenario_embedding_dim"])
        input_dim = len(self.embeddings) * config["embedding_dim"] + len(dense)
        self.input_scale = nn.Parameter(torch.ones(input_dim))
        self.input_bias = nn.Parameter(torch.zeros(input_dim))
        self.input_norm_std = math.sqrt(1.0 + config["input_norm_eps"])

        sei_hidden = config["sei_hidden"]
        sei_args = input_dim, sei_hidden, config["sei_experts"], config["sei_dropout"]
        self.shared_sei = SubExpertIntegration(*sei_args)
        self.domain_sei = nn.ModuleList(SubExpertIntegration(*sei_args) for _ in range(num_domains))
        self.san = _relu_mlp(config["scenario_embedding_dim"], [*config["san_hidden"], num_domains])

        cgc_input = 3 * sei_hidden[-1]
        cgc_hidden = config["cgc_hidden"]
        private_count = config["cgc_private_experts"]
        shared_count = config["cgc_shared_experts"]
        head_count = num_domains * num_tasks
        self.cgc_private = nn.ModuleList(
            nn.ModuleList(_relu_mlp(cgc_input, cgc_hidden) for _ in range(private_count))
            for _ in range(head_count)
        )
        self.cgc_shared = nn.ModuleList(_relu_mlp(cgc_input, cgc_hidden) for _ in range(shared_count))
        self.cgc_gates = nn.ModuleList(
            _linear(cgc_input, private_count + shared_count) for _ in range(head_count)
        )
        tower_hidden = config["tower_hidden"]
        self.towers = nn.ModuleList(
            nn.Sequential(_relu_mlp(cgc_hidden[-1], tower_hidden), _linear(tower_hidden[-1], 1))
            for _ in range(head_count)
        )
        self.reporting_metadata = {
            "baseline_label": "HiNet (source adaptation with CGC axis correction)",
            "source": config["source"],
            "num_domains": num_domains,
            "num_tasks": num_tasks,
            "head_order": [f"d{d}_t{t}" for d in range(num_domains) for t in range(num_tasks)],
            "predictor_order": list(self.predictors),
            "domain_input": f"batch.domain ({domain}), separate scenario embedding",
            "categorical_embedding_dim": config["embedding_dim"],
            "scenario_embedding_dim": config["scenario_embedding_dim"],
            "categorical_oov_id": 0,
            "input_width": input_dim,
            "input_norm": {"mode": "inference statistics throughout", "eps": config["input_norm_eps"],
                           "mean": 0.0, "variance": 1.0, "trainable_affine": True},
            "initialization": {"embeddings": "normal with std 1/sqrt(width), truncated at +/-2 std",
                               "linear_kernels": "Glorot uniform", "linear_biases": "zero"},
            "sei": {"blocks": 1 + num_domains, "experts_per_block": config["sei_experts"],
                    "widths": sei_hidden, "dropout_after_each_relu": config["sei_dropout"]},
            "san": {"widths": [*config["san_hidden"], num_domains],
                    "normalization": "softmax over all scenarios, then mask the active domain",
                    "concatenation": ["transfer", "current_domain", "shared"]},
            "cgc": {"layers": 1, "widths": cgc_hidden, "input_width": cgc_input,
                    "private_experts_per_head": private_count, "global_shared_experts": shared_count,
                    "candidate_order": ["private", "global_shared"], "dropout": 0.0,
                    "softmax": {"axis": 1, "meaning": "experts", "release_axis": -1,
                                "release_shape": ["B", private_count + shared_count, 1]}},
            "towers": {"count": head_count, "widths": [*tower_hidden, 1], "dropout": 0.0},
            "objective": {"name": "observed-domain BCEWithLogits sum", "batch_denominator": "B",
                          "observed_labels_per_row": num_tasks, "positive_weight": 1.0,
                          "head_weight": 1.0},
            "optimizer": {"name": "PyTorch Adam", "eps": config["adam_eps"],
                          "epsilon_convention": "after second-moment bias correction (TF1 uses epsilon-hat)"},
            "pretraining_stages": 0,
            "refresh_stages": 0,
        }

    def encode(self, fields):
        x = torch.cat([
            fields[name].float().unsqueeze(-1) if name in self.dense else self.embeddings[name](fields[name])
            for name in self.predictors
        ], dim=1)
        # The source's input batch norm always uses its initial running statistics.
        return (x / self.input_norm_std) * self.input_scale + self.input_bias

    def scenario_features(self, x, domain):
        shared = self.shared_sei(x)
        values = torch.stack([block(x) for block in self.domain_sei], dim=1)
        current_mask = F.one_hot(domain, self.num_domains).unsqueeze(-1).bool()
        current = (values * current_mask).sum(dim=1)
        weights = self.san(self.scenario_embedding(domain)).softmax(dim=1).unsqueeze(-1)
        transfer = (values * weights.masked_fill(current_mask, 0.0)).sum(dim=1)
        return torch.cat((transfer, current, shared), dim=1)

    def all_logits(self, features):
        shared = [expert(features) for expert in self.cgc_shared]
        logits = []
        for private, gate, tower in zip(self.cgc_private, self.cgc_gates, self.towers):
            candidates = torch.stack([expert(features) for expert in private] + shared, dim=1)
            # The expert axis gives each candidate its own learned weight.
            weights = gate(features).relu().softmax(dim=1)
            logits.append(tower((candidates * weights.unsqueeze(-1)).sum(dim=1)))
        return torch.cat(logits, dim=1).reshape(-1, self.num_domains, self.num_tasks)

    def forward(self, batch):
        features = self.scenario_features(self.encode(batch.x), batch.domain)
        logits = self.all_logits(features)
        index = batch.domain[:, None, None].expand(-1, 1, self.num_tasks)
        return logits.gather(dim=1, index=index).squeeze(1)

    def training_loss(self, batch, output, *, epoch, batch_index):
        per_label = F.binary_cross_entropy_with_logits(output, batch.y, reduction="none")
        total = per_label.mean(dim=0).sum()
        domain_mask = F.one_hot(batch.domain, self.num_domains).to(per_label.dtype)
        per_cell = domain_mask.T @ per_label.detach() / len(batch.domain)
        return {
            "loss": total,
            "bce_sum": total,
            **{f"bce_d{d}_t{t}": per_cell[d, t]
               for d in range(self.num_domains) for t in range(self.num_tasks)},
        }

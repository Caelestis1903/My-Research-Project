"""Coupled Adam decay groups for Scheme 1."""

import torch
from torch import nn


def build_optimizer(model, optimizer_config):
    groups = {
        "embedding_full": [table.weight for table in model.embeddings],
        "pair_coefficients": [model.pair_coefficients],
        "dense_weights": [],
        "no_decay": [model.domain_code.weight, model.task_code.weight, model.field_code.weight],
        "condition_final": list(model.conditioner[-1].parameters()),
    }
    if model.age_index is not None:
        groups["embedding_full"].append(model.age_weight)
        groups["no_decay"].append(model.age_bias)
    for module in model.modules():
        if isinstance(module, nn.Linear) and module is not model.conditioner[-1]:
            groups["dense_weights"].append(module.weight)
            groups["no_decay"].append(module.bias)
        elif isinstance(module, nn.LayerNorm):
            groups["no_decay"].extend(module.parameters())

    weight_decay = optimizer_config["weight_decay"]
    params = [
        {
            "name": name,
            "params": group,
            "weight_decay": weight_decay if name in (
                "embedding_full", "pair_coefficients", "dense_weights"
            ) else 0.0,
        }
        for name, group in groups.items()
    ]
    return torch.optim.Adam(
        params, lr=optimizer_config["lr"], betas=tuple(optimizer_config["betas"]),
        eps=optimizer_config["eps"], decoupled_weight_decay=False,
    )


def post_optimizer_step(model, optimizer, step_context):
    pass

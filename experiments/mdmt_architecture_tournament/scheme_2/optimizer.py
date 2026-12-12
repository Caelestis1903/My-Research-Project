"""Coupled Adam groups and private-member clipping triggers."""

import torch
from torch import nn


def input_adapters(model):
    private = tuple(predictor.adapter for predictor in model.predictors)
    return private if model.wide else (model.shared, *private)


def build_optimizer(model, optimizer_config):
    adapters = input_adapters(model)
    embedding_full = [adapter.table.weight for adapter in adapters]
    age_weights = [adapter.age.weight for adapter in adapters if adapter.age is not None]
    embedding_full.extend(age_weights)
    age_weight_ids = {id(weight) for weight in age_weights}
    dense_weights = []
    no_decay = []
    for module in model.modules():
        if isinstance(module, nn.Linear):
            if id(module.weight) not in age_weight_ids:
                dense_weights.append(module.weight)
            no_decay.append(module.bias)
        elif isinstance(module, nn.LayerNorm):
            no_decay.extend(module.parameters())
    if model.router is not None:
        no_decay.extend((model.router.domain_code.weight, model.router.task_code.weight))

    groups = [
        {"name": name, "params": params,
         "weight_decay": optimizer_config["weight_decay"] if name != "no_decay" else 0.0}
        for name, params in (
            ("embedding_full", embedding_full),
            ("dense_weights", dense_weights),
            ("no_decay", no_decay),
        )
    ]
    return torch.optim.Adam(
        groups, lr=optimizer_config["lr"], betas=tuple(optimizer_config["betas"]),
        eps=optimizer_config["eps"], decoupled_weight_decay=False,
    )


def member_grad_norms(model, parameter_norms):
    zero = model.predictors[0].first.weight.new_zeros(())
    combined = []
    for predictor in model.predictors:
        norms = [parameter_norms[id(p)] for p in predictor.parameters() if id(p) in parameter_norms]
        combined.append(torch.linalg.vector_norm(torch.stack(norms)) if norms else zero)
    return torch.stack(combined).detach()


def post_optimizer_step(model, optimizer, step_context):
    pass

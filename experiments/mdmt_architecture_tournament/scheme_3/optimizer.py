"""Scheme 3 coupled Adam parameter groups and shared-gradient diagnostics."""

import torch
from torch import nn


def build_optimizer(model, optimizer_config):
    adapter = model.adapter
    embeddings = [adapter.table.weight]
    if adapter.age is not None:
        embeddings.append(adapter.age.weight)
    shared = [module.weight for module in model.trunk.modules() if isinstance(module, nn.Linear)]
    towers = [module.weight for module in model.towers.modules() if isinstance(module, nn.Linear)]
    no_decay = []
    for module in model.modules():
        if isinstance(module, nn.Linear) and module.bias is not None:
            no_decay.append(module.bias)
        elif isinstance(module, nn.LayerNorm):
            no_decay.extend(module.parameters())
    wd = optimizer_config["weight_decay"]
    groups = [
        {"name": name, "params": parameters, "weight_decay": decay}
        for name, parameters, decay in (
            ("embedding_full", embeddings, wd),
            ("shared_dense", shared, wd),
            ("ranking_towers", towers, wd),
            ("calibration_no_decay", model.calibrators.parameters(), 0.0),
            ("bias_norm_no_decay", no_decay, 0.0),
        )
    ]
    return torch.optim.Adam(
        groups, lr=optimizer_config["lr"], betas=tuple(optimizer_config["betas"]),
        eps=optimizer_config["eps"], decoupled_weight_decay=False,
    )


def shared_grad_norm(model, parameter_norms):
    norms = [parameter_norms[id(p)] for p in model.shared_parameters() if id(p) in parameter_norms]
    return (torch.linalg.vector_norm(torch.stack(norms)).detach() if norms
            else model.bridge_scales.new_zeros(()))


def post_optimizer_step(model, optimizer, step_context):
    pass

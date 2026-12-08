"""One native Adam step with an additional bias-corrected denominator term."""

import torch


@torch.no_grad()
def step_with_diagonal(optimizer, diagonal):
    """Apply a nonnegative gradient-squared diagonal keyed by shared parameter."""
    corrections = []
    for group in optimizer.param_groups:
        if any(group.get(flag, False) for flag in (
            "amsgrad", "maximize", "differentiable", "decoupled_weight_decay",
        )):
            raise ValueError("The shared denominator requires the registered coupled Adam")
        for param in group["params"]:
            if param.grad is None or param not in diagonal:
                continue
            variance = diagonal[param]
            if variance.shape != param.shape or not bool((variance.isfinite() & (variance >= 0)).all()):
                raise ValueError("Invalid shared variance diagonal")
            coordinates = variance.flatten().nonzero().flatten()
            if coordinates.numel():
                old = param.flatten()[coordinates]
                corrections.append((group, param, coordinates, old, variance.flatten()[coordinates]))

    optimizer.step()
    for group, param, coordinates, old, variance in corrections:
        state = optimizer.state[param]
        step = state["step"].item()
        beta1, beta2 = group["betas"]
        mhat = state["exp_avg"].flatten()[coordinates].double() / (1 - beta1 ** step)
        vhat = state["exp_avg_sq"].flatten()[coordinates].double() / (1 - beta2 ** step)
        denominator = (vhat + variance).sqrt().add_(group["eps"])
        param.view(-1)[coordinates] = (old.double() - group["lr"] * mhat / denominator).to(param.dtype)

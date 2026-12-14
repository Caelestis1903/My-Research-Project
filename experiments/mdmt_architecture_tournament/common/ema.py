"""Inference-only Fast EMA initialized from the online model."""

from copy import deepcopy

import torch


class FastEMA:
    def __init__(self, online, rho=0.999, average_buffers=()):
        self.model = deepcopy(online).requires_grad_(False).eval()
        self.rho = rho
        self.updates = 0
        self.parameters = list(zip(self.model.parameters(), online.parameters(), strict=True))
        buffers = dict(self.model.named_buffers())
        source_buffers = dict(online.named_buffers())
        if any(name not in buffers or not buffers[name].is_floating_point() for name in average_buffers):
            raise ValueError("EMA averaged buffers must be declared floating buffers")
        self.averaged = self.parameters + [(buffers[name], source_buffers[name]) for name in average_buffers]
        self.copied = [(target, source_buffers[name]) for name, target in buffers.items()
                       if name not in average_buffers]

    @torch.no_grad()
    def update(self):
        if self.averaged:
            ema, online = zip(*self.averaged)
            torch._foreach_mul_(ema, self.rho)
            torch._foreach_add_(ema, online, alpha=1 - self.rho)
        for target, source in self.copied:
            target.copy_(source)
        self.updates += 1

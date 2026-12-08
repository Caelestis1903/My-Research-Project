"""Validation readouts of the unchanged online trajectory."""
import copy
import math
import time
from contextlib import ExitStack

import numpy as np
import torch
from torch import nn

from experiments.kuairand_diagnosis_20261205 import train as baseline


class Shadow(baseline.Shadow):
    def __init__(self, model, rho):
        super().__init__(model, rho)
        self.updates = 0

    def update(self):
        super().update()
        self.updates += 1


def validation_metrics(bundle, predictions):
    values = baseline.metrics(bundle.val_y, predictions, bundle.val_x[:, -1])
    for domain in range(3):
        for task in range(2):
            cell = f"d{domain}t{task}"
            values[f"{cell}_n"] = values.pop(f"{cell}_count")
            values[f"{cell}_positives"] = values.pop(f"{cell}_positive")
    if any(value is None or not math.isfinite(value) for value in values.values()):
        raise FloatingPointError("Validation metrics require all six finite cells")
    return values


def forward_with_logits(model, x, hypergate):
    if hypergate:
        logits = model(x).float()
        return logits.sigmoid(), logits
    tower_logits = [None] * 6

    def capture(index):
        def hook(_layer, _args, output):
            tower_logits[index] = output.squeeze(1)
        return hook

    with ExitStack() as hooks:
        if len(model.tower) != 6:
            raise ValueError("Expected six M3 tower outputs")
        for index, tower in enumerate(model.tower):
            if not isinstance(tower[-1], nn.Linear):
                raise ValueError("M3 tower does not end in the frozen Linear layer")
            hooks.enter_context(tower[-1].register_forward_hook(capture(index)))
        probabilities = model(x.T)
    domains = x[:, -1:].long()
    logits = torch.stack(tower_logits, dim=1).gather(1, torch.cat((domains, domains + 3), dim=1))
    torch.testing.assert_close(logits.sigmoid(), probabilities, rtol=0, atol=torch.finfo(torch.float32).eps)
    return probabilities, logits


@torch.no_grad()
def average_parameters(scratch, fast, slow, online):
    for (name, target), (fast_name, recent), (slow_name, distant) in zip(
            scratch.named_parameters(), fast.named_parameters(), slow.named_parameters(), strict=True):
        if name != fast_name or name != slow_name:
            raise ValueError("Parameter names differ across the two EMA scales")
        target.copy_(.5 * recent + .5 * distant)
    for (name, target), (online_name, source) in zip(scratch.named_buffers(), online.named_buffers(), strict=True):
        if name != online_name:
            raise ValueError("Buffer names differ across online and MS-Param models")
        target.copy_(source)


class ValidationReadouts:
    def __init__(self, model, shadows, config, device, hypergate):
        self.hypergate = hypergate
        self.device = device
        self.batch_size = config["eval_batch_size"]
        self.alpha = config["alpha"]
        self.blends = {"ms_logit": self.alpha}
        if config["sensitivity"]:
            self.blends["ms_logit_07"] = .7
        self.models = {
            "online": model, "ema_fast": shadows["fast"].model, "slow": shadows["slow"].model,
            "ms_param": copy.deepcopy(model).requires_grad_(False),
        }
        self.names = ("online", "ema_fast", "ms_param", *self.blends)

    @torch.inference_mode()
    def evaluate(self, bundle):
        models = self.models
        predictions = {name: [] for name in self.names}
        timing = dict.fromkeys((*self.names, "slow"), 0.)
        modes = [(module, module.training) for model in models.values() for module in model.modules()]
        for model in models.values():
            model.eval()
        try:
            started = time.perf_counter()
            average_parameters(models["ms_param"], models["ema_fast"], models["slow"], models["online"])
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            timing["ms_param"] += time.perf_counter() - started
            for offset in range(0, len(bundle.val_y), self.batch_size):
                x = torch.as_tensor(bundle.val_x[offset:offset+self.batch_size].copy(), device=self.device)
                logits = {}
                for name, model in models.items():
                    started = time.perf_counter()
                    if name == "ms_param":
                        out = model(x).float().sigmoid() if self.hypergate else model(x.T)
                    else:
                        out, z = forward_with_logits(model, x, self.hypergate)
                        if name in ("ema_fast", "slow"):
                            logits[name] = z
                    if name != "slow":
                        predictions[name].append(out.cpu().numpy())
                    elif self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    timing[name] += time.perf_counter() - started
                fast, slow = logits["ema_fast"], logits["slow"]
                for name, fast_weight in self.blends.items():
                    started = time.perf_counter()
                    slow_weight = .5 if name == "ms_logit" else .3
                    predictions[name].append((fast_weight * fast + slow_weight * slow).sigmoid().cpu().numpy())
                    timing[name] += time.perf_counter() - started
        finally:
            for module, was_training in modes:
                module.training = was_training

        hashes = {name: baseline.state_digest(model.state_dict()) for name, model in models.items()}
        readings = {}
        for name in self.names:
            started = time.perf_counter()
            values = validation_metrics(bundle, np.concatenate(predictions[name]))
            timing[name] += time.perf_counter() - started
            model_hash = hashes.get(name)
            if model_hash is None:
                model_hash = baseline.digest(dict(fast=hashes["ema_fast"], slow=hashes["slow"],
                                                  alpha=self.blends[name]))
            readings[name] = dict(**values, model_hash=model_hash, readout_seconds=timing[name])
        return readings, {"slow_forward_seconds": timing["slow"], "slow_model_hash": hashes["slow"]}

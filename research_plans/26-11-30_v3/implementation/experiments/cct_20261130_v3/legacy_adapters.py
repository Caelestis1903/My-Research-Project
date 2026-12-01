"""Preserve original PAIR/A21 identities and isolate the strict-pair adaptation."""
import copy

import torch

from experiments.conditional_history_shared_update_20261122.history_controls import history_config, make_history_optimizer
from experiments.conditional_information_momentum_20261102_v3 import objectives as legacy_objectives
from experiments.conditional_information_momentum_20261102_v3 import protocol as legacy
from experiments.conditional_information_momentum_20261102_v3.optimizers import shared_name


class LegacyPAIRAdapter:
    method = "C04"

    def __init__(self, dataset, features=None):
        self.config = legacy.config("P00", dataset, .05)
        self.features = features

    def make_optimizer(self, model):
        return legacy.make_optimizer(model, self.config)

    def state_dict(self):
        return dict(method=self.method, config=self.config.copy())

    def load_state_dict(self, state):
        if state != self.state_dict():
            raise ValueError("Legacy adapter identity mismatch")

    def step(self, model, optimizer, ema, x, y, row_ids, config, context):
        legacy_context = dict(context, study="EMA02V2")
        result = legacy_objectives.train_step(model, optimizer, ema, x, y, row_ids,
                                              self.config, legacy_context, diagnostic=False)
        channel = "OPTIMIZER_HISTORY" if self.method == "C03" else "LEGACY_PAIR"
        result["diagnostics"].update(context=legacy_context, method=self.method, mechanism_channel=channel)
        return result


class LegacyA21Adapter(LegacyPAIRAdapter):
    method = "C03"

    def __init__(self, dataset, features=None):
        self.config = history_config("A21", dataset, .05)
        self.features = features

    def make_optimizer(self, model):
        return make_history_optimizer(model, self.config)


class CollapsedMatchedOptimizer:
    """A21 dense update with one strict current PAIR supervision per step."""
    def __init__(self, model, config):
        self.alpha, self.wd, self.lr = (config[k] for k in ("alpha_pair", "weight_decay", "lr"))
        self.named = list(model.named_parameters())
        self.shared = [(n, p) for n, p in self.named if shared_name(n)]
        self.adam = torch.optim.Adam([p for n, p in self.named if not shared_name(n)], lr=self.lr,
                                    weight_decay=self.wd, betas=(.9, .999), eps=1e-8,
                                    foreach=False, fused=False, amsgrad=False)
        self.moments = {}
        self.pair_clock = 0

    def zero_grad(self, set_to_none=True):
        for _, p in self.named:
            p.grad = None if set_to_none else torch.zeros_like(p)

    @torch.no_grad()
    def step(self, raw_pair_grad=None, has_pairs=False):
        if has_pairs:
            if raw_pair_grad is None or len(raw_pair_grad) != len(self.shared):
                raise ValueError("Matched A21 requires the joint strict PAIR gradient")
            self.pair_clock += 1
        for index, (name, p) in enumerate(self.shared):
            if p.grad is None:
                raise RuntimeError(f"Missing S_dense gradient for {name}")
            if name not in self.moments:
                self.moments[name] = dict(step=0, m=torch.zeros_like(p), v=torch.zeros_like(p),
                                          h=torch.zeros_like(p))
            state = self.moments[name]
            mixed = p.grad.add(p, alpha=self.wd)
            real = mixed
            if has_pairs:
                r = raw_pair_grad[index]
                real = mixed - self.alpha * r
                state["h"].mul_(.99).add_(r, alpha=.01)
            state["step"] += 1
            step = state["step"]
            state["m"].mul_(.9).add_(real, alpha=.1)
            state["v"].mul_(.999).addcmul_(mixed, mixed, value=.001)
            numerator = state["m"] / (1 - .9 ** step)
            if has_pairs:
                numerator.add_(state["h"], alpha=self.alpha / (1 - .99 ** self.pair_clock))
            denom = (state["v"] / (1 - .999 ** step)).sqrt().add_(1e-8)
            p.addcdiv_(numerator, denom, value=-self.lr)
        self.adam.step()

    def state_dict(self):
        return dict(alpha=self.alpha, wd=self.wd, lr=self.lr, pair_clock=self.pair_clock,
                    moments=copy.deepcopy(self.moments), adam=self.adam.state_dict())

    def load_state_dict(self, state):
        if (state["alpha"], state["wd"], state["lr"]) != (self.alpha, self.wd, self.lr):
            raise ValueError("Matched A21 optimizer identity mismatch")
        self.adam.load_state_dict(copy.deepcopy(state["adam"]))
        self.pair_clock = state["pair_clock"]
        devices = {n: p.device for n, p in self.shared}
        self.moments = {n: {k: v.detach().to(devices[n]).clone() if torch.is_tensor(v) else v
                           for k, v in moments.items()} for n, moments in state["moments"].items()}

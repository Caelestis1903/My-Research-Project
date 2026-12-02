"""Pinned AutoIFS network, archived bias corrections and RAM phase transition."""

import torch
from torch import nn
from torch.nn import functional as F

from .common import BaselineModel, EpochDriver, adam, cpu_tensor_state
from .sources import load_autoifs_class


class MixedFieldEmbedding(nn.Module):
    """EXP068 offset tables and a continuous scalar multiplier per dense field."""

    def __init__(self, fields, dim):
        super().__init__()
        self.fields = fields
        self.embedding = nn.Parameter(torch.empty(fields.category_rows, dim))
        nn.init.xavier_uniform_(self.embedding)
        self.dense_vector = nn.Parameter(torch.empty(len(fields.dense_indices), dim))
        if fields.dense_indices:
            nn.init.xavier_uniform_(self.dense_vector)

    def forward(self, x):
        columns = []
        dense_i = 0
        for i, name in enumerate(self.fields.columns):
            if name in self.fields.dense:
                columns.append(x[:, i:i + 1] * self.dense_vector[dense_i])
                dense_i += 1
            else:
                ids = x[:, i].long() + self.fields.offsets[name]
                columns.append(F.embedding(ids, self.embedding))
        return torch.stack(columns, dim=1)


class AutoIFSAdapter(BaselineModel):
    def __init__(self, fields, config):
        super().__init__(fields, config)
        cfg = config["model"]
        opt = {"latent_dim": cfg["latent_dim"], "lora_r": cfg["lora_r"],
               "mlp_dims": cfg["mlp_dims"], "mlp_dropout": cfg["mlp_dropout"],
               "use_bn": cfg["use_bn"], "task_num": 2, "domain_list": [0, 1, 2],
               "feat_num": fields.coordinate_count, "field_num": len(fields.columns)}
        feature_embedding = MixedFieldEmbedding(fields, opt["latent_dim"])
        self.network = load_autoifs_class()(opt)
        self.network.embedding = feature_embedding
        self.network.gate_embedding = MixedFieldEmbedding(fields, opt["latent_dim"])
        self.network.gate_embedding.load_state_dict(feature_embedding.state_dict())
        self._patch_output_bias_shapes()

        # Tensor-only snapshots carry the hard ticket and temperature into inference.
        self.register_buffer("_ticket", torch.tensor(False))
        self.register_buffer("_search_epoch_index", torch.tensor(0))
        self._apply_phase()
        self.register_load_state_dict_post_hook(self._apply_phase)

    def _patch_output_bias_shapes(self):
        net = self.network
        net.D_bias = nn.ParameterList([
            nn.Parameter(torch.zeros(kernel.shape[1])) for kernel in net.D_kernels
        ])
        net.T_bias = nn.ParameterList([
            nn.Parameter(torch.zeros(kernel.shape[1])) for kernel in net.T_kernels
        ])
        net.D_lora_bias = nn.ParameterList([
            nn.Parameter(torch.zeros(net.domain_num, kernel.shape[1])) for kernel in net.D_kernels
        ])
        net.T_lora_bias = nn.ParameterList([
            nn.Parameter(torch.zeros(net.task_num, kernel.shape[1])) for kernel in net.T_kernels
        ])

    def _apply_phase(self, *_):
        self.network.ticket = bool(self._ticket.item())
        cfg = self.config
        start, end = cfg["temperature_start"], cfg["temperature_end"]
        j = self._search_epoch_index.item()
        self.network.temp = start * (end / start) ** (j / (cfg["search_epochs"] - 1))
        self.network.gate_embedding.requires_grad_(False)
        for name in ("gate_hypernet", "gate_head0", "gate_head1"):
            getattr(self.network, name).requires_grad_(not self.network.ticket)

    def set_phase(self, *, ticket, search_epoch_index):
        self._ticket.fill_(ticket)
        self._search_epoch_index.fill_(search_epoch_index)
        self._apply_phase()

    def forward_with_logits(self, x, labels=None):
        self.fields.check_rows(x)
        result = self.network(x, self.fields.domain(x).unsqueeze(1))
        logits = torch.cat([result[t] for t in range(2)], dim=1)
        selector_logits = self.network.weights
        self.network.weights = [raw.detach() for raw in selector_logits]
        if labels is None or self.network.ticket:
            return logits, {}
        penalties = self.config["model"]["gate_penalties"]
        gate_penalty = sum(weight * torch.sigmoid(self.network.temp * raw).mean()
                           for weight, raw in zip(penalties, selector_logits, strict=True))
        return logits, {"gate_penalty": gate_penalty}

    def make_optimizer_driver(self):
        return AutoIFSDriver(self)


class AutoIFSDriver(EpochDriver):
    """Ten search epochs, epoch-nine rewind, selector transfer and fresh reuse Adam."""

    def __init__(self, model):
        self.model = model
        self.phase = "reuse" if model.network.ticket else "search"
        self.epoch = 1
        self.rewind = None
        self.selector = None
        self.optimizers = self._optimizers()

    def _optimizers(self):
        cfg = self.model.config
        groups = {"base": [], "gate": []}
        for name, parameter in self.model.network.named_parameters():
            if parameter.requires_grad:
                groups["gate" if "gate" in name else "base"].append(parameter)
        if self.phase == "search":
            return {
                "base": adam(groups["base"], cfg, cfg["search_lr"], cfg["search_weight_decay"]),
                "gate": adam(groups["gate"], cfg, cfg["search_lr"] * cfg["gate_lr_ratio"],
                             cfg["gate_weight_decay"]),
            }
        return {"base": adam(groups["base"], cfg, cfg["reuse_lr"], cfg["reuse_weight_decay"])}

    def begin_epoch(self):
        super().begin_epoch()
        if self.phase == "search":
            cfg = self.model.config
            j = self.epoch - 1
            if j == cfg["rewind_epoch_index"]:
                self.rewind = cpu_tensor_state(self.model)
            self.model.set_phase(ticket=False, search_epoch_index=j)

    def finish_epoch(self):
        cfg = self.model.config
        if self.phase == "search" and self.epoch == cfg["search_epochs"]:
            self._start_reuse()
        else:
            super().finish_epoch()

    def _start_reuse(self):
        if self.rewind is None:
            raise ValueError("AutoIFS reuse requires the state entering search epoch 10")
        model = self.model
        net = model.network
        names = ("gate_hypernet", "gate_head0", "gate_head1")
        self.selector = {name: cpu_tensor_state(getattr(net, name)) for name in names}
        self.selector["gate_embedding"] = cpu_tensor_state(net.embedding)
        model.load_state_dict(self.rewind)
        for name, tensors in self.selector.items():
            getattr(net, name).load_state_dict(tensors)
        model.set_phase(ticket=True, search_epoch_index=model.config["search_epochs"] - 1)
        model.zero_grad(set_to_none=True)
        self.phase, self.epoch = "reuse", 1
        self.optimizers = self._optimizers()

    def state_dict(self):
        return {**super().state_dict(), "rewind": self.rewind, "selector": self.selector}

    def load_state_dict(self, state):
        expected_phase = "reuse" if self.model.network.ticket else "search"
        if state["phase"] != expected_phase:
            raise ValueError("AutoIFS model state and optimizer phase disagree")
        self.phase = expected_phase
        self.optimizers = self._optimizers()
        super().load_state_dict(state)
        self.rewind, self.selector = state["rewind"], state["selector"]

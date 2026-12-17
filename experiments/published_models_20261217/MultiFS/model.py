"""Hierarchical feature-value selection with a shared-embedding DeepFM."""

from itertools import accumulate, combinations
from math import exp

import torch
from torch import nn
from torch.nn import functional as F

from ...mdmt_history_information_20261103.protocol import cpu_copy, state_digest

DOMAINS = 3
DOMAIN_PAIRS = tuple(combinations(range(DOMAINS), 2))
DOMAIN_NAMES = tuple(f"d{domain}" for domain in range(DOMAINS))


class _ClippedSign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value.sign()

    @staticmethod
    def backward(ctx, gradient):
        return gradient.clamp(-1, 1)


def _mlp(input_width, hidden_widths):
    layers = []
    for width in hidden_widths:
        layers.extend((nn.Linear(input_width, width), nn.ReLU()))
        input_width = width
    layers.append(nn.Linear(input_width, 1))
    return nn.Sequential(*layers)


def _fm(fields):
    squared_sum = fields.sum(dim=1).square()
    sum_of_squares = fields.square().sum(dim=1)
    return 0.5 * (squared_sum - sum_of_squares).sum(dim=1, keepdim=True)


class MultiFS(nn.Module):
    def __init__(self, schema, config):
        super().__init__()
        self.config = config
        self.columns = tuple(schema["columns"])
        self.domain_column = schema["domain_column"]
        dense_columns = tuple(schema["dense_columns"])
        if dense_columns not in ((), ("age",)) or self.domain_column not in self.columns:
            raise ValueError("MultiFS requires the audited EXP088 feature schema")
        self.age_index = self.columns.index("age") if dense_columns else None
        vocab_sizes = schema["vocab_sizes"]
        sizes = [1 if name in dense_columns else vocab_sizes[name] for name in self.columns]
        if sizes[self.columns.index(self.domain_column)] != DOMAINS:
            raise ValueError("MultiFS requires one input slot for each of the three domain IDs")
        offsets = tuple(accumulate(sizes, initial=0))
        self.register_buffer("offsets", torch.tensor(offsets[:-1]), persistent=False)

        if config["mlp_bn"] or config["mlp_dropout"] != 0:
            raise ValueError("MultiFS uses DeepFM with no batch normalization or dropout")
        self.embedding = nn.Embedding(offsets[-1], config["embedding_dim"])
        nn.init.xavier_uniform_(self.embedding.weight)
        width = len(self.columns) * config["embedding_dim"]
        self.heads = nn.ModuleList(_mlp(width, config["mlp_dims"]) for _ in range(DOMAINS))

        init = config["mask_weight_init"]
        self.mask_scale = config["mask_scaling"] * (1 + exp(-init))
        self.shared_gate = nn.Parameter(torch.full((offsets[-1],), init))
        self.private_gates = nn.ParameterList(
            nn.Parameter(torch.full_like(self.shared_gate, init)) for _ in range(DOMAINS)
        )
        self.threshold = nn.Parameter(torch.tensor(config["init_thre"]))
        self.register_buffer("hard_shared_mask", torch.zeros_like(self.shared_gate))
        self.register_buffer("hard_domain_masks", torch.zeros(DOMAINS, offsets[-1]))
        self.register_buffer("ticket", torch.tensor(False))
        self._ticket_active = False
        self.register_load_state_dict_post_hook(self._restore_ticket)

        self.search_epochs = config["search_epochs"]
        self.rewind_epoch = config["rewind_epoch"]
        if not 1 <= self.rewind_epoch < self.search_epochs:
            raise ValueError("MultiFS must rewind to an earlier completed search epoch")
        self.temperature = 1.0
        self._search_epoch = 0
        self._search_steps = 0
        self._rewind_step = 0
        self._rewind = None

    def _restore_ticket(self, module, incompatible_keys):
        self._ticket_active = self.ticket.item()

    def _field_indices(self, batch):
        ids = []
        for index, name in enumerate(self.columns):
            if index == self.age_index:
                ids.append(torch.zeros_like(batch.domain))
            elif name == self.domain_column:
                ids.append(batch.domain)
            else:
                ids.append(batch.x[name])
        return torch.stack(ids, dim=1) + self.offsets

    def _masks(self, indices):
        if self._ticket_active:
            return self.hard_shared_mask[indices], self.hard_domain_masks[:, indices]

        shared = self.mask_scale * (self.temperature * self.shared_gate[indices]).sigmoid()
        private = self.mask_scale * (
            self.temperature * torch.stack([gate[indices] for gate in self.private_gates])
        ).sigmoid()
        # The sign backward clips each field occurrence before lookup gradients are summed.
        choose_shared = _ClippedSign.apply(F.relu(shared - self.threshold))
        return shared, choose_shared * shared + (1 - choose_shared) * private

    def forward(self, batch):
        indices = self._field_indices(batch)
        fields = self.embedding(indices)
        if self.age_index is not None:
            values = fields.new_ones(indices.shape)
            values[:, self.age_index] = batch.x["age"]
            fields = fields * values.unsqueeze(-1)

        shared_mask, domain_masks = self._masks(indices)
        domain_logits = []
        for head, mask in zip(self.heads, domain_masks, strict=True):
            view = fields * mask.unsqueeze(-1)
            domain_logits.append(head(view.flatten(1)) + _fm(view))
        output = {"logits": torch.cat(domain_logits, dim=1).gather(1, batch.domain[:, None])}
        if self.training:
            shared_view = fields * shared_mask.unsqueeze(-1)
            shared_fm = _fm(shared_view)
            output["shared_logits"] = torch.cat(
                [head(shared_view.flatten(1)) + shared_fm for head in self.heads], dim=1
            )
        return output

    def training_loss(self, batch, output, *, epoch, batch_index):
        domain_bce = F.binary_cross_entropy_with_logits(output["logits"], batch.y)
        shared_logits = output["shared_logits"]
        shared_bce = F.binary_cross_entropy_with_logits(shared_logits, batch.y.expand_as(shared_logits))
        loss = domain_bce + self.config["lambda1"] * shared_bce
        components = {"loss": loss, "domain_bce": domain_bce, "shared_bce": shared_bce}
        if self._ticket_active:
            return components

        private_prob = (self.temperature * torch.stack(tuple(self.private_gates))).sigmoid()
        shared_prob = (self.temperature * self.shared_gate).sigmoid()
        shares = F.one_hot(batch.domain, num_classes=DOMAINS).to(private_prob.dtype).mean(dim=0)
        sparse_penalty = (
            self.config["lambda2_s"] * shared_prob.sum()
            + self.config["lambda2"] * (shares * private_prob.sum(dim=1)).sum()
        )
        overlap_penalty = self.config["lambda3"] * sum(
            (shares[i] + shares[j]) * (private_prob[i] * private_prob[j]).sum()
            for i, j in DOMAIN_PAIRS
        )
        self._search_steps += 1
        return dict(components, loss=loss + sparse_penalty + overlap_penalty,
                    sparse_penalty=sparse_penalty, overlap_penalty=overlap_penalty)

    def _backbone_parameters(self):
        return (*self.embedding.parameters(), *self.heads.parameters())

    def make_optimizer(self, *, stage, lr):
        groups = [{"params": self._backbone_parameters(),
                   "weight_decay": self.config["adam_weight_decay"]}]
        if stage == "search":
            groups.extend((
                {"params": [self.shared_gate, *self.private_gates], "weight_decay": 0},
                {"params": [self.threshold], "lr": 0.01 * lr, "weight_decay": 0},
            ))
        elif stage != "final":
            raise ValueError(f"Unknown MultiFS optimizer stage {stage!r}")
        return torch.optim.Adam(groups, lr=lr, betas=tuple(self.config["adam_betas"]),
                                eps=self.config["adam_eps"])

    def begin_search_epoch(self, epoch):
        if self._ticket_active or epoch != self._search_epoch + 1 or epoch > self.search_epochs:
            raise ValueError("MultiFS search epochs must run in order before hardening")
        if epoch == self.rewind_epoch + 1:
            self._rewind = cpu_copy(self._backbone_parameters())
            self._rewind_step = self._search_steps
        self._search_epoch = epoch
        self.temperature = self.config["final_temp"] ** ((epoch - 1) / (self.search_epochs - 1))

    def search_diagnostics(self):
        return {"temperature": self.temperature, "threshold": self.threshold.item()}

    @torch.no_grad()
    def finish_search(self):
        if self._search_epoch != self.search_epochs or self._rewind is None:
            raise RuntimeError("MultiFS hardening requires a completed search and a rewind snapshot")

        shared_bits = self.shared_gate > 0
        private_bits = torch.stack([gate > 0 for gate in self.private_gates])
        self.hard_shared_mask.copy_(self.mask_scale * shared_bits)
        choose_shared = self.hard_shared_mask > self.threshold
        domain_bits = torch.where(choose_shared, shared_bits, private_bits)
        self.hard_domain_masks.copy_(self.mask_scale * domain_bits)
        self.ticket.fill_(True)
        self._ticket_active = True

        for parameter, rewind in zip(self._backbone_parameters(), self._rewind, strict=True):
            parameter.copy_(rewind)
        self._rewind = None
        self.zero_grad(set_to_none=True)

        private_only = ~choose_shared & private_bits
        union_difference = domain_bits != (shared_bits | private_bits)
        return {
            "threshold": self.threshold.item(),
            "total_slots": self.shared_gate.numel(),
            "shared_retained": int(shared_bits.sum()),
            "private_positive": dict(zip(DOMAIN_NAMES, private_bits.sum(dim=1).tolist())),
            "domain_retained": dict(zip(DOMAIN_NAMES, domain_bits.sum(dim=1).tolist())),
            "private_only_retained": dict(zip(DOMAIN_NAMES, private_only.sum(dim=1).tolist())),
            "private_overlap": {
                f"d{i}_d{j}": int((private_only[i] & private_only[j]).sum()) for i, j in DOMAIN_PAIRS
            },
            "union_difference": dict(zip(DOMAIN_NAMES, union_difference.sum(dim=1).tolist())),
            "rewind_step": self._rewind_step,
            "search_steps": self._search_steps,
            "hard_ticket_sha256": state_digest({"hard_shared_mask": self.hard_shared_mask,
                                                 "hard_domain_masks": self.hard_domain_masks,
                                                 "ticket": self.ticket}),
        }

    @torch.no_grad()
    def final_batch_coverage(self, batch):
        masks = self.hard_domain_masks[batch.domain[:, None], self._field_indices(batch)]
        masked_fields = torch.zeros(DOMAINS, dtype=torch.int64, device=batch.domain.device)
        total_fields = torch.zeros_like(masked_fields)
        masked_fields.scatter_add_(0, batch.domain, masks.eq(0).sum(dim=1))
        total_fields.scatter_add_(0, batch.domain, torch.full_like(batch.domain, len(self.columns)))
        return {"masked_fields": masked_fields, "total_fields": total_fields}

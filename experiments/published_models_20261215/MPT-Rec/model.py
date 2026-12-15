import math
import time

import torch
from torch import nn
from torch.nn import functional as F


ROUTING = "mtl"


class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, coefficient):
        ctx.coefficient = coefficient
        return features.view_as(features)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.coefficient * gradient, None


def _mlp(input_width, hidden_widths, *, logit=False):
    layers = []
    for width in hidden_widths:
        layers.extend((nn.Linear(input_width, width), nn.ReLU()))
        input_width = width
    if logit:
        layers.append(nn.Linear(input_width, 1))
    return nn.Sequential(*layers)


class MPTRec(nn.Module):
    def __init__(self, feature_specs, num_tasks, config, train_rows):
        super().__init__()
        self.config = config
        domain_column = feature_specs["domain_column"]
        self.dense_fields = [name for name in feature_specs["dense_columns"] if name != domain_column]
        self.embeddings = nn.ModuleDict({
            name: nn.Embedding(feature_specs["vocab_sizes"][name], config["embedding_dim"])
            for name in feature_specs["sparse_columns"] if name != domain_column
        })
        input_width = len(self.dense_fields) + len(self.embeddings) * config["embedding_dim"]
        expert_widths = config["expert_widths"]
        expert_output = expert_widths[-1]
        self.shared_expert = _mlp(input_width, expert_widths)
        self.task_embeddings = nn.Embedding(num_tasks, expert_output)
        self.classifier = nn.Linear(expert_output, num_tasks)
        nn.init.xavier_uniform_(self.classifier.weight)
        self.specific_experts = nn.ModuleList()
        self.gates = nn.ModuleList()
        self.towers = nn.ModuleList()
        for _ in range(num_tasks):
            self.specific_experts.append(_mlp(input_width, expert_widths))
            self.gates.append(nn.Linear(input_width, 2, bias=False))
            self.towers.append(_mlp(expert_output, config["tower_widths"], logit=True))

        sorted_rows, row_order = train_rows.sort()
        if sorted_rows.numel() == 0 or (sorted_rows[1:] == sorted_rows[:-1]).any():
            raise ValueError("MPT-Rec requires unique training row IDs per domain")
        generator = torch.Generator().manual_seed(config["route_seed"] ^ 0x4D505452)
        initial = torch.randint(num_tasks, (train_rows.numel(),), generator=generator)
        self.register_buffer("training_rows", sorted_rows, persistent=False)
        self.register_buffer("latent_assignments", initial[row_order])

    def forward(self, batch):
        fields = [batch.x[name].float().unsqueeze(1) for name in self.dense_fields]
        fields.extend(table(batch.x[name]) for name, table in self.embeddings.items())
        encoded = torch.cat(fields, dim=1)
        shared = self.shared_expert(encoded)
        fused_logits = []
        shared_logits = []
        for task, (expert, gate, tower) in enumerate(zip(self.specific_experts, self.gates, self.towers)):
            specific = expert(encoded) * self.task_embeddings.weight[task]
            weights = gate(encoded).softmax(dim=1)
            fused = weights[:, :1] * specific + weights[:, 1:] * shared
            fused_logits.append(tower(fused))
            if self.training:
                shared_logits.append(tower(shared))

        output = {"logits": torch.cat(fused_logits, dim=1)}
        if self.training:
            output.update(shared_logits=torch.cat(shared_logits, dim=1), shared=shared)
        return output

    def training_loss(self, batch, output, *, epoch, batch_index):
        config = self.config
        batch_size = config["batch_size"]
        progress = (batch_index + (epoch - 1) * batch_size) / (config["max_epochs"] * batch_size)
        coefficient = 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0
        log_probs = self.classifier(GradientReversal.apply(output["shared"], coefficient)).log_softmax(1)
        slots = torch.searchsorted(self.training_rows, batch.rows)
        classifier_nll = F.nll_loss(log_probs, self.latent_assignments[slots])
        fused_bce = F.binary_cross_entropy_with_logits(output["logits"], batch.y, reduction="none").mean(0)
        shared_bce = F.binary_cross_entropy_with_logits(output["shared_logits"], batch.y, reduction="none").mean(0)

        embedding_norm = sum(table.weight.square().sum() for table in self.embeddings.values())
        linear_norm = sum(layer.weight.square().sum()
                          for mlp in (self.shared_expert, *self.specific_experts, *self.towers)
                          for layer in mlp if isinstance(layer, nn.Linear))
        regularizer = 0.5 * (config["embedding_l2"] * embedding_norm + config["linear_l2"] * linear_norm)
        loss = (fused_bce.sum() + config["shared_bce_weight"] * shared_bce.sum()
                + config["classifier_weight"] * classifier_nll + regularizer)
        return {
            "loss": loss,
            "fused_bce_task0": fused_bce[0],
            "fused_bce_task1": fused_bce[1],
            "shared_bce_task0": shared_bce[0],
            "shared_bce_task1": shared_bce[1],
            "classifier_nll": classifier_nll,
            "regularizer": regularizer,
            "grl_coefficient": loss.new_tensor(coefficient),
        }

    @torch.no_grad()
    def after_train_epoch(self, train_batches, *, epoch):
        stats = {}
        if epoch % self.config["reassignment_interval"] == 0:
            if self.latent_assignments.is_cuda:
                torch.cuda.synchronize(self.latent_assignments.device)
            start = time.perf_counter()
            was_training = self.training
            self.eval()
            rows, assignments = [], []
            for batch in train_batches:
                logits = self(batch)["logits"]
                bce = F.binary_cross_entropy_with_logits(logits, batch.y, reduction="none")
                rows.append(batch.rows)
                assignments.append(bce.argmin(dim=1))
            self.train(was_training)
            if not rows:
                raise ValueError("MPT-Rec reassignment received no training rows")
            sorted_rows, order = torch.cat(rows).sort()
            if not torch.equal(sorted_rows, self.training_rows):
                raise ValueError("MPT-Rec reassignment must cover every training row exactly once")
            updated = torch.cat(assignments)[order]
            stats["latent_changed"] = (self.latent_assignments != updated).sum().item()
            self.latent_assignments.copy_(updated)
            stats["reassignment_examples"] = updated.numel()
            stats["reassignment_seconds"] = time.perf_counter() - start
        stats["latent_task_counts"] = self.latent_assignments.bincount(minlength=2).tolist()
        return stats


def build_model(feature_specs, *, num_domains, num_tasks, config, train_data):
    if (num_domains, num_tasks) != (1, 2):
        raise ValueError("MPT-Rec expects one domain and two tasks per member")
    return MPTRec(feature_specs, num_tasks, config, train_data.rows)

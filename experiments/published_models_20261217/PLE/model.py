import torch
from torch import nn
from torch.nn import functional as F

from ..layers import FieldEncoder, linear, mix_experts, relu_mlp


class ExtractionLayer(nn.Module):
    def __init__(self, input_dim, width, num_experts, *, propagate_shared):
        super().__init__()
        self.experts = nn.ModuleList(
            nn.ModuleList(relu_mlp(input_dim, [width]) for _ in range(num_experts))
            for _ in range(3)
        )
        self.task_gates = nn.ModuleList(
            linear(input_dim, 2 * num_experts, bias=False) for _ in range(2)
        )
        self.shared_gate = (
            linear(input_dim, 3 * num_experts, bias=False) if propagate_shared else None
        )

    def forward(self, streams):
        experts = [
            torch.stack([expert(stream) for expert in group], dim=1)
            for group, stream in zip(self.experts, streams)
        ]
        shared_experts = experts[2]
        outputs = [
            mix_experts(torch.cat((experts[task], shared_experts), dim=1), gate(streams[task]))
            for task, gate in enumerate(self.task_gates)
        ]
        if self.shared_gate is not None:
            outputs.append(mix_experts(torch.cat(experts, dim=1), self.shared_gate(streams[2])))
        return outputs


class PLE(nn.Module):
    def __init__(self, schema, config):
        super().__init__()
        self.encoder = FieldEncoder(schema, config["embedding_dim"])
        first_width, final_width = config["expert_hidden"]
        experts_per_group = config["experts_per_group"]
        self.first_layer = ExtractionLayer(
            self.encoder.output_dim, first_width, experts_per_group, propagate_shared=True,
        )
        self.final_layer = ExtractionLayer(
            first_width, final_width, experts_per_group, propagate_shared=False,
        )
        self.towers = nn.ModuleList(
            relu_mlp(final_width, config["tower_hidden"], 1) for _ in range(2)
        )
        self.task_loss_weights = tuple(config["task_loss_weights"])
        self.task_loss_decay = tuple(config["task_loss_decay"])

    def forward(self, batch):
        inputs = self.encoder(batch.x)
        streams = self.first_layer((inputs, inputs, inputs))
        outputs = self.final_layer(streams)
        return torch.cat([tower(value) for tower, value in zip(self.towers, outputs)], dim=1)

    def training_loss(self, batch, output, *, epoch, batch_index):
        task_bce = F.binary_cross_entropy_with_logits(
            output, batch.y.float(), reduction="none",
        ).mean(dim=0)
        weights = output.new_tensor([
            initial * decay ** (epoch - 1)
            for initial, decay in zip(self.task_loss_weights, self.task_loss_decay)
        ])
        return {
            "loss": (task_bce * weights).sum(),
            "task0_bce": task_bce[0],
            "task1_bce": task_bce[1],
            "task0_weight": weights[0],
            "task1_weight": weights[1],
        }

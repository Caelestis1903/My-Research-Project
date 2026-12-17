import torch
from torch import nn

from ..layers import FieldEncoder, linear, mix_experts, relu_mlp


class MMoE(nn.Module):
    def __init__(self, schema, config):
        super().__init__()
        self.encoder = FieldEncoder(schema, config["embedding_dim"])
        expert_width = config["expert_hidden"]
        num_experts = config["num_experts"]
        self.experts = nn.ModuleList(
            relu_mlp(self.encoder.output_dim, [expert_width]) for _ in range(num_experts)
        )
        self.gates = nn.ModuleList(
            linear(self.encoder.output_dim, num_experts, bias=False) for _ in range(2)
        )
        self.towers = nn.ModuleList(
            relu_mlp(expert_width, config["tower_hidden"], 1) for _ in range(2)
        )

    def forward(self, batch):
        inputs = self.encoder(batch.x)
        experts = torch.stack([expert(inputs) for expert in self.experts], dim=1)
        return torch.cat([
            tower(mix_experts(experts, gate(inputs)))
            for gate, tower in zip(self.gates, self.towers)
        ], dim=1)

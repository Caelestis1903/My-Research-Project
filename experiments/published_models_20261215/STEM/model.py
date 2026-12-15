"""STEM-Net adapted from LiangcaiSu/STEM and the October STEM task adapter."""
import torch
from torch import nn
from torch.nn import functional as F


def mlp(input_dim, hidden, output_dim=None):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(input_dim, width), nn.ReLU()))
        input_dim = width
    if output_dim is not None:
        layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


class STEMLayer(nn.Module):
    def __init__(self, width, expert_hidden, gate_hidden):
        super().__init__()
        self.specific_experts = nn.ModuleList(
            mlp(width, expert_hidden) for _ in range(2)
        )
        self.shared_expert = mlp(width, expert_hidden)
        self.gates = nn.ModuleList(mlp(width, gate_hidden, 3) for _ in range(3))

    def forward(self, inputs):
        specific = [expert(value) for expert, value in zip(self.specific_experts, inputs)]
        shared = self.shared_expert(inputs[-1])
        outputs = []
        for target, gate in enumerate(self.gates):
            if target < 2:
                candidates = [value if source == target else value.detach()
                              for source, value in enumerate(specific)]
                gate_input = inputs[target] + inputs[-1]
            else:
                candidates = specific
                gate_input = inputs[-1]
            values = torch.stack([*candidates, shared], dim=1)
            coefficients = gate(gate_input).softmax(dim=1)
            outputs.append((values * coefficients.unsqueeze(-1)).sum(dim=1))
        return outputs


class STEM(nn.Module):
    def __init__(self, schema, config):
        super().__init__()
        self.columns = tuple(schema["columns"])
        self.dense = frozenset(schema["dense_columns"])
        self.embedding_dim = config["embedding_dim"]
        self.embedding_l2 = config["embedding_l2"]
        embedding_width = 3 * self.embedding_dim
        self.fields = nn.ModuleList()
        for column in self.columns:
            if column in self.dense:
                field = nn.Linear(1, embedding_width, bias=False)
            else:
                field = nn.Embedding(schema["vocab_sizes"][column], embedding_width)
                nn.init.normal_(field.weight, std=1e-4)
            self.fields.append(field)
        self.stem = STEMLayer(len(self.columns) * self.embedding_dim,
                              config["expert_hidden"], config["gate_hidden"])
        self.towers = nn.ModuleList(
            mlp(config["expert_hidden"][-1], config["tower_hidden"], 1) for _ in range(2)
        )
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, batch):
        vectors = [
            field(batch.x[column].unsqueeze(1) if column in self.dense else batch.x[column])
            for column, field in zip(self.columns, self.fields)
        ]
        embeddings = torch.stack(vectors, dim=1)
        chunks = [chunk.flatten(1) for chunk in embeddings.split(self.embedding_dim, dim=2)]
        values = self.stem(chunks)
        return torch.cat([tower(values[task]) for task, tower in enumerate(self.towers)], dim=1)

    def training_loss(self, batch, output, *, epoch, batch_index):
        bce = F.binary_cross_entropy_with_logits(output, batch.y, reduction="none").mean(dim=0).sum()
        regularizer = (self.embedding_l2 / 2) * sum(
            field.weight.square().sum() for field in self.fields if isinstance(field, nn.Embedding)
        )
        return {"loss": bce + regularizer, "bce_sum": bce, "embedding_l2": regularizer}

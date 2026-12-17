import torch
from torch import nn


def linear(input_dim, output_dim, *, bias=True):
    layer = nn.Linear(input_dim, output_dim, bias=bias)
    nn.init.xavier_uniform_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def relu_mlp(input_dim, hidden, output_dim=None):
    layers = []
    for width in hidden:
        layers.extend((linear(input_dim, width), nn.ReLU()))
        input_dim = width
    if output_dim is not None:
        layers.append(linear(input_dim, output_dim))
    return nn.Sequential(*layers)


def mix_experts(experts, gate_logits):
    weights = gate_logits.softmax(dim=1)
    return (experts * weights.unsqueeze(-1)).sum(dim=1)


class FieldEncoder(nn.Module):
    def __init__(self, schema, embedding_dim, *, exclude=None, scalar_dense=False,
                 embedding_std=None):
        super().__init__()
        self.columns = tuple(name for name in schema["columns"] if name != exclude)
        self.dense = frozenset(schema["dense_columns"])
        self.fields = nn.ModuleList()
        self.output_dim = 0
        for name in self.columns:
            if name in self.dense:
                field = nn.Identity() if scalar_dense else linear(1, embedding_dim)
                self.output_dim += 1 if scalar_dense else embedding_dim
            else:
                field = nn.Embedding(schema["vocab_sizes"][name], embedding_dim)
                if embedding_std is None:
                    nn.init.xavier_uniform_(field.weight)
                else:
                    nn.init.normal_(field.weight, std=embedding_std)
                self.output_dim += embedding_dim
            self.fields.append(field)

    def forward(self, fields):
        return torch.cat([
            field(fields[name].float().unsqueeze(1) if name in self.dense else fields[name])
            for name, field in zip(self.columns, self.fields)
        ], dim=1)

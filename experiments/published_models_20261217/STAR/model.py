import torch
from torch import nn

from ..layers import FieldEncoder, relu_mlp


class PartitionedNormalization(nn.Module):
    def __init__(self, width, num_domains, epsilon, momentum):
        super().__init__()
        self.epsilon = epsilon
        self.momentum = momentum
        self.gamma = nn.Parameter(torch.ones(width))
        self.beta = nn.Parameter(torch.zeros(width))
        self.domain_gamma = nn.ParameterList(
            nn.Parameter(torch.ones(width)) for _ in range(num_domains)
        )
        self.domain_beta = nn.ParameterList(
            nn.Parameter(torch.zeros(width)) for _ in range(num_domains)
        )
        self.register_buffer("running_mean", torch.zeros(num_domains, width, dtype=torch.float32))
        self.register_buffer("running_var", torch.ones(num_domains, width, dtype=torch.float32))

    def forward(self, values, domain):
        if self.training:
            mean = values.mean(dim=0)
            centered = values - mean
            variance = centered.square().mean(dim=0)
            with torch.no_grad():
                self.running_mean[domain].lerp_(mean, 1.0 - self.momentum)
                self.running_var[domain].lerp_(variance, 1.0 - self.momentum)
        else:
            centered = values - self.running_mean[domain]
            variance = self.running_var[domain]
        scale = self.gamma * self.domain_gamma[domain]
        shift = self.beta + self.domain_beta[domain]
        return scale * centered * torch.rsqrt(variance + self.epsilon) + shift


class StarLinear(nn.Module):
    def __init__(self, input_dim, output_dim, num_domains):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(input_dim, output_dim))
        self.bias = nn.Parameter(torch.zeros(output_dim))
        self.domain_weight = nn.ParameterList(
            nn.Parameter(torch.empty(input_dim, output_dim)) for _ in range(num_domains)
        )
        self.domain_bias = nn.ParameterList(
            nn.Parameter(torch.zeros(output_dim)) for _ in range(num_domains)
        )
        nn.init.xavier_uniform_(self.weight)
        for weight in self.domain_weight:
            nn.init.xavier_uniform_(weight)

    def forward(self, values, domain):
        weight = self.weight * self.domain_weight[domain]
        bias = self.bias + self.domain_bias[domain]
        return values @ weight + bias


class STAR(nn.Module):
    def __init__(self, schema, num_domains, config):
        super().__init__()
        self.num_domains = num_domains
        embedding_dim = config["embedding_dim"]
        embedding_std = config["embedding_std"]
        self.encoder = FieldEncoder(
            schema, embedding_dim, exclude=schema["domain_column"],
            scalar_dense=True, embedding_std=embedding_std,
        )
        self.domain_embedding = nn.ParameterList(
            nn.Parameter(torch.empty(embedding_dim)) for _ in range(num_domains)
        )
        for vector in self.domain_embedding:
            nn.init.normal_(vector, std=embedding_std)
        width = self.encoder.output_dim
        self.pn = PartitionedNormalization(width, num_domains,
                                           config["pn_epsilon"], config["pn_momentum"])
        widths = [width, *config["main_hidden"], 1]
        self.main = nn.ModuleList(
            StarLinear(input_dim, output_dim, num_domains)
            for input_dim, output_dim in zip(widths, widths[1:])
        )
        self.auxiliary = relu_mlp(width + embedding_dim, config["auxiliary_hidden"], 1)

    def forward(self, batch):
        values = self.encoder(batch.x)
        main_logits = values.new_empty((len(values), 1))
        domain_vectors = values.new_empty((len(values), self.domain_embedding[0].numel()))
        for domain in range(self.num_domains):
            positions = (batch.domain == domain).nonzero(as_tuple=True)[0]
            if not positions.numel():
                continue
            hidden = self.pn(values[positions], domain)
            for index in range(len(self.main) - 1):
                hidden = self.main[index](hidden, domain).relu()
            main_logits[positions] = self.main[-1](hidden, domain)
            domain_vectors[positions] = self.domain_embedding[domain]
        return main_logits + self.auxiliary(torch.cat((values, domain_vectors), dim=1))

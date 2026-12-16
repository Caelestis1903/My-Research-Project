"""One-level PLE+SDSP from Wen et al., KDD 2025, DOI 10.1145/3711896.3737043."""

import heapq

import torch
from torch import nn
from torch.nn import functional as F


ROUTING = "mdr"
MOVIELENS_SPARSE = ("user_id", "movie_id", "gender", "occupation", "zip", "cate_id")
DOMAINS = 3
WIDTH = 16
PROTOTYPES = 10
PRIVATE_EXPERTS = 2


def quota_widths(counts, batch_size):
    total = sum(counts)
    if len(counts) != DOMAINS or min(counts) <= 0:
        raise ValueError("SDSP requires three nonempty Train domains")
    widths = [round(count / total * batch_size) for count in counts]
    while sum(widths) > batch_size:
        widths[widths.index(max(widths))] -= 1
    while sum(widths) < batch_size:
        widths[widths.index(min(widths))] += 1
    if min(widths) <= 0 or min(count // width for count, width in zip(counts, widths)) < 1:
        raise ValueError("SDSP requires positive quotas and a full quota batch")
    return widths


class PLESDSP(nn.Module):
    def __init__(self, sparse, dense, vocab_sizes, widths):
        super().__init__()
        self.sparse = tuple(sparse)
        self.dense = tuple(dense)
        self.widths = tuple(widths)
        self.embeddings = nn.ModuleDict()
        for name in self.sparse:
            table = nn.Embedding(vocab_sizes[name], WIDTH)
            nn.init.normal_(table.weight, mean=0, std=1e-4)
            self.embeddings[name] = table
        inputs = WIDTH * len(sparse) + len(dense)
        self.private = nn.ModuleList(nn.Linear(inputs, WIDTH) for _ in range(DOMAINS * PRIVATE_EXPERTS))
        self.shared = nn.ModuleList(nn.Linear(inputs, WIDTH) for _ in range(DOMAINS))
        self.gates = nn.ModuleList(nn.Linear(inputs, PRIVATE_EXPERTS + DOMAINS) for _ in range(DOMAINS))
        self.towers = nn.ModuleList(
            nn.Sequential(nn.Linear(WIDTH, 8), nn.ReLU(), nn.Linear(8, 1)) for _ in range(DOMAINS)
        )
        self.encoders = nn.ModuleList(nn.Linear(width, PROTOTYPES) for width in widths)
        self.decoders = nn.ModuleList(nn.Linear(PROTOTYPES, width) for width in widths)
        self.register_buffer("scored_mask", torch.ones((DOMAINS, DOMAINS), dtype=torch.bool))

    def set_mask(self, domains):
        if len(domains) != DOMAINS or any(
            domain not in sources or any(source not in range(DOMAINS) for source in sources)
            for domain, sources in enumerate(domains)
        ):
            raise ValueError("Each SDSP mask must include the target's own shareable expert")
        self.scored_mask.copy_(torch.tensor(
            [[source in sources for source in range(DOMAINS)] for sources in domains],
            device=self.scored_mask.device,
        ))

    def mask_sets(self):
        return [[source for source, keep in enumerate(row) if keep]
                for row in self.scored_mask.tolist()]

    def domain_outputs(self, features):
        embedded = [self.embeddings[name](features[name]) for name in self.sparse]
        embedded.extend(features[name].float().unsqueeze(1) for name in self.dense)
        x = torch.cat(embedded, dim=1)
        shared = [expert(x).relu() for expert in self.shared]
        for domain, gate in enumerate(self.gates):
            first = domain * PRIVATE_EXPERTS
            specific = [expert(x).relu() for expert in self.private[first:first + PRIVATE_EXPERTS]]
            values = torch.stack(specific + shared, dim=1)
            weights = gate(x).softmax(dim=1).unsqueeze(-1)
            mask = self.scored_mask[domain]
            restricted = torch.cat((weights[:, :PRIVATE_EXPERTS],
                                    weights[:, PRIVATE_EXPERTS:].masked_fill(~mask[:, None], -torch.inf)),
                                   dim=1).softmax(dim=1)
            yield (values * torch.where(mask.all(), weights, restricted)).sum(dim=1)

    def predict(self, batch):
        logit = batch.domain.new_zeros((len(batch.domain), 1), dtype=torch.float32)
        representations = []
        for domain, (hidden, tower) in enumerate(zip(self.domain_outputs(batch.x), self.towers)):
            rows = batch.domain == domain
            logit = torch.where(rows.unsqueeze(1), tower(hidden), logit)
            representations.append((rows, hidden))
        return logit, representations

    def forward(self, batch):
        logit, _ = self.predict(batch)
        return logit

    def reconstruct(self, domain, hidden):
        hidden = hidden.detach()
        count = len(hidden)
        encoder, decoder = self.encoders[domain], self.decoders[domain]
        latent = F.linear(hidden.T, encoder.weight[:, :count], encoder.bias).relu()
        decoded = F.linear(latent, decoder.weight[:count], decoder.bias[:count]).relu()
        return latent.T, decoded.T

    def training_objective(self, batch, prototype_weight):
        logit, representations = self.predict(batch)
        bce = F.binary_cross_entropy(logit.sigmoid(), batch.y.float())
        prototypes = []
        reconstruction = bce.new_zeros(())
        for domain, (rows, hidden) in enumerate(representations):
            observed = hidden[rows].detach()
            if len(observed) == 0:
                prototypes.append(None)
                continue
            latent, decoded = self.reconstruct(domain, observed)
            prototypes.append(latent)
            reconstruction = reconstruction + torch.linalg.vector_norm(decoded - observed)
        loss = bce + prototype_weight * reconstruction
        return loss, bce, reconstruction, tuple(prototypes)


def build_model(feature_specs, *, num_domains, num_tasks, config, train_data):
    if (num_domains, num_tasks) != (DOMAINS, 1):
        raise ValueError("SDSP requires three domains and one task per member")
    domain_name = feature_specs["domain_column"]
    sparse_set = set(feature_specs["sparse_columns"])
    if config["dataset"] == "movielens":
        sparse, dense = MOVIELENS_SPARSE, ("age",)
    else:
        sparse = tuple(name for name in feature_specs["columns"] if name != domain_name)
        dense = ()
    if not set(sparse) <= sparse_set or not set(dense) <= set(feature_specs["dense_columns"]):
        raise ValueError("The packed feature schema differs from the approved SDSP preset")
    counts = torch.bincount(train_data.domain, minlength=DOMAINS).tolist()
    if counts != config["data_identity"]["train_domain_counts"]:
        raise ValueError("The packed Train domain counts differ from the EXP068 identity")
    widths = quota_widths(counts, config["batch_size"])
    return PLESDSP(sparse, dense, feature_specs["vocab_sizes"], widths)


@torch.no_grad()
def directed_distances(prototypes):
    by_target = []
    for target, left in enumerate(prototypes):
        distances = []
        for source, right in enumerate(prototypes):
            if source == target:
                distances.append(left.new_zeros(()))
            else:
                pairs = F.pairwise_distance(left[:, None, :], right[None, :, :], p=2, eps=1e-6)
                # Keep the release's ordered additions across target prototypes.
                distances.append(sum(pairs.min(dim=1).values.unbind()) / len(left))
        by_target.append(torch.stack(distances))
    return torch.stack(by_target).cpu().tolist()


def nearest_domains(distances, requested):
    nearest = heapq.nsmallest(requested + 1, distances)
    return [source for source, distance in enumerate(distances) if distance in nearest]

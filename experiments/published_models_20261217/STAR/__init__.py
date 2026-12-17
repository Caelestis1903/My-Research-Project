import json
from pathlib import Path

import torch

from .model import STAR

ROUTING = "mdr"
CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())


def build_model(feature_specs, *, num_domains, num_tasks, config, train_data):
    if (num_domains, num_tasks) != (3, 1):
        raise ValueError("STAR members require three domains and one task")
    return STAR(feature_specs, num_domains, config)


def iter_train_positions(domain_ids, batch_size, generator):
    batches = []
    for domain in range(3):
        positions = (domain_ids == domain).nonzero(as_tuple=True)[0]
        if positions.numel():
            shuffled = positions[torch.randperm(positions.numel(), generator=generator)]
            batches.extend(shuffled.split(batch_size))
    for batch_index in torch.randperm(len(batches), generator=generator).tolist():
        yield batches[batch_index]

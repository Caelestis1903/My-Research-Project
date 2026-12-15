"""MGOE with one two-task member per domain."""

from .graph import CLUSTERS, RECENT, TAU, prepare_graph
from .graph_keys import graph_source_identity, prepare_graph_keys
from .model import MGOE

ROUTING = "mtl"
CONFIG = {
    "learning_rates": [0.005, 0.001],
    "batch_size": 1024,
    "max_epochs": 10,
    "min_epochs": 4,
    "patience": 5,
    "shuffle": True,
    "adam_weight_decay": 1e-5,
    "adam_betas": [0.9, 0.999],
    "adam_eps": 1e-8,
    "source": {
        "paper": "https://doi.org/10.1145/3770854.3783958",
        "arxiv": "https://arxiv.org/abs/2506.10520v5",
        "repository": "https://github.com/RainmannnnN/MGOE",
        "commit": "5766bc4ccd34e7ffe191bc8cb1b2d50ce6d5ca28",
    },
    "architecture": {
        "embedding_dim": 10, "clusters": CLUSTERS, "recent": RECENT, "tau": TAU,
        "expert_widths": [256, 256, 256], "gate_widths": [128, 64],
        "tower_widths": [200, 80], "layers": 1, "specific_experts": 4,
        "shared_experts": 1, "explicit_l2": 1e-5,
    },
}


def build_model(feature_specs, *, num_domains, num_tasks, config, train_data):
    if (num_domains, num_tasks) != (1, 2):
        raise ValueError("MGOE requires one domain and two tasks per member")
    graph, receipt = prepare_graph(train_data, config)
    return MGOE(graph, receipt, config["architecture"])

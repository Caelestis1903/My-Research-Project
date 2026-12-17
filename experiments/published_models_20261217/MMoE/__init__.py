import json
from pathlib import Path

from .model import MMoE

ROUTING = "mtl"
CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())


def build_model(feature_specs, *, num_domains, num_tasks, config, train_data):
    if (num_domains, num_tasks) != (1, 2):
        raise ValueError("MMoE members require one domain and two tasks")
    return MMoE(feature_specs, config)

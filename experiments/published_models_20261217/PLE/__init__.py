import json
from pathlib import Path

from .model import PLE

ROUTING = "mtl"
CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())


def build_model(feature_specs, *, num_domains, num_tasks, config, train_data):
    if (num_domains, num_tasks) != (1, 2):
        raise ValueError("PLE members require one domain and two tasks")
    return PLE(feature_specs, config)

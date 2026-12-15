import json
from pathlib import Path

from .model import STEM

ROUTING = "mtl"
CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())


def build_model(feature_specs, *, num_domains, num_tasks, config, train_data):
    if num_domains != 1 or num_tasks != 2:
        raise ValueError("STEM members require one domain and two tasks")
    return STEM(feature_specs, config)

"""HiNet source adaptation for the joint EXP088 route."""

import json
from pathlib import Path

from .model import HiNet


ROUTING = "mdmt"
CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())


def build_model(feature_specs, *, num_domains, num_tasks, config, train_data):
    if (num_domains, num_tasks) != (3, 2):
        raise ValueError("HiNet requires three domains and two tasks")
    return HiNet(feature_specs, num_domains, num_tasks, config)

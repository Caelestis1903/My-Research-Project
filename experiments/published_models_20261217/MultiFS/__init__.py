"""MultiFS–DeepFM three-domain, single-task member."""

import json
from pathlib import Path

from .model import DOMAINS, MultiFS

ROUTING = "mdr"
CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())


def build_model(feature_specs, *, num_domains, num_tasks, config, train_data):
    if (num_domains, num_tasks) != (DOMAINS, 1):
        raise ValueError("MultiFS requires three domains and one task per member")
    return MultiFS(feature_specs, config)

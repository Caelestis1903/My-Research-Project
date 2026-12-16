"""AREAD as a three-domain single-task member of the EXP068 benchmark."""

import json
from pathlib import Path

from .model import AREAD, DOMAINS

ROUTING = "mdr"
CONFIG_PATH = Path(__file__).with_name("config.json")
CONFIG = json.loads(CONFIG_PATH.read_text())


def build_model(feature_specs, *, num_domains, num_tasks, config, train_data):
    if num_domains != DOMAINS or num_tasks != 1:
        raise ValueError("AREAD members require three domains and one output task")
    return AREAD(feature_specs, config)

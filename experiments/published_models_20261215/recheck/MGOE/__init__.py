"""Approved MGOE candidates under the existing per-domain routing."""

from ...MGOE import CONFIG, ROUTING, graph_source_identity, prepare_graph, prepare_graph_keys
from .diagnostics import validation_diagnostics
from .model import MGOE

SOURCE_DEPENDENCIES = ("MGOE/model.py", "MGOE/diagnostics.py")


def build_model(feature_specs, *, num_domains, num_tasks, config, train_data):
    if (num_domains, num_tasks) != (1, 2):
        raise ValueError("MGOE requires one domain and two tasks per member")
    graph, receipt = prepare_graph(train_data, config)
    return MGOE(graph, receipt, config)
